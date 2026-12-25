import math

import numpy as np
from scipy.linalg import solve_triangular

from ._candidates import _IncProj
from ._config import BIG_ROWS, LEAN_CAP, MAX_SWAPS, NOVELTY_MIN, PEN0, SWAP_TOL, SWAP_TRY
from ._hat import _HatInc
from ._labels import _Ctx, _rule_matrix
from ._linalg import _gs_add, _gs_basis, _ut, _ut_tri
from ._loss import _bias0, _dispersion, _gh, _objective, _refit, _refit_lag
from ._search import _search, _search_hb, _search_hinc


class _PathState:
    """State of _grow_steps between two rules (one fold, one vocabulary, no depth): the
    rules so far, their weights, the span basis and the novelty sums."""

    def __init__(self, model=None, ctx=None, y=None, kmax=0, alpha=0.0, hb=None, chb=None):
        if model is None:
            return
        self.chb = chb
        Phi, Phi2, _, _, cov1, _, _ = ctx
        n = len(y)
        self.model, self.ctx, self.y, self.kmax, self.alpha, self.hb = (
            model,
            ctx,
            y,
            kmax,
            alpha,
            hb,
        )
        self.chosen = set()
        self.Q = np.ones((n, 1))
        self.QT = np.ones((1, n))
        self.theta = np.array([_bias0(model.cfg, y)])
        self.E = np.empty((kmax + 1, n))
        self.E[0] = 1.0 / math.sqrt(n)
        self.r = 1
        sq = Phi2.sum(axis=0)
        ssc = sq - cov1 * cov1 / n
        self.nov_ok = ssc > 1e-12 * np.maximum(sq, 1e-300)
        self.nov_bar = sq - NOVELTY_MIN * ssc
        self.nov = (self.E[0] @ Phi) ** 2
        self.k = 0
        self.lag = None

    def copy(self):
        c = _PathState()
        c.model, c.ctx, c.y, c.kmax, c.alpha, c.hb = (
            self.model,
            self.ctx,
            self.y,
            self.kmax,
            self.alpha,
            self.hb,
        )
        c.chb = self.chb
        c.chosen = set(self.chosen)
        c.Q, c.QT, c.theta = (self.Q, self.QT, self.theta)
        c.E = self.E.copy()
        c.r = self.r
        c.nov_ok = self.nov_ok.copy()
        c.nov_bar, c.nov = (self.nov_bar, self.nov)
        c.k = self.k
        c.lag = self.lag
        return c

    def search(self, depth):
        """The search of _grow_steps to depth: the best after each level (a list)."""
        Phi, Phi2, Phi32, var_of, cov1, min_cov, max_cov = self.ctx
        model, y, Q, hb, alpha = (self.model, self.y, self.Q, self.hb, self.alpha)
        g, h = _gh(model.cfg, y, Q @ self.theta)
        pen = np.full(Q.shape[1], alpha)
        pen[0] = PEN0
        novel = self.nov_ok & (self.nov < self.nov_bar)
        self.lag = None
        levels = []
        if hb is None or hb[3]["own"].size:
            Ut = _ut(Q, h, pen, QT=self.QT)
            _search(
                Phi,
                Phi2,
                Phi32,
                cov1,
                var_of,
                g,
                h,
                Ut,
                self.E[: self.r],
                _dispersion(model.cfg, g),
                alpha,
                depth,
                min_cov,
                max_cov,
                self.chosen,
                None if hb is None else hb[:3],
                novel=novel,
                levels=levels,
                bar_skip=model.task == "binary",
                haux=None if hb is None else hb[3],
                chb=self.chb,
            )
        elif len(y) >= BIG_ROWS:
            Ut, Lc, hQ = _ut_tri(Q, h, pen, keep=True)
            if model.task == "binary":
                self.lag = (Lc, hQ)
            del Lc, hQ
        else:
            Ut = _ut_tri(Q, h, pen, QT=self.QT)
        if hb is not None and (not hb[3]["own"].size):
            _search_hb(
                Phi,
                Phi2,
                Phi32,
                cov1,
                var_of,
                g,
                h,
                Ut,
                self.E[: self.r],
                _dispersion(model.cfg, g),
                alpha,
                depth,
                min_cov,
                max_cov,
                self.chosen,
                hb,
                novel=novel,
                levels=levels,
                bar_skip=model.task == "binary",
            )
        return levels

    def apply(self, best):
        """The rule found joins: weights refitted, span basis and novelty sums grown."""
        Phi = self.ctx[0]
        model, y, alpha = (self.model, self.y, self.alpha)
        _, rule, m = best
        self.chosen.add(rule)
        if len(rule) == 1:
            self.nov_ok[rule[0]] = False
        Q = np.column_stack([self.Q, m])
        QT = np.vstack([self.QT, m])
        pen = np.full(Q.shape[1], alpha)
        pen[0] = PEN0
        if self.lag is not None:
            self.theta = _refit_lag(model.cfg, Q, y, pen, np.append(self.theta, 0.0), *self.lag)
        else:
            self.theta = _refit(model.cfg, Q, y, pen, np.append(self.theta, 0.0), QT=QT)
        self.Q, self.QT = (Q, QT)
        E, r = (self.E, self.r)
        v = m - E[:r].T @ (E[:r] @ m)
        v -= E[:r].T @ (E[:r] @ v)
        nv = float(np.sqrt(v @ v))
        if nv > 1e-07 * float(np.sqrt(m @ m)):
            E[r] = v / nv
            self.nov = self.nov + (E[r] @ Phi) ** 2
            self.r = r + 1
        self.k += 1


class _DepthFamily:
    """Fold paths of the configurations (v, 1), (v, 2), ... of one vocabulary on one fold.
    Paths whose rules agree so far share one state: a search to the deepest depth among
    them ranks the shallower levels exactly as their own searches would (_search adds
    the levels one after the other), so one search and one refit serve them all; a path
    that takes another rule, or does not move at this step, goes on from a copy.
    want: the depths that the caller advances at this step."""

    def __init__(self, state, depths):
        self.of = {d: state for d in depths}
        self.pend = {}
        self.want = set(depths)

    def next(self, d):
        if d in self.pend:
            return self.pend.pop(d)
        st = self.of.get(d)
        if st is None:
            return None
        mates = [e for e in sorted(self.of) if self.of[e] is st]
        go = [e for e in mates if e == d or (e in self.want and e not in self.pend)]
        for e in mates:
            if e not in go:
                self.of[e] = st.copy()
        res = {}
        if st.k < st.kmax:
            levels = st.search(max(go))
            for e in go:
                b = levels[min(e, len(levels)) - 1] if levels else None
                res[e] = b if b is not None and b[0] > 1e-12 else None
        groups = {}
        for e in go:
            groups.setdefault(None if res.get(e) is None else res[e][1], []).append(e)
        keys = [key for key in groups if key is not None]
        states = {key: st if i == 0 else st.copy() for i, key in enumerate(keys)}
        for key in keys:
            states[key].apply(res[groups[key][0]])
            for e in groups[key]:
                self.of[e] = states[key]
        for e in groups.get(None, []):
            del self.of[e]
        for e in go:
            if e != d:
                self.pend[e] = None if res.get(e) is None else res[e][1]
        return None if res.get(d) is None else res[d][1]


def _family_steps(fam, d):
    """Generator of the rules of depth d of a _DepthFamily (as _grow_steps yields them)."""
    while True:
        rule = fam.next(d)
        if rule is None:
            return
        yield rule


def _replay_steps(rules, gen):
    """The rules a path generator already yielded, then the generator itself."""
    for rule in list(rules):
        yield rule
    for rule in gen:
        yield rule


def _grow_inc(cfg, ctx, y, depth, kmax, alpha, start, depth2, switch):
    """_grow from start (squared loss, plain residuals), U' grown by bordering."""
    Phi, Phi2, Phi32, var_of, cov1, min_cov, max_cov = ctx
    n = len(y)
    rules = list(start)
    chosen = set(rules)
    Q = np.column_stack([np.ones(n), _rule_matrix(Phi, rules)])
    kq = Q.shape[1]
    pen = np.full(kq, alpha)
    pen[0] = PEN0
    try:
        Lc = np.linalg.cholesky(Q.T @ Q + np.diag(pen))
    except np.linalg.LinAlgError:
        return None
    U = np.empty((kq + kmax, n))
    U[:kq] = solve_triangular(Lc, Q.T, lower=True, check_finite=False)
    z = list(U[:kq] @ y)
    E = np.empty((kq + kmax, n))
    r = 0
    for j in range(kq):
        r = _gs_add(E, r, Q[:, j])
    P = U[:kq] @ Phi
    inc = _IncProj(Phi32, np.einsum("kl,kl->l", P, P))
    ones = np.ones(n)
    for _ in range(kmax - len(rules)):
        Ut = U[:kq]
        g = y - Ut.T @ np.array(z)
        inc.Ut = Ut
        dpt = depth2 if switch is not None and len(rules) >= switch else depth
        best = _search(
            Phi,
            Phi2,
            Phi32,
            cov1,
            var_of,
            g,
            ones,
            Ut,
            E[:r],
            _dispersion(cfg, g),
            alpha,
            dpt,
            min_cov,
            max_cov,
            chosen,
            inc=inc,
        )
        if best is None or not best[0] > 1e-12:
            break
        _, rule, m = best
        rules.append(rule)
        chosen.add(rule)
        lv = Ut @ m
        d2 = float(m @ m) + alpha - float(lv @ lv)
        if not d2 > 0.0:
            return None
        u = (m - Ut.T @ lv) / math.sqrt(d2)
        U[kq] = u
        kq += 1
        z.append(float(u @ y))
        inc.p1 = inc.p1 + (u @ Phi) ** 2
        r = _gs_add(E, r, m)
    return rules


def _grow_steps(cfg, ctx, y, depth, kmax, alpha, hb=None, force=False):
    """_grow (no warm start, depth switch or leave-one-out), one rule per step; the
    span basis grows by Gram-Schmidt."""
    Phi, Phi2, Phi32, var_of, cov1, min_cov, max_cov = ctx
    n = len(y)
    chosen = set()
    Q = np.ones((n, 1))
    theta = np.array([_bias0(cfg, y)])
    E = np.empty((kmax + 1, n))
    E[0] = 1.0 / math.sqrt(n)
    r = 1
    sq = Phi2.sum(axis=0)
    ssc = sq - cov1 * cov1 / n
    nov_ok = ssc > 1e-12 * np.maximum(sq, 1e-300)
    nov_bar = sq - NOVELTY_MIN * ssc
    nov = (E[0] @ Phi) ** 2
    for _ in range(kmax):
        g, h = _gh(cfg, y, Q @ theta)
        pen = np.full(Q.shape[1], alpha)
        pen[0] = PEN0
        novel = nov_ok & (nov < nov_bar)
        Ut, Lc, hQ = _ut_tri(Q, h, pen, keep=True)
        lag = (Lc, hQ)
        del Lc, hQ
        best = _search_hb(
            Phi,
            Phi2,
            Phi32,
            cov1,
            var_of,
            g,
            h,
            Ut,
            E[:r],
            _dispersion(cfg, g),
            alpha,
            depth,
            min_cov,
            max_cov,
            chosen,
            hb,
            novel=novel,
            bar_skip=True,
        )
        del Ut
        if best is None or not best[0] > 1e-12:
            return
        _, rule, m = best
        chosen.add(rule)
        if len(rule) == 1:
            nov_ok[rule[0]] = False
        Q = np.column_stack([Q, m])
        pen = np.full(Q.shape[1], alpha)
        pen[0] = PEN0
        theta = _refit_lag(cfg, Q, y, pen, np.append(theta, 0.0), *lag)
        del lag
        v = m - E[:r].T @ (E[:r] @ m)
        v -= E[:r].T @ (E[:r] @ v)
        nv = float(np.sqrt(v @ v))
        if nv > 1e-07 * float(np.sqrt(m @ m)):
            E[r] = v / nv
            nov = nov + (E[r] @ Phi) ** 2
            r += 1
        yield rule


def _grow_lean(cfg, ctx, y, depth, kmax, alpha, hb, store):
    """_grow_steps on a _RowsPhi, columns written to store."""
    Phi, sq, _, var_of, cov1, min_cov, max_cov = ctx
    Hb, _, Cs, aux = hb
    CT = Cs.T.tocsr()
    n = len(y)
    chosen = set()
    theta = np.array([_bias0(cfg, y)])
    E = np.empty((int(min(kmax + 1, LEAN_CAP)), n))
    E[0] = 1.0 / math.sqrt(n)
    r = 1
    ssc = sq - cov1 * cov1 / n
    nov_ok = ssc > 1e-12 * np.maximum(sq, 1e-300)
    nov_bar = sq - NOVELTY_MIN * ssc
    nov = (CT @ (E[0] @ Hb)) ** 2
    for k in range(kmax):
        Q = store(k + 1)
        g, h = _gh(cfg, y, Q @ theta)
        pen = np.full(k + 1, alpha)
        pen[0] = PEN0
        novel = nov_ok & (nov < nov_bar)
        Ut, Lc, hQ = _ut_tri(Q, h, pen, keep=True)
        best = _search_hb(
            Phi,
            None,
            None,
            cov1,
            var_of,
            g,
            h,
            Ut,
            E[:r],
            _dispersion(cfg, g),
            alpha,
            depth,
            min_cov,
            max_cov,
            chosen,
            hb,
            novel=novel,
            bar_skip=cfg.task == "binary",
        )
        if best is None or not best[0] > 1e-12:
            return
        _, rule, m = best
        chosen.add(rule)
        if len(rule) == 1:
            nov_ok[rule[0]] = False
        Q = store(k + 2)
        Q[:, k + 1] = m
        pen = np.full(k + 2, alpha)
        pen[0] = PEN0
        theta = _refit_lag(cfg, Q, y, pen, np.append(theta, 0.0), Lc, hQ)
        del Lc, hQ
        v = m - E[:r].T @ (E[:r] @ m)
        v -= E[:r].T @ (E[:r] @ v)
        nv = float(np.sqrt(v @ v))
        if nv > 1e-07 * float(np.sqrt(m @ m)):
            if r == E.shape[0]:
                E = np.vstack([E, np.empty((int(min(LEAN_CAP // 2, kmax + 1 - r)), n))])
            E[r] = v / nv
            nov = nov + (CT @ (E[r] @ Hb)) ** 2
            r += 1
        del Ut, g, h, best, m, v, Q
        yield rule


def _swap(cfg, ctx, y, rules, depth, alpha, hb=None):
    """Exchange rules at fixed size while the exact penalised objective decreases."""
    Phi, Phi2, Phi32, var_of, cov1, min_cov, max_cov = ctx
    n = len(y)
    rules = list(rules)
    K = len(rules)
    if K == 0:
        return rules
    pen = np.full(K + 1, alpha)
    pen[0] = PEN0
    Q = np.column_stack([np.ones(n), _rule_matrix(Phi, rules)])
    theta0 = np.zeros(K + 1)
    theta0[0] = _bias0(cfg, y)
    theta = _refit(cfg, Q, y, pen, theta0)
    obj = _objective(cfg, Q, y, pen, theta)
    hz = None
    if hb is None and isinstance(ctx, _Ctx) and (ctx.hb is not None):
        hz = _HatInc(ctx.hb, Phi2)
    for _ in range(MAX_SWAPS):
        _, h = _gh(cfg, y, Q @ theta)
        A = Q.T @ (Q * h[:, None]) + np.diag(pen)
        try:
            dinv = np.diag(np.linalg.inv(A))
        except np.linalg.LinAlgError:
            break
        cost = theta[1:] ** 2 / np.maximum(dinv[1:], 1e-300)
        swapped = False
        for j in np.argsort(cost)[:SWAP_TRY]:
            col = int(j) + 1
            keep = np.array([c for c in range(K + 1) if c != col], dtype=int)
            Qm = Q[:, keep]
            pm = pen[keep]
            tm = _refit(cfg, Qm, y, pm, theta[keep])
            gm, hm = _gh(cfg, y, Qm @ tm)
            Z = _gs_basis(Qm)
            if hb is not None:
                Ut = _ut_tri(Qm, hm, pm)
                best = _search_hb(
                    Phi,
                    Phi2,
                    Phi32,
                    cov1,
                    var_of,
                    gm,
                    hm,
                    Ut,
                    Z,
                    _dispersion(cfg, gm),
                    alpha,
                    depth,
                    min_cov,
                    max_cov,
                    set(rules),
                    hb,
                    bar_skip=cfg.task == "binary",
                )
            elif hz is not None:
                hz.memo, hz.UT, hz.kt = ({}, None, 0)
                best = _search_hinc(
                    Phi,
                    Phi2,
                    cov1,
                    var_of,
                    gm,
                    _ut(Qm, hm, pm),
                    Z,
                    _dispersion(cfg, gm),
                    alpha,
                    depth,
                    min_cov,
                    max_cov,
                    set(rules),
                    hz,
                )
            else:
                Ut = _ut(Qm, hm, pm)
                best = _search(
                    Phi,
                    Phi2,
                    Phi32,
                    cov1,
                    var_of,
                    gm,
                    hm,
                    Ut,
                    Z,
                    _dispersion(cfg, gm),
                    alpha,
                    depth,
                    min_cov,
                    max_cov,
                    set(rules),
                    bar_skip=cfg.task == "binary",
                )
            if best is None or not best[0] > 1e-12:
                continue
            _, rule, m = best
            Qn = np.column_stack([Qm, m])
            tn = _refit(cfg, Qn, y, pen, np.append(tm, 0.0))
            on = _objective(cfg, Qn, y, pen, tn)
            if on < obj - SWAP_TOL * (1.0 + abs(obj)):
                del rules[col - 1]
                rules.append(rule)
                Q, theta, obj = (Qn, tn, on)
                swapped = True
                break
        if not swapped:
            break
    return rules
