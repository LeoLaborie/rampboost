import math

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import nnls

from ._candidates import _CertFail, _CertProj, _IncProj
from ._conclusions import (
    _centres,
    _curve_opt,
    _dual_ridge,
    _dual_ridge_coef,
    _klr_exact,
    _plr,
    _press,
    _primal,
    _rank_stats,
    _slope_gram,
    _slope_inputs,
    _tsk_design,
    _tsk_exact,
    _tsk_pen,
    _z_stats,
)
from ._config import (
    ALPHA_GEN,
    ALPHA_GRID,
    BAR_REJ,
    BEAM,
    BIG_REG_ROWS,
    BIG_ROWS,
    COARSE,
    COMPACT_TOL,
    ES_CAP,
    ES_KMIN,
    ES_MEM,
    ES_MEM_REG,
    ES_TREND,
    ES_WIN,
    EXT_DEPTH_ADD,
    EXT_TOL,
    EXT_TRIGGER,
    EXT_WIN,
    EXTRAP_MIN,
    EXTRAP_REPS,
    GP_FOLD_ITER,
    GP_ITER,
    GP_NMAX,
    GP_PRIOR,
    GP_PROTO,
    GP_ROOM,
    GP_TRIM,
    GP_WMAX,
    HATS_MAX,
    HIGH,
    LEV_MAX,
    LEV_POWER,
    LOG_CLIP,
    LOG_TOL,
    LOG_WIN,
    MAX_COND,
    MISSING,
    NOVELTY_MIN,
    NUMERICAL_ERRORS,
    PEN0,
    PRESS_STEP,
    RAW,
    REFINE_ROUNDS,
    REFINE_TOL,
    REFINE_WIN,
    SE_MULT,
    SELECT_TOL,
    VOCABS,
    _counted,
)
from ._grow import (
    _DepthFamily,
    _family_steps,
    _grow_inc,
    _grow_lean,
    _grow_steps,
    _PathState,
    _replay_steps,
    _swap,
)
from ._hat import _big_hb, _hat_design, _HatInc, _lean_context
from ._kernel import _gp_fit, _gp_stats, _gp_values
from ._labels import (
    _build_labels,
    _cond_data,
    _cond_design,
    _cond_mu,
    _context,
    _Ctx,
    _label_values,
    _layout,
    _rule_matrix,
    _rule_rows,
)
from ._linalg import _gemm_tile, _gs_add, _ridge_solve, _ut
from ._loss import _bias0, _dispersion, _f1, _f1_threshold, _gh, _refit
from ._refine import _refine_path, _refined_loss
from ._rulebase import _compact, _compact_values
from ._search import _search, _search_hinc
from ._slopes import _SlopeSelector
from ._trackers import (
    _copy_fold,
    _FastPaths,
    _LeanPaths,
    _LogitPaths,
    _RegPath,
    _sure_all_gt,
    _sure_argmin,
    _sure_select,
    _Unsure,
)
from ._validation import _folds, _heldout_loss, _lean_setup, _oof_paths, _oof_pipeline, _path_losses


class _RuleBooster:
    def __init__(self, cfg):
        self.cfg = cfg
        self.task = cfg.task
        self.seed = cfg.seed
        self.slopes_ = None
        self.cst_ = [0, 0, 0, 0]
        self.zstats_ = None
        self.threshold_ = 0.0
        self.weak_ = False
        self.c_labels_ = None
        self.log_target_ = False
        self.log_model_ = None
        self.log_mode_ = "log"
        self.add_weight_ = 0.0
        self.oof_ = None
        self.cfg_ = None
        self.loo_allowed = True
        self.gp_ = None
        self.gp_w_ = (1.0, 0.0)
        self.coof_ = None
        self.s1_refined_ = None
        self.s1_decide_ = None
        self.s1_run_ = None
        self.big_reg_ = False

    def _grow(
        self,
        ctx,
        y,
        depth,
        kmax,
        alpha,
        start=None,
        depth2=None,
        switch=None,
        loo_from=None,
        fold=False,
    ):
        """Greedy path of kmax rules; from rule index `switch` on, the search depth is
        depth2. `start` continues an existing path (warm start). From rule index
        `loo_from` on (regression), the search uses leave-one-out residuals."""
        if self.task == "regression" and self.big_reg_:
            return self._grow_big(ctx, y, depth, kmax, alpha, start, depth2, switch, loo_from, fold)
        Phi, Phi2, Phi32, var_of, cov1, min_cov, max_cov = ctx
        n = len(y)
        rules, chosen = ([], set())
        Q = np.ones((n, 1))
        theta = np.array([_bias0(self.cfg, y)])
        E = np.empty((2 + max(kmax, len(start) if start else 0), n))
        E[0] = 1.0 / math.sqrt(n)
        r = 1
        if start:
            rules = list(start)
            chosen = set(rules)
            Q = np.column_stack([Q, _rule_matrix(Phi, rules)])
            for j in range(1, Q.shape[1]):
                r = _gs_add(E, r, Q[:, j])
            pen = np.full(Q.shape[1], alpha)
            pen[0] = PEN0
            theta = _refit(self.cfg, Q, y, pen, np.append(theta, np.zeros(len(rules))))
        cert = _CertProj(Phi32, Phi2) if self.task == "regression" else None
        if fold:
            sq = Phi2.sum(axis=0)
            ssc = sq - cov1 * cov1 / n
            nov_ok = ssc > 1e-12 * np.maximum(sq, 1e-300)
            for rule in rules:
                if len(rule) == 1:
                    nov_ok[rule[0]] = False
            nov_bar = sq - NOVELTY_MIN * ssc
            Pz = E[:r] @ Phi
            nov = np.einsum("kl,kl->l", Pz, Pz)
        for _ in range(kmax - len(rules)):
            g, h = _gh(self.cfg, y, Q @ theta)
            pen = np.full(Q.shape[1], alpha)
            pen[0] = PEN0
            Ut = _ut(Q, h, pen)
            Z = E[:r]
            dpt = depth
            if switch is not None and depth2 is not None and (len(rules) >= switch):
                dpt = depth2
            if loo_from is not None and len(rules) >= loo_from and (self.task == "regression"):
                lev = np.einsum("ki,ki->i", Ut, Ut)
                r0 = g
                g = g * (1.0 - np.minimum(lev, LEV_MAX)) ** LEV_POWER
                g = g - Ut.T @ (Ut @ (g - r0))
            novel = nov_ok & (nov < nov_bar) if fold else None
            best = None
            if cert is not None:
                try:
                    best = _search(
                        Phi,
                        Phi2,
                        Phi32,
                        cov1,
                        var_of,
                        g,
                        h,
                        Ut,
                        Z,
                        _dispersion(self.cfg, g),
                        alpha,
                        dpt,
                        min_cov,
                        max_cov,
                        chosen,
                        novel=novel,
                        cert=cert,
                    )
                except _CertFail:
                    cert.stats[2] += 1
                    best = _search(
                        Phi,
                        Phi2,
                        Phi32,
                        cov1,
                        var_of,
                        g,
                        h,
                        Ut,
                        Z,
                        _dispersion(self.cfg, g),
                        alpha,
                        dpt,
                        min_cov,
                        max_cov,
                        chosen,
                        novel=novel,
                    )
            else:
                best = _search(
                    Phi,
                    Phi2,
                    Phi32,
                    cov1,
                    var_of,
                    g,
                    h,
                    Ut,
                    Z,
                    _dispersion(self.cfg, g),
                    alpha,
                    dpt,
                    min_cov,
                    max_cov,
                    chosen,
                    novel=novel,
                    bar_skip=self.task == "binary",
                )
            if best is None or not best[0] > 1e-12:
                break
            _, rule, m = best
            rules.append(rule)
            chosen.add(rule)
            Q = np.column_stack([Q, m])
            r_old, r = (r, _gs_add(E, r, m))
            if fold:
                if len(rule) == 1:
                    nov_ok[rule[0]] = False
                if r > r_old:
                    nov = nov + (E[r_old] @ Phi) ** 2
            pen = np.full(Q.shape[1], alpha)
            pen[0] = PEN0
            theta = _refit(self.cfg, Q, y, pen, np.append(theta, 0.0))
        if cert is not None:
            self.cst_ = [a + b for a, b in zip(self.cst_, cert.stats)]
        return rules

    def _grow_big(self, ctx, y, depth, kmax, alpha, start, depth2, switch, loo_from, fold):
        """_grow past BIG_REG_ROWS: U' bordered, projections by _IncProj."""
        Phi, Phi2, Phi32, var_of, cov1, min_cov, max_cov = ctx
        n = len(y)
        rules = list(start) if start else []
        chosen = set(rules)
        Q = np.ones((n, 1))
        if rules:
            Q = np.column_stack([Q, _rule_matrix(Phi, rules)])
        kq = Q.shape[1]
        pen = np.full(kq, alpha)
        pen[0] = PEN0
        try:
            Lc = np.linalg.cholesky(Q.T @ Q + np.diag(pen))
        except np.linalg.LinAlgError:
            self.big_reg_ = False
            try:
                return self._grow(
                    ctx,
                    y,
                    depth,
                    kmax,
                    alpha,
                    start=start,
                    depth2=depth2,
                    switch=switch,
                    loo_from=loo_from,
                    fold=fold,
                )
            finally:
                self.big_reg_ = True
        cap = kq + max(kmax - len(rules), 0)
        U = np.empty((cap, n))
        U[:kq] = solve_triangular(Lc, Q.T, lower=True, check_finite=False)
        z = np.empty(cap)
        z[:kq] = U[:kq] @ y
        del Q, Lc
        E = np.empty((cap + 1, n))
        E[0] = 1.0 / math.sqrt(n)
        r = 1
        for rule in rules:
            r = _gs_add(E, r, _rule_matrix(Phi, [rule])[:, 0])
        P = U[:kq] @ Phi
        inc = _IncProj(Phi32, np.einsum("kl,kl->l", P, P))
        del P
        if fold:
            sq = Phi2.sum(axis=0)
            ssc = sq - cov1 * cov1 / n
            nov_ok = ssc > 1e-12 * np.maximum(sq, 1e-300)
            for rule in rules:
                if len(rule) == 1:
                    nov_ok[rule[0]] = False
            nov_bar = sq - NOVELTY_MIN * ssc
            Pz = E[:r] @ Phi
            nov = np.einsum("kl,kl->l", Pz, Pz)
            del Pz
        ones = np.ones(n)
        hb = ctx.hb if isinstance(ctx, _Ctx) else None
        hinc = _HatInc(hb, Phi2) if hb is not None else None
        for _ in range(kmax - len(rules)):
            Ut = U[:kq]
            if kq == 1:
                g = _gh(self.cfg, y, np.ones((n, 1)) @ np.array([_bias0(self.cfg, y)]))[0]
            else:
                g = y - Ut.T @ z[:kq]
            dpt = depth
            if switch is not None and depth2 is not None and (len(rules) >= switch):
                dpt = depth2
            if loo_from is not None and len(rules) >= loo_from:
                lev = np.einsum("ki,ki->i", Ut, Ut)
                r0 = g
                g = g * (1.0 - np.minimum(lev, LEV_MAX)) ** LEV_POWER
                g = g - Ut.T @ (Ut @ (g - r0))
            inc.Ut = Ut
            if hinc is not None:
                best = _search_hinc(
                    Phi,
                    Phi2,
                    cov1,
                    var_of,
                    g,
                    Ut,
                    E[:r],
                    _dispersion(self.cfg, g),
                    alpha,
                    dpt,
                    min_cov,
                    max_cov,
                    chosen,
                    hinc,
                    p1=inc.p1,
                    novel=nov_ok & (nov < nov_bar) if fold else None,
                )
            else:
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
                    _dispersion(self.cfg, g),
                    alpha,
                    dpt,
                    min_cov,
                    max_cov,
                    chosen,
                    inc=inc,
                    novel=nov_ok & (nov < nov_bar) if fold else None,
                )
            if best is None or not best[0] > 1e-12:
                break
            _, rule, m = best
            lv = Ut @ m
            d2 = float(m @ m) + alpha - float(lv @ lv)
            if not d2 > 1e-10 * (float(m @ m) + alpha):
                self.big_reg_ = False
                try:
                    return self._grow(
                        ctx,
                        y,
                        depth,
                        kmax,
                        alpha,
                        start=rules,
                        depth2=depth2,
                        switch=switch,
                        loo_from=loo_from,
                        fold=fold,
                    )
                finally:
                    self.big_reg_ = True
            rules.append(rule)
            chosen.add(rule)
            u = (m - Ut.T @ lv) / math.sqrt(d2)
            U[kq] = u
            z[kq] = float(u @ y)
            kq += 1
            inc.p1 = inc.p1 + (u @ Phi) ** 2
            r_old, r = (r, _gs_add(E, r, m))
            if fold:
                if len(rule) == 1:
                    nov_ok[rule[0]] = False
                if r > r_old:
                    nov = nov + (E[r_old] @ Phi) ** 2
        return rules

    def _grow_gen(self, ctx, y, depth, kmax, alpha):
        """_grow(ctx, y, depth, kmax, alpha, fold=True) below BIG_REG_ROWS, one rule at a
        time: the same computations in the same order, so the same path."""
        Phi, Phi2, Phi32, var_of, cov1, min_cov, max_cov = ctx
        n = len(y)
        rules, chosen = ([], set())
        Q = np.ones((n, 1))
        theta = np.array([_bias0(self.cfg, y)])
        E = np.empty((2 + kmax, n))
        E[0] = 1.0 / math.sqrt(n)
        r = 1
        cert = _CertProj(Phi32, Phi2) if self.task == "regression" else None
        sq = Phi2.sum(axis=0)
        ssc = sq - cov1 * cov1 / n
        nov_ok = ssc > 1e-12 * np.maximum(sq, 1e-300)
        nov_bar = sq - NOVELTY_MIN * ssc
        Pz = E[:r] @ Phi
        nov = np.einsum("kl,kl->l", Pz, Pz)
        try:
            for _ in range(kmax):
                g, h = _gh(self.cfg, y, Q @ theta)
                pen = np.full(Q.shape[1], alpha)
                pen[0] = PEN0
                Ut = _ut(Q, h, pen)
                Z = E[:r]
                novel = nov_ok & (nov < nov_bar)
                args = (
                    Phi,
                    Phi2,
                    Phi32,
                    cov1,
                    var_of,
                    g,
                    h,
                    Ut,
                    Z,
                    _dispersion(self.cfg, g),
                    alpha,
                    depth,
                    min_cov,
                    max_cov,
                    chosen,
                )
                if cert is not None:
                    try:
                        best = _search(*args, novel=novel, cert=cert)
                    except _CertFail:
                        cert.stats[2] += 1
                        best = _search(*args, novel=novel)
                else:
                    best = _search(*args, novel=novel)
                if best is None or not best[0] > 1e-12:
                    break
                _, rule, m = best
                rules.append(rule)
                chosen.add(rule)
                Q = np.column_stack([Q, m])
                r_old, r = (r, _gs_add(E, r, m))
                if len(rule) == 1:
                    nov_ok[rule[0]] = False
                if r > r_old:
                    nov = nov + (E[r_old] @ Phi) ** 2
                pen = np.full(Q.shape[1], alpha)
                pen[0] = PEN0
                theta = _refit(self.cfg, Q, y, pen, np.append(theta, 0.0))
                yield rule
        finally:
            if cert is not None:
                self.cst_ = [a + b for a, b in zip(self.cst_, cert.stats)]

    def _stage1_reg(self, X, Pv, var_v, members, specs, configs, folds, y, h0):
        """Regression stage 1 with an early stop (module docstring): the fold paths of all
        configurations grow in step, their held-out losses tracked by _RegPath. Returns the
        exact prefix losses (+inf past a stop), the paths and more(ci, k), which grows a
        stopped configuration on to k rules and sets its exact losses."""
        nf, nc, na = (len(folds), len(configs), len(ALPHA_GRID))
        est = np.full((nf, nc, self.cfg.max_rules, na), np.inf)
        paths = [[[] for _ in configs] for _ in folds]
        gens, rps = ({}, {})
        for fi, (tr, va) in enumerate(folds):
            ctxs = {}
            scale = len(tr) * h0
            for ci, (v, dpt) in enumerate(configs):
                if v not in ctxs:
                    ctxs[v] = self._rctx(X[tr], Pv[v][tr], var_v[v], members[v], specs)
                gens[fi, ci] = self._grow_gen(
                    ctxs[v], y[tr], dpt, self.cfg.max_rules, ALPHA_GEN * scale
                )
                rps[fi, ci] = _RegPath(self.cfg, y[tr], y[va], [ar * scale for ar in ALPHA_GRID])
        alive = np.ones((nc, nf), dtype=bool)
        done = [0] * nc
        stopped = [False] * nc

        def advance(ci, track=True):
            k = done[ci]
            v = configs[ci][0]
            for fi, (tr, va) in enumerate(folds):
                rule = next(gens[fi, ci], None) if alive[ci, fi] else None
                if rule is None:
                    alive[ci, fi] = False
                else:
                    paths[fi][ci].append(rule)
                if not track:
                    continue
                if rule is not None:
                    col = _rule_matrix(Pv[v], [rule])[:, 0]
                    est[fi, ci, k] = rps[fi, ci].add(col[tr], col[va])
                else:
                    est[fi, ci, k] = est[fi, ci, k - 1] if k else rps[fi, ci].base
            done[ci] = k + 1

        def stop_now(ci):
            kk = done[ci]
            if kk < ES_KMIN or kk <= ES_WIN or kk >= self.cfg.max_rules or (not alive[ci].any()):
                return False
            tot = est.sum(axis=0)
            c0, k0, a0 = np.unravel_index(int(np.argmin(tot)), tot.shape)
            b = float(tot[c0, k0, a0])
            se = math.sqrt(nf) * float(np.std(est[:, c0, k0, a0], ddof=1))
            Lc = est[:, ci, :kk].sum(axis=0)
            last = Lc[kk - ES_WIN :]
            left = self.cfg.max_rules - kk
            fall = np.fmax((Lc[kk - ES_WIN - 1] - Lc[kk - 1]) / ES_WIN, 0.0)
            thr = b + max(se, b * SELECT_TOL)
            if np.all(last > thr) and np.all(Lc[kk - 1] - fall * left > thr):
                return True
            if nc == 1:
                return False
            thr = b + max(min(se, ES_CAP * b), b * SELECT_TOL)
            if not np.all(last > thr):
                return False
            for w in range(1, ES_TREND):
                lo = kk - 1 - (w + 1) * ES_WIN
                if lo < 0:
                    break
                fall = np.fmax(fall, (Lc[lo] - Lc[lo + ES_WIN]) / ES_WIN)
            return bool(np.all(Lc[kk - 1] - fall * left > thr))

        for _ in range(self.cfg.max_rules):
            live = [ci for ci in range(nc) if not stopped[ci] and done[ci] < self.cfg.max_rules]
            if not live:
                break
            for ci in live:
                advance(ci)
            for ci in live:
                stopped[ci] = stop_now(ci)
        while True:
            redo = [
                ci
                for ci in range(nc)
                if done[ci] < self.cfg.max_rules and alive[ci].any() and (not stop_now(ci))
            ]
            if not redo:
                break
            for ci in redo:
                while done[ci] < self.cfg.max_rules and alive[ci].any():
                    advance(ci)
                    if stop_now(ci):
                        break
        rps.clear()
        loss = np.zeros((nc, self.cfg.max_rules, na))
        loss_f = np.zeros((nf, nc, self.cfg.max_rules, na))

        def exact(ci):
            acc = np.zeros((self.cfg.max_rules, na))
            for fi, (tr, va) in enumerate(folds):
                R = _rule_matrix(Pv[configs[ci][0]], paths[fi][ci])
                lf = _path_losses(self.cfg, R[tr], y[tr], R[va], y[va], len(tr) * h0)
                if alive[ci, fi] and done[ci] < self.cfg.max_rules:
                    lf[done[ci] :] = np.inf
                loss_f[fi, ci] = lf
                acc += lf
            loss[ci] = acc

        for ci in range(nc):
            exact(ci)

        def more(ci, k):
            k = min(int(k), self.cfg.max_rules)
            if done[ci] >= k or not alive[ci].any():
                return False
            while done[ci] < k and alive[ci].any():
                advance(ci, False)
            exact(ci)
            return True

        self.es_ = done
        return (loss, loss_f, paths, more)

    def _stage1_binary(
        self, X, Pv, var_v, configs, folds, y, h0, spec_v, fast=False, lean=None, replay=None
    ):
        """Binary stage 1: fold paths grown in step; a configuration stops once every
        ridge's pooled loss (and trend) stayed over best + one SE for ES_WIN rules.
        fast: bounded losses (else _Unsure). lean: _lean_setup. replay: (generators,
        paths, families) of an interrupted run, whose rules are taken again (the paths
        do not depend on the losses)."""
        nf, nc, na = (len(folds), len(configs), len(ALPHA_GRID))
        loss_f = np.full((nf, nc, self.cfg.max_rules, na), np.inf)
        err_f = np.zeros((nf, nc, self.cfg.max_rules, na)) if fast else None
        paths = [[[] for _ in configs] for _ in folds]
        gens = {}
        fams = {}
        alphas = [[ar * (len(tr) * h0) for ar in ALPHA_GRID] for tr, _ in folds]
        if lean is not None:
            lps = [_LeanPaths(folds, y, alphas, self.cfg.max_rules) for _ in configs]
        if replay is not None:
            gens_old, paths_old, fams = replay
            gens = {
                (fi, ci): _replay_steps(paths_old[fi][ci], gens_old[fi, ci])
                for fi in range(nf)
                for ci in range(nc)
            }
        self.s1_run_ = (gens, paths, fams) if lean is None else None
        for fi, (tr, _) in enumerate(folds if replay is None else []):
            scale = len(tr) * h0
            ctxs, hbs, cbs = ({}, {}, {})
            for ci, (v, dpt) in enumerate(configs):
                if lean is not None:
                    if v not in ctxs:
                        ctxs[v], hbs[v] = _lean_context(
                            self.cfg, lean[v][0], lean[v][1], tr, var_v[v]
                        )
                    gens[fi, ci] = _grow_lean(
                        self.cfg,
                        ctxs[v],
                        y[tr],
                        dpt,
                        self.cfg.max_rules,
                        ALPHA_GEN * scale,
                        hbs[v],
                        lps[ci].store(fi, len(tr)),
                    )
                    continue
                if v not in ctxs:
                    ctxs[v] = _context(self.cfg, Pv[v][tr], var_v[v])
                    hbs[v] = _hat_design(X[tr], ctxs[v][0], spec_v[v])
                    cbs[v] = None
                    if hbs[v] is not None and hbs[v][0].shape[1] > HATS_MAX * len(spec_v[v]):
                        if hbs[v][0].shape[1] <= BAR_REJ * len(spec_v[v]):
                            cbs[v] = hbs[v]
                        hbs[v] = None
                if (fi, v) not in fams:
                    fams[fi, v] = _DepthFamily(
                        _PathState(
                            self,
                            ctxs[v],
                            y[tr],
                            self.cfg.max_rules,
                            ALPHA_GEN * scale,
                            hbs[v],
                            cbs[v],
                        ),
                        [c[1] for c in configs if c[0] == v],
                    )
                gens[fi, ci] = _family_steps(fams[fi, v], dpt)
        if lean is None:
            lps = [
                (_FastPaths if fast else _LogitPaths)(folds, y, alphas, self.cfg.max_rules)
                for _ in configs
            ]

        def wanted(cis):
            for (fi, v), fam in fams.items():
                fam.want = {configs[c][1] for c in cis if configs[c][0] == v and alive[c, fi]}

        pair = {}
        if fams and lean is None and (replay is None):
            for ci, (v, dpt) in enumerate(configs):
                if dpt == 2 and (v, 3) in configs:
                    pair[ci] = configs.index((v, 3))
        mate = {c3: c2 for c2, c3 in pair.items()}
        stale = {c2: np.ones(nf, dtype=bool) for c2 in pair}
        took = {c2: np.zeros(nf, dtype=bool) for c2 in pair}
        took_k = {c2: -1 for c2 in pair}
        alive = np.ones((nc, nf), dtype=bool)
        done = [0] * nc
        stopped = [False] * nc
        fine = np.zeros((nc, self.cfg.max_rules, na), dtype=bool) if fast else None
        state = {"best": None, "refined": 0}

        def refine_cells(mask):
            for ci, kq, ai in zip(*np.nonzero(mask)):
                ci, kq, ai = (int(ci), int(kq), int(ai))
                for fi in range(nf):
                    lp = lps[ci]
                    if ci in pair and stale[ci][fi]:
                        lp = lps[pair[ci]]
                    n_r = len(paths[fi][ci])
                    if n_r == 0 or kq >= done[ci]:
                        continue
                    kr = min(kq + 1, n_r)
                    if kr > len(lp.hist):
                        raise _Unsure
                    out = lp.refine(fi, ai, kr)
                    if out is None:
                        raise _Unsure
                    k_end = done[ci] if kr == n_r and n_r < done[ci] else kq + 1
                    loss_f[fi, ci, kr - 1 : k_end, ai] = out[0]
                    err_f[fi, ci, kr - 1 : k_end, ai] = out[1]
                fine[ci, kq, ai] = True
                state["refined"] += 1

        def decide(fn):
            if not fast:
                return fn()
            for _ in range(REFINE_ROUNDS):
                try:
                    return fn()
                except _Unsure as u:
                    if u.mask is None:
                        raise
                    todo = u.mask & ~fine
                    if not todo.any():
                        raise
                    refine_cells(todo)
            return fn()

        def advance(ci):
            k = done[ci]
            v = configs[ci][0]
            lp = lps[ci]
            ctr = np.zeros((nf, lp.Q.shape[1]))
            cva = np.zeros((nf, lp.Qv.shape[1]))
            for fi, (tr, va) in enumerate(folds):
                rule = next(gens[fi, ci], None) if alive[ci, fi] else None
                if rule is not None:
                    paths[fi][ci].append(rule)
                    if lean is not None:
                        cva[fi, : len(va)] = _rule_rows(lean[v][0], rule, va)
                        continue
                    col = _rule_matrix(Pv[v], [rule])[:, 0]
                    ctr[fi, : len(tr)] = col[tr]
                    cva[fi, : len(va)] = col[va]
                else:
                    alive[ci, fi] = False
            if lean is not None:
                lp.need(k + 2)
                ctr = lp.Q[:, :, k + 1]
            act = alive[ci]
            if ci in pair:
                c3, st, tk = (pair[ci], stale[ci], took[ci])
                for fi in range(nf):
                    fam = fams[fi, v]
                    s2 = fam.of.get(2)
                    tk[fi] = bool(
                        alive[ci, fi]
                        and s2 is not None
                        and (fam.of.get(3) is s2)
                        and (3 in fam.pend)
                    )
                    if st[fi] and (not tk[fi]):
                        _copy_fold(lps[c3], lp, fi)
                        st[fi] = False
                took_k[ci] = k
                act = alive[ci] & ~(st & tk)
            elif ci in mate:
                c2 = mate[ci]
                st = stale[c2]
                with_us = took[c2] if took_k[c2] == k and done[c2] == k + 1 else None
                for fi in range(nf):
                    if st[fi] and (with_us is None or not with_us[fi]):
                        _copy_fold(lp, lps[c2], fi)
                        st[fi] = False
            out = lp.add(ctr, cva, act) if alive[ci].any() else None
            if fast and out is not None:
                out, oe = out
                if lp.bad:
                    raise _Unsure
            for fi in range(nf):
                if alive[ci, fi]:
                    if out is not None:
                        loss_f[fi, ci, k] = out[fi]
                        if fast:
                            err_f[fi, ci, k] = oe[fi]
                else:
                    loss_f[fi, ci, k] = loss_f[fi, ci, k - 1] if k > 0 else lp.base[fi]
                    if fast and k > 0:
                        err_f[fi, ci, k] = err_f[fi, ci, k - 1]
            if ci in mate:
                c2 = mate[ci]
                for fi in np.flatnonzero(stale[c2]).tolist():
                    loss_f[fi, c2, k] = loss_f[fi, ci, k]
                    if fast:
                        err_f[fi, c2, k] = err_f[fi, ci, k]
            done[ci] = k + 1

        def bar():
            tot = loss_f.sum(axis=0)
            c0, k0, a0 = np.unravel_index(int(np.argmin(tot)), tot.shape)
            b = float(tot[c0, k0, a0])
            se = math.sqrt(nf) * float(np.std(loss_f[:, c0, k0, a0], ddof=1))
            if not fast:
                return b + max(se, b * SELECT_TOL)
            et = err_f.sum(axis=0)
            _sure_argmin(tot, et, (c0, k0, a0))
            eb = float(et[c0, k0, a0])
            ese = math.sqrt(nf) * float(np.linalg.norm(err_f[:, c0, k0, a0])) / math.sqrt(nf - 1)
            state["best"] = (int(c0), int(k0), int(a0))
            return (b + max(se, b * SELECT_TOL), eb + ese + SELECT_TOL * eb)

        def can_stop(ci, thr):
            kk = done[ci]
            if kk < ES_KMIN or kk <= ES_WIN or kk >= self.cfg.max_rules:
                return False
            Lc = loss_f[:, ci, :kk].sum(axis=0)
            if not fast:
                if not np.all(Lc[kk - ES_WIN :] > thr):
                    return False
                slope = np.fmax((Lc[kk - ES_WIN - 1] - Lc[kk - 1]) / ES_WIN, 0.0)
                return bool(np.all(Lc[kk - 1] - slope * (self.cfg.max_rules - kk) > thr))
            thr, et = thr
            Ec = err_f[:, ci, :kk].sum(axis=0)

            def open_cells(rows, cols):
                mask = np.zeros((nc, self.cfg.max_rules, na), dtype=bool)
                for r_ in rows:
                    mask[ci, r_] = cols
                if state["best"] is not None:
                    mask[state["best"]] = True
                return _Unsure(mask)

            try:
                if not _sure_all_gt(Lc[kk - ES_WIN :], Ec[kk - ES_WIN :], thr, et):
                    return False
            except _Unsure as u:
                if u.mask is None:
                    raise
                mask = np.zeros((nc, self.cfg.max_rules, na), dtype=bool)
                mask[ci, kk - ES_WIN : kk] = u.mask
                if state["best"] is not None:
                    mask[state["best"]] = True
                raise _Unsure(mask) from None
            slope = np.fmax((Lc[kk - ES_WIN - 1] - Lc[kk - 1]) / ES_WIN, 0.0)
            es = (Ec[kk - ES_WIN - 1] + Ec[kk - 1]) / ES_WIN
            try:
                return _sure_all_gt(
                    Lc[kk - 1] - slope * (self.cfg.max_rules - kk),
                    Ec[kk - 1] + es * (self.cfg.max_rules - kk),
                    thr,
                    et,
                )
            except _Unsure as u:
                if u.mask is None:
                    raise
                raise open_cells((kk - 1, kk - ES_WIN - 1), u.mask) from None

        def stop_now(ci):
            return decide(lambda: can_stop(ci, decide(bar)))

        for _ in range(self.cfg.max_rules):
            live = [ci for ci in range(nc) if not stopped[ci] and done[ci] < self.cfg.max_rules]
            if not live:
                break
            wanted(live)
            for ci in live:
                advance(ci)
            for ci in live:
                stopped[ci] = stop_now(ci)
        while True:
            redo = [ci for ci in range(nc) if done[ci] < self.cfg.max_rules and (not stop_now(ci))]
            if not redo:
                break
            for ci in redo:
                while done[ci] < self.cfg.max_rules:
                    wanted([ci])
                    advance(ci)
                    if stop_now(ci):
                        break
        self.es_ = [int(d) for d in done]
        self.s1_decide_ = decide
        self.s1_refined_ = state
        return (loss_f.sum(axis=0), loss_f, paths, err_f)

    def _sure_choice(self, loss, loss_f, err_f, configs, Pv, paths, folds, y, h0):
        coarse_rows = np.array([c[0] == COARSE for c in configs], dtype=bool)
        decide = self.s1_decide_

        def first():
            loss = loss_f.sum(axis=0)
            err = err_f.sum(axis=0)
            pos = np.unravel_index(int(np.argmin(loss)), loss.shape)
            _sure_argmin(loss, err, pos)
            best = float(loss[pos])
            eb = float(err[pos])
            try:
                sel = _sure_select(
                    loss,
                    err,
                    best * (1.0 + SELECT_TOL) + 1e-12,
                    eb * (1.0 + SELECT_TOL),
                    coarse_rows,
                )
            except _Unsure as u:
                if u.mask is not None:
                    u.mask[pos] = True
                raise
            return (sel, pos, best, eb)

        (ci, k_idx, ai), pos, best, eb = decide(first)
        weak, f1 = (False, None)
        if self.cfg.weak_f1 > 0.0:
            yo, fo = _oof_paths(
                self.cfg, Pv[configs[ci][0]], paths, ci, k_idx + 1, ALPHA_GRID[ai], folds, y, h0
            )
            f1 = _f1(yo, fo >= 0.0)
            if f1 < self.cfg.weak_f1:
                weak = True
                nf = len(folds)

                def second():
                    loss = loss_f.sum(axis=0)
                    err = err_f.sum(axis=0)
                    p_ = np.unravel_index(int(np.argmin(loss)), loss.shape)
                    if p_ != pos:
                        mk = np.zeros(loss.shape, dtype=bool)
                        mk[p_] = mk[pos] = True
                        raise _Unsure(mk)
                    best = float(loss[pos])
                    eb = float(err[pos])
                    lb = loss_f[(slice(None),) + pos]
                    se = SE_MULT * math.sqrt(nf) * float(np.std(lb, ddof=1))
                    ese = (
                        SE_MULT
                        * math.sqrt(nf)
                        * float(np.linalg.norm(err_f[(slice(None),) + pos]))
                        / math.sqrt(nf - 1)
                    )
                    try:
                        return _sure_select(
                            loss,
                            err,
                            best + max(se, best * SELECT_TOL) + 1e-12,
                            eb + ese + SELECT_TOL * eb,
                            coarse_rows,
                        )
                    except _Unsure as u:
                        if u.mask is not None:
                            u.mask[pos] = True
                        raise

                ci, k_idx, ai = decide(second)
        return (ci, k_idx, ai, weak, f1)

    def _rctx(self, Xr, Pr, var_of, cols, specs):
        ctx = _Ctx(_context(self.cfg, Pr, var_of))
        if self.task == "regression" and self.big_reg_:
            sp = [specs[int(c)] for c in cols]
            hb = _hat_design(Xr, Pr, sp)
            if hb[0].shape[1] <= HATS_MAX * len(sp):
                ctx.hb = hb
        return ctx

    def _slope_curve(self, X, y, folds, fold_M, form, tot1, alpha_r, h0):
        """Lower end of the final slope penalty range (factor of the validated ratio):
        pooled held-out optimum with conclusions fitted on n_fold / n of each fold's
        rows against the one at n_fold rows (tot1), continued one such step."""
        n = len(y)
        f_c, cen_c = form
        tots = np.zeros(len(self.cfg.slope_grid))
        for fi, (tr, va) in enumerate(folds):
            Mtr, Mva, zs, rs = fold_M[fi]
            m_sub = int(max(min(round(len(tr) * len(tr) / float(n)), len(tr)), 2))
            Zall = _slope_inputs(X[tr], f_c, zs, rs)
            Zva = _slope_inputs(X[va], f_c, zs, rs)
            for rep in range(EXTRAP_REPS):
                rng = np.random.default_rng([self.seed, 104729, fi, rep])
                idx = np.sort(rng.permutation(len(tr))[:m_sub])
                Ms = Mtr[idx]
                Zs = Zall[idx]
                ys = y[tr][idx]
                C = _centres(Ms, Zs) if cen_c else None
                al = alpha_r * m_sub * h0
                A0 = Ms @ Ms.T / al
                B0 = Mva @ Ms.T / al
                S = _slope_gram(Ms, Zs, Ms, Zs, C)
                Sv = _slope_gram(Mva, Zva, Ms, Zs, C)
                for s_i, lr in enumerate(self.cfg.slope_grid):
                    lam = lr * m_sub * h0
                    fv = _dual_ridge(A0 + S / lam, ys, B0 + Sv / lam)
                    tots[s_i] += float(np.sum((y[va] - fv) ** 2))
        self.tots_ = tots
        return self._slope_lo(tots, tot1, folds, n)

    def _slope_lo(self, tots, tot1, folds, n):
        n_fold = float(np.mean([len(tr) for tr, _ in folds]))
        if not (np.all(np.isfinite(tots)) and np.all(np.isfinite(tot1))):
            return n_fold / n
        xs = np.log(np.array(self.cfg.slope_grid, dtype=np.float64))
        l1 = _curve_opt(xs, tot1)
        ls = _curve_opt(xs, tots)
        lo = float(min(max(math.exp(l1 - ls), EXTRAP_MIN), n_fold / n))
        self.extrap_ = [round(math.exp(ls), 6), round(math.exp(l1), 6), round(lo, 3)]
        return lo

    def _exact_lo(self, X, y, folds, fidx, designs, dual, lazy, alpha_ratio, h0):
        """slope_lo from primal losses at its three parabola points."""
        form, a_i, Lf, cols = lazy
        n_s = len(self.cfg.slope_grid)
        for pos, fi in enumerate(fidx):
            if fi in dual:
                res = _tsk_exact(
                    self.cfg, X, y, folds[fi], designs[fi], form, cols, alpha_ratio, h0
                )
                for col in cols:
                    Lf[pos, col] = res[col][0]
        tot1 = Lf[:, 1 + a_i * n_s : 1 + (a_i + 1) * n_s].sum(axis=0)
        return self._slope_lo(self.tots_, tot1, folds, len(y))

    def fit(self, X, y, groups=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        _gemm_tile.cache_clear()  # it depends on the number of threads, which can change between fits
        self.gp_ = None
        self.gp_w_ = (1.0, 0.0)
        self.coof_ = None
        self.diag_ = {}
        folds = _folds(self.cfg, y, groups)
        self._fit_rules(X, y, folds)
        if self.cfg.gp_on and self.task == "regression" and (self.coof_ is not None):
            self._fit_kernel(X, y, folds)
        self.diag_["cert"] = list(self.cst_) + [_gemm_tile()]
        return self

    def _fit_kernel(self, X, y, folds):
        """Learns the kernel member and stacks it with the rule model (docstring)."""
        m_max = int(min(GP_PROTO, self.cfg.stack_rules - int(self.n_rules_)))
        if m_max < GP_ROOM or not np.all(np.isfinite(y)):
            return
        if len(self.coof_) != len(folds):
            return
        st = _gp_stats(X)
        yv = np.concatenate([y[va] for _, va in folds])
        C = np.concatenate(self.coof_)
        if not np.all(np.isfinite(C)):
            return
        sse_c = float(np.sum((yv - C) ** 2))

        def held(cand, prior, iters, cut):
            parts = []
            part = 0.0
            for tr, va in folds:
                mf = _gp_fit(
                    X[tr],
                    y[tr],
                    st,
                    m_max,
                    cand["theta"],
                    iters,
                    self.seed,
                    prior,
                    self.cfg.monitor,
                )
                if mf is None:
                    break
                parts.append(_gp_values(mf, X[va]))
                part += float(np.sum((y[va] - parts[-1]) ** 2))
                if part > cut * (1.0 + 1e-09):
                    break
            if len(parts) < len(folds):
                return None
            Gc = np.concatenate(parts)
            if not np.all(np.isfinite(Gc)):
                return None
            return (float(np.sum((yv - Gc) ** 2)), Gc)

        cands = {}
        order = GP_PRIOR
        best = None
        if len(y) > GP_NMAX:
            rank = []
            for p in GP_PRIOR:
                cands[p] = _gp_fit(X, y, st, m_max, None, GP_ITER, self.seed, p, self.cfg.monitor)
                r = None if cands[p] is None else held(cands[p], p, 0, math.inf)
                if r is not None:
                    rank.append((r[0], GP_PRIOR.index(p), p, r[1]))
            if rank:
                top = min(rank, key=lambda q: q[:2])
                best = (top[0], cands[top[2]], top[3], top[2])
                order = []
        for prior in order:
            if prior not in cands:
                cands[prior] = _gp_fit(
                    X, y, st, m_max, None, GP_ITER, self.seed, prior, self.cfg.monitor
                )
            cand = cands[prior]
            if cand is None:
                continue
            cut = GP_TRIM * sse_c if best is None else min(best[0], GP_TRIM * sse_c)
            r = held(cand, prior, GP_FOLD_ITER, cut)
            if r is None:
                continue
            if best is None or r[0] < best[0]:
                best = (r[0], cand, r[1], prior)
        if best is None:
            return
        sse_g, mem, G, prior = best
        n_p = int(len(mem["U"]))
        self.diag_.update(
            {
                "gp_ratio": round(sse_g / max(sse_c, 1e-300), 3),
                "gp_m": n_p,
                "gp_noise": round(mem["noise"], 4),
                "gp_prior": prior,
            }
        )
        if not sse_g <= GP_TRIM * sse_c:
            return
        try:
            wv, _ = nnls(np.column_stack([C, G]), yv)
        except NUMERICAL_ERRORS as error:
            self.cfg.monitor.failed("weight of the prototype rules", error)
            return
        wc, wg = (float(wv[0]), float(wv[1]))
        if not (np.isfinite(wc) and np.isfinite(wg) and (wg > 0.0)):
            return
        if wg > GP_WMAX:
            wg = GP_WMAX
            wc = max(0.0, float(C @ (yv - wg * G)) / max(float(C @ C), 1e-300))
        sse_s = float(np.sum((yv - wc * C - wg * G) ** 2))
        self.diag_["gp_w"] = (round(wc, 3), round(wg, 3))
        self.diag_["gp_gain"] = round(1.0 - sse_s / max(sse_c, 1e-300), 4)
        self.gp_ = mem
        self.gp_w_ = (wc, wg)
        n_cond = int(mem["U"].shape[1])
        if wc > 0.0:
            self.n_rules_ = int(self.n_rules_ + n_p)
            self.max_conditions_ = int(max(self.max_conditions_, n_cond))
        else:
            self.n_rules_ = n_p
            self.max_conditions_ = n_cond

    def _fit_rules(self, X, y, folds):
        self.log_target_ = False
        self.log_model_ = None
        self.log_factor_ = 1.0
        self.log_gain_ = None
        self.log_wins_ = None
        self._fit_core(X, y, folds)
        if (
            self.task == "regression"
            and self.oof_
            and (not self.extended_)
            and (len(self.oof_) == len(folds))
        ):
            self.coof_ = [self.oof_[fi] for fi in range(len(self.oof_))]
        if not (
            self.task == "regression"
            and self.cfg.log_target
            and self.oof_
            and (not self.extended_)
            and np.all(np.isfinite(y))
            and (float(y.min()) > 0.0)
        ):
            return self
        ly = np.log(y)
        alt = _RuleBooster(self.cfg)
        alt.loo_allowed = False
        alt._fit_core(X, ly, folds, cfg=self.cfg_)
        if not alt.oof_:
            return self
        common = [fi for fi in sorted(self.oof_) if fi in alt.oof_]
        if len(common) < len(folds):
            return self
        lo = float(ly.min())
        hi = float(ly.max())
        marg = LOG_CLIP * max(hi - lo, 1e-12)
        e_l = [np.exp(np.clip(alt.oof_[fi], lo - marg, hi + marg)) for fi in common]
        yv = [y[folds[fi][1]] for fi in common]
        ee = sum(float(e @ e) for e in e_l)
        if not ee > 0.0:
            return self
        fac = sum((float(e @ t) for e, t in zip(e_l, yv))) / ee
        if not (np.isfinite(fac) and fac > 0.0):
            return self
        sse_a = np.array([float(np.sum((t - self.oof_[fi]) ** 2)) for fi, t in zip(common, yv)])
        tot_a = float(sse_a.sum())
        cands = [
            (
                "log",
                (0.0, fac),
                np.array([float(np.sum((t - fac * e) ** 2)) for e, t in zip(e_l, yv)]),
            )
        ]
        if self.n_rules_ + alt.n_rules_ <= self.cfg.stack_rules:
            D = np.column_stack(
                [np.concatenate([self.oof_[fi] for fi in common]), np.concatenate(e_l)]
            )
            wv = np.linalg.lstsq(D, np.concatenate(yv), rcond=None)[0]
            if np.all(np.isfinite(wv)) and wv[0] > 0.0 and (wv[1] > 0.0):
                wa, wb = (float(wv[0]), float(wv[1]))
                cands.append(
                    (
                        "stack",
                        (wa, wb),
                        np.array(
                            [
                                float(np.sum((t - wa * self.oof_[fi] - wb * e) ** 2))
                                for fi, e, t in zip(common, e_l, yv)
                            ]
                        ),
                    )
                )
        best = None
        for mode, wts, sse in cands:
            tot = float(sse.sum())
            wins = float(np.mean(sse < sse_a))
            if (
                tot < tot_a * (1.0 - LOG_TOL)
                and wins >= LOG_WIN
                and (best is None or tot < best[3])
            ):
                best = (mode, wts, wins, tot)
        self.log_gain_ = {m: 1.0 - float(s.sum()) / max(tot_a, 1e-300) for m, _, s in cands}
        if best is None:
            return self
        mode, (wa, wb), self.log_wins_, _ = best
        self.log_target_ = True
        self.log_model_ = alt
        self.log_mode_ = mode
        self.add_weight_ = float(wa)
        self.log_factor_ = float(wb)
        self.log_lo_ = lo - marg
        self.log_hi_ = hi + marg
        self.coof_ = [wa * self.oof_[fi] + wb * e for fi, e in zip(common, e_l)]
        if mode == "stack":
            self.n_rules_ = int(self.n_rules_ + alt.n_rules_)
            self.max_conditions_ = int(max(self.max_conditions_, alt.max_conditions_))
        else:
            self.n_rules_ = int(alt.n_rules_)
            self.max_conditions_ = int(alt.max_conditions_)
        return self

    def _fit_core(self, X, y, folds, cfg=None):
        n = len(y)
        self.big_reg_ = self.task == "regression" and n > BIG_REG_ROWS
        self.oof_ = None
        self.cfg_ = None
        self.log_target_ = False
        self.c_labels_ = None
        specs, Phi, members = _build_labels(X)
        vocabs = [v for v in VOCABS if members[v].size > 0]
        # The mean of a constant target is rounded: the residuals are noise, not exact zeros.
        constant = self.task == "regression" and bool(np.all(y == y[0]))
        if constant or not vocabs:
            self.specs_ = [(0, HIGH, 0.0, 1.0, 0.5)]
            self.rules_ = [(0,)]
            self.bias_ = float(y[0]) if constant else _bias0(self.cfg, y)
            self.weights_ = np.zeros(1)
            self.n_rules_ = 1
            self.max_conditions_ = 1
            return self
        var_all = np.array([s[0] for s in specs], dtype=int)
        Pv = {v: Phi[:, members[v]] for v in vocabs}
        del Phi
        var_v = {v: var_all[members[v]] for v in vocabs}
        if self.task == "regression":
            h0 = 1.0
        else:
            p0 = float(np.clip(np.mean(y), 0.01, 0.99))
            h0 = p0 * (1.0 - p0)
        configs = [(v, dpt) for v in vocabs for dpt in self.cfg.depths]
        if cfg is not None and tuple(cfg) in configs:
            configs = [tuple(cfg)]
        self.cfg.monitor.step(
            f"cross-validating rule paths: {n} rows, {_counted(len(specs), 'label')}, "
            f"{_counted(len(configs), 'setting')}, {len(folds)} folds"
        )
        loss, loss_f, more, paths, sel = self._stage1(
            folds, Pv, X, configs, h0, members, n, specs, var_v, vocabs, y
        )
        P, ai, alpha_ratio, ci, cols, depth, k_star, spec_of, var_of, vocab = self._choose(
            Pv, configs, folds, h0, loss, loss_f, members, more, paths, sel, specs, var_v, y
        )
        self.cfg.monitor.step(
            f"chosen: {_counted(k_star, 'rule')}, at most {_counted(depth, 'condition')} each"
        )
        alpha_ratio, depth_s, extended, k_final, k_star = self._extend(
            P,
            X,
            ai,
            alpha_ratio,
            ci,
            cols,
            depth,
            folds,
            h0,
            k_star,
            loss,
            loss_f,
            n,
            paths,
            specs,
            var_of,
            y,
        )
        self.cfg.monitor.step("trying rule swaps")
        fold_rules, use_swaps = self._try_swaps(
            P, X, alpha_ratio, ci, cols, depth_s, folds, h0, k_star, paths, specs, var_of, y
        )
        self.cfg.monitor.step("moving label bounds")
        checks, fold_ab, refine_iter = self._choose_refinement(
            X, alpha_ratio, fold_rules, folds, h0, spec_of, y
        )
        self._decision_threshold(
            P, X, alpha_ratio, checks, fold_ab, fold_rules, folds, h0, refine_iter, y
        )
        self.cfg.monitor.step("trying linear conclusions")
        (
            alpha_mult,
            appr,
            dual_folds,
            fidx,
            fstore,
            keep_designs,
            lazy,
            picks,
            slope_form,
            slope_lo,
            slope_ratio,
            tsk_designs,
        ) = self._choose_slopes(
            P, X, alpha_ratio, checks, extended, fold_ab, fold_rules, folds, h0, n, refine_iter, y
        )
        self._keep_oof(
            P,
            X,
            alpha_ratio,
            appr,
            checks,
            dual_folds,
            extended,
            fidx,
            fold_ab,
            fold_rules,
            folds,
            fstore,
            h0,
            picks,
            refine_iter,
            slope_form,
            slope_ratio,
            tsk_designs,
            y,
        )
        self.cfg.monitor.step("fitting the final rules on all rows")
        Q, alpha_c, alpha_f, refined, scale, scale_c = self._final_rules(
            P,
            X,
            alpha_ratio,
            cols,
            depth,
            depth_s,
            extended,
            folds,
            h0,
            k_final,
            k_star,
            keep_designs,
            n,
            refine_iter,
            spec_of,
            specs,
            use_swaps,
            var_of,
            y,
        )
        theta = self._final_conclusions(
            Q,
            X,
            alpha_c,
            alpha_f,
            alpha_mult,
            alpha_ratio,
            dual_folds,
            fidx,
            folds,
            h0,
            keep_designs,
            lazy,
            n,
            scale,
            scale_c,
            slope_form,
            slope_lo,
            slope_ratio,
            tsk_designs,
            y,
        )
        self._store(
            X, alpha_ratio, depth, refine_iter, refined, slope_ratio, theta, use_swaps, vocab
        )
        return self

    def _stage1(self, folds, Pv, X, configs, h0, members, n, specs, var_v, vocabs, y):
        """The candidate models and their held-out losses."""
        loss = np.zeros((len(configs), self.cfg.max_rules, len(ALPHA_GRID)))
        loss_f = np.zeros((len(folds), len(configs), self.cfg.max_rules, len(ALPHA_GRID)))
        paths = [[[] for _ in configs] for _ in folds]
        self.es_ = None
        mem = (
            20.0 * n * self.cfg.cv_folds * self.cfg.cv_repeats * sum(Pv[v].shape[1] for v in vocabs)
        )
        sel = None
        self.diag_s1_ = None
        lean = None
        if self.task == "binary" and mem > ES_MEM:
            lean = _lean_setup(self.cfg, X, Pv, specs, members, vocabs, folds, configs)
        folds_s1 = folds
        more = None
        if self.task == "regression" and (not self.big_reg_):
            n_tr = max((len(tr) for tr, _ in folds))
            mem_r = (
                8.0
                * len(folds)
                * (
                    n_tr
                    * (
                        4 * len(configs) * self.cfg.max_rules
                        + (MAX_COND + 1) * sum(Pv[v].shape[1] for v in vocabs)
                    )
                    + BEAM
                    * self.cfg.max_rules
                    * sum(((dpt - 1) * Pv[v].shape[1] for v, dpt in configs))
                )
            )
            if mem_r <= ES_MEM_REG:
                loss, loss_f, paths, more = self._stage1_reg(
                    X, Pv, var_v, members, specs, configs, folds, y, h0
                )
                folds_s1 = []
        if self.task == "binary" and (mem <= ES_MEM or lean is not None):
            spec_v = {v: [specs[int(c)] for c in members[v]] for v in vocabs}
            folds_s1 = []
            try:
                loss, loss_f, paths, err_f = self._stage1_binary(
                    X, Pv, var_v, configs, folds, y, h0, spec_v, fast=True, lean=lean
                )
                if err_f is not None:
                    sel = self._sure_choice(loss, loss_f, err_f, configs, Pv, paths, folds, y, h0)
                    self.diag_s1_ = 1 if lean is None else 2
            except _Unsure:
                self.diag_s1_ = 0
                self.s1_decide_ = None
                if lean is None:
                    loss, loss_f, paths, _ = self._stage1_binary(
                        X, Pv, var_v, configs, folds, y, h0, spec_v, replay=self.s1_run_
                    )
                else:
                    sel = None
                    self.es_ = None
                    self.diag_s1_ = -1
                    loss = np.zeros((len(configs), self.cfg.max_rules, len(ALPHA_GRID)))
                    loss_f = np.zeros(
                        (len(folds), len(configs), self.cfg.max_rules, len(ALPHA_GRID))
                    )
                    paths = [[[] for _ in configs] for _ in folds]
                    folds_s1 = folds
            self.s1_decide_ = None
            self.s1_run_ = None
            lean = None
        for fi, (tr, va) in enumerate(folds_s1):
            ytr = y[tr]
            scale = len(tr) * h0
            for v in vocabs:
                ctx = self._rctx(X[tr], Pv[v][tr], var_v[v], members[v], specs)
                for ci, (cfg_v, dpt) in enumerate(configs):
                    if cfg_v != v:
                        continue
                    rules = self._grow(
                        ctx, ytr, dpt, self.cfg.max_rules, ALPHA_GEN * scale, fold=True
                    )
                    paths[fi][ci] = rules
                    R = _rule_matrix(Pv[v], rules)
                    lf = _path_losses(self.cfg, R[tr], ytr, R[va], y[va], scale)
                    loss_f[fi, ci] = lf
                    loss[ci] += lf
        return (loss, loss_f, more, paths, sel)

    def _choose(
        self, Pv, configs, folds, h0, loss, loss_f, members, more, paths, sel, specs, var_v, y
    ):
        """Vocabulary, depth, size and ridge from the held-out losses."""
        best = float(loss.min())
        coarse_rows = np.array([c[0] == COARSE for c in configs], dtype=bool)

        def select(ok):
            k_i = int(np.flatnonzero(ok.any(axis=(0, 2)))[0])
            sub = np.where(ok[:, k_i, :], loss[:, k_i, :], np.inf)
            if coarse_rows.any() and np.isfinite(sub[coarse_rows]).any():
                sub[~coarse_rows] = np.inf
            c_i, a_i = np.unravel_index(int(np.argmin(sub)), sub.shape)
            return (int(c_i), k_i, int(a_i))

        ok = loss <= best * (1.0 + SELECT_TOL) + 1e-12
        ci, k_idx, ai = select(ok) if sel is None else sel[:3]
        while more is not None:
            grew = any([more(c, k_idx + 1) for c in range(len(configs))])
            if (
                not grew
                and self.cfg.ext_rules > self.cfg.max_rules
                and (k_idx + 1 >= EXT_TRIGGER * self.cfg.max_rules)
            ):
                grew = more(ci, self.cfg.max_rules)
            if not grew:
                break
            best = float(loss.min())
            ok = loss <= best * (1.0 + SELECT_TOL) + 1e-12
            ci, k_idx, ai = select(ok)
        more = None
        self.weak_ = False
        self.oof_f1_ = None
        if sel is not None:
            self.weak_, self.oof_f1_ = (sel[3], sel[4])
        elif self.task == "binary" and self.cfg.weak_f1 > 0.0:
            yo, fo = _oof_paths(
                self.cfg, Pv[configs[ci][0]], paths, ci, k_idx + 1, ALPHA_GRID[ai], folds, y, h0
            )
            self.oof_f1_ = _f1(yo, fo >= 0.0)
            if self.oof_f1_ < self.cfg.weak_f1:
                self.weak_ = True
                c0, k0, a0 = np.unravel_index(int(np.argmin(loss)), loss.shape)
                lb = loss_f[:, c0, k0, a0]
                se = SE_MULT * math.sqrt(len(folds)) * float(np.std(lb, ddof=1))
                ok = loss <= best + max(se, best * SELECT_TOL) + 1e-12
                ci, k_idx, ai = select(ok)
        vocab, depth = configs[ci]
        self.cfg_ = (vocab, depth)
        k_star = k_idx + 1
        alpha_ratio = ALPHA_GRID[ai]
        P = Pv[vocab]
        var_of = var_v[vocab]
        cols = members[vocab]

        def spec_of(l):
            return specs[int(cols[l])]

        return (P, ai, alpha_ratio, ci, cols, depth, k_star, spec_of, var_of, vocab)

    def _extend(
        self,
        P,
        X,
        ai,
        alpha_ratio,
        ci,
        cols,
        depth,
        folds,
        h0,
        k_star,
        loss,
        loss_f,
        n,
        paths,
        specs,
        var_of,
        y,
    ):
        """Longer rule paths when the best size is close to the limit."""
        extended = False
        depth_s = depth
        k_final = k_star
        self.ext_gain_ = None
        self.ext_wins_ = None
        self.ext_loo_ = False
        self.loo_gain_ = None
        if (
            self.task == "regression"
            and self.cfg.ext_rules > self.cfg.max_rules
            and (k_star >= EXT_TRIGGER * self.cfg.max_rules)
        ):
            depth_e = int(min(depth + EXT_DEPTH_ADD, max(self.cfg.ext_depth_max, depth)))
            loss_e = np.zeros((self.cfg.ext_rules, len(ALPHA_GRID)))
            loss_fe = np.zeros((len(folds), self.cfg.ext_rules, len(ALPHA_GRID)))
            for exact in (False, True) if self.loo_allowed and (not self.big_reg_) else (True,):
                loss_e[:] = 0.0
                ext_paths = []
                for fi, (tr, va) in enumerate(folds):
                    ytr = y[tr]
                    scale = len(tr) * h0
                    ctx = self._rctx(X[tr], P[tr], var_of, cols, specs)
                    rules = (
                        None
                        if exact
                        else _grow_inc(
                            self.cfg,
                            ctx,
                            ytr,
                            depth,
                            self.cfg.ext_rules,
                            ALPHA_GEN * scale,
                            paths[fi][ci],
                            depth_e,
                            self.cfg.max_rules,
                        )
                    )
                    if rules is None:
                        rules = self._grow(
                            ctx,
                            ytr,
                            depth,
                            self.cfg.ext_rules,
                            ALPHA_GEN * scale,
                            start=paths[fi][ci],
                            depth2=depth_e,
                            switch=self.cfg.max_rules,
                            fold=True,
                        )
                    ext_paths.append(rules)
                    R = _rule_matrix(P, rules)
                    lf = _path_losses(self.cfg, R[tr], ytr, R[va], y[va], scale, self.cfg.ext_rules)
                    loss_fe[fi] = lf
                    loss_e += lf
                best_e = float(loss_e.min())
                ok_e = loss_e <= best_e * (1.0 + SELECT_TOL) + 1e-12
                k_e = int(np.flatnonzero(ok_e.any(axis=1))[0])
                a_e = int(np.argmin(np.where(ok_e[k_e], loss_e[k_e], np.inf)))
                base_l = float(loss[ci].min())
                ref = loss_f[:, ci, k_star - 1, ai]
                wins = float(np.mean(loss_fe[:, k_e, a_e] < ref))
                gain = 1.0 - float(loss_e[k_e, a_e]) / max(base_l, 1e-300)
                step = 1.0 / len(folds)
                close = int(np.sum(np.abs(loss_fe[:, k_e, a_e] - ref) < 0.005 * ref))
                le = np.where(ok_e[k_e], loss_e[k_e], np.inf)
                le[a_e] = np.inf
                if not (
                    abs(gain - EXT_TOL) < 0.005
                    or abs(k_e + 1 - self.cfg.max_rules) <= 3
                    or close >= 2
                    or (EXT_WIN - step - 1e-09 <= wins < EXT_WIN + step - 1e-09)
                    or (float(le.min()) < loss_e[k_e, a_e] * (1.0 + 0.0005))
                ):
                    break
            self.ext_gain_ = gain
            self.ext_wins_ = wins
            if (
                k_e + 1 > self.cfg.max_rules
                and float(loss_e[k_e, a_e]) < base_l * (1.0 - EXT_TOL)
                and (wins >= EXT_WIN)
            ):
                extended = True
                depth_s = depth_e
                k_star = k_e + 1
                ai = a_e
                alpha_ratio = ALPHA_GRID[ai]
                for fi in range(len(folds)):
                    paths[fi][ci] = ext_paths[fi]
                if self.loo_allowed:
                    loss_h = np.zeros((self.cfg.ext_rules, len(ALPHA_GRID)))
                    loo_paths = []
                    for tr, va in folds:
                        ytr = y[tr]
                        scale = len(tr) * h0
                        ctx = self._rctx(X[tr], P[tr], var_of, cols, specs)
                        rules = self._grow(
                            ctx,
                            ytr,
                            depth,
                            self.cfg.ext_rules,
                            ALPHA_GEN * scale,
                            depth2=depth_e,
                            switch=self.cfg.max_rules,
                            loo_from=0,
                            fold=True,
                        )
                        loo_paths.append(rules)
                        R = _rule_matrix(P, rules)
                        loss_h += _path_losses(
                            self.cfg, R[tr], ytr, R[va], y[va], scale, self.cfg.ext_rules
                        )
                    best_h = float(loss_h.min())
                    ok_h = loss_h <= best_h * (1.0 + SELECT_TOL) + 1e-12
                    k_h = int(np.flatnonzero(ok_h.any(axis=1))[0])
                    a_h = int(np.argmin(np.where(ok_h[k_h], loss_h[k_h], np.inf)))
                    self.loo_gain_ = 1.0 - float(loss_h[k_h, a_h]) / max(
                        float(loss_e[k_e, a_e]), 1e-300
                    )
                    self.ext_loo_ = True
                    for fi in range(len(folds)):
                        paths[fi][ci] = loo_paths[fi]
                    k_star = k_h + 1
                    ai = a_h
                    alpha_ratio = ALPHA_GRID[ai]
                k_final = k_star
                if k_star > self.cfg.max_rules:
                    n_fold = float(np.mean([len(tr) for tr, _ in folds]))
                    k_final = int(min(self.cfg.ext_rules, round(k_star * n / max(n_fold, 1.0))))
        self.extended_ = extended
        self.diag_ = {
            "ext": int(extended),
            "loo": int(self.ext_loo_),
            "ks": int(k_star),
            "ew": self.ext_wins_,
            "k": int(k_final),
            "lg": None if self.loo_gain_ is None else round(self.loo_gain_, 4),
        }
        if self.es_ is not None:
            self.diag_["es"] = list(self.es_)
            self.diag_["s1"] = self.diag_s1_
            if self.s1_refined_ is not None:
                self.diag_["rf"] = int(self.s1_refined_["refined"])
        return (alpha_ratio, depth_s, extended, k_final, k_star)

    def _try_swaps(
        self, P, X, alpha_ratio, ci, cols, depth_s, folds, h0, k_star, paths, specs, var_of, y
    ):
        """Rule exchanges, kept if they lower the held-out loss."""
        fold_base = [list(paths[fi][ci][:k_star]) for fi in range(len(folds))]
        fold_swap = [list(r) for r in fold_base]
        use_swaps = False
        base_tot, swap_tot, changed = (0.0, 0.0, False)
        for fi, (tr, va) in enumerate(folds):
            rules0 = fold_base[fi]
            if not rules0:
                continue
            alpha = alpha_ratio * len(tr) * h0
            ctx = self._rctx(X[tr], P[tr], var_of, cols, specs)
            rules1 = _swap(
                self.cfg,
                ctx,
                y[tr],
                rules0,
                depth_s,
                alpha,
                hb=_big_hb(self.cfg, X[tr], P[tr], cols, specs),
            )
            fold_swap[fi] = rules1
            if rules1 != rules0:
                changed = True
                base_tot += _heldout_loss(self.cfg, P, rules0, tr, va, y, alpha)
                swap_tot += _heldout_loss(self.cfg, P, rules1, tr, va, y, alpha)
        use_swaps = bool(changed and swap_tot < base_tot)
        fold_rules = fold_swap if use_swaps else fold_base
        return (fold_rules, use_swaps)

    def _choose_refinement(self, X, alpha_ratio, fold_rules, folds, h0, spec_of, y):
        """How far the label bounds are moved."""
        refine_iter = 0
        checks = tuple(int(c) for c in self.cfg.refine_checks)
        fold_ab = [None] * len(folds)
        if len(checks) > 1 and checks[0] == 0 and (max(checks) > 0):
            per_fold = []
            elig = [
                fi
                for fi in range(len(folds))
                if fold_rules[fi] and np.any(_layout(fold_rules[fi], spec_of)["kind"] != MISSING)
            ]
            wins_c = np.zeros(len(checks) - 1)
            for j_, fi in enumerate(elig):
                tr, va = folds[fi]
                rules_f = fold_rules[fi]
                lay = _layout(rules_f, spec_of)
                alpha = alpha_ratio * len(tr) * h0
                pen = np.full(len(rules_f) + 1, alpha)
                pen[0] = PEN0
                live_c = [
                    c == 0 or not (wins_c[c - 1] + (len(elig) - j_)) / len(elig) < REFINE_WIN
                    for c in range(len(checks))
                ]
                upto = max(checks[c] for c in range(len(checks)) if live_c[c])
                ab = _refine_path(self.cfg, X[tr], y[tr], lay, pen, checks, upto=upto)
                fold_ab[fi] = (lay, ab)
                per_fold.append(
                    [
                        _refined_loss(self.cfg, X, lay, a, b, tr, va, y, pen)
                        if live_c[c]
                        else np.inf
                        for c, (a, b) in enumerate(ab)
                    ]
                )
                r_ = per_fold[-1]
                wins_c += np.array([r_[c] < r_[0] for c in range(1, len(checks))])
                if np.all((wins_c + (len(elig) - j_ - 1)) / len(elig) < REFINE_WIN):
                    per_fold = []
                    break
            if per_fold:
                Lf = np.array(per_fold)
                tot = Lf.sum(axis=0)
                best_c, best_t = (0, float(tot[0]))
                for c in range(1, len(checks)):
                    wins = float(np.mean(Lf[:, c] < Lf[:, 0]))
                    if (
                        np.isfinite(tot[c])
                        and tot[c] < tot[0] * (1.0 - REFINE_TOL)
                        and (wins >= REFINE_WIN)
                        and (tot[c] < best_t)
                    ):
                        best_c, best_t = (c, float(tot[c]))
                refine_iter = checks[best_c]
        return (checks, fold_ab, refine_iter)

    def _decision_threshold(
        self, P, X, alpha_ratio, checks, fold_ab, fold_rules, folds, h0, refine_iter, y
    ):
        """Threshold of a weak classifier."""
        self.threshold_ = 0.0
        if self.task == "binary" and self.weak_:
            yo, fo = _oof_pipeline(
                self.cfg, X, P, fold_rules, fold_ab, refine_iter, checks, folds, y, alpha_ratio, h0
            )
            self.threshold_ = _f1_threshold(yo, fo)

    def _choose_slopes(
        self, P, X, alpha_ratio, checks, extended, fold_ab, fold_rules, folds, h0, n, refine_iter, y
    ):
        """Linear conclusions: form and penalty."""
        return _SlopeSelector(self).run(
            P, X, alpha_ratio, checks, extended, fold_ab, fold_rules, folds, h0, n, refine_iter, y
        )

    def _keep_oof(
        self,
        P,
        X,
        alpha_ratio,
        appr,
        checks,
        dual_folds,
        extended,
        fidx,
        fold_ab,
        fold_rules,
        folds,
        fstore,
        h0,
        picks,
        refine_iter,
        slope_form,
        slope_ratio,
        tsk_designs,
        y,
    ):
        """Held-out predictions for the later stages."""
        if self.task == "regression" and (self.cfg.log_target or self.cfg.gp_on):
            if slope_ratio is not None and len(fidx) == len(folds):
                c_f = picks[slope_form][0]
                for pos in (
                    ()
                    if extended and self.loo_allowed
                    else sorted(
                        p_ for p_ in appr[slope_form] if fidx[p_] not in dual_folds[slope_form]
                    )
                ):
                    res = _tsk_exact(
                        self.cfg,
                        X,
                        y,
                        folds[fidx[pos]],
                        tsk_designs[fidx[pos]],
                        slope_form,
                        [c_f],
                        alpha_ratio,
                        h0,
                    )
                    fstore[slope_form][pos][c_f] = res[c_f][1]
                if dual_folds.get(slope_form) and (not (extended and self.loo_allowed)):
                    for pos, fi in enumerate(fidx):
                        if fi in dual_folds[slope_form]:
                            res = _tsk_exact(
                                self.cfg,
                                X,
                                y,
                                folds[fi],
                                tsk_designs[fi],
                                slope_form,
                                [c_f],
                                alpha_ratio,
                                h0,
                            )
                            fstore[slope_form][pos][c_f] = res[c_f][1]
                self.oof_ = {fi: np.array(fr[c_f]) for fi, fr in zip(fidx, fstore[slope_form])}
            else:
                _, fo = _oof_pipeline(
                    self.cfg,
                    X,
                    P,
                    fold_rules,
                    fold_ab,
                    refine_iter,
                    checks,
                    folds,
                    y,
                    alpha_ratio,
                    h0,
                )
                cuts = np.cumsum([len(va) for _, va in folds])[:-1]
                self.oof_ = {fi: f_ for fi, f_ in enumerate(np.split(fo, cuts))}

    def _final_rules(
        self,
        P,
        X,
        alpha_ratio,
        cols,
        depth,
        depth_s,
        extended,
        folds,
        h0,
        k_final,
        k_star,
        keep_designs,
        n,
        refine_iter,
        spec_of,
        specs,
        use_swaps,
        var_of,
        y,
    ):
        """Rules and label bounds on all rows."""
        scale = n * h0
        ctx = self._rctx(X, P, var_of, cols, specs)
        hb_f = _big_hb(self.cfg, X, P, cols, specs)
        if extended:
            rules = self._grow(
                ctx,
                y,
                depth,
                k_final,
                ALPHA_GEN * scale,
                depth2=depth_s,
                switch=self.cfg.max_rules,
                loo_from=0 if self.ext_loo_ else None,
            )
        elif hb_f is not None:
            rules = list(
                _grow_steps(self.cfg, ctx, y, depth, k_star, ALPHA_GEN * scale, hb_f, force=True)
            )
        else:
            rules = self._grow(ctx, y, depth, k_star, ALPHA_GEN * scale)
        if rules and use_swaps:
            rules = _swap(self.cfg, ctx, y, rules, depth_s, alpha_ratio * scale, hb=hb_f)
        if not rules:
            corr = (y - y.mean()) @ (P - P.mean(axis=0))
            rules = [(int(np.argmax(np.abs(corr))),)]
        alpha_f = alpha_ratio * scale
        scale_c = scale
        if keep_designs:
            scale_c = float(np.mean([len(tr) for tr, _ in folds])) * h0
        alpha_c = alpha_ratio * scale_c
        Q = None
        refined = False
        if refine_iter > 0:
            lay = _layout(rules, spec_of)
            if np.any(lay["kind"] != MISSING):
                pen = np.full(len(rules) + 1, alpha_f)
                pen[0] = PEN0
                a, b = _refine_path(self.cfg, X, y, lay, pen, (refine_iter,))[0]
                Xc, obs = _cond_data(X, lay["var"])
                mu, fill = _cond_mu(Xc, obs, lay["kind"], a, b)
                Qr, _ = _cond_design(mu, lay["slot"])
                spread = Qr.max(axis=0) - Qr.min(axis=0)
                keep = [k for k in range(len(rules)) if spread[k + 1] > 1e-09]
                if keep and np.all(np.isfinite(Qr)):
                    new_specs, new_rules = ([], [])
                    for k in keep:
                        idx = []
                        for s_ in range(len(rules[k])):
                            c = int(lay["slot"][k, s_])
                            kd = int(lay["kind"][c])
                            j = int(lay["var"][c])
                            if kd == MISSING:
                                spec = (j, MISSING, 0.0, 1.0, 0.0)
                            else:
                                spec = (j, kd, float(a[c]), float(b[c]), float(fill[c]))
                            idx.append(len(new_specs))
                            new_specs.append(spec)
                        new_rules.append(tuple(idx))
                    self.specs_ = new_specs
                    self.rules_ = new_rules
                    Q = Qr[:, [0] + [k + 1 for k in keep]]
                    refined = True
        if Q is None:
            R = _rule_matrix(P, rules)
            Q = np.column_stack([np.ones(n), R])
            used = sorted({l for r in rules for l in r})
            remap = {l: i for i, l in enumerate(used)}
            self.specs_ = [specs[int(cols[l])] for l in used]
            self.rules_ = [tuple(remap[l] for l in r) for r in rules]
        return (Q, alpha_c, alpha_f, refined, scale, scale_c)

    def _final_conclusions(
        self,
        Q,
        X,
        alpha_c,
        alpha_f,
        alpha_mult,
        alpha_ratio,
        dual_folds,
        fidx,
        folds,
        h0,
        keep_designs,
        lazy,
        n,
        scale,
        scale_c,
        slope_form,
        slope_lo,
        slope_ratio,
        tsk_designs,
        y,
    ):
        """Conclusions on all rows."""
        theta = None
        K = Q.shape[1] - 1
        self.zstats_ = None
        self.rstats_ = None
        self.form_ = RAW
        self.centred_ = False
        self.slopes_ = None
        if slope_ratio is not None:
            zs = _z_stats(X)
            rs = _rank_stats(X)
            Zf = _slope_inputs(X, slope_form[0], zs, rs)
            Mf = Q[:, 1:]
            C = _centres(Mf, Zf) if slope_form[1] else None
            dd = Zf.shape[1]
            if self.task == "regression":
                lam_f = slope_ratio * scale
                if keep_designs:
                    hi = scale_c / scale
                    grams = []

                    def press_pick(lo):
                        fac, pick = (hi, -1)
                        if lo < hi * (1.0 - 1e-09):
                            if not grams:
                                grams.append(Mf @ Mf.T / (alpha_c * alpha_mult))
                                grams.append(_slope_gram(Mf, Zf, Mf, Zf, C))
                            A0, Sg = grams
                            m_ = int(math.ceil(math.log(hi / lo) / math.log(PRESS_STEP))) + 1
                            best_p = np.inf
                            for j, fq in enumerate(
                                np.exp(np.linspace(math.log(hi), math.log(lo), m_))
                            ):
                                pr = _press(A0 + Sg / (slope_ratio * float(fq) * scale), y)
                                if np.isfinite(pr) and pr < best_p:
                                    best_p, fac, pick = (pr, float(fq), j)
                        return (fac, pick)

                    fac, pick = press_pick(slope_lo)
                    if pick > 0 and lazy is not None:
                        slope_lo = self._exact_lo(
                            X,
                            y,
                            folds,
                            fidx,
                            tsk_designs,
                            dual_folds[slope_form],
                            lazy,
                            alpha_ratio,
                            h0,
                        )
                        fac, pick = press_pick(slope_lo)
                        self.diag_["lo_exact"] = 1
                    lam_f = slope_ratio * fac * scale
                    if self.extrap_ is not None:
                        self.extrap_.append(round(fac, 3))
                th = None
                if 1 + K + K * dd > n:
                    th = _dual_ridge_coef(Mf, Zf, C, y, alpha_c * alpha_mult, lam_f, PEN0)
                if th is None or not np.all(np.isfinite(th)):
                    Qs = _tsk_design(Mf, Zf, C)
                    th = _ridge_solve(
                        Qs.T @ Qs, Qs.T @ y, _tsk_pen(K, dd, alpha_c * alpha_mult, lam_f)
                    )
            elif _primal(n, 1 + K + K * dd):
                th0 = np.zeros(1 + K + K * dd)
                th0[0] = _bias0(self.cfg, y)
                pen_t = _tsk_pen(K, dd, alpha_f * alpha_mult, slope_ratio * scale)
                if n >= BIG_ROWS:
                    th = _plr(_tsk_design(Mf, Zf, C), y, pen_t, th0)
                else:
                    th = _refit(self.cfg, _tsk_design(Mf, Zf, C), y, pen_t, th0)
            else:
                al = alpha_f * alpha_mult
                lam = slope_ratio * scale
                Kt = 1.0 / PEN0 + Mf @ Mf.T / al + _slope_gram(Mf, Zf, Mf, Zf, C) / lam
                a_d = _klr_exact(Kt, y)
                sl = (Mf * a_d[:, None]).T @ Zf / lam
                if C is not None:
                    sl -= (Mf.T @ a_d / lam)[:, None] * C
                th = np.concatenate([[float(np.sum(a_d)) / PEN0], Mf.T @ a_d / al, sl.ravel()])
            if np.all(np.isfinite(th)):
                slopes = np.array(th[1 + K :].reshape(K, dd), dtype=np.float64)
                theta = np.array(th[: 1 + K], dtype=np.float64)
                if C is not None:
                    theta[1:] -= np.sum(slopes * C, axis=1)
                self.zstats_ = zs
                self.rstats_ = rs
                self.form_ = int(slope_form[0])
                self.centred_ = bool(slope_form[1])
                self.slopes_ = slopes
        if self.slopes_ is None:
            pen = np.full(Q.shape[1], alpha_c)
            pen[0] = PEN0
            theta0 = np.zeros(Q.shape[1])
            theta0[0] = _bias0(self.cfg, y)
            theta = _refit(self.cfg, Q, y, pen, theta0)
        return theta

    def _store(
        self, X, alpha_ratio, depth, refine_iter, refined, slope_ratio, theta, use_swaps, vocab
    ):
        """Fitted attributes, exact merge of the rules."""
        self.bias_ = float(theta[0])
        self.weights_ = np.array(theta[1:], dtype=np.float64)
        self.slope_ratio_ = slope_ratio if self.slopes_ is not None else None
        self.diag_["sl"] = self.slope_ratio_
        self.diag_["xt"] = self.extrap_
        self.n_rules_ = int(len(self.rules_))
        self.max_conditions_ = int(max(len(r) for r in self.rules_))
        self.n_ramp_rules_ = self.n_rules_
        self.c_labels_ = None
        if self.cfg.merge_rules and self.slopes_ is None and self.n_rules_ > 1:
            comp = _compact(self.specs_, self.rules_, self.weights_, self.bias_)
            if comp is not None and len(comp[1]) < self.n_rules_:
                F0 = self.decision_function(X)
                Fc = _compact_values(X, comp[0], comp[1], comp[2], comp[3])
                same = np.all(np.isfinite(Fc)) and float(np.max(np.abs(Fc - F0))) <= COMPACT_TOL * (
                    1.0 + float(np.max(np.abs(F0)))
                )
                if same and self.task == "binary":
                    same = bool(np.all((Fc >= self.threshold_) == (F0 >= self.threshold_)))
                if same:
                    self.c_labels_, self.c_rules_, self.c_weights_, self.c_bias_ = comp
                    self.n_rules_ = int(len(self.c_rules_))
                    self.max_conditions_ = int(max(len(r) for r in self.c_rules_))
        self.depth_ = int(depth)
        self.alpha_ratio_ = float(alpha_ratio)
        self.vocab_ = "coarse" if vocab == COARSE else "fine"
        self.swapped_ = bool(use_swaps)
        self.refine_iter_ = int(refine_iter) if refined else 0

    def decision_function(self, X):
        X = np.asarray(X, dtype=np.float64)
        if self.c_labels_ is not None:
            return _compact_values(X, self.c_labels_, self.c_rules_, self.c_weights_, self.c_bias_)
        cache = {}
        F = np.full(X.shape[0], self.bias_)
        Z = None
        if self.slopes_ is not None:
            Z = _slope_inputs(X, self.form_, self.zstats_, self.rstats_)
        for k, (rule, w) in enumerate(zip(self.rules_, self.weights_)):
            m = np.ones(X.shape[0])
            for l in rule:
                if l not in cache:
                    j, kind, a, b, fill = self.specs_[l]
                    cache[l] = _label_values(X[:, j], kind, a, b, fill)
                m = m * cache[l]
            if Z is None:
                F = F + w * m
            else:
                F = F + m * (w + Z @ self.slopes_[k])
        return F

    def predict(self, X):
        if self.gp_ is None:
            return self._predict_rules(X)
        wc, wg = self.gp_w_
        out = wg * _gp_values(self.gp_, np.asarray(X, dtype=np.float64))
        if wc > 0.0:
            out = out + wc * self._predict_rules(X)
        return out

    def _predict_rules(self, X):
        if self.log_target_:
            F = self.log_model_.decision_function(X)
            out = self.log_factor_ * np.exp(np.clip(F, self.log_lo_, self.log_hi_))
            if self.log_mode_ == "stack":
                out = out + self.add_weight_ * self.decision_function(X)
            return out
        F = self.decision_function(X)
        if self.task == "regression":
            return F
        return (F >= self.threshold_).astype(int)
