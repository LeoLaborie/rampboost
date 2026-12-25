import numpy as np

from ._conclusions import (
    _centres,
    _dual_exact,
    _dual_fast,
    _dual_ridge_pen,
    _klr,
    _plr,
    _plr_b,
    _rank_stats,
    _slope_gram,
    _slope_gram_mm,
    _slope_inputs,
    _tsk_design,
    _tsk_exact,
    _tsk_pen,
    _z_stats,
)
from ._config import (
    ALPHA_MULT,
    BIG_ROWS,
    CENTRES,
    FORM_WIN,
    KLR_TOL,
    PEN0,
    RAW,
    S4_PRIMAL,
    S4_SLOW,
    S4_SLOW_BIG,
    S4_TOL,
    SLOPE_FORMS,
    SLOPE_SE,
    SLOPE_TOL,
    SLOPE_WIN,
    TRANSFER_MAX_N,
)
from ._labels import _cond_data, _cond_design, _cond_mu, _rule_matrix
from ._linalg import _ridge_chol, _ridge_solve, _s4_err
from ._loss import _bias0, _f1_threshold, _loss, _refit
from ._trackers import _Unsure


class _SlopeSelector:
    """Chooses the form and the penalty of the linear conclusions."""

    def __init__(self, model):
        self.model = model

    def fit_form(self, fd, f, cen, s_lo, loose):
        tr, va, Mtr, Mva, zs, rs, K, alpha, l0, f0, Bs, th_b = fd
        n_tr = len(tr)
        row, frow, erow = ([l0], [f0], [0.0])
        if s_lo is None:
            return (row + [np.inf] * self.nc_, frow + [None] * self.nc_, erow + [0.0] * self.nc_)
        Ztr = _slope_inputs(self.X[tr], f, zs, rs)
        Zva = _slope_inputs(self.X[va], f, zs, rs)
        C = _centres(Mtr, Ztr) if cen else None
        dd = Ztr.shape[1]
        primal = 1 + K + K * dd <= S4_PRIMAL * n_tr
        if primal:
            Qtr = _tsk_design(Mtr, Ztr, C)
            Qva = _tsk_design(Mva, Zva, C)
        else:
            Str = _slope_gram(Mtr, Ztr, Mtr, Ztr, C)
            Sva = _slope_gram(Mva, Zva, Mtr, Ztr, C)
        for am in ALPHA_MULT:
            res, ers = ({}, {})
            a_w = Gw = None
            if primal and loose and (am == 1.0):
                a_w = np.concatenate([th_b, np.zeros(K * dd)])
            if not primal and am not in Bs:
                Bs[am] = (
                    1.0 / PEN0 + Mtr @ Mtr.T / (alpha * am),
                    1.0 / PEN0 + Mva @ Mtr.T / (alpha * am),
                )
            for s_i in range(self.n_s - 1, s_lo - 1, -1):
                lam = self.model.cfg.slope_grid[s_i] * n_tr * self.h0
                pen_s = _tsk_pen(K, dd, alpha * am, lam) if primal else None
                if primal and loose:
                    a_w, res[s_i], ers[s_i], Gw = _plr_b(
                        Qtr,
                        self.y[tr],
                        pen_s,
                        a_w,
                        Gw,
                        Qva,
                        self.y[va],
                        S4_TOL if self.n >= BIG_ROWS else KLR_TOL,
                        S4_SLOW_BIG if self.n >= BIG_ROWS else S4_SLOW,
                    )
                    ers[s_i] = 0.0
                    continue
                if primal:
                    a_w = _plr(Qtr, self.y[tr], pen_s, a_w)
                    res[s_i] = Qva @ a_w
                    continue
                Btr, Bva = Bs[am]
                a_w = _klr(Btr + Str / lam, self.y[tr], a_w)
                res[s_i] = (Bva + Sva / lam) @ a_w
            for s_i in range(self.n_s):
                fv = res.get(s_i)
                row.append(
                    _loss(self.model.cfg, self.y[va], fv)
                    if fv is not None and np.all(np.isfinite(fv))
                    else np.inf
                )
                frow.append(fv)
                erow.append(ers.get(s_i, 0.0))
        return (row, frow, erow)

    def exact(self, key):
        for j_ in sorted(self.appr[key]) if self.reg_fast else ():
            row = self.per_fold[key][j_]
            cols = [j for j in range(1, len(row)) if np.isfinite(row[j])]
            res = (_dual_exact if self.fidx[j_] in self.dual_folds[key] else _tsk_exact)(
                self.model.cfg,
                self.X,
                self.y,
                self.folds[self.fidx[j_]],
                self.tsk_designs[self.fidx[j_]],
                key,
                cols,
                self.alpha_ratio,
                self.h0,
            )
            for j in cols:
                row[j], self.fstore[key][j_][j] = res[j]
            self.per_err[key][j_] = [0.0] * len(row)
            self.appr[key].discard(j_)
        for j_, fd in enumerate(self.bfold):
            if self.per_err[key][j_][1:] and max(self.per_err[key][j_][1:]) > 0.0:
                r_ = self.fit_form(fd, *key, self.s_los[j_, key], False)
                self.per_fold[key][j_], self.fstore[key][j_], self.per_err[key][j_] = r_

    def pick_of(self, Lf, Ef=None):
        tot = Lf.sum(axis=0)
        sure = Ef is not None
        et = np.zeros_like(tot) if Ef is None else Ef.sum(axis=0)
        ta = tot[0] * (1.0 - SLOPE_TOL)
        okA = tot < ta
        okB = np.mean(Lf < Lf[:, :1], axis=0) >= SLOPE_WIN
        if sure and np.any((np.abs(tot - ta) <= et)[1:] & okB[1:]):
            raise _Unsure
        best_c, best_t = (0, float(tot[0]))
        for c_ in range(1, Lf.shape[1]):
            wins = float(np.mean(Lf[:, c_] < Lf[:, 0]))
            if np.isfinite(tot[c_]) and okA[c_] and (wins >= SLOPE_WIN) and (tot[c_] < best_t):
                best_c, best_t = (c_, float(tot[c_]))
        if best_c > 0:
            cand = [
                c_
                for c_ in range(1, Lf.shape[1])
                if okA[c_] and c_ != best_c and (np.mean(Lf[:, c_] < Lf[:, 0]) >= SLOPE_WIN)
            ]
            if sure and any(abs(tot[c_] - best_t) <= et[c_] + et[best_c] for c_ in cand):
                raise _Unsure
            a_i, s_i = divmod(best_c - 1, self.n_s)
            for s2 in range(self.n_s - 1, s_i, -1):
                c_ = 1 + a_i * self.n_s + s2
                wins = float(np.mean(Lf[:, c_] < Lf[:, 0]))
                if np.isfinite(tot[c_]) and okA[c_] and (wins >= SLOPE_WIN):
                    if (
                        sure
                        and abs(tot[c_] - best_t * (1.0 + SLOPE_SE)) <= et[c_] + 2.0 * et[best_c]
                    ):
                        raise _Unsure
                    if tot[c_] <= best_t * (1.0 + SLOPE_SE):
                        best_c = c_
                        break
        return (best_c, tot)

    def sure_pick(self, key):
        Lf = np.array(self.per_fold[key])
        if not self.bfold and (not self.reg_fast):
            return self.pick_of(Lf)
        try:
            return self.pick_of(Lf, np.array(self.per_err[key]))
        except _Unsure:
            self.exact(key)
            return self.pick_of(np.array(self.per_fold[key]))

    def pick_among(self, cands, base, sure=False):
        chosen, ref, best_tot, eb = (None, None, np.inf, 0.0)
        if base in self.picks:
            ref = self.picks[base][1][:, self.picks[base][0]]
            er = self.picks[base][2][:, self.picks[base][0]]
            chosen, best_tot, eb = (base, float(ref.sum()), float(er.sum()))
        for f in cands:
            if f == base or f not in self.picks:
                continue
            c_f, L_f, E_f = self.picks[f]
            lf, ef = (L_f[:, c_f], E_f[:, c_f])
            if ref is not None:
                m_ = ef + er
                if (
                    sure
                    and np.any(np.abs(lf - ref) <= m_)
                    and (np.mean(lf < ref - m_) < FORM_WIN <= np.mean(lf <= ref + m_))
                ):
                    raise _Unsure
                if float(np.mean(lf < ref)) < FORM_WIN:
                    continue
            if sure and abs(float(lf.sum()) - best_tot) <= float(ef.sum()) + eb:
                raise _Unsure
            if float(lf.sum()) < best_tot:
                chosen, best_tot, eb = (f, float(lf.sum()), float(ef.sum()))
        return chosen

    def sure_among(self, cands, base):
        try:
            return self.pick_among(cands, base, bool(self.bfold) or self.reg_fast)
        except _Unsure:
            for f in list(self.picks):
                self.exact(f)
                b_, _ = self.pick_of(np.array(self.per_fold[f]))
                self.picks[f] = (
                    b_,
                    np.array(self.per_fold[f]),
                    np.zeros(np.shape(self.per_fold[f])),
                )
            for f in [f for f in self.picks if self.picks[f][0] == 0]:
                del self.picks[f]
            return self.pick_among(cands, base)

    def run(
        self, P, X, alpha_ratio, checks, extended, fold_ab, fold_rules, folds, h0, n, refine_iter, y
    ):
        self.X = X
        self.alpha_ratio = alpha_ratio
        self.folds = folds
        self.h0 = h0
        self.n = n
        self.y = y
        self.appr = None
        self.picks = None
        slope_ratio = None
        slope_form = (RAW, False)
        alpha_mult = 1.0
        self.fstore = {}
        ystore = []
        self.fidx = []
        keep_designs = bool(
            extended
            and self.model.task == "regression"
            and self.model.loo_allowed
            and (self.n <= TRANSFER_MAX_N)
        )
        fold_M = {}
        self.tsk_designs = {}
        self.dual_folds = {}
        lazy = None
        slope_lo = 1.0
        self.model.extrap_ = None
        if len(self.model.cfg.slope_grid) > 0 and (
            self.model.task == "regression" or self.model.cfg.binary_slopes
        ):
            ci_ref = checks.index(refine_iter) if refine_iter in checks else 0
            self.n_s = len(self.model.cfg.slope_grid)
            keys = [(f, cen) for f in SLOPE_FORMS for cen in CENTRES]
            self.per_fold = {key: [] for key in keys}
            self.fstore = {key: [] for key in keys}
            self.dual_folds = {key: set() for key in keys}
            n_rows = max(1, sum(1 for r_ in fold_rules if r_))
            lost_b = {key: np.zeros(self.n_s * len(ALPHA_MULT)) for key in keys}
            shut = {key: np.zeros(self.n_s * len(ALPHA_MULT)) for key in keys}
            bar_r = np.inf if keep_designs else n_rows * (1.0 - SLOPE_WIN) + 1e-09
            self.bfold = []
            self.reg_fast = bool(self.model.big_reg_ and (not keep_designs))
            self.appr = {key: set() for key in keys}
            for fi, (tr, va) in enumerate(self.folds):
                rules_f = fold_rules[fi]
                if not rules_f:
                    continue
                if refine_iter > 0 and fold_ab[fi] is not None:
                    lay, ab = fold_ab[fi]
                    a, b = ab[ci_ref]
                    Xc, obs = _cond_data(self.X[tr], lay["var"])
                    mu, fill = _cond_mu(Xc, obs, lay["kind"], a, b)
                    Mtr = _cond_design(mu, lay["slot"])[0][:, 1:]
                    Xv, ov = _cond_data(self.X[va], lay["var"])
                    mv, _ = _cond_mu(Xv, ov, lay["kind"], a, b, fill=fill)
                    Mva = _cond_design(mv, lay["slot"])[0][:, 1:]
                else:
                    R = _rule_matrix(P, rules_f)
                    Mtr, Mva = (R[tr], R[va])
                zs = _z_stats(self.X[tr])
                rs = _rank_stats(self.X[tr])
                K = Mtr.shape[1]
                alpha = self.alpha_ratio * len(tr) * self.h0
                if keep_designs:
                    fold_M[fi] = (Mtr, Mva, zs, rs)
                l0 = None
                if self.model.task == "binary":
                    ystore.append(self.y[va])
                    k0 = K + 1
                    pen0 = np.full(k0, alpha)
                    pen0[0] = PEN0
                    Qtr0 = np.column_stack([np.ones(len(tr)), Mtr])
                    Qva0 = np.column_stack([np.ones(len(va)), Mva])
                    th00 = np.zeros(k0)
                    th00[0] = _bias0(self.model.cfg, self.y[tr])
                    th_b = _refit(self.model.cfg, Qtr0, self.y[tr], pen0, th00)
                    f0 = Qva0 @ th_b
                    l0 = _loss(self.model.cfg, self.y[va], f0)
                    self.bfold.append((tr, va, Mtr, Mva, zs, rs, K, alpha, l0, f0, {}, th_b))
                    continue
                self.tsk_designs[fi] = (Mtr, Mva, zs, rs)
                n_tr = len(tr)
                MM = MMv = None
                for f, cen in keys:
                    Ztr = _slope_inputs(self.X[tr], f, zs, rs)
                    Zva = _slope_inputs(self.X[va], f, zs, rs)
                    C = _centres(Mtr, Ztr) if cen else None
                    dd = Ztr.shape[1]
                    row = None
                    if 1 + K + K * dd > n_tr:
                        if MM is None:
                            MM = Mtr @ Mtr.T
                            MMv = Mva @ Mtr.T
                        if l0 is None:
                            k0 = K + 1
                            pen0 = np.full(k0, alpha)
                            pen0[0] = PEN0
                            Q0 = np.column_stack([np.ones(n_tr), Mtr])
                            th0 = _ridge_solve(Q0.T @ Q0, Q0.T @ self.y[tr], pen0)
                            f0 = np.column_stack([np.ones(len(va)), Mva]) @ th0
                            l0 = _loss(self.model.cfg, self.y[va], f0)
                        S = _slope_gram_mm(MM, Mtr, Ztr, Mtr, Ztr, C)
                        Sv = _slope_gram_mm(MMv, Mva, Zva, Mtr, Ztr, C)
                        for fast in (True, False) if self.reg_fast else (False,):
                            row, frow, rough = ([l0], [f0], False)
                            for a_i, am in enumerate(ALPHA_MULT):
                                A0 = MM / (alpha * am)
                                A0v = MMv / (alpha * am)
                                for s_i, lr in enumerate(self.model.cfg.slope_grid):
                                    if not shut[f, cen][a_i * self.n_s + s_i] < bar_r:
                                        row.append(np.inf)
                                        frow.append(None)
                                        continue
                                    lam = lr * n_tr * self.h0
                                    fv = (
                                        _dual_fast(A0 + S / lam, self.y[tr], A0v + Sv / lam, PEN0)
                                        if fast
                                        else None
                                    )
                                    rough = rough or fv is not None
                                    if fv is None:
                                        fv = _dual_ridge_pen(
                                            A0 + S / lam, self.y[tr], A0v + Sv / lam, PEN0
                                        )
                                    if fv is None or not np.all(np.isfinite(fv)):
                                        row = None
                                        break
                                    row.append(_loss(self.model.cfg, self.y[va], fv))
                                    frow.append(fv)
                                if row is None:
                                    break
                            if row is None or not (
                                rough
                                and any(
                                    (
                                        r_ != np.inf and (not abs(r_ - l0) > _s4_err(r_, v_))
                                        for r_, v_ in zip(row[1:], frow[1:])
                                    )
                                )
                            ):
                                break
                        if row is not None:
                            self.dual_folds[f, cen].add(fi)
                            if rough:
                                self.appr[f, cen].add(len(self.per_fold[f, cen]))
                    if row is None:
                        Qtr = _tsk_design(Mtr, Ztr, C)
                        Qva = _tsk_design(Mva, Zva, C)
                        G = Qtr.T @ Qtr
                        c = Qtr.T @ self.y[tr]
                        if l0 is None:
                            k0 = K + 1
                            pen0 = np.full(k0, alpha)
                            pen0[0] = PEN0
                            th0 = _ridge_solve(G[:k0, :k0], c[:k0], pen0)
                            f0 = Qva[:, :k0] @ th0
                            l0 = _loss(self.model.cfg, self.y[va], f0)
                        for fast in (True, False) if self.reg_fast else (False,):
                            row, frow, rough = ([l0], [f0], False)
                            for a_i, am in enumerate(ALPHA_MULT):
                                for s_i, lr in enumerate(self.model.cfg.slope_grid):
                                    if not shut[f, cen][a_i * self.n_s + s_i] < bar_r:
                                        row.append(np.inf)
                                        frow.append(None)
                                        continue
                                    pen_s = _tsk_pen(K, dd, alpha * am, lr * len(tr) * self.h0)
                                    th = _ridge_chol(G, c, pen_s) if fast else None
                                    rough = rough or th is not None
                                    if th is None:
                                        th = _ridge_solve(G, c, pen_s)
                                    fv = Qva @ th
                                    row.append(_loss(self.model.cfg, self.y[va], fv))
                                    frow.append(fv)
                            if not (
                                rough
                                and any(
                                    (
                                        r_ != np.inf and (not abs(r_ - l0) > _s4_err(r_, v_))
                                        for r_, v_ in zip(row[1:], frow[1:])
                                    )
                                )
                            ):
                                break
                        if rough:
                            self.appr[f, cen].add(len(self.per_fold[f, cen]))
                    shut[f, cen] += np.array([not r_ < row[0] for r_ in row[1:]])
                    self.per_fold[f, cen].append(row)
                    self.fstore[f, cen].append(frow)
                self.fidx.append(fi)
            self.per_err = {key: [] for key in keys}
            self.s_los = {}
            self.nc_ = self.n_s * len(ALPHA_MULT)
            if self.reg_fast:
                for key in keys:
                    self.per_err[key] = [
                        [
                            _s4_err(r_, self.fstore[key][j_][j])
                            if j_ in self.appr[key] and j > 0 and np.isfinite(r_)
                            else 0.0
                            for j, r_ in enumerate(row)
                        ]
                        for j_, row in enumerate(self.per_fold[key])
                    ]
            gone = set()
            if self.bfold:
                ref = None
                for key in keys:
                    lost_r = 0.0
                    for j_, fd in enumerate(self.bfold):
                        open_ = (n_rows - lost_b[key]) / n_rows >= SLOPE_WIN
                        s_lo = (
                            int(np.flatnonzero(open_.reshape(-1, self.n_s).any(axis=0))[0])
                            if open_.any()
                            else None
                        )
                        self.s_los[j_, key] = s_lo
                        row, frow, erow = self.fit_form(fd, *key, s_lo, True)
                        if s_lo is not None:
                            if np.any(np.abs(np.array(row[1:]) - row[0]) <= np.array(erow[1:])):
                                row, frow, erow = self.fit_form(fd, *key, s_lo, False)
                            lost_b[key] += np.array([not r_ < row[0] for r_ in row[1:]])
                        self.per_fold[key].append(row)
                        self.fstore[key].append(frow)
                        self.per_err[key].append(erow)
                        if ref is not None:
                            d_ = np.array(row[1:]) - ref[0][j_]
                            lost_r = lost_r + (d_ > np.array(erow[1:]) + ref[1][j_])
                            if np.all((n_rows - lost_r) / n_rows < FORM_WIN):
                                gone.add(key)
                                break
                    if key == keys[0] and keys[0] == (RAW, False):
                        c_b, _ = self.sure_pick(key)
                        if c_b > 0:
                            ref = (
                                np.array(self.per_fold[key])[:, c_b],
                                np.array(self.per_err[key])[:, c_b],
                            )
            self.picks = {}
            for f in keys:
                if not self.per_fold[f] or f in gone:
                    continue
                best_c, tot = self.sure_pick(f)
                if best_c > 0:
                    self.picks[f] = (
                        best_c,
                        np.array(self.per_fold[f]),
                        np.array(self.per_err[f])
                        if self.bfold or self.reg_fast
                        else np.zeros(np.shape(self.per_fold[f])),
                    )
            chosen = self.sure_among(keys, (RAW, False))
            if chosen is not None:
                if self.model.task == "binary" and self.model.weak_ and self.bfold:
                    self.exact(chosen)
                c_f = self.picks[chosen][0]
                a_i, s_i = divmod(c_f - 1, self.n_s)
                slope_ratio = float(self.model.cfg.slope_grid[s_i])
                alpha_mult = float(ALPHA_MULT[a_i])
                slope_form = chosen
                if self.model.task == "binary" and self.model.weak_ and self.fstore.get(chosen):
                    fo = np.concatenate([fr[c_f] for fr in self.fstore[chosen]])
                    self.model.threshold_ = _f1_threshold(np.concatenate(ystore), fo)
        if keep_designs and slope_ratio is not None and (len(fold_M) == len(self.folds)):
            a_i = int(ALPHA_MULT.index(alpha_mult)) if alpha_mult in ALPHA_MULT else 0
            self.n_s = len(self.model.cfg.slope_grid)
            tot1 = self.picks[slope_form][1][:, 1 + a_i * self.n_s : 1 + (a_i + 1) * self.n_s].sum(
                axis=0
            )
            slope_lo = self.model._slope_curve(
                self.X,
                self.y,
                self.folds,
                fold_M,
                slope_form,
                tot1,
                self.alpha_ratio * alpha_mult,
                self.h0,
            )
            i_t = int(np.argmin(tot1))
            if (
                self.dual_folds.get(slope_form)
                and 0 < i_t < self.n_s - 1
                and np.all(np.isfinite(tot1))
                and np.all(np.isfinite(self.model.tots_))
            ):
                lazy = (
                    slope_form,
                    a_i,
                    self.picks[slope_form][1],
                    [1 + a_i * self.n_s + j for j in (i_t - 1, i_t, i_t + 1)],
                )
        fold_M = {}
        return (
            alpha_mult,
            self.appr,
            self.dual_folds,
            self.fidx,
            self.fstore,
            keep_designs,
            lazy,
            self.picks,
            slope_form,
            slope_lo,
            slope_ratio,
            self.tsk_designs,
        )
