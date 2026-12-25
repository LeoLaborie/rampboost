import math

import numpy as np
from scipy.optimize import nnls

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
    BIG_REG_ROWS,
    BIG_ROWS,
    COMPACT_TOL,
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
    LOG_CLIP,
    LOG_TOL,
    LOG_WIN,
    MISSING,
    NUMERICAL_ERRORS,
    PEN0,
    PRESS_STEP,
    RAW,
    REFINE_TOL,
    REFINE_WIN,
    _counted,
)
from ._greedy import _depths, _grow
from ._grow import (
    _grow_steps,
    _swap,
)
from ._hat import _big_hb, _hat_design
from ._kernel import _gp_fit, _gp_stats, _gp_values
from ._labels import (
    _cond_data,
    _cond_design,
    _cond_mu,
    _context,
    _Ctx,
    _label_values,
    _layout,
    _rule_matrix,
)
from ._linalg import _gemm_tile, _ridge_solve
from ._loss import _bias0, _f1_threshold, _refit
from ._paths import _extend
from ._race import _cross_validate
from ._refine import _refine_path, _refined_loss
from ._rulebase import _compact, _compact_values
from ._slopes import _SlopeSelector
from ._training import _Choices, _Training
from ._validation import _folds, _heldout_loss, _oof_pipeline


class _RuleBooster:
    def __init__(self, cfg):
        self.cfg = cfg
        self.task = cfg.task
        self.seed = cfg.seed
        self.slopes_ = None
        self.form_ = RAW
        self.centred_ = False
        self.zstats_ = None
        self.rstats_ = None
        self.threshold_ = 0.0
        self.weak_ = False
        self.c_labels_ = None
        self.log_target_ = False
        self.log_model_ = None
        self.log_mode_ = "log"
        self.add_weight_ = 0.0
        self.oof_ = None
        self.cfg_ = None
        self.extended_ = False
        self.loo_allowed = True
        self.gp_ = None
        self.gp_w_ = (1.0, 0.0)
        self.coof_ = None
        self.big_reg_ = False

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
        return self._slope_lo(tots, tot1, folds, n)

    def _slope_lo(self, tots, tot1, folds, n):
        n_fold = float(np.mean([len(tr) for tr, _ in folds]))
        if not (np.all(np.isfinite(tots)) and np.all(np.isfinite(tot1))):
            return n_fold / n
        xs = np.log(np.array(self.cfg.slope_grid, dtype=np.float64))
        l1 = _curve_opt(xs, tot1)
        ls = _curve_opt(xs, tots)
        return float(min(max(math.exp(l1 - ls), EXTRAP_MIN), n_fold / n))

    def fit(self, X, y, groups=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        _gemm_tile.cache_clear()  # it depends on the number of threads of this fit
        folds = _folds(self.cfg, y, groups)
        self._fit_rules(X, y, folds)
        if self.cfg.gp_on and self.task == "regression" and (self.coof_ is not None):
            self._fit_kernel(X, y, folds)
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

        def learn(prior):
            number = GP_PRIOR.index(prior) + 1
            self.cfg.monitor.step(f"prototype rules: setting {number} of {len(GP_PRIOR)}")
            return _gp_fit(X, y, st, m_max, None, GP_ITER, self.seed, prior, self.cfg.monitor)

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
                cands[p] = learn(p)
                r = None if cands[p] is None else held(cands[p], p, 0, math.inf)
                if r is not None:
                    rank.append((r[0], GP_PRIOR.index(p), p, r[1]))
            if rank:
                top = min(rank, key=lambda q: q[:2])
                best = (top[0], cands[top[2]], top[3])
                order = []
        for prior in order:
            if prior not in cands:
                cands[prior] = learn(prior)
            cand = cands[prior]
            if cand is None:
                continue
            cut = GP_TRIM * sse_c if best is None else min(best[0], GP_TRIM * sse_c)
            r = held(cand, prior, GP_FOLD_ITER, cut)
            if r is None:
                continue
            if best is None or r[0] < best[0]:
                best = (r[0], cand, r[1])
        if best is None:
            return
        sse_g, mem, G = best
        n_p = int(len(mem["U"]))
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
        self.gp_ = mem
        self.gp_w_ = (wc, wg)
        if wc > 0.0:
            self.n_rules_ = int(self.n_rules_ + n_p)
        else:
            self.n_rules_ = n_p

    def _fit_rules(self, X, y, folds):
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
        self.cfg.monitor.step("trying a model of the logarithm of the target")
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
                and (best is None or tot < best[2])
            ):
                best = (mode, wts, tot)
        if best is None:
            return self
        mode, (wa, wb), _ = best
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
        else:
            self.n_rules_ = int(alt.n_rules_)
        return self

    def _fit_core(self, X, y, folds, cfg=None):
        n = len(y)
        self.big_reg_ = self.task == "regression" and n > BIG_REG_ROWS
        training = _Training(self.cfg, X, y, folds, self.big_reg_)
        specs, vocabs, h0 = training.conditions, training.vocabularies, training.row_curvature
        # The mean of a constant target is rounded: the residuals are noise, not exact zeros.
        constant = self.task == "regression" and bool(np.all(y == y[0]))
        if constant or not vocabs:
            self.specs_ = [(0, HIGH, 0.0, 1.0, 0.5)]
            self.rules_ = [(0,)]
            self.bias_ = float(y[0]) if constant else _bias0(self.cfg, y)
            self.weights_ = np.zeros(1)
            self.n_rules_ = 1
            return self
        configs = [(v, dpt) for v in vocabs for dpt in self.cfg.depths]
        if cfg is not None and tuple(cfg) in configs:
            configs = [tuple(cfg)]
        self.cfg.monitor.step(
            f"cross-validating rule paths: {n} rows, {_counted(len(specs), 'candidate condition')}, "
            f"{_counted(len(configs), 'setting')}, {len(folds)} folds"
        )
        paths, (setting, last, ratio, self.weak_) = _cross_validate(training, configs)
        vocab, depth = self.cfg_ = configs[setting]
        choices = _Choices(
            vocabulary=vocab,
            depth=depth,
            size=last + 1,
            ratio=ALPHA_GRID[ratio],
            fold_rules=[rules[setting][: last + 1] for rules in paths.rules],
            late_depth=depth,
            final_size=last + 1,
        )
        self.cfg.monitor.step(
            f"chosen: {_counted(choices.size, 'rule')}, at most {_counted(depth, 'condition')} each"
        )
        _extend(training, paths, choices, setting, ratio, self.loo_allowed)
        self.extended_ = extended = choices.extended
        alpha_ratio, depth_s = choices.ratio, choices.late_depth
        k_star, k_final = choices.size, choices.final_size
        P, cols = training.memberships[vocab], training.numbers[vocab]
        var_of = training.columns[vocab]

        def spec_of(l):
            return specs[int(cols[l])]

        self.cfg.monitor.step("trying rule swaps")
        fold_rules, use_swaps = self._try_swaps(
            P, X, alpha_ratio, cols, depth_s, folds, h0, choices.fold_rules, specs, var_of, y
        )
        self.cfg.monitor.step("moving the ends of the ramps")
        checks, fold_ab, refine_iter = self._choose_refinement(
            X, alpha_ratio, fold_rules, folds, h0, spec_of, y
        )
        self._decision_threshold(
            P, X, alpha_ratio, checks, fold_ab, fold_rules, folds, h0, refine_iter, y
        )
        (
            alpha_mult,
            appr,
            dual_folds,
            fidx,
            fstore,
            keep_designs,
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
        Q, alpha_c, alpha_f, scale, scale_c = self._final_rules(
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
            keep_designs,
            n,
            scale,
            scale_c,
            slope_form,
            slope_lo,
            slope_ratio,
            y,
        )
        self._store(X, alpha_ratio, slope_ratio, theta)
        return self

    def _try_swaps(self, P, X, alpha_ratio, cols, depth_s, folds, h0, fold_base, specs, var_of, y):
        """Rule exchanges, kept if they lower the held-out loss."""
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
            rules = _grow(
                self.cfg,
                ctx,
                y,
                _depths(depth, self.cfg.max_rules, depth_s, k_final),
                ALPHA_GEN * scale,
                leave_one_out=self.loo_allowed,
                many_rows=self.big_reg_,
            )
        elif hb_f is not None:
            rules = list(_grow_steps(self.cfg, ctx, y, depth, k_star, ALPHA_GEN * scale, hb_f))
        else:
            rules = _grow(
                self.cfg, ctx, y, [depth] * k_star, ALPHA_GEN * scale, many_rows=self.big_reg_
            )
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
        if Q is None:
            R = _rule_matrix(P, rules)
            Q = np.column_stack([np.ones(n), R])
            used = sorted({l for r in rules for l in r})
            remap = {l: i for i, l in enumerate(used)}
            self.specs_ = [specs[int(cols[l])] for l in used]
            self.rules_ = [tuple(remap[l] for l in r) for r in rules]
        return (Q, alpha_c, alpha_f, scale, scale_c)

    def _final_conclusions(
        self,
        Q,
        X,
        alpha_c,
        alpha_f,
        alpha_mult,
        keep_designs,
        n,
        scale,
        scale_c,
        slope_form,
        slope_lo,
        slope_ratio,
        y,
    ):
        """Conclusions on all rows."""
        theta = None
        K = Q.shape[1] - 1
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
                    hi = fac = scale_c / scale
                    if slope_lo < hi * (1.0 - 1e-09):
                        A0 = Mf @ Mf.T / (alpha_c * alpha_mult)
                        Sg = _slope_gram(Mf, Zf, Mf, Zf, C)
                        m_ = int(math.ceil(math.log(hi / slope_lo) / math.log(PRESS_STEP))) + 1
                        best_p = np.inf
                        for fq in np.exp(np.linspace(math.log(hi), math.log(slope_lo), m_)):
                            pr = _press(A0 + Sg / (slope_ratio * float(fq) * scale), y)
                            if np.isfinite(pr) and pr < best_p:
                                best_p, fac = (pr, float(fq))
                    lam_f = slope_ratio * fac * scale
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

    def _store(self, X, alpha_ratio, slope_ratio, theta):
        """Fitted attributes, exact merge of the rules."""
        self.bias_ = float(theta[0])
        self.weights_ = np.array(theta[1:], dtype=np.float64)
        self.slope_ratio_ = slope_ratio if self.slopes_ is not None else None
        self.n_rules_ = int(len(self.rules_))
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
        self.alpha_ratio_ = float(alpha_ratio)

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
