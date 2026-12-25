import math

import numpy as np
from scipy.linalg import solve_triangular
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold

from ._config import (
    ALPHA_GRID,
    FOLD_MIN,
    HATS_MAX,
    HOLD_ROWS,
    LEAN_MEM,
    PEN0,
    REPEAT_ROWS,
    WEAK_K,
    WEAK_N,
)
from ._hat import _hat_design
from ._labels import _cond_data, _cond_design, _cond_mu, _rule_matrix
from ._loss import _bias0, _loss, _refit
from ._trackers import _LogitPath


def _lean_setup(cfg, X, Pv, specs, members, vocabs, folds, configs):
    """Lean stage 1 data (None: labels off the ramp basis, or LEAN_MEM passed)."""
    hbs = {}
    nb = 0
    for v in vocabs:
        sp = [specs[int(c)] for c in members[v]]
        hb = _hat_design(X, Pv[v], sp)
        if hb[0].shape[1] > HATS_MAX * len(sp):
            return None
        hbs[v] = hb
        nb += hb[0].shape[1]
    n = X.shape[0]
    ntr = max((len(tr) for tr, _ in folds))
    nva = max((len(va) for _, va in folds))
    nf, k1, nc = (len(folds), cfg.max_rules + 1, len(configs))
    est = (
        nc * nf * k1 * (16.0 * ntr + 8.0 * nva)
        + 12.0 * nf * ntr * nb
        + 8.0 * n * sum(Pv[v].shape[1] for v in vocabs)
        + 8.0 * nc * nf * len(ALPHA_GRID) * (k1 * k1 + 3 * ntr)
    )
    if est > LEAN_MEM:
        return None
    out = {}
    for v in vocabs:
        PT = np.ascontiguousarray(Pv[v].T)
        Pv[v] = PT.T
        out[v] = (PT, hbs[v])
    return out


def _path_losses(cfg, Rtr, ytr, Rva, yva, scale, kmax=None):
    """Validation loss for every prefix size K (1..kmax) and ridge value."""
    if kmax is None:
        kmax = cfg.max_rules
    out = np.zeros((kmax, len(ALPHA_GRID)))
    K = Rtr.shape[1]
    b0 = _bias0(cfg, ytr)
    if K == 0:
        out[:] = _loss(cfg, yva, np.full(len(yva), b0))
        return out
    if cfg.task == "binary":
        lp = _LogitPath(ytr, yva, [ar * scale for ar in ALPHA_GRID], K)
        for k in range(K):
            out[k] = lp.add(Rtr[:, k], Rva[:, k])
        out[K:] = out[K - 1]
        out[WEAK_K:, :WEAK_N] = np.inf
        return out
    Qtr = np.column_stack([np.ones(len(ytr)), Rtr])
    Qva = np.column_stack([np.ones(len(yva)), Rva])
    A_full = Qtr.T @ Qtr
    c_full = Qtr.T @ ytr
    Qp = np.hstack([Qtr, np.zeros((len(ytr), kmax - K))])
    Qpv = np.hstack([Qva, np.zeros((len(yva), kmax - K))])
    Ap = Qp.T @ Qp
    cp = Qp.T @ ytr
    done = True
    for ai, ar in enumerate(ALPHA_GRID):
        pen = np.full(kmax + 1, ar * scale)
        pen[0] = PEN0
        try:
            Lc = np.linalg.cholesky(Ap + np.diag(pen))
        except np.linalg.LinAlgError:
            done = False
            break
        z = solve_triangular(Lc, cp, lower=True, check_finite=False)
        W = solve_triangular(Lc, Qpv.T, lower=True, check_finite=False).T
        F = np.cumsum(W * z[None, :], axis=1)
        out[:K, ai] = np.sum((yva[:, None] - F[:, 1 : K + 1]) ** 2, axis=0)
        out[K:, ai] = out[K - 1, ai]
    if done and np.all(np.isfinite(out)):
        return out
    for ai, ar in enumerate(ALPHA_GRID):
        alpha = ar * scale
        theta = np.array([b0])
        for k in range(1, K + 1):
            pen = np.full(k + 1, alpha)
            pen[0] = PEN0
            theta = np.linalg.solve(A_full[: k + 1, : k + 1] + np.diag(pen), c_full[: k + 1])
            out[k - 1, ai] = _loss(cfg, yva, Qva[:, : k + 1] @ theta)
        out[K:, ai] = out[K - 1, ai]
    return out


def _heldout_loss(cfg, P, rules, tr, va, y, alpha):
    """Validation loss of a fixed rule set re-fitted on the training rows."""
    R = _rule_matrix(P, rules)
    Qtr = np.column_stack([np.ones(len(tr)), R[tr]])
    Qva = np.column_stack([np.ones(len(va)), R[va]])
    pen = np.full(Qtr.shape[1], alpha)
    pen[0] = PEN0
    theta0 = np.zeros(Qtr.shape[1])
    theta0[0] = _bias0(cfg, y[tr])
    theta = _refit(cfg, Qtr, y[tr], pen, theta0)
    return _loss(cfg, y[va], Qva @ theta)


def _group_folds(cfg, y, groups):
    """_folds that never splits a group: at most cv_folds folds, one per group at least."""
    n = len(y)
    out = []
    k = min(cfg.cv_folds, len(np.unique(groups)))
    reps = cfg.cv_repeats if n < REPEAT_ROWS else 1
    for r in range(reps):
        rs = (cfg.seed * 7919 + 13 * r + 1) % 2147483647
        cls = StratifiedGroupKFold if cfg.task == "binary" else GroupKFold
        out.extend(
            cls(n_splits=k, shuffle=True, random_state=rs).split(
                np.zeros(n), y.astype(int) if cfg.task == "binary" else y, groups
            )
        )
    if cfg.task == "binary":
        out = [(tr, va) for tr, va in out if y[tr].min() < y[tr].max() and va.size]
        if len(out) < 2:
            raise ValueError("groups cannot be used: each class needs rows in at least two groups.")
    if reps == 1:
        out = out[: max(FOLD_MIN, math.ceil(HOLD_ROWS * cfg.cv_folds / n))]
    return out


def _folds(cfg, y, groups=None):
    n = len(y)
    if groups is not None:
        return _group_folds(cfg, y, groups)
    out = []
    reps = cfg.cv_repeats if n < REPEAT_ROWS else 1
    for r in range(reps):
        rs = (cfg.seed * 7919 + 13 * r + 1) % 2147483647
        if cfg.task == "binary":
            yi = y.astype(int)
            counts = np.bincount(yi, minlength=2)
            if counts.min() >= cfg.cv_folds:
                splitter = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=rs)
                out.extend(splitter.split(np.zeros(n), yi))
                continue
        splitter = KFold(n_splits=cfg.cv_folds, shuffle=True, random_state=rs)
        out.extend(splitter.split(np.zeros(n)))
    if reps == 1:
        out = out[: max(FOLD_MIN, math.ceil(HOLD_ROWS * cfg.cv_folds / n))]
    return out


def _oof_paths(cfg, P, paths, ci, k, alpha_ratio, folds, y, h0):
    """Pooled held-out logits of the first k rules of every fold path."""
    ys, fs = ([], [])
    for fi, (tr, va) in enumerate(folds):
        rules = list(paths[fi][ci][:k])
        alpha = alpha_ratio * len(tr) * h0
        if rules:
            R = _rule_matrix(P, rules)
            Qtr = np.column_stack([np.ones(len(tr)), R[tr]])
            Qva = np.column_stack([np.ones(len(va)), R[va]])
        else:
            Qtr = np.ones((len(tr), 1))
            Qva = np.ones((len(va), 1))
        pen = np.full(Qtr.shape[1], alpha)
        pen[0] = PEN0
        theta0 = np.zeros(Qtr.shape[1])
        theta0[0] = _bias0(cfg, y[tr])
        theta = _refit(cfg, Qtr, y[tr], pen, theta0)
        ys.append(y[va])
        fs.append(Qva @ theta)
    return (np.concatenate(ys), np.concatenate(fs))


def _oof_pipeline(cfg, X, P, fold_rules, fold_ab, refine_iter, checks, folds, y, alpha_ratio, h0):
    """Pooled held-out logits of the fold pipelines (rules, swaps, refinement)."""
    ci_ref = checks.index(refine_iter) if refine_iter in checks else 0
    ys, fs = ([], [])
    for fi, (tr, va) in enumerate(folds):
        rules_f = fold_rules[fi]
        alpha = alpha_ratio * len(tr) * h0
        if rules_f and refine_iter > 0 and (fold_ab[fi] is not None):
            lay, ab = fold_ab[fi]
            a, b = ab[ci_ref]
            Xc, obs = _cond_data(X[tr], lay["var"])
            mu, fill = _cond_mu(Xc, obs, lay["kind"], a, b)
            Qtr, _ = _cond_design(mu, lay["slot"])
            Xv, ov = _cond_data(X[va], lay["var"])
            mv, _ = _cond_mu(Xv, ov, lay["kind"], a, b, fill=fill)
            Qva, _ = _cond_design(mv, lay["slot"])
        elif rules_f:
            R = _rule_matrix(P, rules_f)
            Qtr = np.column_stack([np.ones(len(tr)), R[tr]])
            Qva = np.column_stack([np.ones(len(va)), R[va]])
        else:
            Qtr = np.ones((len(tr), 1))
            Qva = np.ones((len(va), 1))
        pen = np.full(Qtr.shape[1], alpha)
        pen[0] = PEN0
        theta0 = np.zeros(Qtr.shape[1])
        theta0[0] = _bias0(cfg, y[tr])
        theta = _refit(cfg, Qtr, y[tr], pen, theta0)
        ys.append(y[va])
        fs.append(Qva @ theta)
    return (np.concatenate(ys), np.concatenate(fs))
