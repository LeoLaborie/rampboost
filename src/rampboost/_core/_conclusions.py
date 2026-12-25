import math

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.lapack import dpotrf, dpotrs, spotrf, spotrs
from scipy.special import ndtri

from ._config import (
    ALPHA_MULT,
    BOTH,
    DUAL_REFINE,
    KLR_FLOOR,
    KLR_ITER,
    KLR_SLOW,
    KLR_TOL,
    MAX_NEWTON,
    PEN0,
    PRIMAL_RATIO,
    RANK,
    RAW,
    S4_SAFE,
    S4_SLOW,
)
from ._linalg import _ridge_solve
from ._loss import _logloss_sum, _loss, _sig, _sigmoid


def _z_stats(X):
    """Centre, scale and clip range (in standard units) of every variable."""
    d = X.shape[1]
    m = np.zeros(d)
    s = np.ones(d)
    lo = np.zeros(d)
    hi = np.zeros(d)
    for j in range(d):
        x = X[:, j]
        xo = x[~np.isnan(x)]
        if xo.size >= 2:
            mj = float(xo.mean())
            sj = float(xo.std())
            if sj > 1e-12:
                m[j], s[j] = (mj, sj)
                lo[j] = (float(xo.min()) - mj) / sj
                hi[j] = (float(xo.max()) - mj) / sj
    return (m, s, lo, hi)


def _z_values(X, stats):
    """Standardised variables clipped to the training range; missing -> 0 (mean)."""
    m, s, lo, hi = stats
    Z = np.clip((X - m) / s, lo, hi)
    Z[np.isnan(Z)] = 0.0
    return Z


def _rank_stats(X):
    """Per variable: sorted distinct training values and their rank-Gauss scores."""
    out = []
    for j in range(X.shape[1]):
        x = X[:, j]
        xo = x[~np.isnan(x)]
        if xo.size < 2:
            out.append(None)
            continue
        u, inv, cnt = np.unique(xo, return_inverse=True, return_counts=True)
        if u.size < 2:
            out.append(None)
            continue
        cum = np.cumsum(cnt)
        sc = ndtri((cum - 0.5 * cnt) / xo.size)
        v = sc[inv]
        mu = float(v.mean())
        sd = float(v.std())
        if not sd > 1e-12:
            out.append(None)
            continue
        out.append((u, (sc - mu) / sd))
    return out


def _rank_values(X, rstats):
    """Rank-Gauss scores, interpolated between training values, clamped outside their
    range; missing -> 0 (mean)."""
    Z = np.zeros(X.shape)
    for j, st in enumerate(rstats):
        if st is None:
            continue
        u, sc = st
        x = X[:, j]
        ok = ~np.isnan(x)
        Z[ok, j] = np.interp(x[ok], u, sc)
    return Z


def _slope_inputs(X, form, zs, rs):
    if form == RAW:
        return _z_values(X, zs)
    if form == RANK:
        return _rank_values(X, rs)
    return np.hstack([_z_values(X, zs), _rank_values(X, rs)])


def _centres(M, Z):
    """Membership-weighted mean of every slope input within every rule (K x d)."""
    s = M.sum(axis=0)
    return M.T @ Z / np.maximum(s, 1e-12)[:, None]


def _tsk_design(M, Z, C=None):
    """[1, memberships, membership_k * (z_j - c_kj) for every rule k and input j]."""
    n, K = M.shape
    if C is None:
        S = (M[:, :, None] * Z[:, None, :]).reshape(n, K * Z.shape[1])
    else:
        S = (M[:, :, None] * (Z[:, None, :] - C[None, :, :])).reshape(n, K * Z.shape[1])
    return np.column_stack([np.ones(n), M, S])


def _tsk_pen(K, d, alpha, lam):
    pen = np.empty(1 + K + K * d)
    pen[0] = PEN0
    pen[1 : 1 + K] = alpha
    pen[1 + K :] = lam
    return pen


def _slope_gram(Ma, Za, Mb, Zb, C=None):
    """Inner products S_a S_b' of the TSK-1 slope blocks of two row sets, without
    forming them: sum_k m_ak m_bk (z_a - c_k)'(z_b - c_k)."""
    G = Ma @ Mb.T * (Za @ Zb.T)
    if C is None:
        return G
    Aa = Za @ C.T
    Ab = Zb @ C.T
    cc = np.sum(C * C, axis=1)
    return G - Ma * Aa @ Mb.T - Ma @ (Mb * Ab).T + Ma * cc[None, :] @ Mb.T


def _klr(Kt, y, a0=None):
    """Ridge logistic fit in kernel form (Kt = Q diag(pen)^-1 Q', f = Kt a): chord steps
    a <- a - (I + W Kt)^-1 (a + p - y), W refreshed (Newton, R&W 2006 alg. 3.1) when the
    decrement falls by less than KLR_SLOW."""
    n = y.size
    a = np.zeros(n) if a0 is None else np.array(a0, dtype=np.float64)
    f = Kt @ a
    obj = _logloss_sum(y, f) + 0.5 * float(a @ f)
    fac, sw, last = (None, None, None)
    fresh = False
    for _ in range(KLR_ITER):
        p = _sig(f)
        r = a + p - y
        if fac is None:
            sw = np.sqrt(np.maximum(p * (1.0 - p), 1e-12))
            B = sw[:, None] * Kt * sw[None, :]
            B[np.diag_indices_from(B)] += 1.0
            fac, info = dpotrf(B, lower=1, clean=0, overwrite_a=1)
            if info != 0:
                B = sw[:, None] * Kt * sw[None, :]
                B[np.diag_indices_from(B)] += 1.0 + 1e-08 * float(np.sum(sw * sw * np.diag(Kt)) + n)
                fac, info = dpotrf(B, lower=1, clean=0, overwrite_a=1)
                if info != 0:
                    break
            fresh, last = (True, None)
        Kr = Kt @ r
        step = r - sw * dpotrs(fac, sw * Kr, lower=1)[0]
        dec = float(Kr @ step)
        if not dec > KLR_TOL * (1.0 + abs(obj)):
            break
        if last is not None and dec > KLR_SLOW * last:
            fac = None
            continue
        if not fresh and dec <= KLR_FLOOR * (1.0 + abs(obj)):
            a = a - step
            f = Kt @ a
            obj = _logloss_sum(y, f) + 0.5 * float(a @ f)
            last = dec
            continue
        t = 1.0
        accepted = False
        while t >= 1e-06:
            cand = a - t * step
            fc = Kt @ cand
            oc = _logloss_sum(y, fc) + 0.5 * float(cand @ fc)
            if oc <= obj:
                accepted = True
                break
            if not fresh:
                break
            t *= 0.5
        if not accepted:
            if fresh:
                break
            fac = None
            continue
        a, f, obj = (cand, fc, oc)
        last, fresh = (dec, False)
    return a


def _primal(n, p):
    """True when the primal form (p coefficients) is cheaper than the kernel form."""
    return p <= PRIMAL_RATIO * n


def _plr(Q, y, pen, th0=None):
    """_klr in primal form (theta), the factor being that of Q'WQ + diag(pen)."""
    th = np.zeros(Q.shape[1]) if th0 is None else np.array(th0, dtype=np.float64)
    f = Q @ th
    obj = _logloss_sum(y, f) + 0.5 * float(np.dot(pen, th * th))
    fac, last = (None, None)
    fresh = False
    for _ in range(KLR_ITER):
        p = _sig(f)
        g = Q.T @ (p - y) + pen * th
        if fac is None:
            Qw = Q * np.sqrt(np.maximum(p * (1.0 - p), 1e-12))[:, None]
            H = Qw.T @ Qw
            H[np.diag_indices_from(H)] += pen
            fac, info = dpotrf(H, lower=1, clean=0, overwrite_a=0)
            if info != 0:
                H[np.diag_indices_from(H)] += 1e-08 * (float(np.trace(H)) + 1.0)
                fac, info = dpotrf(H, lower=1, clean=0, overwrite_a=0)
                if info != 0:
                    break
            fresh, last = (True, None)
        step = dpotrs(fac, g, lower=1)[0]
        dec = float(g @ step)
        if not dec > KLR_TOL * (1.0 + abs(obj)):
            break
        if last is not None and dec > KLR_SLOW * last:
            fac = None
            continue
        if not fresh and dec <= KLR_FLOOR * (1.0 + abs(obj)):
            th = th - step
            f = Q @ th
            obj = _logloss_sum(y, f) + 0.5 * float(np.dot(pen, th * th))
            last = dec
            continue
        t = 1.0
        accepted = False
        while t >= 1e-06:
            cand = th - t * step
            fc = Q @ cand
            oc = _logloss_sum(y, fc) + 0.5 * float(np.dot(pen, cand * cand))
            if oc <= obj:
                accepted = True
                break
            if not fresh:
                break
            t *= 0.5
        if not accepted:
            if fresh:
                break
            fac = None
            continue
        th, f, obj = (cand, fc, oc)
        last, fresh = (dec, False)
    return th


def _gram32(Q, sw, pen):
    Qw = np.empty(Q.shape, dtype=np.float32)
    np.multiply(Q, sw[:, None], out=Qw, casting="same_kind")
    Gw = (Qw.T @ Qw).astype(np.float64)
    del Qw
    fac, info = dpotrf(Gw + np.diag(pen), lower=1, clean=0, overwrite_a=1)
    if info == 0:
        return (Gw, fac)
    Qw = Q * sw[:, None]
    Gw = Qw.T @ Qw
    fac, info = dpotrf(Gw + np.diag(pen), lower=1, clean=0, overwrite_a=1)
    return (Gw, fac) if info == 0 else (None, None)


def _plr_b(Q, y, pen, th0, Gw, Qv, yv, tol=KLR_TOL, slow=S4_SLOW):
    """_plr, first factor from the last fit's Gram Gw, refreshed past S4_SLOW: fit,
    held-out logits, their loss error bound, Gram."""
    th = np.zeros(Q.shape[1]) if th0 is None else np.array(th0, dtype=np.float64)
    f = Q @ th
    obj = _logloss_sum(y, f) + 0.5 * float(np.dot(pen, th * th))
    fac, last, fresh, dec, rho = (None, None, False, np.inf, 0.0)
    if Gw is not None:
        fac, info = dpotrf(Gw + np.diag(pen), lower=1, clean=0, overwrite_a=1)
        if info != 0:
            fac = None
    for _ in range(4 * KLR_ITER):
        p = _sig(f)
        g = Q.T @ (p - y) + pen * th
        if fac is None:
            Gw, fac = _gram32(Q, np.sqrt(np.maximum(p * (1.0 - p), 1e-12)), pen)
            if fac is None:
                return (th, None, np.inf, None)
            fresh, last, rho = (True, None, 0.0)
        step = dpotrs(fac, g, lower=1)[0]
        dec = float(g @ step)
        if last is not None:
            rho = max(rho, dec / last)
        if not dec > tol * (1.0 + abs(obj)):
            break
        if last is not None and dec > slow * last:
            fac = None
            continue
        t = 1.0
        accepted = False
        while t >= 1e-06:
            cand = th - t * step
            fc = Q @ cand
            oc = _logloss_sum(y, fc) + 0.5 * float(np.dot(pen, cand * cand))
            if oc <= obj:
                accepted = True
                break
            if not fresh:
                break
            t *= 0.5
        if not accepted:
            if fresh:
                break
            fac = None
            continue
        th, f, obj = (cand, fc, oc)
        last, fresh = (dec, False)
    else:
        dec = np.inf
    fv = Qv @ th
    if fac is None or not dec < np.inf or (not rho < S4_SLOW + 1e-09):
        return (th, fv, np.inf, Gw)
    gv = Qv.T @ (_sig(fv) - yv)
    gh = float(gv @ dpotrs(fac, gv, lower=1)[0])
    tail = math.sqrt(max(dec, 0.0)) / (1.0 - math.sqrt(rho))
    err = S4_SAFE * math.sqrt(max(gh, 0.0)) * (
        tail + 4.0 * math.sqrt(tol * (1.0 + abs(obj)))
    ) + 1e-12 * abs(_logloss_sum(yv, fv))
    return (th, fv, err if np.isfinite(err) else np.inf, Gw)


def _klr_exact(Kt, y):
    """Newton for the same minimiser (R&W alg. 3.1, step halving), for the final model."""
    n = y.size
    a = np.zeros(n)
    f = Kt @ a
    obj = _logloss_sum(y, f) + 0.5 * float(a @ f)
    eye = np.eye(n)
    for _ in range(MAX_NEWTON):
        p = _sigmoid(f)
        w = np.maximum(p * (1.0 - p), 1e-12)
        sw = np.sqrt(w)
        B = eye + sw[:, None] * Kt * sw[None, :]
        try:
            Lc = np.linalg.cholesky(B)
        except np.linalg.LinAlgError:
            Lc = np.linalg.cholesky(B + eye * (1e-08 * float(np.trace(B))))
        bvec = w * f + (y - p)
        u = np.linalg.solve(Lc.T, np.linalg.solve(Lc, sw * (Kt @ bvec)))
        a_new = bvec - sw * u
        t = 1.0
        accepted = False
        while t >= 1e-06:
            cand = a + t * (a_new - a)
            fc = Kt @ cand
            oc = _logloss_sum(y, fc) + 0.5 * float(cand @ fc)
            if oc <= obj:
                accepted = True
                break
            t *= 0.5
        if not accepted:
            break
        dec = obj - oc
        a, f, obj = (cand, fc, oc)
        if dec <= 1e-10 * (1.0 + abs(obj)):
            break
    return a


def _dual_ridge(Kt, y, Kv):
    """Kernel-form ridge with a free intercept (Kt = Q diag(pen)^-1 Q' without it):
    predicts Kv a + b, where (Kt + I) a + b = y and sum(a) = 0."""
    n = y.size
    A = Kt + np.eye(n)
    try:
        fac = cho_factor(A, lower=True)
    except np.linalg.LinAlgError:
        fac = cho_factor(A + np.eye(n) * (1e-08 * float(np.trace(A)) / n + 1e-10), lower=True)
    sol = cho_solve(fac, np.column_stack([y, np.ones(n)]))
    b = float(sol[:, 0].sum()) / max(float(sol[:, 1].sum()), 1e-300)
    a = sol[:, 0] - b * sol[:, 1]
    return Kv @ a + b


def _dual_ridge_pen(Kt, y, Kv, pen0):
    """_dual_ridge, intercept penalised by pen0 (Sherman-Morrison on 1 1' / pen0), as
    the primal ridge. Kt is overwritten; None if not positive definite."""
    n = y.size
    Kt[np.diag_indices_from(Kt)] += 1.0
    fac, info = dpotrf(Kt, lower=1, clean=0, overwrite_a=1)
    if info != 0:
        return None
    sol = dpotrs(fac, np.column_stack([y, np.ones(n)]), lower=1)[0]
    b0 = float(sol[:, 0].sum()) / (pen0 + float(sol[:, 1].sum()))
    return Kv @ (sol[:, 0] - b0 * sol[:, 1]) + b0


def _dual_fast(Kt, y, Kv, pen0):
    n = y.size
    Kt[np.diag_indices_from(Kt)] += 1.0
    fac, info = spotrf(Kt.astype(np.float32), lower=1, clean=0, overwrite_a=1)
    if info != 0:
        return None
    B = np.column_stack([y, np.ones(n)])
    X = spotrs(fac, B.astype(np.float32), lower=1)[0].astype(np.float64)
    for _ in range(DUAL_REFINE):
        D = spotrs(fac, (B - Kt @ X).astype(np.float32), lower=1)[0].astype(np.float64)
        X += D
        if np.all(np.max(np.abs(D), axis=0) <= 1e-10 * np.max(np.abs(X), axis=0)):
            b0 = float(X[:, 0].sum()) / (pen0 + float(X[:, 1].sum()))
            return Kv @ (X[:, 0] - b0 * X[:, 1]) + b0
    return None


def _slope_gram_mm(MM, Ma, Za, Mb, Zb, C=None):
    """_slope_gram with the membership Gram Ma Mb' given."""
    G = MM * (Za @ Zb.T)
    if C is None:
        return G
    Aa = Za @ C.T
    Ab = Zb @ C.T
    cc = np.sum(C * C, axis=1)
    return G - Ma * Aa @ Mb.T - Ma @ (Mb * Ab).T + Ma * cc[None, :] @ Mb.T


def _curve_opt(xs, tot):
    """Abscissa of the minimum of a curve known on a grid: the vertex of the parabola
    through the grid minimum and its two neighbours (an edge minimum stays there)."""
    i = int(np.argmin(tot))
    if i == 0 or i == len(tot) - 1:
        return float(xs[i])
    x0, x1, x2 = (float(xs[i - 1]), float(xs[i]), float(xs[i + 1]))
    d1 = (float(tot[i]) - float(tot[i - 1])) / (x1 - x0)
    d2 = (float(tot[i + 1]) - float(tot[i])) / (x2 - x1)
    curv = (d2 - d1) / (x2 - x0)
    if not curv > 0.0:
        return x1
    return float(min(max(0.5 * (x0 + x1) - d1 / (2.0 * curv), x0), x2))


def _press(Kt, y):
    """Leave-one-out squared error of the kernel-form ridge fit with a free intercept:
    G = (Kt + I)^-1, g = G 1, residuals a = G y - b g, b = g'y / 1'g, divided by
    G_ii - g_i^2 / 1'g."""
    n = y.size
    G = np.linalg.inv(Kt + np.eye(n))
    g = G.sum(axis=1)
    den = float(g.sum())
    a = G @ y - float(g @ y) / den * g
    p = np.diag(G) - g * g / den
    return float(np.mean((a / np.maximum(p, 1e-09)) ** 2))


def _dual_ridge_coef(M, Z, C, y, al, lam, pen0):
    """Coefficients of the primal ridge on _tsk_design(M, Z, C) with penalties _tsk_pen,
    from the n x n kernel system (Woodbury); None if not positive definite."""
    n = y.size
    Kt = _slope_gram(M, Z, M, Z, C)
    Kt /= lam
    Kt += (M @ M.T) / al
    Kt[np.diag_indices_from(Kt)] += 1.0
    fac, info = dpotrf(Kt, lower=1, clean=0, overwrite_a=1)
    if info != 0:
        return None
    sol = dpotrs(fac, np.column_stack([y, np.ones(n)]), lower=1)[0]
    b0 = float(sol[:, 0].sum()) / (pen0 + float(sol[:, 1].sum()))
    a = sol[:, 0] - b0 * sol[:, 1]
    Ma = M.T @ a
    sl = (M * a[:, None]).T @ Z
    if C is not None:
        sl -= Ma[:, None] * C
    return np.concatenate([[b0], Ma / al, sl.ravel() / lam])


def _tsk_exact(cfg, X, y, fold, design, form, cols, alpha_ratio, h0):
    """Primal TSK-1 fit of one fold as in stage 4: {col: (loss, predictions)}."""
    tr, va = fold
    Mtr, Mva, zs, rs = design
    f, cen = form
    K = Mtr.shape[1]
    dd_ = X.shape[1] * (2 if f == BOTH else 1)
    if 1 + K + K * dd_ > len(tr):
        res = _dual_exact(cfg, X, y, fold, design, form, cols, alpha_ratio, h0)
        if all(np.all(np.isfinite(v[0])) for v in res.values()):
            return res
    alpha = alpha_ratio * len(tr) * h0
    Ztr = _slope_inputs(X[tr], f, zs, rs)
    Zva = _slope_inputs(X[va], f, zs, rs)
    C = _centres(Mtr, Ztr) if cen else None
    Qtr = _tsk_design(Mtr, Ztr, C)
    Qva = _tsk_design(Mva, Zva, C)
    dd = Ztr.shape[1]
    G = Qtr.T @ Qtr
    c = Qtr.T @ y[tr]
    n_s = len(cfg.slope_grid)
    out = {}
    for col in cols:
        a_i, s_i = divmod(col - 1, n_s)
        th = _ridge_solve(
            G, c, _tsk_pen(K, dd, alpha * ALPHA_MULT[a_i], cfg.slope_grid[s_i] * len(tr) * h0)
        )
        fv = Qva @ th
        out[col] = (_loss(cfg, y[va], fv), fv)
    return out


def _dual_exact(cfg, X, y, fold, design, form, cols, alpha_ratio, h0):
    tr, va = fold
    Mtr, Mva, zs, rs = design
    Ztr = _slope_inputs(X[tr], form[0], zs, rs)
    Zva = _slope_inputs(X[va], form[0], zs, rs)
    C = _centres(Mtr, Ztr) if form[1] else None
    MM = Mtr @ Mtr.T
    MMv = Mva @ Mtr.T
    S = _slope_gram_mm(MM, Mtr, Ztr, Mtr, Ztr, C)
    Sv = _slope_gram_mm(MMv, Mva, Zva, Mtr, Ztr, C)
    alpha = alpha_ratio * len(tr) * h0
    out = {}
    for col in cols:
        a_i, s_i = divmod(col - 1, len(cfg.slope_grid))
        am = ALPHA_MULT[a_i]
        lam = cfg.slope_grid[s_i] * len(tr) * h0
        fv = _dual_ridge_pen(
            MM / (alpha * am) + S / lam, y[tr], MMv / (alpha * am) + Sv / lam, PEN0
        )
        out[col] = (np.inf, fv) if fv is None else (_loss(cfg, y[va], fv), fv)
    return out
