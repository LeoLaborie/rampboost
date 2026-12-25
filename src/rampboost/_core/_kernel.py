import math

import numpy as np
from scipy.linalg import solve_triangular
from scipy.linalg.lapack import dpotri
from scipy.optimize import minimize

from ._config import GP_DROP, GP_FEAT, GP_NMAX, GP_PRIOR_SD, GP_RES, NUMERICAL_ERRORS
from ._linalg import _chol_inv


def _gp_stats(X):
    """Mean, scale and usable columns of the kernel inputs."""
    d = X.shape[1]
    m = np.zeros(d)
    s = np.ones(d)
    ok = np.zeros(d, dtype=bool)
    for j in range(d):
        x = X[:, j]
        xo = x[~np.isnan(x)]
        if xo.size >= 2:
            sj = float(xo.std())
            if sj > 1e-12:
                m[j], s[j], ok[j] = (float(xo.mean()), sj, True)
    return (m, s, ok)


def _gp_inputs(X, st):
    """Standardised usable variables; a missing value takes the mean (0)."""
    m, s, ok = st
    Z = (X[:, ok] - m[ok]) / s[ok]
    Z[np.isnan(Z)] = 0.0
    return np.clip(Z, -1000000.0, 1000000.0)


def _gp_gram(A, B):
    """exp(-|a - b|^2 / 2) for the rows of A and B (scaled inputs)."""
    D = (A * A).sum(axis=1)[:, None] + (B * B).sum(axis=1)[None, :] - 2.0 * (A @ B.T)
    return np.exp(-0.5 * np.maximum(D, 0.0))


def _gp_nlml(theta, Z, t, pm, potri=False):
    """Negative log posterior of theta = (log sf2, log w_1..d, log sn2) and gradient:
    t ~ N(0, sf2 * exp(-sum_j w_j dz_j^2 / 2) + sn2 * I), log w_j ~ N(pm, sd^2)."""
    n, d = Z.shape
    sf2 = math.exp(theta[0])
    w = np.exp(theta[1 : 1 + d])
    sn2 = math.exp(theta[1 + d])
    Zw = Z * np.sqrt(w)
    Kr = sf2 * _gp_gram(Zw, Zw)
    K = Kr.copy()
    K[np.diag_indices(n)] += sn2
    try:
        Lc = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return (1e25, np.zeros_like(theta))
    if potri:
        Ki, info = dpotri(Lc, lower=1)
        if info != 0:
            return (1e25, np.zeros_like(theta))
        Ki = np.tril(Ki)
        Ki += np.tril(Ki, -1).T
    else:
        Ki = _chol_inv(Lc)
    a = Ki @ t
    f = 0.5 * float(t @ a) + float(np.log(np.diag(Lc)).sum())
    A = (Ki - np.outer(a, a)) * Kr
    arow = A.sum(axis=1)
    g = np.empty_like(theta)
    g[0] = 0.5 * float(arow.sum())
    g[1 : 1 + d] = (
        -0.5 * w * ((Z * Z * arow[:, None]).sum(axis=0) - np.einsum("ij,ij->j", Z, A @ Z))
    )
    g[1 + d] = 0.5 * sn2 * (float(np.trace(Ki)) - float(a @ a))
    r = (theta[1 : 1 + d] - pm) / GP_PRIOR_SD
    f += 0.5 * float(r @ r)
    g[1 : 1 + d] += r / GP_PRIOR_SD
    if not (np.isfinite(f) and np.all(np.isfinite(g))):
        return (1e25, np.zeros_like(theta))
    return (f, g)


def _gp_block(A, u):
    """Features of the prototype u at the rows A: the kernel k(a, u) and its
    derivatives in u, (a_j - u_j) * k (firing strength times a linear conclusion)."""
    D = A - u[None, :]
    k = np.exp(-0.5 * (D * D).sum(axis=1))
    return np.column_stack([k, D * k[:, None]])


def _gp_cross(u, V):
    """Inner products, in the function space of the kernel, of the features of u
    with those of every prototype in V."""
    m, d = V.shape
    D = u[None, :] - V
    k = np.exp(-0.5 * (D * D).sum(axis=1))
    G = np.empty((m, 1 + d, 1 + d))
    G[:, 0, 0] = k
    G[:, 0, 1:] = D * k[:, None]
    G[:, 1:, 0] = -D * k[:, None]
    G[:, 1:, 1:] = (np.eye(d)[None, :, :] - D[:, :, None] * D[:, None, :]) * k[:, None, None]
    return G.transpose(1, 0, 2).reshape(1 + d, m * (1 + d))


def _gp_select(Zw, m_max, tol):
    """Block pivoted Cholesky: next prototype = row least explained by the features
    taken, until the mean unexplained variance is under tol or m_max. Returns the rows,
    the factor Cc of their features' Gram and Lf = Cc^-1 Phi'."""
    n, d = Zw.shape
    b = 1 + d
    resid = np.ones(n)
    idx = []
    Cc = np.zeros((0, 0))
    Lf = np.zeros((0, n))
    for _ in range(int(min(m_max, n))):
        i = int(np.argmax(resid))
        if resid[i] <= 1e-10 or (idx and float(resid.sum()) <= tol * n):
            break
        u = Zw[i]
        Rm = _gp_block(Zw, u).T
        S = np.eye(b)
        R = Cc.shape[0]
        V = np.zeros((R, b))
        if idx:
            V = solve_triangular(Cc, _gp_cross(u, Zw[idx]).T, lower=True)
            S = S - V.T @ V
            Rm = Rm - V.T @ Lf
        S[np.diag_indices_from(S)] += 1e-10
        try:
            Cs = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            try:
                Cs = np.linalg.cholesky(S + 1e-06 * np.eye(b))
            except np.linalg.LinAlgError:
                break
        Ln = solve_triangular(Cs, Rm, lower=True)
        Cn = np.zeros((R + b, R + b))
        Cn[:R, :R] = Cc
        Cn[R:, :R] = V.T
        Cn[R:, R:] = Cs
        Cc = Cn
        Lf = np.vstack([Lf, Ln])
        resid = np.maximum(resid - (Ln * Ln).sum(axis=0), 0.0)
        idx.append(i)
    return (idx, Cc, Lf)


def _gp_fit(X, y, st, m_max, theta0, iters, seed, prior, monitor):
    """Kernel member on (X, y): hyper-parameters at the posterior mode, prototypes,
    conclusions by the subset-of-regressors mean. None if it cannot be built."""
    Z = _gp_inputs(X, st)
    n, d = Z.shape
    if d == 0 or n < 10:
        return None
    mu = float(y.mean())
    sd = float(y.std())
    if not sd > 1e-12:
        return None
    t = (y - mu) / sd
    pm = prior - math.log(d)
    if theta0 is None:
        theta0 = np.concatenate([[math.log(0.5)], np.full(d, -math.log(d)), [math.log(0.3)]])
    Zh, th = (Z, t)
    if n > GP_NMAX:
        perm = np.random.default_rng(seed).permutation(n)
        sub = np.sort(perm[:GP_NMAX])
        Zh, th = (Z[sub], t[sub])
        if n > 4 * GP_NMAX:
            sub = np.sort(perm[: 4 * GP_NMAX])
            Z, t = (Z[sub], t[sub])
    bounds = [(-7.0, 5.0)] + [(-12.0, 4.0)] * d + [(-9.0, 2.0)]
    theta = np.array(theta0, dtype=np.float64)
    if iters > 0:
        try:
            res = minimize(
                _gp_nlml,
                theta,
                args=(Zh, th, pm, n > GP_NMAX),
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": int(iters), "maxfun": int(1.5 * iters) + 10},
            )
            if np.all(np.isfinite(res.x)):
                theta = np.array(res.x, dtype=np.float64)
        except NUMERICAL_ERRORS as error:
            monitor.failed("widths of the prototype rules", error)
    w = np.exp(theta[1 : 1 + d])
    span = Z.max(axis=0) - Z.min(axis=0)
    act = w * span * span >= GP_DROP
    if not act.any():
        return None
    ratio = math.exp(theta[1 + d] - theta[0])
    sw = np.sqrt(w[act])
    Zw = Z[:, act] * sw
    b = 1 + Zw.shape[1]
    idx, Cc, Lf = _gp_select(Zw, max(1, min(m_max, GP_FEAT // b)), GP_RES * ratio)
    if not idx:
        return None
    try:
        wh = np.linalg.solve(Lf @ Lf.T + ratio * np.eye(Lf.shape[0]), Lf @ t)
        coef = solve_triangular(Cc.T, wh, lower=False)
    except (np.linalg.LinAlgError, ValueError):
        return None
    if not np.all(np.isfinite(coef)):
        return None
    return {
        "st": st,
        "act": act,
        "sw": sw,
        "U": Zw[idx].copy(),
        "coef": (sd * coef).reshape(len(idx), b),
        "mu": mu,
        "theta": theta,
        "noise": ratio,
    }


def _gp_values(mem, X):
    """mean + sum of firing strength * linear conclusion over the prototype rules."""
    Zw = _gp_inputs(X, mem["st"])[:, mem["act"]] * mem["sw"]
    out = np.full(X.shape[0], mem["mu"])
    for u, c in zip(mem["U"], mem["coef"]):
        out += _gp_block(Zw, u) @ c
    return out
