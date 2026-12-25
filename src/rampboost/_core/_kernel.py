"""Prototype rules: a Gaussian process written as fuzzy rules.

In regression, full mode can also add a model that predicts a row from the training rows that look
like it. This file fits it. ``_model.py`` then chooses its share in the prediction.

The Gaussian process (Rasmussen and Williams, 2006). The columns are centred and divided by their
standard deviation: z. The target is too: t. The similarity of two rows is

    k(z, z') = exp(-1/2 * sum over j of w_j (z_j - z'_j)^2)

where w_j says how much column j matters. The model is t = f(z) + error. The error is normal, with
variance ``noise``. Before the data are seen, the values of f at any set of rows are normal too,
with mean 0 and covariance signal * k(z, z'), so that similar rows get close values. The prediction
is the mean of f given the data. signal, the w_j and noise get their most probable values given the
data (``_gp_nlml``).

As rules. Let x_j = sqrt(w_j) z_j, and take a training row u as a prototype. The function

    m(x) = exp(-|x - u|^2 / 2) = product over j of exp(-(x_j - u_j)^2 / 2)

is the membership of x in "x_1 is near u_1 AND x_2 is near u_2 ...", where near is a bell curve. Its
derivative by u_j is (x_j - u_j) m(x). A weight c_0 on m and a weight c_j on each derivative give

    m(x) * (c_0 + sum over j of c_j (x_j - u_j))

that is a rule which ends with a linear formula: IF x is near u THEN c_0 + sum of c_j (x_j - u_j).

With every training row as a prototype, the sum of these rules is the prediction of the process.
Fewer are enough: ``_gp_select`` adds, one by one, the row that the prototypes chosen so far explain
least. The weights c then minimise

    |t - Phi c|^2 + noise / signal * c'G c

where the columns of Phi are the functions above at the training rows, and G holds their inner
products in the space of functions that goes with the kernel. This approximation is known as the
subset of regressors (Quiñonero-Candela and Rasmussen, 2005), here with derivatives in addition.
"""

import math

import numpy as np
from scipy.linalg import solve_triangular
from scipy.linalg.lapack import dpotri
from scipy.optimize import minimize

from ._config import GP_DROP, GP_FEAT, GP_NMAX, GP_PRIOR_SD, GP_RES, NUMERICAL_ERRORS, _varies
from ._linalg import _chol_inv

# ---- inputs


def _gp_stats(X):
    """Mean and standard deviation of each column over its known values, and whether the process
    can use it: a constant column, or one with fewer than 2 known values, is left out."""
    d = X.shape[1]
    mean = np.zeros(d)
    deviation = np.ones(d)
    usable = np.zeros(d, dtype=bool)
    for j in range(d):
        x = X[:, j]
        known = x[~np.isnan(x)]
        if known.size < 2:
            continue
        spread = float(known.std())
        if _varies(spread, np.abs(known).max()):
            mean[j], deviation[j], usable[j] = (float(known.mean()), spread, True)
    return (mean, deviation, usable)


def _gp_inputs(X, st):
    """The usable columns, centred and divided by their standard deviation (z). A missing value
    counts as the mean, 0. ``st`` comes from ``_gp_stats``."""
    mean, deviation, usable = st
    Z = (X[:, usable] - mean[usable]) / deviation[usable]
    Z[np.isnan(Z)] = 0.0
    return np.clip(Z, -1000000.0, 1000000.0)


# ---- the parameters of the process


def _gp_gram(A, B):
    """exp(-|a - b|^2 / 2) for every row a of A and b of B, from |a|^2 + |b|^2 - 2 a.b."""
    distance = (A * A).sum(axis=1)[:, None] + (B * B).sum(axis=1)[None, :] - 2.0 * (A @ B.T)
    return np.exp(-0.5 * np.maximum(distance, 0.0))


def _gp_nlml(theta, Z, t, pm, potri=False):
    """What the parameters of the process minimise, and its gradient.

    theta holds logarithms: log signal, log w_1, ..., log w_d, log noise. The covariance of t is

        K = Ks + noise * I    where Ks = signal * k(z, z')

    and the function is minus the log of the probability of t and of theta, without constants:

        1/2 t'K^-1 t + 1/2 log det K + 1/2 sum over j of ((log w_j - pm) / GP_PRIOR_SD)^2

    The last term is the prior on w: it keeps each w_j near exp(pm) unless the data say otherwise.
    With a = K^-1 t and A = (K^-1 - a a') * Ks, entry by entry, the derivatives of the first two
    terms are

        by log signal    1/2 sum of A
        by log w_j       -1/4 w_j sum over i, l of A_il (z_ij - z_lj)^2
        by log noise     1/2 noise (trace K^-1 - a'a)

    ``potri`` computes K^-1 with another function of LAPACK, faster for 1,000 rows. The last digits
    differ. Where K cannot be factored, a huge value sends the optimiser back.
    """
    n, d = Z.shape
    failure = (1e25, np.zeros_like(theta))
    signal = math.exp(theta[0])
    w = np.exp(theta[1 : 1 + d])
    noise = math.exp(theta[1 + d])
    scaled = Z * np.sqrt(w)
    Ks = signal * _gp_gram(scaled, scaled)
    K = Ks.copy()
    K[np.diag_indices(n)] += noise
    try:
        factor = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return failure
    if potri:
        inverse, info = dpotri(factor, lower=1)
        if info != 0:
            return failure
        inverse = np.tril(inverse)
        inverse += np.tril(inverse, -1).T
    else:
        inverse = _chol_inv(factor)
    a = inverse @ t
    value = 0.5 * float(t @ a) + float(np.log(np.diag(factor)).sum())
    A = (inverse - np.outer(a, a)) * Ks
    row_sums = A.sum(axis=1)
    gradient = np.empty_like(theta)
    gradient[0] = 0.5 * float(row_sums.sum())
    # sum of A_il (z_i - z_l)^2 = 2 * (sum of z_i^2 * row_sums_i - sum of z_i (A z)_i)
    squares = (Z * Z * row_sums[:, None]).sum(axis=0)
    gradient[1 : 1 + d] = -0.5 * w * (squares - np.einsum("ij,ij->j", Z, A @ Z))
    gradient[1 + d] = 0.5 * noise * (float(np.trace(inverse)) - float(a @ a))
    from_prior = (theta[1 : 1 + d] - pm) / GP_PRIOR_SD
    value += 0.5 * float(from_prior @ from_prior)
    gradient[1 : 1 + d] += from_prior / GP_PRIOR_SD
    if not (np.isfinite(value) and np.all(np.isfinite(gradient))):
        return failure
    return (value, gradient)


def _gp_parameters(Z, t, pm, theta0, iters, potri, monitor):
    """The parameters theta that minimise ``_gp_nlml``, after at most ``iters`` iterations of
    L-BFGS-B from ``theta0``. If the optimiser fails, ``theta0`` itself. See ``_gp_nlml`` for
    ``potri``."""
    theta = np.array(theta0, dtype=np.float64)
    if iters <= 0:
        return theta
    signal, relevance, noise = ((-7.0, 5.0), (-12.0, 4.0), (-9.0, 2.0))  # limits of the logarithms
    try:
        result = minimize(
            _gp_nlml,
            theta,
            args=(Z, t, pm, potri),
            jac=True,
            method="L-BFGS-B",
            bounds=[signal] + [relevance] * Z.shape[1] + [noise],
            options={"maxiter": int(iters), "maxfun": int(1.5 * iters) + 10},
        )
    except NUMERICAL_ERRORS as error:
        monitor.failed("widths of the prototype rules", error)
        return theta
    if np.all(np.isfinite(result.x)):
        return np.array(result.x, dtype=np.float64)
    return theta


# ---- prototypes. Here x are the scaled inputs sqrt(w_j) z_j.


def _gp_block(A, u):
    """The functions that the prototype u adds, at the rows of A: its membership
    m = exp(-|a - u|^2 / 2), then (a_j - u_j) m for each column j. One column per function."""
    difference = A - u[None, :]
    m = np.exp(-0.5 * (difference * difference).sum(axis=1))
    return np.column_stack([m, difference * m[:, None]])


def _gp_cross(u, V):
    """Inner products of the functions of prototype u (rows) with those of the prototypes V
    (columns), in the space of functions that goes with the kernel.

    There, the product of k(., u) and k(., v) is k(u, v). The other functions of a prototype are the
    derivatives of the first one, and a derivative by u or by v can be taken after the product. So
    with k = k(u, v) and D = u - v, the products are

        k(., u)                       and  k(., v)                       k
        k(., u)                       and  derivative of k(., v) by v_j  D_j k
        derivative of k(., u) by u_i  and  k(., v)                       -D_i k
        derivative of k(., u) by u_i  and  derivative of k(., v) by v_j  [i = j] k - D_i D_j k

    where [i = j] is 1 if i = j and 0 otherwise.
    """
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
    """Choose the prototypes among the rows of ``Zw`` (scaled inputs), one by one.

    The functions of the prototypes explain a part of the kernel. What they leave at row x is the
    variance of f(x) that remains once the values and the slopes of f at the prototypes are known,
    in units of the signal: 1 before the first prototype, 0 at a prototype. The next prototype is
    the row where the most is left. It stops when the mean over the rows is at most ``tol``, or with
    ``m_max`` prototypes.

    Returns the chosen rows, the lower Cholesky factor C of G (inner products of all the functions)
    and C^-1 Phi', where Phi holds the functions at all the rows. At row x, what is left is 1 minus
    the sum of the squares in column x of C^-1 Phi'. Each prototype adds rows to C and to C^-1 Phi',
    and leaves the others as they are: this is a Cholesky factorisation with pivots, by blocks.
    """
    n, d = Zw.shape
    left = np.ones(n)
    rows = []
    factor = np.zeros((0, 0))
    whitened = np.zeros((0, n))
    for _ in range(int(min(m_max, n))):
        row = int(np.argmax(left))
        if left[row] <= 1e-10 or (rows and float(left.sum()) <= tol * n):
            break
        u = Zw[row]
        values = _gp_block(Zw, u).T
        gram = np.eye(1 + d)  # the functions of one prototype are orthonormal
        border = np.zeros((factor.shape[0], 1 + d))
        if rows:
            border = solve_triangular(factor, _gp_cross(u, Zw[rows]).T, lower=True)
            gram = gram - border.T @ border
            values = values - border.T @ whitened
        corner = _gp_corner(gram)
        if corner is None:
            break
        added = solve_triangular(corner, values, lower=True)
        factor = _gp_extended(factor, border, corner)
        whitened = np.vstack([whitened, added])
        left = np.maximum(left - (added * added).sum(axis=0), 0.0)
        rows.append(row)
    return (rows, factor, whitened)


def _gp_extended(factor, border, corner):
    """The matrix [factor, 0; border', corner]."""
    k, size = border.shape
    extended = np.zeros((k + size, k + size))
    extended[:k, :k] = factor
    extended[k:, :k] = border.T
    extended[k:, k:] = corner
    return extended


def _gp_corner(gram):
    """Lower Cholesky factor of a matrix that rounding errors can make slightly negative: a little
    is added to its diagonal, then more. None if that is not enough."""
    gram[np.diag_indices_from(gram)] += 1e-10
    for extra in (0.0, 1e-06):
        try:
            return np.linalg.cholesky(gram + extra * np.eye(len(gram)))
        except np.linalg.LinAlgError:
            continue
    return None


# ---- the model


def _gp_fit(X, y, st, m_max, theta0, iters, seed, prior, monitor):
    """Fit the process on (X, y) and write it as at most ``m_max`` prototype rules.

    ``st`` comes from ``_gp_stats``. ``theta0`` is where the search for the parameters starts (None:
    a fixed point) and ``iters`` its largest number of iterations. The prior on log w_j is centred
    on ``prior`` - log d, because a distance is a sum over the d columns. With many rows, the
    parameters are learned on GP_NMAX rows drawn at random, and the rules on at most 4 times as
    many.

    Returns None if there is nothing to learn from or if a computation fails, else a dictionary:

        st       as given
        act      which of the usable columns are kept
        sw       sqrt(w_j) of these columns
        U        the prototypes (rules x kept columns), as scaled inputs
        coef     c_0, then the c_j, of each rule, in units of y
        mu       the mean of y, to add to the sum of the rules
        theta    the parameters, see ``_gp_nlml``
    """
    Z = _gp_inputs(X, st)
    n, d = Z.shape
    if d == 0 or n < 10:
        return None
    mean = float(y.mean())
    deviation = float(y.std())
    if not deviation > 1e-12:
        return None
    t = (y - mean) / deviation
    if theta0 is None:
        theta0 = np.concatenate([[math.log(0.5)], np.full(d, -math.log(d)), [math.log(0.3)]])
    Z_few, t_few = (Z, t)
    many = n > GP_NMAX
    if many:
        order = np.random.default_rng(seed).permutation(n)
        few = np.sort(order[:GP_NMAX])
        Z_few, t_few = (Z[few], t[few])
        if n > 4 * GP_NMAX:
            more = np.sort(order[: 4 * GP_NMAX])
            Z, t = (Z[more], t[more])
    theta = _gp_parameters(Z_few, t_few, prior - math.log(d), theta0, iters, many, monitor)
    w = np.exp(theta[1 : 1 + d])
    span = Z.max(axis=0) - Z.min(axis=0)
    kept = w * span * span >= GP_DROP  # the others hardly change any similarity
    if not kept.any():
        return None
    noise_to_signal = math.exp(theta[1 + d] - theta[0])
    scale = np.sqrt(w[kept])
    rules = _gp_rules(Z[:, kept] * scale, t, noise_to_signal, m_max)
    if rules is None:
        return None
    prototypes, coef = rules
    return {
        "st": st,
        "act": kept,
        "sw": scale,
        "U": prototypes,
        "coef": deviation * coef,
        "mu": mean,
        "theta": theta,
    }


def _gp_rules(Zw, t, noise_to_signal, m_max):
    """The prototypes and the weights c of their functions, one row per prototype. None if they
    cannot be computed.

    c minimises |t - Phi c|^2 + noise_to_signal * c'G c. With G = C C' and L = C^-1 Phi', the vector
    b = C'c minimises |t - L'b|^2 + noise_to_signal * |b|^2, which is a plain ridge regression.
    """
    n_functions = 1 + Zw.shape[1]
    most = max(1, min(m_max, GP_FEAT // n_functions))
    rows, factor, L = _gp_select(Zw, most, GP_RES * noise_to_signal)
    if not rows:
        return None
    try:
        b = np.linalg.solve(L @ L.T + noise_to_signal * np.eye(L.shape[0]), L @ t)
        c = solve_triangular(factor.T, b, lower=False)
    except (np.linalg.LinAlgError, ValueError):
        return None
    if not np.all(np.isfinite(c)):
        return None
    return (Zw[rows].copy(), c.reshape(len(rows), n_functions))


def _gp_values(mem, X):
    """Predictions for the rows of X. ``mem`` is what ``_gp_fit`` returns: mu + the sum over the
    rules of membership * (c_0 + sum over j of c_j (x_j - u_j))."""
    Zw = _gp_inputs(X, mem["st"])[:, mem["act"]] * mem["sw"]
    out = np.full(X.shape[0], mem["mu"])
    for u, c in zip(mem["U"], mem["coef"]):
        out += _gp_block(Zw, u) @ c
    return out
