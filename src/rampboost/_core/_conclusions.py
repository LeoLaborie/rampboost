"""Linear formulas at the end of the rules, and the regressions that fit them.

A plain rule k adds m_k(x) w_k to the output for a row x, where m_k(x) is its membership, from 0 to
1, and w_k its weight. With a linear formula, it adds

    m_k(x) (w_k + v_k1 (z_1(x) - C_k1) + v_k2 (z_2(x) - C_k2) + ...)

The inputs z_j are the columns of the data, brought to a common scale, or their ranks. They are the
same for all rules. The slopes v_kj say how the output changes with z_j where the rule applies.
Rules with such conclusions are called TSK rules, for Takagi, Sugeno and Kang: hence the ``tsk`` in
some names.

C_kj is 0, or the mean of z_j over the rows, weighted by their memberships in rule k. Without a
penalty on the weights, both give the same outputs, because w_k can make up for the difference. With
one, they do not: where the mean is not 0, a slope that is not centred also moves the level of the
rule.

Once the conditions of the rules are known, the output is linear in all the unknowns, F = Q theta:

    columns of Q                                 theta    penalty
    1                                            b        PEN0, almost none
    m_k                for each rule k           w_k      alpha
    m_k (z_j - C_kj)   for each k and input j    v_kj     lam

So this is a ridge regression, or a logistic regression with the same penalties. The names used
below: M holds the memberships (rows x rules), Z the inputs (rows x inputs), C the centres (rules x
inputs), S the last block of Q, and P = diag(penalties).

Two ways to solve the same problem. K rules and d inputs make p = 1 + K + K d columns, which is
often more than the n rows. The best theta is always P^-1 Q'a, for a vector a with one number per
row. So it can be found with one unknown per column or with one unknown per row (the primal and the
dual forms). In regression:

    by columns    theta = (Q'Q + P)^-1 Q'y                           a system of p equations
    by rows       theta = P^-1 Q'a,  a = (G + I)^-1 y,               a system of n equations
                  G = Q P^-1 Q' = 1 / PEN0 + M M' / alpha + S S' / lam

G is called a kernel matrix. ``_slope_gram`` computes S S' without S. For new rows, the output is
F = G_new a, where G_new has the products between the new rows and the training rows. In
classification, there is no such formula for theta or a: Newton's method finds them, in either form.

``tests/test_core_ridge.py`` compares the solutions by columns and by rows with each other, and with
textbook formulas.
"""

import numpy as np
from scipy.linalg.lapack import dpotrf, dpotrs, spotrf, spotrs
from scipy.special import ndtri

from ._config import (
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
    _varies,
)
from ._linalg import _ridge_chol, _ridge_solve
from ._loss import _logloss_sum, _loss, _penalised_logloss, _sig, _sigmoid

# ---- the inputs of the formulas


def _z_stats(X):
    """What ``_z_values`` needs to know about each column of the training rows: its mean, its
    standard deviation, and its lowest and highest values in standard deviations from the mean.

    A column with a single value gets (0, 1, 0, 0), which makes its input 0 everywhere.
    """
    n_columns = X.shape[1]
    mean = np.zeros(n_columns)
    scale = np.ones(n_columns)
    low = np.zeros(n_columns)
    high = np.zeros(n_columns)
    for j in range(n_columns):
        x = X[:, j]
        x = x[~np.isnan(x)]
        if x.size < 2:
            continue
        deviation = float(x.std())
        if _varies(deviation, np.abs(x).max()):
            mean[j], scale[j] = float(x.mean()), deviation
            low[j] = (float(x.min()) - mean[j]) / deviation
            high[j] = (float(x.max()) - mean[j]) / deviation
    return (mean, scale, low, high)


def _z_values(X, stats):
    """The columns in standard deviations from their training mean.

    Values outside the training range count as its nearest end, so that a slope never goes on
    beyond the data it was fitted on. A missing value counts as the mean, which is 0 here.
    """
    mean, scale, low, high = stats
    Z = np.clip((X - mean) / scale, low, high)
    Z[np.isnan(Z)] = 0.0
    return Z


def _rank_stats(X):
    """What ``_rank_values`` needs to know about each column of the training rows: its distinct
    values, and a score for each one. None for a column with a single value.

    The score is the place of the value in the sorted column, brought to the scale of a normal
    distribution: a value with a share q of the rows below it, plus half of the rows equal to it,
    gets the number that a standard normal variable stays under with probability q. The scores are
    then standardised. They depend on the order of the values only, so an extreme value has no more
    effect than any other largest value.
    """
    tables = []
    for j in range(X.shape[1]):
        x = X[:, j]
        x = x[~np.isnan(x)]
        values, place, counts = np.unique(x, return_inverse=True, return_counts=True)
        if values.size < 2:
            tables.append(None)
            continue
        scores = ndtri((np.cumsum(counts) - 0.5 * counts) / x.size)
        of_rows = scores[place]
        mean, deviation = float(of_rows.mean()), float(of_rows.std())
        tables.append((values, (scores - mean) / deviation) if deviation > 1e-12 else None)
    return tables


def _rank_values(X, tables):
    """The scores of ``_rank_stats``, with straight lines between the training values and constants
    outside their range. A missing value gets 0, the mean."""
    Z = np.zeros(X.shape)
    for j, table in enumerate(tables):
        if table is not None:
            known = ~np.isnan(X[:, j])
            Z[known, j] = np.interp(X[known, j], *table)
    return Z


def _slope_inputs(X, form, zs, rs):
    """The inputs Z of the formulas. ``form`` is ``RAW`` (columns on a standard scale), ``RANK``
    (ranks), or ``BOTH``, which has two inputs per column of X. ``zs`` and ``rs`` come from
    ``_z_stats`` and ``_rank_stats`` on the training rows."""
    if form == RAW:
        return _z_values(X, zs)
    if form == RANK:
        return _rank_values(X, rs)
    return np.hstack([_z_values(X, zs), _rank_values(X, rs)])


def _centres(M, Z):
    """The mean of each input over the rows of each rule, weighted by their memberships."""
    return M.T @ Z / np.maximum(M.sum(axis=0), 1e-12)[:, None]


# ---- the columns and their products


def _tsk_design(M, Z, C=None):
    """The matrix Q: 1, then the memberships, then S. The columns m_k (z_j - C_kj) of S go rule
    after rule. No C means 0."""
    inputs = Z[:, None, :] if C is None else Z[:, None, :] - C[None, :, :]
    slopes = (M[:, :, None] * inputs).reshape(len(M), M.shape[1] * Z.shape[1])
    return np.column_stack([np.ones(len(M)), M, slopes])


def _tsk_pen(K, d, alpha, lam):
    """The penalty of each column of ``_tsk_design``, for K rules and d inputs."""
    pen = np.empty(1 + K + K * d)
    pen[0] = PEN0
    pen[1 : 1 + K] = alpha
    pen[1 + K :] = lam
    return pen


def _slope_gram(Ma, Za, Mb, Zb, C=None, products=None):
    """The products S_a S_b' between the rows of two tables a and b, without the matrices S.

    For a row i of a and a row j of b, whose inputs are the vectors z_i and z_j,

        (S_a S_b')_ij = sum over the rules k of m_ik m_jk (z_i - C_k)'(z_j - C_k)

    Without C, this is (M_a M_b')_ij times (Z_a Z_b')_ij. With C, the product is expanded in four
    terms. ``products`` is M_a M_b', if the caller has it.
    """
    G = (Ma @ Mb.T if products is None else products) * (Za @ Zb.T)
    if C is None:
        return G
    a_to_centres = Za @ C.T
    b_to_centres = Zb @ C.T
    centre_squares = np.sum(C * C, axis=1)
    return (
        G
        - Ma * a_to_centres @ Mb.T
        - Ma @ (Mb * b_to_centres).T
        + Ma * centre_squares[None, :] @ Mb.T
    )


# ---- regression, one unknown per row
#
# The intercept has almost no penalty, so 1 / PEN0 would be a million in every cell of G, and digits
# would be lost. In these functions, G leaves this term out, and the intercept b is solved apart:
#
#     (G + I) a = y - b    and    PEN0 b = sum(a)
#
# With u = (G + I)^-1 y and v = (G + I)^-1 1, this gives b = sum(u) / (PEN0 + sum(v)), a = u - b v.


def _intercept(u, v, pen0):
    """The intercept b, from the solutions u and v above."""
    return float(u.sum()) / (pen0 + float(v.sum()))


def _dual_solve(Kt, y, pen0):
    """The unknowns a and the intercept b for the products ``Kt`` of the training rows, which are
    overwritten. With ``pen0`` = 0, the intercept is free. None if rounding makes the system
    impossible to solve. A number that is not finite can give results that are not finite either:
    the callers check them."""
    Kt[np.diag_indices_from(Kt)] += 1.0
    factor, info = dpotrf(Kt, lower=1, clean=0, overwrite_a=1)
    if info != 0:
        return None
    u, v = dpotrs(factor, np.column_stack([y, np.ones(y.size)]), lower=1)[0].T
    b = _intercept(u, v, pen0)
    return (u - b * v, b)


def _dual_fast(Kt, y, Kv, pen0):
    """The outputs of new rows, from the products ``Kt`` of the training rows and ``Kv`` of the new
    rows with the training rows. ``Kt`` is overwritten.

    The system is solved in float32, which is faster if it is large. Then what is left of the right
    side is computed in float64, and solved again in float32 to correct the solution, until a
    correction is below 1e-10 of it. None if this takes more than ``DUAL_REFINE`` corrections.
    """
    Kt[np.diag_indices_from(Kt)] += 1.0
    factor, info = spotrf(Kt.astype(np.float32), lower=1, clean=0, overwrite_a=1)
    if info != 0:
        return None
    sides = np.column_stack([y, np.ones(y.size)])
    solution = spotrs(factor, sides.astype(np.float32), lower=1)[0].astype(np.float64)
    for _ in range(DUAL_REFINE):
        left = (sides - Kt @ solution).astype(np.float32)
        correction = spotrs(factor, left, lower=1)[0].astype(np.float64)
        solution += correction
        size = np.max(np.abs(solution), axis=0)
        if np.all(np.max(np.abs(correction), axis=0) <= 1e-10 * size):
            u, v = solution.T
            b = _intercept(u, v, pen0)
            return Kv @ (u - b * v) + b
    return None


def _dual_ridge_coef(M, Z, C, y, al, lam, pen0):
    """All the unknowns b, w and v, in the order of the columns of ``_tsk_design``, for the
    penalties ``al`` of the weights and ``lam`` of the slopes. None if ``_dual_solve`` fails.

    They are P^-1 Q'a: w_k = m_k'a / al, and v_kj = sum over the rows of a m_k (z_j - C_kj) / lam.
    """
    Kt = _slope_gram(M, Z, M, Z, C)
    Kt /= lam
    Kt += (M @ M.T) / al
    solved = _dual_solve(Kt, y, pen0)
    if solved is None:
        return None
    a, b = solved
    weights = M.T @ a
    slopes = (M * a[:, None]).T @ Z
    if C is not None:
        slopes -= weights[:, None] * C
    return np.concatenate([[b], weights / al, slopes.ravel() / lam])


def _press(Kt, y):
    """The mean squared leave-one-out error: each row is predicted by a model fitted on the others.

    No model is fitted again. With H = (Kt + I)^-1 and h = H 1, the errors of the full model with a
    free intercept are a = H y - b h, where b = h'y / 1'h. The error of row i without row i is

        a_i / (H_ii - h_i^2 / 1'h)
    """
    H = np.linalg.inv(Kt + np.eye(y.size))
    h = H.sum(axis=1)
    total = float(h.sum())
    a = H @ y - float(h @ y) / total * h
    share = np.diag(H) - h * h / total
    return float(np.mean((a / np.maximum(share, 1e-09)) ** 2))


# ---- regression, held-out losses of a fold


def _formula_losses(cfg, X, y, fold, design, form, choices, ratio, row_curvature, fast=False):
    """Fit the weights and the slopes on the training rows of a fold, for several penalties.

    - ``fold``: the training rows and the held-out rows;
    - ``design``: the memberships of the training rows and of the held-out rows in the rules of this
      fold, then ``_z_stats`` and ``_rank_stats`` of its training rows;
    - ``form``: what the slopes multiply (see ``_slope_inputs``), and whether it is centred;
    - ``choices``: those to compute. Choice c has the penalty ratio ``slope_grid[c - 1]``;
    - ``ratio``: the penalty ratio of the weights. A ratio times the number of training rows and
      ``row_curvature`` gives a penalty.

    Returns {choice: (loss, outputs)} for the held-out rows.

    The system has one equation per column or per row, whichever is fewer. With ``fast``, it is
    solved in float32, then corrected until a correction is below 1e-10 of the solution.
    """
    train, held_out = fold
    M_train, M_held_out, zstats, rstats = design
    inputs, centred = form
    n_rules = M_train.shape[1]
    n_inputs = X.shape[1] * (2 if inputs == BOTH else 1)
    if 1 + n_rules + n_rules * n_inputs > len(train):
        results = _formula_losses_by_rows(
            cfg, X, y, fold, design, form, choices, ratio, row_curvature, fast
        )
        if all(np.isfinite(loss) for loss, _ in results.values()):
            return results
    Z_train = _slope_inputs(X[train], inputs, zstats, rstats)
    Z_held_out = _slope_inputs(X[held_out], inputs, zstats, rstats)
    C = _centres(M_train, Z_train) if centred else None
    Q_train = _tsk_design(M_train, Z_train, C)
    Q_held_out = _tsk_design(M_held_out, Z_held_out, C)
    products = Q_train.T @ Q_train
    with_target = Q_train.T @ y[train]
    alpha = ratio * len(train) * row_curvature
    results = {}
    for choice in choices:
        lam = cfg.slope_grid[choice - 1] * len(train) * row_curvature
        penalties = _tsk_pen(n_rules, n_inputs, alpha, lam)
        theta = _ridge_chol(products, with_target, penalties) if fast else None
        if theta is None:
            theta = _ridge_solve(products, with_target, penalties)
        output = Q_held_out @ theta
        results[choice] = (_loss(cfg, y[held_out], output), output)
    return results


def _formula_losses_by_rows(
    cfg, X, y, fold, design, form, choices, ratio, row_curvature, fast=False
):
    """``_formula_losses`` with one unknown per row. A choice that fails has an infinite loss."""
    train, held_out = fold
    M_train, M_held_out, zstats, rstats = design
    inputs, centred = form
    Z_train = _slope_inputs(X[train], inputs, zstats, rstats)
    Z_held_out = _slope_inputs(X[held_out], inputs, zstats, rstats)
    C = _centres(M_train, Z_train) if centred else None
    alpha = ratio * len(train) * row_curvature
    products = M_train @ M_train.T
    slopes = _slope_gram(M_train, Z_train, M_train, Z_train, C, products)
    products_held_out = M_held_out @ M_train.T
    slopes_held_out = _slope_gram(M_held_out, Z_held_out, M_train, Z_train, C, products_held_out)
    products /= alpha
    products_held_out /= alpha
    results = {}
    for choice in choices:
        lam = cfg.slope_grid[choice - 1] * len(train) * row_curvature
        G_held_out = products_held_out + slopes_held_out / lam
        output = _dual_fast(products + slopes / lam, y[train], G_held_out, PEN0) if fast else None
        if output is None:
            solved = _dual_solve(products + slopes / lam, y[train], PEN0)
            if solved is None:
                results[choice] = (np.inf, None)
                continue
            a, b = solved
            output = G_held_out @ a + b
        results[choice] = (_loss(cfg, y[held_out], output), output)
    return results


# ---- classification
#
# The log loss needs Newton's method: a series of steps, each one with a new Hessian matrix (the
# second derivatives) to compute and to factorise. That is most of the work, and the slopes are
# fitted for hundreds of combinations of a fold, a form and a penalty.
#
# So ``_minimise`` keeps each factorised Hessian for several steps. The gradient is always exact, so
# the steps lead to the same minimum. They only get there a little less directly.


class _ByColumns:
    """The penalised log loss of F = Q theta, with one unknown per column of Q.

        loss       sum of log(1 + exp(F)) - y F, plus 1/2 theta'P theta
        gradient   g = Q'(p - y) + P theta,  with p = 1 / (1 + exp(-F))
        Hessian    A = Q'HQ + P,             with H = diag(p (1 - p))
        step       A^-1 g, to subtract from theta

    The decrement g'A^-1 g is about twice what the loss can still fall by.
    """

    def __init__(self, Q, y, penalties):
        self.Q = Q
        self.y = y
        self.penalties = penalties

    def output(self, theta):
        return self.Q @ theta

    def loss(self, theta, F):
        return _penalised_logloss(self.y, F, self.penalties, theta)

    def factorise(self, p):
        """The Cholesky factor of the Hessian. If rounding makes this impossible, a little is added
        to its diagonal, which changes the steps but not the minimum. None if this fails too."""
        weighted = self.Q * np.sqrt(np.maximum(p * (1.0 - p), 1e-12))[:, None]
        A = weighted.T @ weighted
        A[np.diag_indices_from(A)] += self.penalties
        factor, info = dpotrf(A, lower=1, clean=0, overwrite_a=0)
        if info != 0:
            A[np.diag_indices_from(A)] += 1e-08 * (float(np.trace(A)) + 1.0)
            factor, info = dpotrf(A, lower=1, clean=0, overwrite_a=0)
        return factor if info == 0 else None

    def step(self, factor, theta, p):
        """The step and its decrement."""
        gradient = self.Q.T @ (p - self.y) + self.penalties * theta
        step = dpotrs(factor, gradient, lower=1)[0]
        return step, float(gradient @ step)


class _ByColumnsFloat32(_ByColumns):
    """``_ByColumns`` with the products Q'HQ in float32, which is faster. If the Hessian cannot be
    factorised, they are computed again in float64.

    ``products`` is the matrix Q'HQ of the last Hessian. The Hessian for other penalties P can start
    from it: H is not the right one any more, but it is close.
    """

    products = None

    def factorise(self, p):
        roots = np.sqrt(np.maximum(p * (1.0 - p), 1e-12))
        weighted = np.empty(self.Q.shape, dtype=np.float32)
        np.multiply(self.Q, roots[:, None], out=weighted, casting="same_kind")
        self.products = (weighted.T @ weighted).astype(np.float64)
        factor = self.with_penalties(self.products)
        if factor is None:
            weighted = self.Q * roots[:, None]
            self.products = weighted.T @ weighted
            factor = self.with_penalties(self.products)
        if factor is None:
            self.products = None
        return factor

    def with_penalties(self, products):
        """The Cholesky factor of ``products`` + P, or None."""
        A = products + np.diag(self.penalties)
        factor, info = dpotrf(A, lower=1, clean=0, overwrite_a=1)
        return factor if info == 0 else None


class _ByRows:
    """The same problem as ``_ByColumns``, with one unknown per row: theta = P^-1 Q'a.

    ``G`` is Q P^-1 Q', so that F = G a, and theta'P theta = a'G a.

        gradient   G r,          with r = a + p - y
        Hessian    G H G + G
        step       r - R (I + R G R)^-1 R G r,  with R = sqrt(H)

    This way to write the step is from Rasmussen and Williams (2006), Gaussian Processes for Machine
    Learning, algorithm 3.1. All eigenvalues of I + R G R are at least 1, while G can be singular.
    """

    def __init__(self, G, y):
        self.G = G
        self.y = y

    def output(self, a):
        return self.G @ a

    def loss(self, a, F):
        return _logloss_sum(self.y, F) + 0.5 * float(a @ F)

    def factorise(self, p):
        """R, and the Cholesky factor of I + R G R. If rounding makes this impossible, a little is
        added to the diagonal, as in ``_ByColumns``. None if this fails too."""
        roots = np.sqrt(np.maximum(p * (1.0 - p), 1e-12))
        A = roots[:, None] * self.G * roots[None, :]
        A[np.diag_indices_from(A)] += 1.0
        factor, info = dpotrf(A, lower=1, clean=0, overwrite_a=1)
        if info != 0:
            A = roots[:, None] * self.G * roots[None, :]
            trace = float(np.sum(roots * roots * np.diag(self.G)) + self.y.size)
            A[np.diag_indices_from(A)] += 1.0 + 1e-08 * trace
            factor, info = dpotrf(A, lower=1, clean=0, overwrite_a=1)
        return (roots, factor) if info == 0 else None

    def step(self, factor, a, p):
        """The step and its decrement."""
        roots, factor = factor
        r = a + p - self.y
        gradient = self.G @ r
        step = r - roots * dpotrs(factor, roots * gradient, lower=1)[0]
        return step, float(gradient @ step)


def _shorten(problem, unknowns, step, loss, halve=True):
    """Subtract the step, or half of it, a quarter... until the loss is not above ``loss``.

    Returns the new unknowns, their outputs and their loss. None if this fails, or if the whole step
    fails and ``halve`` is False.
    """
    length = 1.0
    while length >= 1e-06:
        candidate = unknowns - length * step
        F = problem.output(candidate)
        value = problem.loss(candidate, F)
        if value <= loss:
            return candidate, F, value
        if not halve:
            return None
        length *= 0.5
    return None


def _minimise(
    problem,
    unknowns,
    factor=None,
    tolerance=KLR_TOL,
    slow=KLR_SLOW,
    unchecked=KLR_FLOOR,
    most_steps=KLR_ITER,
):
    """The unknowns that minimise the loss of ``problem``, from a first guess.

    The search ends when the decrement is at most ``tolerance``, times 1 + the loss. The Hessian is
    computed again if a step leaves more than a share ``slow`` of the decrement, or if it raises the
    loss. Steps are halved only right after a new Hessian: with an old one, a step that raises the
    loss is the sign that a new Hessian is needed.

    With an old Hessian and a decrement of at most ``unchecked``, times 1 + the loss, the step is
    taken without comparing the losses, because rounding can hide a fall that small.

    ``factor`` is a factorised Hessian to start with, even if it is not quite the right one.
    """
    F = problem.output(unknowns)
    loss = problem.loss(unknowns, F)
    previous = None  # decrement of the last step with this Hessian
    is_new = False  # whether the Hessian was computed at these unknowns
    for _ in range(most_steps):
        p = _sig(F)
        if factor is None:
            factor = problem.factorise(p)
            if factor is None:
                break
            is_new, previous = True, None
        step, decrement = problem.step(factor, unknowns, p)
        scale = 1.0 + abs(loss)
        if not decrement > tolerance * scale:
            break
        if previous is not None and decrement > slow * previous:
            factor = None
            continue
        if not is_new and decrement <= unchecked * scale:
            unknowns = unknowns - step
            F = problem.output(unknowns)
            loss = problem.loss(unknowns, F)
        else:
            moved = _shorten(problem, unknowns, step, loss, halve=is_new)
            if moved is None:
                if is_new:
                    break
                factor = None
                continue
            unknowns, F, loss = moved
        previous, is_new = decrement, False
    return unknowns


def _primal(n, p):
    """Whether to solve by columns and not by rows, for n rows and p columns.

    A new Hessian costs about p^2 n + p^3 / 3 operations by columns and n^3 / 3 by rows. These
    numbers are equal for p = 0.53 n, and ``PRIMAL_RATIO`` is close to it.
    """
    return p <= PRIMAL_RATIO * n


def _plr(Q, y, pen, th0=None):
    """Penalised logistic regression by columns: the unknowns theta, for the design Q and the
    penalties ``pen``. ``th0`` is a first guess."""
    theta = np.zeros(Q.shape[1]) if th0 is None else np.array(th0, dtype=np.float64)
    return _minimise(_ByColumns(Q, y, pen), theta)


def _plr_b(Q, y, pen, th0, Gw, Qv, yv, tol=KLR_TOL, slow=KLR_SLOW):
    """``_plr`` for one of several penalties, tried one after the other: it starts from what the
    last one left, and scores the held-out rows ``Qv`` and ``yv``.

    ``th0`` and ``Gw`` are the first and the last results of the call for the last penalty: theta,
    and the products Q'HQ. ``tol`` and ``slow`` are the limits of ``_minimise``.

    Returns theta, the held-out outputs, their loss, and the products. If this fails, the outputs
    are None and the loss is infinite.
    """
    theta = np.zeros(Q.shape[1]) if th0 is None else np.array(th0, dtype=np.float64)
    problem = _ByColumnsFloat32(Q, y, pen)
    problem.products = Gw
    factor = None if Gw is None else problem.with_penalties(Gw)
    steps = 4 * KLR_ITER
    theta = _minimise(problem, theta, factor, tol, slow, unchecked=0.0, most_steps=steps)
    output = Qv @ theta
    if problem.products is None or not np.all(np.isfinite(output)):
        return theta, None, np.inf, problem.products
    return theta, output, _logloss_sum(yv, output), problem.products


def _klr(Kt, y, a0=None):
    """Kernel logistic regression, which is the same model by rows: the unknowns a, for the products
    ``Kt`` = Q P^-1 Q'. ``a0`` is a first guess."""
    a = np.zeros(y.size) if a0 is None else np.array(a0, dtype=np.float64)
    return _minimise(_ByRows(Kt, y), a)


def _klr_exact(Kt, y):
    """``_klr`` for the final model, closer to the minimum: Newton's method, with a new Hessian at
    each step.

    The new unknowns are written as in algorithm 3.1 of Rasmussen and Williams (see ``_ByRows``):

        a_new = c - R (I + R G R)^-1 R G c,  with c = H F + y - p
    """
    problem = _ByRows(Kt, y)
    a = np.zeros(y.size)
    F = problem.output(a)
    loss = problem.loss(a, F)
    identity = np.eye(y.size)
    for _ in range(MAX_NEWTON):
        p = _sigmoid(F)
        h = np.maximum(p * (1.0 - p), 1e-12)
        roots = np.sqrt(h)
        A = identity + roots[:, None] * Kt * roots[None, :]
        try:
            factor = np.linalg.cholesky(A)
        except np.linalg.LinAlgError:
            factor = np.linalg.cholesky(A + identity * (1e-08 * float(np.trace(A))))
        c = h * F + (y - p)
        solved = np.linalg.solve(factor.T, np.linalg.solve(factor, roots * (Kt @ c)))
        moved = _shorten(problem, a, a - (c - roots * solved), loss)
        if moved is None:
            break
        before = loss
        a, F, loss = moved
        if before - loss <= 1e-10 * (1.0 + abs(loss)):
            break
    return a
