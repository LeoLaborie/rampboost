"""Small linear systems: the weights of a model, and what its rules already explain.

The problem. Q is the design of the model: a column of ones, then one column of memberships per
rule. h holds one positive weight per row (all ones in regression), H = diag(h), and D = diag(pen)
holds the ridge penalties. Two questions come back at every step of a fit:

- which weights w solve the ridge regression;
- how much of a new column q the columns of Q already explain. The search subtracts this number from
  the squared length of q, so that a rule gets no credit for repeating the others.

The simple version (a prime means transposed: Q' is Q with rows and columns exchanged):

    A = Q'HQ + D                     one row and one column per weight
    w = A^-1 c                       ridge weights (regression: c = Q'y)
    A = L L'                         Cholesky factor, L is lower triangular
    U' = L^-1 Q'H                    one row per column of Q
    ||U'q||^2 = b'A^-1 b             the explained part of q, with b = Q'Hq
    A^-1 = L'^-1 L^-1

Why there is more than this: these systems are solved thousands of times, so some functions call
LAPACK directly, or solve in float32 and then correct the result in float64. The others say what
happens when A is singular, or nearly.

``tests/test_core_ridge.py`` compares the main functions with the formulas above.
"""

import functools
import math

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.linalg.blas import dtrsm
from scipy.linalg.lapack import dgesv, dtrtrs, spotrf, spotrs

from ._config import BIG_ROWS, DUAL_REFINE, FLOAT32_MARGIN


def _solve1(H, g):
    """Solve H x = g for one vector g. None if H is singular.

    This is the LAPACK routine behind np.linalg.solve, called without the checks that numpy adds. On
    systems of a few rows, these checks cost as much as the solution.
    """
    x, info = dgesv(H, g)[2:]
    if info != 0 or math.isnan(float(np.add.reduce(x))):
        try:
            return np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return None
    return x


def _solve_lt(Lc, B):
    """Solve Lc X = B for a table B with one row per row of Lc. X is stored row by row.

    Lc is triangular, but the solver is the general one of np.linalg.solve. A triangular solver, as
    in _ut_tri, is faster and gives the same solution up to rounding. But the last digits of the
    scores would change, and with them, sometimes, the choice between two rules that are almost
    equal.
    """
    x, info = dgesv(Lc, B)[2:]
    if info != 0 or math.isnan(float(np.add.reduce(x, axis=None))):
        return np.linalg.solve(Lc, B)
    return np.ascontiguousarray(x)


def _chol_ut(A, pen):
    """Cholesky factor of A = Q'HQ + diag(pen).

    If this fails because A is singular or nearly, it is tried again with a small number added to
    the diagonal of A: 1e-8 times its trace, plus 1e-10.
    """
    try:
        return np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        return np.linalg.cholesky(A + np.eye(len(pen)) * (1e-08 * np.trace(A) + 1e-10))


def _spm(X, CT):
    """X @ C for a dense X and a sparse C, given ``CT`` = C' from _sorted_t."""
    return (CT @ X.T).T


def _spv(x, CT):
    """x @ C for a vector x and a sparse C, given ``CT`` = C' from _sorted_t."""
    return CT @ x


def _smm(A, X):
    """A @ X for a sparse A and a dense X."""
    return A @ X


def _ut(Q, h, pen, QT=None):
    """The matrix U' that measures what the columns of Q explain.

    U' = L^-1 Q'H, where L is the Cholesky factor of A = Q'HQ + diag(pen). For any column q,
    ||U'q||^2 = b'A^-1 b with b = Q'Hq.

    Q is rows x k, and U' is k x rows. ``QT`` is Q' stored row by row, if the caller has it.
    """
    hQT = (np.ascontiguousarray(Q.T) if QT is None else QT) * h
    A = Q.T @ hQT.T + np.diag(pen)
    Lc = _chol_ut(A, pen)
    return _solve_lt(Lc, hQT)


def _gs_add(E, r, m):
    """Add the direction of a vector m to an orthonormal basis (a Gram-Schmidt step).

    The basis is in the first r rows of E. The part of m along these rows is removed, twice because
    once leaves rounding errors. What is left is scaled to length 1 and written in row r. If less
    than 1e-7 of the length of m is left, m brings nothing new and E does not change.

    Returns the number of rows of the basis.
    """
    v = m - E[:r].T @ (E[:r] @ m)
    v -= E[:r].T @ (E[:r] @ v)
    nv = float(np.sqrt(v @ v))
    if nv > 1e-07 * float(np.sqrt(m @ m)):
        E[r] = v / nv
        r += 1
    return r


def _gs_basis(Q):
    """Orthonormal rows that span the columns of Q. A column that is a combination of earlier ones
    adds no row."""
    E = np.empty((Q.shape[1], Q.shape[0]))
    r = 0
    for j in range(Q.shape[1]):
        r = _gs_add(E, r, Q[:, j])
    return E[:r]


def _ridge_solve(G, c, pen):
    """Solve (G + diag(pen)) w = c.

    If the matrix is singular: the shortest of the least squares solutions.
    """
    A = G + np.diag(pen)
    try:
        return np.linalg.solve(A, c)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, c, rcond=None)[0]


def _ridge_chol(G, c, pen):
    """Solve (G + diag(pen)) w = c with a float32 factor, then correct the result in float64.

    Each correction solves again for what is left, c - A w, which is computed in float64. It stops
    when a correction is below 1e-10 of w. If this takes more than ``DUAL_REFINE`` corrections, or
    if the float32 factor fails, the whole solution is done in float64. None if that fails too.
    """
    A = G + np.diag(pen)
    fac, info = spotrf(A.astype(np.float32), lower=1, clean=0, overwrite_a=1)
    if info == 0:
        x = spotrs(fac, c.astype(np.float32), lower=1)[0].astype(np.float64)
        for _ in range(DUAL_REFINE):
            dx = spotrs(fac, (c - A @ x).astype(np.float32), lower=1)[0].astype(np.float64)
            x += dx
            if np.max(np.abs(dx)) <= 1e-10 * np.max(np.abs(x)):
                return x
    try:
        return cho_solve(cho_factor(A, lower=True, check_finite=False), c, check_finite=False)
    except (np.linalg.LinAlgError, ValueError):
        return None


def _float32_margin(r, fv):
    """Margin for a held-out loss r that comes from an approximate solution.

    ``fv`` holds the held-out predictions. The margin is ``FLOAT32_MARGIN`` * (|r| + ||fv||^2). It
    is a choice, not a proven bound. A comparison closer than this margin is made again with
    solutions in float64.
    """
    return FLOAT32_MARGIN * (abs(r) + float(fv @ fv))


def _sorted_t(C):
    """C' as a sparse matrix stored by rows, for _spm and _spv.

    The column numbers of each row are sorted, which fixes the order of the sums, and so their
    rounding.
    """
    CT = C.T.tocsr()
    CT.sort_indices()
    return CT


@functools.lru_cache(maxsize=1)
def _gemm_tile():
    """Number of rows T such that rows can be computed by groups of T with an unchanged rounding.

    BLAS computes a product A @ B by blocks of rows, and the last digits of a row depend on its
    place in the block. Take only the rows j T to (j + 1) T - 1 of A: with a good T, their product
    with B has exactly the digits of the full product. The search can then recompute some rows of a
    float32 product instead of all. T depends on the BLAS and on the processor, so it is found by
    trial, on three random products of different sizes.

    None if no size works, as with several threads. The search then skips this shortcut. T is found
    again in each fit, because the number of threads can change between two fits.
    """
    rng = np.random.default_rng(0)
    for T in (12, 8, 16, 4, 24, 6):
        ok = True
        for R, n, L in ((5 * T + 7, 700, 37), (9 * T, 60, 130), (3 * T + 1, 300, 9)):
            A = rng.standard_normal((R, n)).astype(np.float32)
            B = rng.random((n, L)).astype(np.float32)
            C = A @ B
            rows = np.unique(np.r_[T : 2 * T, (R // T - 1) * T : R])
            ok = ok and np.array_equal(np.ascontiguousarray(A[rows]) @ B, C[rows])
        if ok:
            return T
    return None


def _ut_tri(Q, h, pen, keep=False, QT=None):
    """_ut with a triangular solver: faster, and equal up to rounding.

    From ``BIG_ROWS`` rows on, U' is not computed. In its place comes the pair (Lc, hQ), with hQ =
    HQ: whoever needs a product U'X computes Lc^-1 (hQ'X), which costs less when X has few columns.

    With ``keep``, returns (U' or this pair, Lc, hQ).
    """
    if Q.shape[0] < BIG_ROWS and (not keep):
        hQT = (np.ascontiguousarray(Q.T) if QT is None else QT) * h
        A = Q.T @ hQT.T + np.diag(pen)
        Lc = _chol_ut(A, pen)
        if Lc.flags.f_contiguous:
            return solve_triangular(Lc, hQT, lower=True, check_finite=False)
        # Lc is stored by rows, so Lc.T is stored by columns, as LAPACK wants: no copy
        x, info = dtrtrs(Lc.T, hQT, lower=0, trans=1, unitdiag=0)
        if info != 0:
            return solve_triangular(Lc, hQT, lower=True, check_finite=False)
        return x
    hQ = Q * h[:, None]
    Lc = _chol_ut(Q.T @ hQ + np.diag(pen), pen)
    if Q.shape[0] >= BIG_ROWS:
        Ut = (Lc, hQ)
    else:
        Ut = solve_triangular(Lc, hQ.T, lower=True, check_finite=False)
    return (Ut, Lc, hQ) if keep else Ut


TRSM_BLOCK = 256
# Matrix size -> do the blocks of _chol_inv give the digits of cho_solve?
_TRSM_OK = {}


def _chol_inv(Lc):
    """A^-1 from the Cholesky factor Lc of A.

    The plain way is cho_solve on the identity matrix: Lc X = I, then Lc' Z = X. X is lower
    triangular, so for each block of ``TRSM_BLOCK`` columns the first system can start at the first
    row that is not zero.

    Matrices of at most ``TRSM_BLOCK`` rows are solved the plain way. Above, the first call for each
    size also computes the plain way. The blocks are used for this size only if both results were
    equal to the last digit.
    """
    n = Lc.shape[0]
    ok = _TRSM_OK.get(n)
    if n <= TRSM_BLOCK or ok is False:
        return cho_solve((Lc, True), np.eye(n))
    bs = TRSM_BLOCK
    X = np.zeros((n, n), order="F")
    for j0 in range(0, n, bs):
        X[j0:, j0 : j0 + bs] = dtrsm(1.0, Lc[j0:, j0:], np.eye(n - j0, min(bs, n - j0)), lower=1)
    Ki = dtrsm(1.0, Lc, X, lower=1, trans_a=1, overwrite_b=1)
    if ok is None:
        ref = cho_solve((Lc, True), np.eye(n))
        _TRSM_OK[n] = bool(
            np.array_equal(ref, Ki) and ref.flags.f_contiguous == Ki.flags.f_contiguous
        )
        return ref
    return Ki
