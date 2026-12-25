import functools
import math

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.linalg.blas import dtrsm
from scipy.linalg.lapack import dgesv, dtrtrs, spotrf, spotrs

from ._config import BIG_ROWS, DUAL_REFINE, S4_REL


def _solve1(H, g):
    """np.linalg.solve(H, g) for a vector g, same bits (the same LAPACK dgesv, called
    without numpy's copies); None where np.linalg.solve raises LinAlgError."""
    x, info = dgesv(H, g)[2:]
    if info != 0 or math.isnan(float(np.add.reduce(x))):
        try:
            return np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return None
    return x


def _solve_lt(Lc, B):
    """np.linalg.solve(Lc, B) (B: k x n), same bits and C order (see _solve1)."""
    x, info = dgesv(Lc, B)[2:]
    if info != 0 or math.isnan(float(np.add.reduce(x, axis=None))):
        return np.linalg.solve(Lc, B)
    return np.ascontiguousarray(x)


def _chol_ut(A, pen):
    try:
        return np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        return np.linalg.cholesky(A + np.eye(len(pen)) * (1e-08 * np.trace(A) + 1e-10))


def _spm(X, CT):
    return (CT @ X.T).T


def _spv(x, CT):
    return CT @ x


def _smm(A, X):
    return A @ X


def _ut(Q, h, pen, QT=None):
    """Return U' (k x n) with ||U'q||^2 = b'A^-1 b, b = Q'Hq, A = Q'HQ + diag(pen).
    QT: Q' contiguous, if at hand (the products and solves are those of np.linalg)."""
    hQT = (np.ascontiguousarray(Q.T) if QT is None else QT) * h
    A = Q.T @ hQT.T + np.diag(pen)
    Lc = _chol_ut(A, pen)
    return _solve_lt(Lc, hQT)


def _gs_add(E, r, m):
    """Gram-Schmidt step (twice) on the rows E[:r]; returns the new row count."""
    v = m - E[:r].T @ (E[:r] @ m)
    v -= E[:r].T @ (E[:r] @ v)
    nv = float(np.sqrt(v @ v))
    if nv > 1e-07 * float(np.sqrt(m @ m)):
        E[r] = v / nv
        r += 1
    return r


def _gs_basis(Q):
    """Orthonormal rows spanning the columns of Q."""
    E = np.empty((Q.shape[1], Q.shape[0]))
    r = 0
    for j in range(Q.shape[1]):
        r = _gs_add(E, r, Q[:, j])
    return E[:r]


def _ridge_solve(G, c, pen):
    A = G + np.diag(pen)
    try:
        return np.linalg.solve(A, c)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, c, rcond=None)[0]


def _ridge_chol(G, c, pen):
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


def _s4_err(r, fv):
    return S4_REL * (abs(r) + float(fv @ fv))


def _sorted_t(C):
    """C' in csr with sorted indices (for _spm / _spv)."""
    CT = C.T.tocsr()
    CT.sort_indices()
    return CT


@functools.lru_cache(maxsize=1)
def _gemm_tile():
    """Row tile T: aligned row tiles of A @ B keep the bits of the full product.

    None if no size does, as with several threads. Then the search skips a shortcut."""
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
    """_ut by a triangular solve; (Lc, hQ) past BIG_ROWS (_search_hb)."""
    if Q.shape[0] < BIG_ROWS and (not keep):
        hQT = (np.ascontiguousarray(Q.T) if QT is None else QT) * h
        A = Q.T @ hQT.T + np.diag(pen)
        Lc = _chol_ut(A, pen)
        if Lc.flags.f_contiguous:
            return solve_triangular(Lc, hQT, lower=True, check_finite=False)
        x, info = dtrtrs(Lc.T, hQT, lower=0, trans=1, unitdiag=0)
        if info != 0:
            return solve_triangular(Lc, hQT, lower=True, check_finite=False)
        return x
    hQ = Q * h[:, None]
    A = Q.T @ hQ + np.diag(pen)
    try:
        Lc = np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        Lc = np.linalg.cholesky(A + np.eye(len(pen)) * (1e-08 * np.trace(A) + 1e-10))
    if Q.shape[0] >= BIG_ROWS:
        Ut = (Lc, hQ)
    else:
        Ut = solve_triangular(Lc, hQ.T, lower=True, check_finite=False)
    return (Ut, Lc, hQ) if keep else Ut


TRSM_BLOCK = 256
_TRSM_OK = {}


def _chol_inv(Lc):
    """cho_solve((Lc, True), I), first solve by blocks (same bits, checked)."""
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
