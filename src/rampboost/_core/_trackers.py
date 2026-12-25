"""Held-out losses along a path of rules, for every penalty.

The problem. The number of rules and the ridge penalty are chosen by cross-validation. A path is a
list of rules in the order in which they were found on the training rows of a fold. For each number
of rules k and each penalty alpha, the weights must be fitted on these rows, and the loss measured
on the rows held out. That is up to 100 x 8 fits per path. The simple version:

    Q = [1, m_1, ..., m_k]                  memberships on the training rows, Q_va on the others
    D = diag(PEN0, alpha, ..., alpha)       the constant is almost free
    regression:      theta = (Q'Q + D)^-1 Q'y
                     loss = ||y_va - Q_va theta||^2
    classification:  repeat until g'A^-1 g is close to 0, with F = Q theta, p = 1 / (1 + exp(-F)):
                         w = p (1 - p)                  weight of each row
                         g = Q'(p - y) + D theta        gradient
                         A = Q' diag(w) Q + D           second derivatives
                         theta = theta - A^-1 g         a Newton step
                     loss = sum of log(1 + exp(F_va)) - y_va F_va,  F_va = Q_va theta

Why a fast version. The next k only adds a column m to Q, so a row b and a corner c to A:

    b = Q' diag(w) m,    c = m' diag(w) m + alpha,    u = A^-1 b,    s = c - b'u

    new A^-1 = [ A^-1 + u u'/s    -u/s ]
               [    -u'/s          1/s ]

In regression w is 1, and this gives the exact solution. In classification w moves with theta, but
an old A^-1 still gives good steps: only the gradient has to be exact at the end.
A is computed again when g'A^-1 g, the "decrement", does not fall fast enough. It is about twice
what is left to gain on the training loss.

The classes do the same work with different means:

    _RegPath      regression, one fold, float32: only to stop a path early
    _LogitPath    classification, one fold
    _LogitPaths   classification, all folds and penalties at once
    _FastPaths    the same with float32 products and fewer steps. Each loss has an error estimate
    _LeanPaths    _FastPaths with less memory, and products in float64

The functions _sure_... compare losses known within an error. They answer only if the answer is the
same for every value within these errors, and raise _Unsure otherwise. The caller then computes the
doubtful losses more precisely.

``tests/test_core_ridge.py`` compares these losses with fits from scratch, and checks that the error
estimates hold.
"""

import math

import numpy as np
from scipy.linalg import solve_triangular
from scipy.linalg.lapack import dpotrf, dpotrs

from ._config import (
    EXP_RESET,
    EXP_STEP,
    FAST_SAFE,
    FAST_SLOW,
    FAST_TOL,
    LEAN_CAP,
    LEAN_TMP,
    LOOSE_TOL,
    LS_MIN,
    MAX_NEWTON,
    PATH_ITER,
    PATH_SLOW,
    PATH_TOL,
    PATHS_SLOW,
    PEN0,
    SMALL_RATIOS,
    SMALL_RATIOS_MAX_RULES,
)
from ._loss import _logloss_sum, _sig


class _LogitPath:
    """Held-out log losses of one path in one fold, for every penalty.

    ``add`` appends a rule. ``base`` is the loss without any rule. For each penalty, ``st`` holds
    [alpha, theta, F = Q theta, the Cholesky factor of A, the row weights w used in A].
    """

    def __init__(self, ytr, yva, alphas, kmax):
        n = ytr.size
        self.y, self.yv, self.k = (ytr, yva, 0)
        self.Q = np.empty((n, kmax + 1), order="F")
        self.Qv = np.empty((yva.size, kmax + 1), order="F")
        self.Q[:, 0] = 1.0
        self.Qv[:, 0] = 1.0
        p = float(np.clip(np.mean(ytr), 0.0001, 1.0 - 0.0001))
        b0 = math.log(p / (1.0 - p))
        self.base = _logloss_sum(yva, np.full(yva.size, b0))
        self.st = [[float(al), np.array([b0]), np.full(n, b0), None, None] for al in alphas]

    def add(self, ctr, cva):
        """Append a rule, given by its memberships on the training and held-out rows.

        Returns the held-out loss for every penalty. A is computed again if the decrement did not
        fall below ``PATH_SLOW`` times the one before. The step that follows is halved until the
        training loss does not rise.
        """
        k = self.k + 1
        self.k = k
        self.Q[:, k] = ctr
        self.Qv[:, k] = cva
        Q = self.Q[:, : k + 1]
        y = self.y
        tol = PATH_TOL * (1.0 + y.size)
        out = np.empty(len(self.st))
        for ai, s in enumerate(self.st):
            alpha, theta, F, L, w = s
            pen = np.full(k + 1, alpha)
            pen[0] = PEN0
            theta = np.append(theta, 0.0)
            p = _sig(F)
            g = Q.T @ (p - y) + pen * theta
            if L is not None:
                wr = w * ctr
                z = solve_triangular(L, Q[:, :k].T @ wr, lower=True, check_finite=False)
                rr = float(ctr @ wr) + alpha
                dd = rr - float(z @ z)
                L2 = None
                if dd > 1e-12 * rr:
                    L2 = np.zeros((k + 1, k + 1))
                    L2[:k, :k] = L
                    L2[k, :k] = z
                    L2[k, k] = math.sqrt(dd)
                L = L2
            last, fresh = (None, False)
            for _ in range(PATH_ITER):
                if L is None:
                    w = p * (1.0 - p)
                    Qw = Q * np.sqrt(w)[:, None]
                    H = Qw.T @ Qw
                    H[np.diag_indices_from(H)] += pen
                    L, info = dpotrf(H, lower=1, clean=1)
                    if info != 0:
                        H[np.diag_indices_from(H)] += 1e-10 * float(np.trace(H))
                        L, info = dpotrf(H, lower=1, clean=1)
                    last, fresh = (None, True)
                step = dpotrs(L, g, lower=1)[0]
                dec = float(g @ step)
                if not dec > tol:
                    break
                if last is not None and dec > PATH_SLOW * last:
                    L = None
                    continue
                if fresh:
                    obj = _logloss_sum(y, F) + 0.5 * float(np.dot(pen, theta * theta))
                    t = 1.0
                    while t >= 1e-06:
                        cand = theta - t * step
                        Fc = Q @ cand
                        if _logloss_sum(y, Fc) + 0.5 * float(np.dot(pen, cand * cand)) <= obj:
                            break
                        t *= 0.5
                    else:
                        break
                    theta, F = (cand, Fc)
                else:
                    theta = theta - step
                    F = Q @ theta
                p = _sig(F)
                g = Q.T @ (p - y) + pen * theta
                last, fresh = (dec, False)
            s[1], s[2], s[3], s[4] = (theta, F, L, w)
            out[ai] = _logloss_sum(self.yv, self.Qv[:, : k + 1] @ theta)
        return out


class _LogitPaths:
    """Held-out log losses of one path per fold, for all folds and penalties at once.

    ``folds`` holds pairs (training rows, held-out rows), ``alphas`` the penalties of each fold, and
    ``kmax`` the largest number of rules. ``F`` is the number of folds here, and ``A`` the number of
    penalties. The first axis of the arrays is the fold. The arrays that depend on the penalty have
    it as their second axis. Shorter folds are padded with zeros: a row of zeros in Q changes
    neither g nor A, and ``Rv`` is 0 for the padded held-out rows.

        Q, QT, Qv        design on the training rows, its transpose, design on the held-out rows
        Y, Yv, tol       targets of these rows. The steps stop when the decrement is below ``tol``

    and with one entry per penalty:

        theta, Fx, P     the weights, Q theta and p
        Ex, nexp         exp(-Q theta), and the number of times it was updated by _move without exp
        Hi, ok, W        A^-1, whether it can be used, and the row weights it was computed with
    """

    def __init__(self, folds, y, alphas, kmax):
        F, A = (len(folds), len(alphas[0]))
        self.F, self.A, self.k = (F, A, 0)
        ntr = np.array([len(tr) for tr, _ in folds])
        nva = np.array([len(va) for _, va in folds])
        n, nv = (int(ntr.max()), int(nva.max()))
        self.n_tr, self.n_va = (ntr, nva)
        self.Q = np.zeros((F, n, kmax + 1))
        self.QT = np.zeros((F, kmax + 1, n))
        self.Qv = np.zeros((F, nv, kmax + 1))
        self.Y = np.zeros((F, n))
        self.Yv = np.zeros((F, nv))
        self.Rv = np.zeros((F, nv))
        b0 = np.zeros(F)
        self.base = np.zeros(F)
        for f, (tr, va) in enumerate(folds):
            self.Q[f, : len(tr), 0] = 1.0
            self.QT[f, 0, : len(tr)] = 1.0
            self.Qv[f, : len(va), 0] = 1.0
            self.Y[f, : len(tr)] = y[tr]
            self.Yv[f, : len(va)] = y[va]
            self.Rv[f, : len(va)] = 1.0
            p = float(np.clip(np.mean(y[tr]), 0.0001, 1.0 - 0.0001))
            b0[f] = math.log(p / (1.0 - p))
            self.base[f] = _logloss_sum(y[va], np.full(len(va), b0[f]))
        self.alpha = np.array(alphas, dtype=np.float64)
        self.theta = np.zeros((F, A, kmax + 1))
        self.theta[:, :, 0] = b0[:, None]
        self.Fx = np.matmul(self.theta[:, :, :1], self.QT[:, :1, :])
        with np.errstate(over="ignore"):
            self.Ex = np.exp(-self.Fx)
        self.P = 1.0 / (1.0 + self.Ex)
        self.nexp = np.zeros((F, A), dtype=int)
        self.Hi = np.zeros((F, A, kmax + 1, kmax + 1))
        self.ok = np.zeros((F, A), dtype=bool)
        self.W = np.zeros((F, A, n))
        self.tol = PATH_TOL * (1.0 + ntr)

    def _move(self, fi, ai, Fn):
        """Store Q theta = ``Fn`` for the pairs (fold, penalty) in ``fi`` and ``ai``, and update p.

        If no value moved by more than ``EXP_STEP``, exp(-Fn) is the old exponential times the
        Taylor polynomial of degree 5 of exp, whose relative error is below 1e-15 here. After
        ``EXP_RESET`` such updates in a row, exp is called again.
        """
        D = self.Fx[fi, ai] - Fn
        small = (np.max(np.abs(D), axis=1) <= EXP_STEP) & (self.nexp[fi, ai] < EXP_RESET)
        E = np.empty_like(Fn)
        if small.any():
            d = D[small]
            E[small] = self.Ex[fi[small], ai[small]] * (
                1.0 + d * (1.0 + d * (0.5 + d * (1.0 / 6.0 + d * (1.0 / 24.0 + d * (1.0 / 120.0)))))
            )
        big = ~small
        if big.any():
            with np.errstate(over="ignore"):
                E[big] = np.exp(-Fn[big])
        self.nexp[fi, ai] = np.where(small, self.nexp[fi, ai] + 1, 0)
        self.Ex[fi, ai] = E
        self.Fx[fi, ai] = Fn
        self.P[fi, ai] = 1.0 / (1.0 + E)

    def add(self, ctr, cva, alive):
        """Append one rule per fold, and return the held-out losses (folds x penalties).

        ``ctr`` and ``cva`` hold the memberships of the new rule of each fold on its training and
        held-out rows, padded with zeros. ``alive`` marks the folds whose path goes on; the losses
        of the others must be ignored.

        A step that raises the decrement is halved. A is computed again if the decrement did not
        fall below ``PATHS_SLOW`` times the one before. With more than ``SMALL_RATIOS_MAX_RULES``
        rules, the ``SMALL_RATIOS`` smallest penalties are no longer computed, and their loss is
        infinite.
        """
        F, A = (self.F, self.A)
        k = self.k + 1
        self.k = k
        self.Q[:, :, k] = ctr
        self.QT[:, k, :] = ctr
        self.Qv[:, :, k] = cva
        Qk, QkT = (self.Q[:, :, : k + 1], self.QT[:, : k + 1, :])
        pen = np.empty((F, A, k + 1))
        pen[:, :, 0] = PEN0
        pen[:, :, 1:] = self.alpha[:, :, None]
        th, Hi, P = (self.theta[:, :, : k + 1], self.Hi, self.P)
        wq = self.W * ctr[:, None, :]
        b = np.matmul(wq, self.Q[:, :, :k])
        c = np.einsum("fan,fn->fa", wq, ctr) + self.alpha
        Hb = np.matmul(Hi[:, :, :k, :k], b[..., None])[..., 0]
        s = c - np.einsum("fak,fak->fa", b, Hb)
        good = self.ok & (s > 1e-12 * c)
        s = np.where(good, s, 1.0)
        Hi[:, :, :k, :k] += Hb[..., :, None] * Hb[..., None, :] * (good / s)[..., None, None]
        Hi[:, :, :k, k] = -Hb / s[..., None]
        Hi[:, :, k, :k] = -Hb / s[..., None]
        Hi[:, :, k, k] = 1.0 / s
        self.ok = good
        Hik = Hi[:, :, : k + 1, : k + 1]
        G = np.matmul(P - self.Y[:, None, :], Qk) + pen * th
        active = np.repeat(np.asarray(alive, dtype=bool)[:, None], A, axis=1)
        if k > SMALL_RATIOS_MAX_RULES:
            active[:, :SMALL_RATIOS] = False
        last = np.full((F, A), np.inf)
        prev = th.copy()
        prev_dec = np.full((F, A), np.inf)
        stp = np.zeros_like(th)
        t = np.ones((F, A))
        d = np.arange(k + 1)
        for _ in range(PATH_ITER):
            need = active & ~self.ok
            if need.any():
                ni, na = np.nonzero(need)
                w = P[ni, na] * (1.0 - P[ni, na])
                self.W[ni, na] = w
                Qw = Qk[ni] * np.sqrt(w)[:, :, None]
                H = np.matmul(Qw.transpose(0, 2, 1), Qw)
                H[:, d, d] += pen[ni, na]
                Hik[ni, na] = np.linalg.inv(H)
                self.ok[ni, na] = True
                last[ni, na] = np.inf
                prev_dec[ni, na] = np.inf
            step = np.matmul(Hik, G[..., None])[..., 0]
            dec = np.einsum("fak,fak->fa", G, step)
            up = active & (dec > prev_dec) & (t > LS_MIN)
            if up.any():
                t[up] *= 0.5
                th[up] = prev[up] - t[up][:, None] * stp[up]
                ui, ua = np.nonzero(up)
                Fn = np.matmul(th[ui, ua][:, None, :], QkT[ui])[:, 0, :]
                self._move(ui, ua, Fn)
                G = np.matmul(P - self.Y[:, None, :], Qk) + pen * th
                continue
            active &= dec > self.tol[:, None]
            slow = active & (dec > PATHS_SLOW * last)
            if slow.any():
                self.ok[slow] = False
                continue
            if not active.any():
                break
            gi, ga = np.nonzero(active)
            prev[gi, ga] = th[gi, ga]
            prev_dec[gi, ga] = dec[gi, ga]
            stp[gi, ga] = step[gi, ga]
            t[gi, ga] = 1.0
            last[gi, ga] = dec[gi, ga]
            th[gi, ga] -= step[gi, ga]
            Fn = np.matmul(th, QkT)
            self._move(gi, ga, Fn[gi, ga])
            G = np.matmul(P - self.Y[:, None, :], Qk) + pen * th
        Fv = np.matmul(th, self.Qv[:, :, : k + 1].transpose(0, 2, 1))
        out = np.sum(
            (np.logaddexp(0.0, Fv) - self.Yv[:, None, :] * Fv) * self.Rv[:, None, :], axis=2
        )
        if k > SMALL_RATIOS_MAX_RULES:
            out[:, :SMALL_RATIOS] = np.inf
        return out


class _RegPath:
    """Held-out squared errors of one path in one fold, for every penalty, in float32.

    They only decide when a path stops growing. The losses that choose the model are computed again
    in float64. For each penalty, with Q'Q + D = L L':

        Li = L^-1        a new rule m adds the row [-l'L^-1 / d, 1 / d]
                         with l = L^-1 Q'm and d^2 = m'm + alpha - l'l
        z = L^-1 Q'y     the weights are theta = Li'z

    ``base`` is the loss without any rule.
    """

    def __init__(self, cfg, ytr, yva, alphas):
        self.cfg = cfg
        n, nv = (len(ytr), len(yva))
        k1 = cfg.max_rules + 1
        self.ytr, self.yva = (ytr, yva)
        self.al = np.array(alphas, dtype=np.float64)
        self.Q = np.empty((k1, n), dtype=np.float32)
        self.Qv = np.empty((k1, nv), dtype=np.float32)
        self.Q[0] = self.Qv[0] = 1.0
        na = len(alphas)
        self.Li = np.zeros((na, k1, k1))
        self.z = np.zeros((na, k1))
        d0 = math.sqrt(n + PEN0)
        self.Li[:, 0, 0] = 1.0 / d0
        self.z[:, 0] = float(ytr.sum()) / d0
        self.k = 1
        self.base = float(np.sum((yva - self.z[0, 0] / d0) ** 2))

    def add(self, q, qv):
        """Append a rule, given by its memberships on the training and held-out rows.

        Returns the held-out squared error for every penalty.
        """
        k = self.k
        a = self.Q[:k] @ q.astype(np.float32)
        qq = float(q @ q)
        c = float(q @ self.ytr)
        self.Q[k] = q
        self.Qv[k] = qv
        Li = self.Li[:, :k, :k]
        l = Li @ a
        d = np.sqrt(np.maximum(qq + self.al - np.einsum("ak,ak->a", l, l), PEN0 * (qq + self.al)))
        self.z[:, k] = (c - np.einsum("ak,ak->a", l, self.z[:, :k])) / d
        self.Li[:, k, :k] = -(l[:, None, :] @ Li)[:, 0, :] / d[:, None]
        self.Li[:, k, k] = 1.0 / d
        self.k = k = k + 1
        th = (self.z[:, None, :k] @ self.Li[:, :k, :k])[:, 0, :]
        r = self.yva[None, :] - th.astype(np.float32) @ self.Qv[:k]
        return np.einsum("av,av->a", r, r)


class _Unsure(Exception):
    """A comparison cannot be settled within the errors.

    ``mask`` marks the losses to compute more precisely. None if this is not known.
    """

    def __init__(self, mask=None):
        super().__init__()
        self.mask = mask


class _FastPaths(_LogitPaths):
    """_LogitPaths with float32 products and a looser stop. Each loss comes with an error estimate.

    ``tol_l`` is the stop of the steps, ``tol_f`` the tighter one of ``refine``. ``hist`` holds the
    weights after each rule. ``bad`` is set if some steps did not end or gave infinite numbers:
    nothing can then be trusted. ``Q32``, ``QT32`` and ``Y32`` are float32 copies.

    The error estimate. Let theta* be the exact weights, g the training gradient at theta and v the
    gradient of the held-out loss at theta. To first order, theta - theta* = A^-1 g, so by the
    Cauchy-Schwarz inequality

        |loss(theta) - loss(theta*)| = |v'A^-1 g| <= sqrt(v'A^-1 v) sqrt(g'A^-1 g)

    The estimate is ``FAST_SAFE`` times this, to cover the higher orders and an A^-1 that is a bit
    old. sqrt(g'A^-1 g) is increased by the square root of the tolerance of _LogitPaths. The losses
    are therefore comparable with those of _LogitPaths too.
    """

    def __init__(self, folds, y, alphas, kmax):
        super().__init__(folds, y, alphas, kmax)
        self.tol_f = FAST_TOL * (1.0 + self.n_tr)
        self.tol_l = max(LOOSE_TOL, FAST_TOL) * (1.0 + self.n_tr)
        self.bad = False
        self.hist = []
        self.Q32 = np.zeros(self.Q.shape, dtype=np.float32)
        self.QT32 = np.zeros(self.QT.shape, dtype=np.float32)
        self.Q32[:, :, 0] = self.Q[:, :, 0]
        self.QT32[:, 0, :] = self.QT[:, 0, :]
        self.Y32 = self.Y.astype(np.float32)

    def _upd(self, mask, th, pen, G):
        """Compute p and the gradient G again for the pairs (fold, penalty) in ``mask``.

        Folds with the same penalties to update are multiplied together.
        """
        k1 = th.shape[2]
        groups = {}
        for f, row in enumerate(mask.tolist()):
            if any(row):
                groups.setdefault(tuple(row), []).append(f)
        with np.errstate(over="ignore"):
            for row, fs in groups.items():
                if all(row):
                    r = slice(None)
                else:
                    r = [a for a, on in enumerate(row) if on]
                if len(fs) > 1 and sum(row) > 1:
                    fa = np.array(fs)
                    if isinstance(r, slice):
                        ix = (fa,)
                    else:
                        ix = (fa[:, None], np.array(r)[None, :])
                    thr = th[ix]
                    E = np.exp(-np.matmul(thr.astype(np.float32), self.QT32[fa, :k1]))
                    E += 1.0
                    Pr = np.reciprocal(E, out=E)
                    self.P[ix] = Pr
                    Pr -= self.Y32[fa][:, None, :]
                    G[ix] = np.matmul(Pr, self.Q32[fa, :, :k1]) + pen[ix] * thr
                    continue
                for f in fs:
                    E = np.exp(-(th[f, r].astype(np.float32) @ self._qt32(f, k1)))
                    E += 1.0
                    Pr = np.reciprocal(E, out=E)
                    self.P[f, r] = Pr
                    Pr -= self.Y32[f]
                    G[f, r] = Pr @ self.Q32[f, :, :k1] + pen[f, r] * th[f, r]

    def _qt32(self, f, k1):
        """Q' of fold f in float32, for its first ``k1`` columns."""
        return self.QT32[f, :k1]

    def _hess(self, Qk, ni, na, w, pen, Hik, d):
        """Compute A^-1 for the pairs (fold, penalty) in ``ni`` and ``na``.

        ``w`` holds the row weights, and ``d`` the places on a diagonal of A.
        """
        Qw = Qk[ni] * np.sqrt(w)[:, :, None]
        H = np.matmul(Qw.transpose(0, 2, 1), Qw)
        H[:, d, d] += pen[ni, na]
        Hik[ni, na] = np.linalg.inv(H)

    def _put(self, k, ctr, cva):
        """Store the memberships of rule k."""
        self.Q[:, :, k] = ctr
        self.QT[:, k, :] = ctr
        self.Qv[:, :, k] = cva
        self.Q32[:, :, k] = ctr
        self.QT32[:, k, :] = ctr

    def add(self, ctr, cva, alive):
        """Append one rule per fold: see _LogitPaths.add.

        Returns the held-out losses and their error estimates (folds x penalties).
        """
        F, A = (self.F, self.A)
        k = self.k + 1
        self.k = k
        self._put(k, ctr, cva)
        Qk = self.Q[:, :, : k + 1]
        pen = np.empty((F, A, k + 1))
        pen[:, :, 0] = PEN0
        pen[:, :, 1:] = self.alpha[:, :, None]
        th, Hi, P = (self.theta[:, :, : k + 1], self.Hi, self.P)
        tolp = np.repeat(self.tol_l[:, None], A, axis=1)
        wq = self.W * ctr[:, None, :]
        b = np.matmul(wq, self.Q[:, :, :k])
        c = np.einsum("fan,fn->fa", wq, ctr) + self.alpha
        Hb = np.matmul(Hi[:, :, :k, :k], b[..., None])[..., 0]
        s = c - np.einsum("fak,fak->fa", b, Hb)
        good = self.ok & (s > 1e-12 * c)
        s = np.where(good, s, 1.0)
        Hi[:, :, :k, :k] += Hb[..., :, None] * Hb[..., None, :] * (good / s)[..., None, None]
        Hi[:, :, :k, k] = -Hb / s[..., None]
        Hi[:, :, k, :k] = -Hb / s[..., None]
        Hi[:, :, k, k] = 1.0 / s
        self.ok = good
        Hik = Hi[:, :, : k + 1, : k + 1]
        active = np.repeat(np.asarray(alive, dtype=bool)[:, None], A, axis=1)
        if k > SMALL_RATIOS_MAX_RULES:
            active[:, :SMALL_RATIOS] = False
        G = np.zeros((F, A, k + 1))
        live = np.flatnonzero(alive)
        Q32k = self.Q32[:, :, : k + 1]
        if live.size == F:
            G = np.matmul((P - self.Y[:, None, :]).astype(np.float32), Q32k) + pen * th
        else:
            G[live] = (
                np.matmul((P[live] - self.Y[live, None, :]).astype(np.float32), Q32k[live])
                + pen[live] * th[live]
            )
        last = np.full((F, A), np.inf)
        prev = th.copy()
        prev_dec = np.full((F, A), np.inf)
        stp = np.zeros_like(th)
        t = np.ones((F, A))
        decf = np.zeros((F, A))
        d = np.arange(k + 1)
        for _ in range(PATH_ITER):
            need = active & ~self.ok
            if need.any():
                ni, na = np.nonzero(need)
                w = P[ni, na] * (1.0 - P[ni, na])
                self.W[ni, na] = w
                self._hess(Qk, ni, na, w, pen, Hik, d)
                self.ok[ni, na] = True
                last[ni, na] = np.inf
                prev_dec[ni, na] = np.inf
            step = np.matmul(Hik, G[..., None])[..., 0]
            dec = np.einsum("fak,fak->fa", G, step)
            up = active & (dec > prev_dec) & (t > LS_MIN)
            if up.any():
                t[up] *= 0.5
                th[up] = prev[up] - t[up][:, None] * stp[up]
                self._upd(up, th, pen, G)
                continue
            done = active & ~(dec > tolp)
            decf[done] = dec[done]
            active &= ~done
            slow = active & (dec > FAST_SLOW * last)
            if slow.any():
                self.ok[slow] = False
                continue
            if not active.any():
                break
            gi, ga = np.nonzero(active)
            prev[gi, ga] = th[gi, ga]
            prev_dec[gi, ga] = dec[gi, ga]
            stp[gi, ga] = step[gi, ga]
            t[gi, ga] = 1.0
            last[gi, ga] = dec[gi, ga]
            th[gi, ga] -= step[gi, ga]
            self._upd(active, th, pen, G)
        else:
            self.bad = True
        Qvk = self.Qv[:, :, : k + 1]
        Fv = np.matmul(th, Qvk.transpose(0, 2, 1))
        lv = np.sum(
            (np.logaddexp(0.0, Fv) - self.Yv[:, None, :] * Fv) * self.Rv[:, None, :], axis=2
        )
        gv = np.matmul((_sig(Fv) - self.Yv[:, None, :]) * self.Rv[:, None, :], Qvk)
        gh = np.einsum("fak,fak->fa", gv, np.matmul(Hik, gv[..., None])[..., 0])
        if not (np.all(np.isfinite(lv)) and np.all(np.isfinite(gh))):
            self.bad = True
        err = FAST_SAFE * np.sqrt(np.maximum(gh, 0.0)) * (
            np.sqrt(np.maximum(decf, 0.0)) + np.sqrt(self.tol)[:, None]
        ) + 1e-12 * np.abs(lv)
        if k > SMALL_RATIOS_MAX_RULES:
            lv[:, :SMALL_RATIOS] = np.inf
            err[:, :SMALL_RATIOS] = 0.0
        self.hist.append(th.copy())
        return (lv, err)

    def refine(self, f, a, k):
        """Compute one loss more precisely: fold f, penalty number a, first k rules.

        Newton steps in float64 from the weights in ``hist``, with a new A at each step. Returns the
        loss and its error estimate, or None if the steps fail.
        """
        n, nv = (int(self.n_tr[f]), int(self.n_va[f]))
        Q = self.Q[f, :n, : k + 1]
        Qv = self.Qv[f, :nv, : k + 1]
        y, yv = (self.Y[f, :n], self.Yv[f, :nv])
        pen = np.full(k + 1, float(self.alpha[f, a]))
        pen[0] = PEN0
        th = np.array(self.hist[k - 1][f, a], dtype=np.float64)
        F = Q @ th
        obj = _logloss_sum(y, F) + 0.5 * float(np.dot(pen, th * th))
        dec, Hi = (np.inf, None)
        for _ in range(MAX_NEWTON):
            p = _sig(F)
            g = Q.T @ (p - y) + pen * th
            H = (Q * (p * (1.0 - p))[:, None]).T @ Q
            H[np.diag_indices_from(H)] += pen
            try:
                Hi = np.linalg.inv(H)
            except np.linalg.LinAlgError:
                return None
            step = Hi @ g
            dec = float(g @ step)
            if not dec > self.tol_f[f]:
                break
            t = 1.0
            while t >= 1e-06:
                cand = th - t * step
                Fc = Q @ cand
                oc = _logloss_sum(y, Fc) + 0.5 * float(np.dot(pen, cand * cand))
                if oc <= obj:
                    break
                t *= 0.5
            else:
                return None
            th, F, obj = (cand, Fc, oc)
        else:
            return None
        Fv = Qv @ th
        lv = _logloss_sum(yv, Fv)
        gv = Qv.T @ (_sig(Fv) - yv)
        gh = float(gv @ (Hi @ gv))
        err = FAST_SAFE * math.sqrt(max(gh, 0.0)) * (
            math.sqrt(max(dec, 0.0)) + math.sqrt(float(self.tol[f]))
        ) + 1e-12 * abs(lv)
        if not (math.isfinite(lv) and math.isfinite(err)):
            return None
        return (lv, err)


def _widen(A, c):
    """A copy of A with c columns on its last axis. The new ones hold zeros."""
    B = np.zeros(A.shape[:2] + (c,), dtype=A.dtype)
    B[:, :, : A.shape[2]] = A
    return B


class _LeanPaths(_FastPaths):
    """_FastPaths with less memory, for many rows.

    The training memberships exist only once, in float64. The functions that grow the paths write
    them directly in ``Q``, through ``store``. Columns are added when they are needed, not all at
    the start.

    ``Q32`` is ``Q`` itself. So the products are in float64, although some of their factors are
    rounded to float32 first. What stays of _FastPaths is its looser stop and its error estimates.
    """

    def __init__(self, folds, y, alphas, kmax):
        F, A = (len(folds), len(alphas[0]))
        self.F, self.A, self.k, self.kmax = (F, A, 0, kmax)
        ntr = np.array([len(tr) for tr, _ in folds])
        nva = np.array([len(va) for _, va in folds])
        n, nv = (int(ntr.max()), int(nva.max()))
        self.n_tr, self.n_va = (ntr, nva)
        self.cap = int(min(kmax + 1, LEAN_CAP))
        self.Q = np.zeros((F, n, self.cap))
        self.Q32 = self.Q
        self.Qv = np.zeros((F, nv, self.cap))
        self.Y = np.zeros((F, n))
        self.Yv = np.zeros((F, nv))
        self.Rv = np.zeros((F, nv))
        b0 = np.zeros(F)
        self.base = np.zeros(F)
        for f, (tr, va) in enumerate(folds):
            self.Q[f, : len(tr), 0] = 1.0
            self.Qv[f, : len(va), 0] = 1.0
            self.Y[f, : len(tr)] = y[tr]
            self.Yv[f, : len(va)] = y[va]
            self.Rv[f, : len(va)] = 1.0
            p = float(np.clip(np.mean(y[tr]), 0.0001, 1.0 - 0.0001))
            b0[f] = math.log(p / (1.0 - p))
            self.base[f] = _logloss_sum(y[va], np.full(len(va), b0[f]))
        self.alpha = np.array(alphas, dtype=np.float64)
        self.theta = np.zeros((F, A, kmax + 1))
        self.theta[:, :, 0] = b0[:, None]
        Fx = np.repeat((b0[:, None] * self.Q[:, :, 0])[:, None, :], A, axis=1)
        self.P = 1.0 / (1.0 + np.exp(-Fx))
        self.Hi = np.zeros((F, A, kmax + 1, kmax + 1))
        self.ok = np.zeros((F, A), dtype=bool)
        self.W = np.zeros((F, A, n))
        self.tol = PATH_TOL * (1.0 + ntr)
        self.tol_f = FAST_TOL * (1.0 + self.n_tr)
        self.tol_l = max(LOOSE_TOL, FAST_TOL) * (1.0 + self.n_tr)
        self.bad = False
        self.hist = []
        self.Y32 = self.Y.astype(np.float32)

    def need(self, k):
        """Make room for k columns."""
        if k > self.cap:
            c = int(min(self.kmax + 1, max(k, self.cap + LEAN_CAP // 2)))
            self.Q = _widen(self.Q, c)
            self.Q32 = self.Q
            self.Qv = _widen(self.Qv, c)
            self.cap = c

    def store(self, f, n):
        """A function of k that gives the first k columns of Q to write in.

        They are those of fold f, for its n training rows.
        """

        def view(k):
            self.need(k)
            return self.Q[f, :n, :k]

        return view

    def _qt32(self, f, k1):
        return self.Q32[f, :, :k1].T

    def _upd(self, mask, th, pen, G):
        k1 = th.shape[2]
        with np.errstate(over="ignore"):
            for f, row in enumerate(mask.tolist()):
                if not any(row):
                    continue
                if all(row):
                    r = slice(None)
                else:
                    r = [a for a, on in enumerate(row) if on]
                E = np.exp(-(th[f, r].astype(np.float32) @ self._qt32(f, k1)))
                E += 1.0
                Pr = np.reciprocal(E, out=E)
                self.P[f, r] = Pr
                Pr -= self.Y32[f]
                G[f, r] = Pr @ self.Q32[f, :, :k1] + pen[f, r] * th[f, r]

    def _hess(self, Qk, ni, na, w, pen, Hik, d):
        """A^-1 by small groups, so that the temporary arrays stay near ``LEAN_TMP`` bytes."""
        c = max(1, int(LEAN_TMP // (8 * Qk.shape[1] * Qk.shape[2])))
        for s in range(0, ni.size, c):
            _FastPaths._hess(self, Qk, ni[s : s + c], na[s : s + c], w[s : s + c], pen, Hik, d)

    def _put(self, k, ctr, cva):
        """Store the held-out memberships of rule k. The training ones are already in Q."""
        self.Qv[:, :, k] = cva


def _copy_fold(src, dst, f):
    """Copy all that ``src`` knows about fold f to ``dst``.

    Both follow paths on the same folds, with the same penalties and number of rules. This serves
    when two paths with the same first rules part ways: until then, only one of them did the work.
    """
    dst.Q[f] = src.Q[f]
    dst.QT[f] = src.QT[f]
    dst.Qv[f] = src.Qv[f]
    dst.theta[f] = src.theta[f]
    dst.Fx[f] = src.Fx[f]
    dst.Ex[f] = src.Ex[f]
    dst.P[f] = src.P[f]
    dst.nexp[f] = src.nexp[f]
    dst.Hi[f] = src.Hi[f]
    dst.ok[f] = src.ok[f]
    dst.W[f] = src.W[f]
    if isinstance(dst, _FastPaths):
        dst.Q32[f] = src.Q32[f]
        dst.QT32[f] = src.QT32[f]
        for hd, hs in zip(dst.hist, src.hist):
            hd[f] = hs[f]


def _sure_all_gt(x, ex, t, et):
    """True if every x > t, for x and t known within ``ex`` and ``et``.

    False if one x is surely below t. _Unsure otherwise.
    """
    d = x - t
    m = ex + et
    if np.any(d < -m):
        return False
    if np.all(d > m):
        return True
    raise _Unsure(~(d > m))


def _sure_argmin(tot, et, pos):
    """Check that ``pos`` is the place of the smallest total, for totals known within ``et``.

    Totals exactly equal to the smallest one are not rivals. _Unsure if another total could be
    smaller.
    """
    b = float(tot[pos])
    gap = tot - b
    if not np.all(np.isfinite(et)):
        raise _Unsure
    rival = (gap <= et + float(et[pos])) & (tot != b)
    if np.any(rival):
        rival[pos] = True
        raise _Unsure(rival)


def _sure_select(loss, err, thr, ethr, coarse_rows):
    """The setting, the number of rules and the penalty to use, for losses known within ``err``.

    ``loss`` has the axes (setting, number of rules, penalty). The smallest number of rules with a
    loss of at most ``thr`` (known within ``ethr``) is taken. Among the losses that reach ``thr`` at
    this number, the smallest wins, but if a setting of ``coarse_rows`` (those with the coarse
    ramps) is among them, only these compete.

    Returns their positions on the three axes. _Unsure if the errors leave a doubt.
    """
    d = thr - loss
    m = err + ethr
    yes = d > m
    no = d < -m
    k_i = None
    for k in range(loss.shape[1]):
        if no[:, k, :].all():
            continue
        if not (yes[:, k, :] | no[:, k, :]).all():
            mask = np.zeros(loss.shape, dtype=bool)
            mask[:, k, :] = ~(yes[:, k, :] | no[:, k, :])
            raise _Unsure(mask)
        k_i = k
        break
    if k_i is None:
        raise _Unsure
    sub = np.where(yes[:, k_i, :], loss[:, k_i, :], np.inf)
    es = err[:, k_i, :]
    if coarse_rows.any() and np.isfinite(sub[coarse_rows]).any():
        sub[~coarse_rows] = np.inf
    c_i, a_i = np.unravel_index(int(np.argmin(sub)), sub.shape)
    fin = np.isfinite(sub)
    try:
        _sure_argmin(np.where(fin, sub, np.inf), np.where(fin, es, 0.0), (c_i, a_i))
    except _Unsure as u:
        if u.mask is None:
            raise
        mask = np.zeros(loss.shape, dtype=bool)
        mask[:, k_i, :] = u.mask
        raise _Unsure(mask) from None
    return (int(c_i), k_i, int(a_i))
