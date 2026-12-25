"""A smaller basis for the candidate conditions, and limits on the scores computed in it.

The problem. The search multiplies its data by the memberships of every candidate condition (called
a label here), a matrix Phi with one row per data row and one column per label. With the fine ramps,
a column of the data can give 54 labels: 27 ramps between 11 points, each in the versions ``high``
and ``low``. These 54 columns are all weighted sums of the same 10 unit ramps and of a constant.

A unit ramp rises from 0 to 1 between two neighbouring points k_s and k_(s+1) of a column, and stays
at 1 after that. (The names of this file call it a hat.) The simple version:

    H_0 = 1    and    H_s(x) = clip((x - k_s) / (k_(s+1) - k_s), 0, 1)
    high(a..b) = sum over s of c_s H_s    c_s = (k_(s+1) - k_s) / (b - a) between a and b, else 0
    low(a..b)  = 1 - high(a..b)
    x missing: each H_s is 0, and a flag column times (membership of a missing value - constant)
    Phi = H C                             C is sparse: one column of numbers c per label
    X Phi = (X H) C                       any product with the labels
    ||R c||^2 = c' (R'R) c                explained part of a label, for R = U' diag(m) H
    H_s H_r = H_r    if s < r             for one data column: H_s is 1 where H_r starts
    Phi^2 = [H, H^2] S                    from the line above; S is sparse too

In ||R c||^2, U' is the matrix of _ut in ``_linalg.py`` and m is the membership of the rule that the
label would extend. The numbers c of one label only touch the constant and one column of the data,
so only a small block of R'R is needed.

Why this is faster: the products have one column per unit ramp instead of one per label. It is used
when H has at most ``HATS_MAX`` times as many columns as Phi. The other labels (``x is missing``,
and the labels of columns with few different values) keep their own column in H.

Some functions return a bound or a yes/no answer instead of the products: they prove that no label
can win, so that the search can stop. A proof covers the rounding errors of the shortcut.

``tests/test_core_search.py`` checks that H C gives back every label, and that the searches in this
basis find a rule with the same score as the plain search.
"""

import math

import numpy as np
from scipy.sparse import csr_array

from ._config import BIG_ROWS, HAT_DISTINCT, HAT_SUB, HATS_MAX, HIGH, LOW, MIN_COV_ABS
from ._labels import _RowsPhi
from ._linalg import _smm, _sorted_t, _spm


def _hat_sq(h, Hb, aux):
    """h' Phi^2 for one vector h: the sum over the rows of h times each squared membership.

    Uses H^2 = H - D with D = H (1 - H). D is sparse, because it is 0 where a ramp is 0 or 1.
    """
    x = h @ Hb
    return aux["S2"].T @ np.concatenate([x, x - aux["DT"] @ h])


def _lean_context(cfg, PT, hb, tr, var_of):
    """The search context of _context and the basis, for the rows ``tr`` only, with little memory.

    ``PT`` holds the memberships of all rows, one label after the other, and ``hb`` the result of
    _hat_design on all rows. The memberships of the rows ``tr`` are read in ``PT`` when needed, not
    copied. In the context, the squared memberships are replaced by their sums, and the float32 copy
    by None.

    Returns (context, basis).
    """
    rows = np.asarray(tr, dtype=np.intp)
    n = rows.size
    L = PT.shape[0]
    sq = np.empty(L)
    cov = np.empty(L)
    for s in range(0, L, 64):
        B = PT[s : s + 64][:, rows]
        cov[s : s + 64] = B.sum(axis=1)
        sq[s : s + 64] = np.einsum("ij,ij->i", B, B)
    min_cov = max(MIN_COV_ABS, cfg.min_cov_frac * n)
    H = np.ascontiguousarray(hb[0][rows])
    aux = dict(hb[3])
    aux["DT"] = hb[3]["DT"][:, rows]
    return (
        (_RowsPhi(PT, rows), sq, None, var_of, cov, min_cov, n - min_cov),
        (H, H.astype(np.float32), hb[2], aux),
    )


def _hat_design(X, P, specs_v):
    """Write the labels of one vocabulary as Phi = H C.

    ``P`` is Phi, and ``specs_v`` holds (column, kind, a, b, membership of a missing value) per
    label. A column of the data gets unit ramps if its labels have at least 3 different ramp ends,
    fewer ends than labels, and if it has at least ``HAT_DISTINCT`` different values. If H C differs
    from Phi by more than 1e-9 somewhere in its labels, they keep their own columns.

    Returns H, H in float32, C, and the tables of _hat_aux. ``labs`` is added to the tables: the
    labels of each column of the data.
    """
    n, L = P.shape
    byvar = {}
    for l, sp in enumerate(specs_v):
        if sp[1] in (HIGH, LOW):
            byvar.setdefault(int(sp[0]), []).append(l)
    cols, ri, ci, vals = ([np.ones(n)], [], [], [])
    done = np.zeros(L, dtype=bool)
    # first column in H, number of columns, has a missing flag
    blocks = []
    # label -> its block
    lab_blk = {}
    for j, ls in byvar.items():
        knots = np.unique(np.array([specs_v[l][2:4] for l in ls], dtype=np.float64))
        m = knots.size
        x = X[:, j]
        miss = np.isnan(x)
        if m < 3 or m >= len(ls) or np.unique(x[~miss]).size < HAT_DISTINCT:
            continue
        xo = np.where(miss, knots[0], x)
        Hj = np.clip((xo[:, None] - knots[None, :-1]) / np.diff(knots)[None, :], 0.0, 1.0)
        Hj[miss] = 0.0
        if miss.any():
            Hj = np.column_stack([Hj, miss.astype(np.float64)])
        Cj = np.zeros((Hj.shape[1], len(ls)))
        c0 = np.zeros(len(ls))
        for q, l in enumerate(ls):
            _, kind, a, b, fill = specs_v[l]
            w = (np.minimum(knots[1:], b) - np.maximum(knots[:-1], a)) / (b - a)
            w = np.where(w > 0.0, w, 0.0)
            Cj[: m - 1, q] = -w if kind == LOW else w
            c0[q] = 1.0 if kind == LOW else 0.0
            if miss.any():
                Cj[m - 1, q] = fill - c0[q]
        if float(np.max(np.abs(Hj @ Cj + c0[None, :] - P[:, ls]))) > 1e-09:
            continue
        nz_r, nz_c = np.nonzero(Cj)
        ri.extend((nz_r + len(cols)).tolist())
        ci.extend(np.array(ls)[nz_c].tolist())
        vals.extend(Cj[nz_r, nz_c].tolist())
        for q in np.flatnonzero(c0):
            ri.append(0)
            ci.append(int(ls[q]))
            vals.append(1.0)
        for l in ls:
            lab_blk[l] = len(blocks)
        blocks.append((len(cols), Hj.shape[1], bool(miss.any())))
        cols.extend(Hj.T)
        done[ls] = True
    own = np.flatnonzero(~done)
    own_col = np.arange(len(cols), len(cols) + own.size)
    for l in own:
        ri.append(len(cols))
        ci.append(int(l))
        vals.append(1.0)
        cols.append(P[:, l])
    H = np.ascontiguousarray(np.column_stack(cols))
    B = H.shape[1]
    C = csr_array((vals, (ri, ci)), shape=(B, L))
    aux = _hat_aux(H, C, blocks, lab_blk, own, own_col, L)
    var = np.array([int(sp[0]) for sp in specs_v], dtype=np.intp)
    aux["labs"] = [np.flatnonzero(var == j) for j in range(int(var.max()) + 1 if L else 0)]
    return (H, H.astype(np.float32), C, aux)


def _hat_aux(H, C, blocks, lab_blk, own, own_col, L):
    """Tables that the products in the basis need.

    A block is the set of unit ramps, and the missing flag, of one column of the data. ``blocks``
    holds (first column in H, number of columns, has a missing flag) per block, ``lab_blk`` the
    block of each label, ``own`` the labels with a column of their own and ``own_col`` these
    columns.

        J     columns of H used by each block: the constant, then its own (V x W1, padded with 0)
        Om    c'Gc for each label = Om times the entries of the V matrices G = R'R (W1 x W1 each)
        hat   the labels made of unit ramps, in the order of the rows of Om
        S2    Phi^2 = [H, H^2] S2
        DT    transpose of H (1 - H)
        CT, S2T, CTa    transposes of C, of S2 and of |C|, stored by rows
        cn2   squared length of each column of C
        c1max, s2max    largest sum of absolute values in a column of C and of S2

    For S2, write a label as c_0 + c_1 H_1 + c_2 H_2 + ... Since H_s H_r = H_r for s < r, its square
    is

        c_0^2 + sum over s of 2 c_s (c_0 + c_1 + ... + c_(s-1)) H_s + c_s^2 H_s^2

    and a missing flag with the number c adds 2 c_0 c + c^2 where the value is missing.
    """
    n, B = H.shape
    V = len(blocks)
    W1 = 1 + max([w for _, w, _ in blocks] + [0])
    J = np.zeros((V, W1), dtype=np.intp)
    s0 = np.zeros(V, dtype=np.intp)
    wid = np.zeros(V, dtype=np.intp)
    mis = np.zeros(V, dtype=bool)
    for v, (s, w, m_) in enumerate(blocks):
        J[v, 1 : 1 + w] = np.arange(s, s + w)
        s0[v], wid[v], mis[v] = (s, w, m_)
    hat = np.array(sorted(lab_blk), dtype=np.intp)
    blk = np.array([lab_blk[int(l)] for l in hat], dtype=np.intp)
    Cc = C.tocsc()
    Cc.sort_indices()
    nh = hat.size
    coef = np.zeros((nh, W1))
    if nh:
        cnt = np.diff(Cc.indptr)[hat]
        qi = np.repeat(np.arange(nh), cnt)
        idx = np.concatenate([np.arange(Cc.indptr[l], Cc.indptr[l + 1]) for l in hat])
        rr = Cc.indices[idx]
        slot = np.where(rr == 0, 0, 1 + rr - s0[blk[qi]])
        np.add.at(coef, (qi, slot), Cc.data[idx])
    a_, b_ = np.triu_indices(W1)
    wgt = coef[:, a_] * coef[:, b_] * np.where(a_ == b_, 1.0, 2.0)
    ri, ci = np.nonzero(wgt)
    Om = csr_array(
        (wgt[ri, ci], (ri, blk[ri] * W1 * W1 + a_[ci] * W1 + b_[ci])),
        shape=(nh, max(V, 1) * W1 * W1),
    )
    nr = wid[blk] - mis[blk]
    c0 = coef[:, 0]
    ramp = coef[:, 1:] * (np.arange(W1 - 1)[None, :] < nr[:, None])
    before = c0[:, None] + np.cumsum(ramp, axis=1) - ramp
    lin = 2.0 * ramp * before
    qq, tt = np.nonzero(ramp)
    rows = [s0[blk[qq]] + tt, B + s0[blk[qq]] + tt]
    vals = [lin[qq, tt], ramp[qq, tt] ** 2]
    labs = [hat[qq], hat[qq]]
    k0 = np.flatnonzero(c0 != 0.0)
    rows.append(np.zeros(k0.size, dtype=np.intp))
    vals.append(c0[k0] ** 2)
    labs.append(hat[k0])
    mq = np.flatnonzero(mis[blk])
    cm = coef[mq, wid[blk[mq]]]
    e = 2.0 * c0[mq] * cm + cm * cm
    rows.append(s0[blk[mq]] + wid[blk[mq]] - 1)
    vals.append(e)
    labs.append(hat[mq])
    rows.append(B + np.asarray(own_col, dtype=np.intp))
    vals.append(np.ones(len(own)))
    labs.append(np.asarray(own, dtype=np.intp))
    S2 = csr_array(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(labs))), shape=(2 * B, L)
    )
    # H (1 - H), exactly 0 for the constant and the missing flags
    D = H * (1.0 - H)
    D[:, 0] = 0.0
    for v in np.flatnonzero(mis):
        D[:, s0[v] + wid[v] - 1] = 0.0
    return {
        "J": J,
        "W1": W1,
        "V": V,
        "Om": Om,
        "hat": hat,
        "own": own,
        "own_col": own_col,
        "S2": S2,
        "DT": csr_array(D.T),
        "cn2": np.asarray(C.multiply(C).sum(axis=0), dtype=np.float64).ravel(),
        "CT": _sorted_t(C),
        "S2T": _sorted_t(S2),
        "CTa": _sorted_t(abs(C)),
        "c1max": float(abs(C).sum(axis=0).max()) if L else 0.0,
        "s2max": float(abs(S2).sum(axis=0).max()) if L else 0.0,
    }


def _hat_proj(R, nb, aux, L):
    """Explained part of every label, for several rules to extend at once.

    R holds ``nb`` blocks of rows, one per rule m_b: the block is U' diag(m_b) H. Returns one row
    per rule and one column per label l, ||U' diag(m_b) phi_l||^2.

    For a label made of unit ramps this is c'Gc, where G holds the products between the columns of R
    that belong to its block. For the others it is the squared length of one column of R.
    """
    J, W1, V = (aux["J"], aux["W1"], aux["V"])
    hat, own, own_col = (aux["hat"], aux["own"], aux["own_col"])
    k1 = R.shape[0] // nb
    out = np.empty((nb, L))
    if hat.size:
        A = np.ascontiguousarray(R[:, J.ravel()].reshape(nb, k1, V, W1).transpose(0, 2, 3, 1))
        G = np.matmul(A, A.transpose(0, 1, 3, 2))
        out[:, hat] = _smm(aux["Om"], G.reshape(nb, V * W1 * W1).T).T
    if own.size:
        Ro = R[:, own_col].reshape(nb, k1, own.size)
        out[:, own] = np.einsum("bkj,bkj->bj", Ro, Ro)
    return out


def _bar_hat(R, nb, aux, L, num, hq, bad, alpha, bar):
    """True if it is certain that no candidate rule scores above ``bar``.

    A candidate is a pair (b, l): a rule m_b of the beam and a label l. ``bad`` marks the pairs that
    are not allowed. The score grows with the explained part, so an upper bound of the explained
    part gives an upper bound of the score. ``hq`` can be a lower bound of m'Hm, which also raises
    the score.

    R is a float32 product, and the search would use this same R. Only what follows is bounded, the
    two ways to get the explained part from R: they differ by float64 rounding, less than 1e-10
    times ||R_b||^2 ||c_l||^2.
    """
    pr = _hat_proj(R, nb, aux, L)
    k1 = R.shape[0] // nb
    R3 = R.reshape(nb, k1, R.shape[1])
    d2 = np.einsum("bkj,bkj->b", R3, R3)[:, None] * aux["cn2"][None, :]
    # upper bounds of the explained parts, then of the scores
    ph = (np.sqrt(np.maximum(pr + 1e-10 * d2, 0.0)) + 1e-10 * np.sqrt(d2)) ** 2 * (1.0 + 1e-10)
    sc = num / np.maximum(hq + alpha - ph, alpha)
    return bool(np.all(sc[~bad] <= bar))


def _cov_bad(MT, Hb, aux, min_cov, max_cov, Phi):
    """Marks the pairs (b, l) whose sum of memberships is below ``min_cov`` or above ``max_cov``.

    ``MT`` holds the rules of the beam, one per row. The sums are computed in the basis. Phi = H C
    holds within 1e-9, and rounding is bounded, so a sum far enough from both limits is on the right
    side. If one sum is too close to a limit, all are computed again from Phi itself.
    """
    n, B = (MT.shape[1], Hb.shape[1])
    X = MT @ Hb
    ca = _spm(X, aux["CT"])
    # Column 0 of the basis is the constant, so X[:, 0] holds the sums of m_b.
    ms = float(X[:, 0].max())
    gam = (n + B + 4 * aux["W1"] + 16) * 2.0 ** (-53)
    bnd = ms * (2e-09 + 4.0 * gam * (aux["c1max"] + 1.0))
    # A sum of memberships is at most the sum of m_b: often no pair can reach max_cov.
    hi = ms * (1.0 + 1e-06) + bnd >= max_cov
    if ((ca > min_cov - bnd) & (ca < min_cov + bnd)).any() or (
        hi and ((ca > max_cov - bnd) & (ca < max_cov + bnd)).any()
    ):
        cov = MT @ Phi
        return (cov < min_cov) | (cov > max_cov)
    out = ca < min_cov
    if hi:
        out |= ca > max_cov
    return out


def _hq_low(W, Hb, aux):
    """Lower bound of W Phi^2, that is of m'Hm for every candidate, computed in the basis.

    W holds h m_b^2 for one rule of the beam per row. The margin covers the 1e-9 between Phi and H
    C, and the rounding of the sums. [H, H^2] is kept in ``aux`` for the next call.
    """
    n = W.shape[1]
    # [H, H^2] is kept with the H it comes from: a copy of aux can hold another H.
    kept = aux.get("HH")
    if kept is not None and kept[0] is Hb:
        HH = kept[1]
    else:
        HH = np.hstack([Hb, Hb * Hb])
        aux["HH"] = (Hb, HH)
    Y = W @ HH
    hq = _spm(Y, aux["S2T"])
    gam = (n + 8 * aux["W1"] + 32) * 2.0 ** (-53)
    return hq - Y[:, :1] * (2.1e-09 + 8.0 * gam * (aux["s2max"] + 1.0))


def _bar_rej(UM, M, Ut, chb, L, num, hq, cov, bad, alpha, bar):
    """_bar_hat for a search that works with the labels themselves, not with the basis.

    It serves when the basis ``chb`` is too wide to replace the labels in the search. One product
    with it can still prove that no candidate beats ``bar``, which saves the wider product with the
    labels.

    The search would use the float32 product of UM with the labels, here replaced by a product with
    the basis. The bound must therefore also cover the float32 rounding of both products, and the
    1e-9 between Phi and H C.
    """
    Hc, Hc32, _, aux = chb
    n, nb = M.shape
    R = (UM @ Hc32).astype(np.float64)
    pr = _hat_proj(R, nb, aux, L)
    k1 = R.shape[0] // nb
    R3 = R.reshape(nb, k1, R.shape[1])
    d2 = np.einsum("bkj,bkj->b", R3, R3)[:, None] * aux["cn2"][None, :]
    u = 2.0 ** (-24)
    gam = n * u / (1.0 - n * u)
    # Between the two float32 products, row k of the result differs by at most ut[k] * w.
    ut = np.abs(Ut).max(axis=1)
    cH = _spm(M.T @ Hc, aux["CTa"])
    w = (gam + 2.0 * u) * (1.0 + 1e-06) * (np.abs(cov) + cH) * (1.0 + 1e-09) + 2e-09 * (
        1.0 + 1e-06
    ) * M.sum(axis=0)[:, None]
    ph = (
        np.sqrt(np.maximum(pr + 1e-10 * d2, 0.0))
        + 1e-10 * np.sqrt(d2)
        + math.sqrt(float(ut @ ut)) * w
    ) ** 2 * (1.0 + 1e-10)
    sc = num / np.maximum(hq + alpha - ph, alpha)
    return bool(np.all(sc[~bad] <= bar))


class _HatInc:
    """Explained parts in regression, kept from one search to the next.

    In regression all row weights are 1, and a new rule adds a row to U' without changing the
    others. For a rule m of the beam, G = R'R with R = U' diag(m) H is a sum over the rows of U'. So
    G is kept for each rule met in a beam, and only the new rows of U' are added.

        sq1     sum of the squared memberships of every label
        memo    rule -> (rows of U' already counted, G of every block, sums for the ``own`` labels)
        UT, kt  the rows of U' received so far, stored as columns, and their number
    """

    def __init__(self, hb, Phi2):
        self.hb = hb
        self.sq1 = np.ones(Phi2.shape[0]) @ Phi2
        self.memo = {}
        self.UT = None
        self.kt = 0

    def proj(self, beam, M, Ut):
        """||U' diag(m_b) phi_l||^2, one row per rule of the beam and one column per label.

        ``M`` holds the memberships of the rules, one per column. When many rows of U' are new, a
        rule that is 0 on more than a fifth of the data is multiplied without these rows.
        """
        Hb, _, _, aux = self.hb
        J, W1, V = (aux["J"], aux["W1"], aux["V"])
        hat, own, own_col = (aux["hat"], aux["own"], aux["own_col"])
        k1 = Ut.shape[0]
        nb = len(beam)
        L = aux["S2"].shape[1]
        if self.UT is None or self.UT.shape[1] < k1:
            UT = np.empty((Ut.shape[1], k1 + 64))
            UT[:, : self.kt] = self.UT[:, : self.kt] if self.kt else 0.0
            self.UT = UT
        if self.kt < k1:
            self.UT[:, self.kt : k1] = Ut[self.kt : k1].T
            self.kt = k1
        blocks, todo, parts = ([], [], {})
        for b in range(nb):
            r0 = self.memo.get(beam[b][0], (0, None, None))[0]
            if r0 >= k1:
                continue
            if k1 - r0 >= HAT_SUB:
                S = np.flatnonzero(M[:, b])
                if 5 * S.size < 4 * M.shape[0]:
                    Vs = self.UT[S, r0:k1] * M[S, b : b + 1]
                    parts[b] = Vs.T @ np.take(Hb, S, axis=0)
                    todo.append((b, k1 - r0))
                    continue
            blocks.append(Ut[r0:k1] * M[:, b])
            todo.append((b, k1 - r0))
        if todo:
            R = np.vstack(blocks) @ Hb if blocks else None
            Jr = J.ravel()
            off = 0
            for b, c in todo:
                key = beam[b][0]
                _, G, so = self.memo.get(key, (0, None, None))
                if b in parts:
                    Rb = parts.pop(b)
                else:
                    Rb = R[off : off + c]
                    off += c
                A = np.ascontiguousarray(Rb[:, Jr].reshape(c, V, W1).transpose(1, 2, 0))
                Ga = np.matmul(A, A.transpose(0, 2, 1)).reshape(V * W1 * W1)
                Ro = Rb[:, own_col]
                sa = np.einsum("kj,kj->j", Ro, Ro)
                self.memo[key] = (k1, Ga if G is None else G + Ga, sa if so is None else so + sa)
        out = np.empty((nb, L))
        ents = [self.memo[beam[b][0]] for b in range(nb)]
        if hat.size:
            out[:, hat] = (aux["Om"] @ np.array([e[1] for e in ents]).T).T
        if own.size:
            out[:, own] = np.array([e[2] for e in ents])
        return out


def _big_hb(cfg, X, P, cols, specs):
    """The basis for the labels ``cols`` in a classification with many rows, or None.

    None in regression, below ``BIG_ROWS`` rows, or if the basis has too many columns to be useful.
    """
    if cfg.task != "binary" or X.shape[0] < BIG_ROWS:
        return None
    sp = [specs[int(c)] for c in cols]
    hb = _hat_design(X, P, sp)
    return hb if hb[0].shape[1] <= HATS_MAX * len(sp) else None
