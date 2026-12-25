import math

import numpy as np
from scipy.sparse import csr_array

from ._config import BIG_ROWS, HAT_DISTINCT, HAT_SUB, HATS_MAX, HIGH, LOW, MIN_COV_ABS
from ._labels import _RowsPhi
from ._linalg import _smm, _sorted_t, _spm


def _hat_sq(h, Hb, aux):
    """h @ Phi**2 by the ramp basis."""
    x = h @ Hb
    return aux["S2"].T @ np.concatenate([x, x - aux["DT"] @ h])


def _lean_context(cfg, PT, hb, tr, var_of):
    """Context and hat design on rows tr from those of all rows."""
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
    """Basis (rows x B) and sparse coefficients (B x L) of one vocabulary's labels: unit
    ramps over the knot intervals and missing flag of each variable with 3+ knots and
    HAT_DISTINCT values, plus a constant; other labels own columns; _hat_aux."""
    n, L = P.shape
    byvar = {}
    for l, sp in enumerate(specs_v):
        if sp[1] in (HIGH, LOW):
            byvar.setdefault(int(sp[0]), []).append(l)
    cols, ri, ci, vals = ([np.ones(n)], [], [], [])
    done = np.zeros(L, dtype=bool)
    blocks = []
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
    """Gram layout (block v: slot 0 = constant, then its basis columns; projection
    c' G_v c) and squares on [1, H, H^2] (unit ramps of a variable: H_s H_r = H_r, s < r)."""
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
    """For nb blocks of rows of R (rows x basis), the squared norm over each block of the
    combination of the basis columns giving every label (nb x L)."""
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
    """True if no candidate (b, l) outside bad scores above bar in _search through a hat
    design. R is the exact float32 product with the basis; its projections by _hat_proj
    (Grams) differ from those through the sparse map by float64 rounding only, bounded by
    1e-10 ||R_b||^2 ||c_l||^2 (both are within ~(k1 + W1^2 + nnz) eps of the exact value),
    and the scores are monotone in the projections."""
    pr = _hat_proj(R, nb, aux, L)
    k1 = R.shape[0] // nb
    R3 = R.reshape(nb, k1, R.shape[1])
    d2 = np.einsum("bkj,bkj->b", R3, R3)[:, None] * aux["cn2"][None, :]
    ph = (np.sqrt(np.maximum(pr + 1e-10 * d2, 0.0)) + 1e-10 * np.sqrt(d2)) ** 2 * (1.0 + 1e-10)
    sc = num / np.maximum(hq + alpha - ph, alpha)
    return bool(np.all(sc[~bad] <= bar))


def _cov_bad(MT, Hb, aux, min_cov, max_cov, Phi):
    """(cov < min_cov) | (cov > max_cov) for the coverages cov = MT @ Phi of _search,
    through the hat basis when no coverage is near a threshold. Phi = Hb C to 1e-9 (the
    check of _hat_design) and M, Hb, Phi >= 0, so the basis value and the exact product
    are both within gamma_n (1 + c1max) msum (float) plus 1e-9 msum (basis) of the real
    one: outside twice that band of both thresholds, the two masks agree; a value in the
    band: the exact product (the same as _search's)."""
    n, B = (MT.shape[1], Hb.shape[1])
    X = MT @ Hb
    ca = _spm(X, aux["CT"])
    ms = float(X[:, 0].max())
    gam = (n + B + 4 * aux["W1"] + 16) * 2.0 ** (-53)
    bnd = ms * (2e-09 + 4.0 * gam * (aux["c1max"] + 1.0))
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
    """Lower bound of hq = W @ Phi2 (rows of W: h m_b^2 >= 0) through the squares map of
    the hat basis, Phi^2 = [H, H^2] S2 (unit ramps of a variable: H_s H_r = H_r, s < r;
    [H, H^2] kept in aux): Phi = H C to 1e-9 with 0 <= Phi <= 1, so Phi^2 to 2.0001e-9;
    every float sum (and S2's coefficients) is within gamma (1 + s2max) of sums bounded
    by wsum = sum_i W_bi."""
    n = W.shape[1]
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
    """_bar_hat for _search without hb, through a hat design too wide for the search
    (chb): UM's product with its basis stands for UM @ Phi32. Both float32 sums are
    within gamma_n of the exact ones; the basis reproduces Phi to 1e-9 (float32 to u);
    |a_kr| <= m_rb max_r |U'_kr| (1 + u)^2, so the gap of each projection coordinate is
    below max|U'_k| w_bl, w through cov and (M'H)|C|."""
    Hc, Hc32, _, aux = chb
    n, nb = M.shape
    R = (UM @ Hc32).astype(np.float64)
    pr = _hat_proj(R, nb, aux, L)
    k1 = R.shape[0] // nb
    R3 = R.reshape(nb, k1, R.shape[1])
    d2 = np.einsum("bkj,bkj->b", R3, R3)[:, None] * aux["cn2"][None, :]
    u = 2.0 ** (-24)
    gam = n * u / (1.0 - n * u)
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
    """Beam projections by per-variable Grams of (U o m)' Hb, grown with U'."""

    def __init__(self, hb, Phi2):
        self.hb = hb
        self.sq1 = np.ones(Phi2.shape[0]) @ Phi2
        self.memo = {}
        self.UT = None
        self.kt = 0

    def proj(self, beam, M, Ut):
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
    if cfg.task != "binary" or X.shape[0] < BIG_ROWS:
        return None
    sp = [specs[int(c)] for c in cols]
    hb = _hat_design(X, P, sp)
    return hb if hb[0].shape[1] <= HATS_MAX * len(sp) else None
