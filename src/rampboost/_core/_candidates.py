"""Choice among scored candidates, and explained parts kept between searches.

The problem. One level of the search (see ``_search.py``) extends each rule m_b of a beam with each
label phi_l. A label is one candidate condition, given by its memberships. This gives one score per
pair (b, l). This file reads the pairs by decreasing score, and picks the beam of the next level and
the best rule of this level. The simple version:

    candidate (b, l)    membership m = m_b * phi_l, for a label on a column that rule b does not use
    same conditions     two pairs that give the same set of conditions count once
    next beam           the first ``BEAM`` candidates, at most ``BEAM_CAP`` per set of columns
    best of the level   the first candidate that is not in the model and brings something new
    m is new            ||m - Z'Z m||^2 > ``NOVELTY_MIN`` * ||m - mean(m)||^2

The rows of Z are an orthonormal basis of the constant and of the memberships of the model. No
weights of the current rules can reproduce the part of m that remains in ||m - Z'Z m||.

The costly part of a score is the explained part ||U'm||^2, where U' is the matrix of _ut in
``_linalg.py``. In regression, a new rule adds one row to U' and leaves the others alone:

    ||U'm||^2 = sum over the rows u of U' of (u'm)^2

so the sum can be kept for each candidate, and only the new row is added. _IncProj does this, for
``_grow_many_rows`` in ``_greedy.py``, which also extends U' without computing it again. In
``_grow``, U' is computed again at each step and its old rows change in their last digits. _CertProj
then keeps the sums with an estimate of their error, and _certify checks that every choice holds for
any scores within these errors. If not, the search computes the products again, without kept sums.

``tests/test_core_search.py`` checks that these searches find a rule with the same score as the
plain search.
"""

import math

import numpy as np

from ._config import BEAM, BEAM_CAP, CERT_DRIFT, NOVELTY_MIN
from ._linalg import _gemm_tile


def _var_mask(beam, var_of):
    """Marks the pairs (rule of the beam, label) where the rule already uses that column."""
    VB = np.zeros((int(var_of.max()) + 1 if var_of.size else 1, len(beam)), dtype=bool)
    for b, q in enumerate(beam):
        for v in q[2]:
            VB[v, b] = True
    return np.take(VB, var_of, axis=0).T


def _novel_many(Z, Mb):
    """_novel for every column of ``Mb``."""
    n = Mb.shape[0]
    sq = np.einsum("ij,ij->j", Mb, Mb)
    s = Mb.sum(axis=0)
    ssc = sq - s * s / n
    Zm = Z @ Mb
    zz = np.einsum("ij,ij->j", Zm, Zm)
    return (ssc > 1e-12 * np.maximum(sq, 1e-300)) & (sq - zz > NOVELTY_MIN * ssc)


def _novel(Z, m):
    """True if the membership m brings something new to the model.

    At least ``NOVELTY_MIN`` of the variation of m around its mean must be outside the span of the
    rows of Z, the constant and the rules of the model. A constant m is never new.
    """
    n = m.shape[0]
    sq = float(m @ m)
    s = float(m.sum())
    ssc = sq - s * s / n
    if not ssc > 1e-12 * max(sq, 1e-300):
        return False
    z = Z @ m
    return sq - float(z @ z) > NOVELTY_MIN * ssc


def _novel_rows(Z, R, Z32):
    """_novel for every row of R, in float32 when that is enough.

    ``Z32`` is Z in float32. The rounding error of the float32 result is bounded by ``eta``. The
    rows closer than this to the threshold are computed again in float64, so the answers are those
    of _novel.
    """
    sq = np.einsum("ij,ij->i", R, R)
    sm = R.sum(axis=1)
    ssc = sq - sm * sm / R.shape[1]
    thr = NOVELTY_MIN * ssc
    e = 1.01 * (R.shape[1] + 2) * 2.0 ** (-24)
    eta = (2.0 * e * math.sqrt(Z.shape[0]) + Z.shape[0] * e * e + 1e-09) * sq
    z = (R.astype(np.float32) @ Z32.T).astype(np.float64)
    dr = sq - np.einsum("ij,ij->i", z, z) - thr
    out = dr > eta
    und = np.flatnonzero((np.abs(dr) <= eta) | (sq < 1e-20))
    if und.size:
        z = R[und] @ Z.T
        out[und] = sq[und] - np.einsum("ij,ij->i", z, z) > thr[und]
    return (ssc > 1e-12 * np.maximum(sq, 1e-300)) & out


def _beam1(order, nf, var_of, Phi):
    """The beam after the first level: the best labels, at most ``BEAM_CAP`` per column.

    ``order`` lists the labels by decreasing score, and only its first ``nf`` are allowed. A member
    of the beam is (its labels, its memberships, its columns).
    """
    out, per = ([], {})
    pos, blk = (0, 64)
    while pos < nf and len(out) < BEAM:
        seg = order[pos : min(pos + blk, nf)]
        for l, j in zip(seg.tolist(), var_of[seg].tolist()):
            c = per.get(j, 0)
            if c < BEAM_CAP:
                per[j] = c + 1
                out.append(((l,), Phi[:, l], frozenset((j,))))
                if len(out) >= BEAM:
                    break
        pos += blk
        blk = 4 * blk
    return out


def _pick(idx, flat, L, beam, Phi, var_of, chosen, Z, vec=None, track=None):
    """Read the candidates of a level by decreasing score: next beam, and best rule of the level.

    ``flat`` holds the scores of all pairs, ``idx`` the places of the best ones in decreasing order.
    The place of the pair (b, l) is b L + l. ``chosen`` holds the rules of the model.

    ``vec`` = (memberships of the beam, memberships of the labels), one per row, allows to test
    novelty by groups of candidates. The result is the same.

    ``track``, a list, receives the number of candidates read and the place of the best one, or -1
    without a best one. The place is -2 if there are too many labels to write a set of them as one
    64-bit integer. The candidates are then tested one by one, and ``track`` does not say how many
    were read.

    Returns (next beam, best), where best is (score, labels, memberships) or None.
    """
    new_beam, per, seen = ([], {}, set())
    lvl_best = None
    rest = None
    tests, p0, p1, nov = (0, 0, 0, None)
    Z32 = None
    bq_, lq_ = np.divmod(idx, L)
    keys = [q[0] for q in beam]
    jread, jbest = (0, -1)
    for j, (s, b, l, v) in enumerate(
        zip(flat[idx].tolist(), bq_.tolist(), lq_.tolist(), var_of[lq_].tolist())
    ):
        jread = j + 1
        if not math.isfinite(s):
            break
        if vec is not None and lvl_best is None and (len(new_beam) >= BEAM):
            # the beam is full: only the best rule is missing, look for it by groups below
            rest = j
            break
        t = tuple(sorted(keys[b] + (l,)))
        if t in seen:
            continue
        seen.add(t)
        vs = beam[b][2] | {v}
        take_beam = len(new_beam) < BEAM and per.get(vs, 0) < BEAM_CAP
        want_best = lvl_best is None and t not in chosen
        if take_beam or want_best:
            m = None
            if want_best:
                if vec is not None and tests >= 4:
                    if not p0 <= j < p1:
                        p0, p1 = (j, j + 32)
                        bq, lq = (bq_[p0:p1], lq_[p0:p1])
                        if Z32 is None:
                            Z32 = Z.astype(np.float32)
                        nov = _novel_rows(Z, vec[0][bq] * vec[1][lq], Z32).tolist()
                    ok = nov[j - p0]
                else:
                    m = beam[b][1] * Phi[:, l]
                    ok = _novel(Z, m)
                    tests += 1
                if ok:
                    if m is None:
                        m = beam[b][1] * Phi[:, l]
                    lvl_best = (float(s), t, m)
                    jbest = j
            if take_beam:
                if m is None:
                    m = beam[b][1] * Phi[:, l]
                new_beam.append((t, m, vs))
                per[vs] = per.get(vs, 0) + 1
        if lvl_best is not None and len(new_beam) >= BEAM:
            break
    if rest is None or float(L) ** (len(beam[0][0]) + 1) > 2.0**62:
        if rest is not None:
            if track is not None:
                track.extend((idx.size, -2))
            return _pick(idx, flat, L, beam, Phi, var_of, chosen, Z)
        if track is not None:
            track.extend((jread, int(idx[jbest]) if jbest >= 0 else -1))
        return (new_beam, lvl_best)
    # The candidates not read yet, without those of score -inf.
    sel = idx[rest:]
    fin = np.isfinite(flat[sel])
    sel = sel[: fin.size if fin.all() else int(fin.argmin())]
    bs, ls = np.divmod(sel, L)
    T = np.sort(np.column_stack([np.array([beam[q][0] for q in range(len(beam))])[bs], ls]), axis=1)
    w = L ** np.arange(T.shape[1], dtype=np.int64)
    # one whole number per set of labels, to compare the sets quickly
    key = T @ w
    old = [u for u in seen | chosen if len(u) == T.shape[1]]
    old = np.array(old, dtype=np.int64).reshape(-1, T.shape[1]) @ w
    first = np.zeros(key.size, dtype=bool)
    first[np.unique(key, return_index=True)[1]] = True
    pos = np.flatnonzero(first & ~np.isin(key, old))
    MT, PT = vec
    if Z32 is None:
        Z32 = Z.astype(np.float32)
    p0, blk = (0, 16)
    while p0 < pos.size:
        q = pos[p0 : p0 + blk]
        hit = np.flatnonzero(_novel_rows(Z, MT[bs[q]] * PT[ls[q]], Z32))
        if hit.size:
            u = int(q[hit[0]])
            b, l = (int(bs[u]), int(ls[u]))
            if track is not None:
                track.extend((rest + u + 1, int(sel[u])))
            return (new_beam, (float(flat[sel[u]]), tuple(T[u].tolist()), beam[b][1] * Phi[:, l]))
        p0, blk = (p0 + blk, min(2 * blk, 256))
    if track is not None:
        track.extend((idx.size if sel.size == idx.size - rest else rest + sel.size + 1, -1))
    return (new_beam, None)


def _first_novel(order, nf, novel, score, Phi):
    """The best label that the mask ``novel`` accepts, as (score, labels, memberships).

    ``order`` lists the labels by decreasing score, and only its first ``nf`` are allowed. None
    without a mask, or if it accepts none of them.
    """
    if novel is None:
        return None
    hit = np.flatnonzero(novel[order[:nf]])
    if not hit.size:
        return None
    l = int(order[hit[0]])
    return (float(score[l]), (l,), Phi[:, l])


class _CertFail(Exception):
    """The error estimates leave a doubt. The caller searches again without them."""


def _exact_rows(bs, M, Ut, Phi32, nb):
    """Explained parts for the rules ``bs`` of the beam, with the digits of the full computation.

    The full computation is one float32 product, with a block of rows per rule of the beam. Only the
    groups of rows that contain the blocks of ``bs`` are multiplied here. Groups of _gemm_tile rows
    keep the rounding of the full product. Returns {b: one explained part per label}.
    """
    k1 = Ut.shape[0]
    R = nb * k1
    T = _gemm_tile()
    # The rows after the last full group are always computed together.
    last = R // T * T
    tiles = set()
    for b in bs:
        tiles.update(range(b * k1 // T, ((b + 1) * k1 - 1) // T + 1))
    rows = np.concatenate(
        [np.arange(t * T, t * T + T) if t * T < last else np.arange(last, R) for t in sorted(tiles)]
    )
    U32 = (M.T[rows // k1] * Ut[rows % k1]).astype(np.float32)
    P = (U32 @ Phi32).astype(np.float64)
    at = {r: i for i, r in enumerate(rows.tolist())}
    out = {}
    for b in bs:
        Pb = np.ascontiguousarray(P[[at[r] for r in range(b * k1, (b + 1) * k1)]])
        out[b] = np.einsum("bkl,bkl->bl", Pb[None], Pb[None])[0]
    return out


class _CertProj:
    """Explained parts in regression, kept between searches with an estimate of their error.

        memo       rule -> (rows of U' already counted, sums over these rows for every label)
        p1         the same for the single labels
        drift      total change of the old rows of U' since the sums were started
        lev        squared length of each column of U'
        fail       recent share of levels that the error estimates could not settle
        n_settled  number of levels that they settled

    If ``drift`` passes ``CERT_DRIFT``, all sums start again.
    """

    def __init__(self, Phi32, Phi2):
        self.Phi = Phi32
        self.Phi2 = Phi2.astype(np.float32)
        self.memo = {}
        self.p1 = (0, None)
        self.Uprev = None
        self.drift = 0.0
        self.lev = None
        self.n_settled = 0
        self.fail = 0.0

    def _check(self, Ut):
        """Compare U' with the last one: update ``drift`` and ``lev``, drop the sums if needed."""
        if Ut is self.Uprev:
            return
        kp = 0 if self.Uprev is None else self.Uprev.shape[0]
        if kp and kp <= Ut.shape[0]:
            self.drift += float(np.sqrt(np.sum((Ut[:kp] - self.Uprev) ** 2)))
        elif kp:
            self.drift = np.inf
        if self.drift > CERT_DRIFT:
            self.memo = {}
            self.p1 = (0, None)
            self.drift = 0.0
        self.Uprev = Ut
        self.lev = np.einsum("ki,ki->i", Ut, Ut).astype(np.float32)

    def proj1(self, Ut, Phi):
        """Explained part of every single label, in float64."""
        self._check(Ut)
        r0, pv = self.p1
        if r0 < Ut.shape[0]:
            P = Ut[r0:] @ Phi
            add = np.einsum("kl,kl->l", P, P)
            pv = add if pv is None else pv + add
            self.p1 = (Ut.shape[0], pv)
        return pv

    def proj(self, beam, M, Ut):
        """Explained part of m_b phi_l, and S, which gives the size of its error.

        Both have one row per rule b of the beam and one column per label l. The explained part is
        made of float32 products, that is of sums of the terms U'_ki m_b(i) phi_l(i) over the rows i
        of the data. S(b, l) is the sum of the squares of all these terms, enlarged by 0.1 %. When
        large terms cancel, the explained part is small, but its rounding error and S stay large.
        The search turns S into an error estimate.
        """
        self._check(Ut)
        k1, n = Ut.shape
        nb = len(beam)
        L = self.Phi.shape[1]
        out = np.empty((nb, L))
        need, cuts, tot = ([], [], 0)
        for b in range(nb):
            r0, pv = self.memo.get(beam[b][0], (0, None))
            if r0 < k1:
                need.append((b, r0, pv))
                cuts.append(tot)
                tot += k1 - r0
            else:
                out[b] = pv
        if need:
            W = np.empty((tot, n), dtype=np.float32)
            for (b, r0, _), p in zip(need, cuts):
                np.multiply(Ut[r0:k1], M[:, b], out=W[p : p + k1 - r0], casting="unsafe")
            Pm = (W @ self.Phi).astype(np.float64)
            del W
            sq = np.add.reduceat(Pm * Pm, cuts, axis=0)
            for (b, _, pv), add in zip(need, sq):
                pv = add if pv is None else pv + add
                self.memo[beam[b][0]] = (k1, pv)
                out[b] = pv
        M2 = (M * M).astype(np.float32) * self.lev[:, None]
        return (out, (M2.T @ self.Phi2).astype(np.float64) * 1.001)


def _nov_close(Z, m):
    """True if rounding could change the answer of _novel for m."""
    sq = float(m @ m)
    s = float(m.sum())
    ssc = sq - s * s / m.shape[0]
    tol = 1e-09 * max(sq, 1e-300)
    z = Z @ m
    return (
        abs(ssc - 1e-12 * max(sq, 1e-300)) <= tol
        or abs(sq - float(z @ z) - NOVELTY_MIN * ssc) <= tol
    )


def _certify(idx, J, lo, hi, beam, L, Phi, var_of, Z, chosen, new_beam, lvl_best, last):
    """Check that the choice of _pick holds for all scores between the bounds ``lo`` and ``hi``.

    The candidates that matter are those whose upper bound reaches the lowest score among the chosen
    ones. The choice is certain if no such candidate could

    - come before the best rule of the level, while being new and not in the model;
    - change the order of the next beam, or enter it.

    The same set of conditions can come from several rules of the beam. Its true score is the same,
    so the highest of its lower bounds holds for all. For the upper bound, the highest one is used
    too, which is the careful choice.

    ``J`` is the number of candidates that _pick read. At the ``last`` level there is no next beam.

    Returns {rule: (lowest, highest score)} for the chosen rules if all is certain, the set of the
    rules of the beam to compute exactly if this could settle the doubt, or None if it could not.
    """
    keys = [q[0] for q in beam]
    acc = [] if last else [q[0] for q in new_beam]
    if not last and len(acc) < BEAM:
        return None
    dec = acc + ([lvl_best[1]] if lvl_best is not None else [])
    if not dec:
        return None
    pos = {}
    for j, i in enumerate(idx[:J].tolist()):
        b, l = divmod(i, L)
        t = tuple(sorted(keys[b] + (l,)))
        if t not in pos:
            pos[t] = (j, i)
    if any(t not in pos for t in dec):
        return None
    # Any candidate that can reach the lowest chosen score could change the choice.
    t0 = min(float(lo[pos[t][1]]) for t in dec)
    sel = np.flatnonzero(hi >= t0)
    if sel.size >= idx.size:
        return None
    groups = {}
    for i, a, c in zip(sel.tolist(), lo[sel].tolist(), hi[sel].tolist()):
        b, l = divmod(i, L)
        t = tuple(sorted(keys[b] + (l,)))
        g = groups.get(t)
        if g is None:
            groups[t] = [[i], a, c, i]
        else:
            g[0].append(i)
            if a > g[1]:
                g[1] = a
            if c > g[2]:
                g[2], g[3] = (c, i)
    lo_g = {t: g[1] for t, g in groups.items()}
    hi_g = {t: g[2] for t, g in groups.items()}
    bad = set()

    def mem(*ts):
        for t in ts:
            bad.update(i // L for i in groups[t][0])

    if lvl_best is not None:
        tb = lvl_best[1]
        jb = pos[tb][0]
        for t in groups:
            if t in chosen or hi_g[t] < lo_g[tb] or (t != tb and t in pos and (pos[t][0] < jb)):
                continue
            b, l = divmod(groups[t][3], L)
            m = beam[b][1] * Phi[:, l]
            if _nov_close(Z, m):
                return None
            if t != tb and _novel(Z, m):
                mem(t, tb)
    if acc:
        for t0_, t1_ in zip(acc[:-1], acc[1:]):
            if not lo_g[t0_] > hi_g[t1_]:
                if lo_g[t0_] == lo_g[t1_]:
                    return None
                mem(t0_, t1_)
        vs = {t: frozenset(var_of[list(t)].tolist()) for t in groups}
        tl = lo_g[acc[-1]]
        for t in groups:
            if t in acc or hi_g[t] < tl:
                continue
            same = [a for a in acc if vs[a] == vs[t]]
            if sum(lo_g[a] > hi_g[t] for a in same) < BEAM_CAP:
                mem(t, *same)
                if len(same) < BEAM_CAP:
                    mem(acc[-1])
    for t in dec:
        m = groups[t][0]
        if len(t) > 2 and len(m) > 1:
            top = pos[t][1]
            for j in m:
                if j != top and hi[j] >= lo[top]:
                    b0, l0 = divmod(top, L)
                    b1, l1 = divmod(j, L)
                    if not np.array_equal(beam[b0][1] * Phi[:, l0], beam[b1][1] * Phi[:, l1]):
                        mem(t)
    if bad:
        return bad
    return {t: (float(lo_g[t]), float(hi_g[t])) for t in dec}


def _level1(Phi, Phi2, cov1, var_of, g, h, Ut, Z, alpha, min_cov, max_cov, chosen, novel, cert):
    """First level of the search, with explained parts kept in ``cert``.

    Returns (best, beam, lowest and highest score of the best), or None if the errors leave a doubt.
    """
    L = Phi.shape[1]
    num = (g @ Phi) ** 2
    pa = cert.proj1(Ut, Phi)
    hq = h @ Phi2
    e = 1e-10 * hq + cert.drift * np.sqrt(hq) * (
        2.0 * np.sqrt(np.maximum(pa, 0.0)) + cert.drift * np.sqrt(hq)
    )
    ok = (cov1 >= min_cov) & (cov1 <= max_cov)
    base = hq + alpha - pa
    score = np.where(ok, num / np.maximum(base, alpha), -np.inf)
    lo = np.where(ok, num / np.maximum(base + e, alpha) * (1.0 - 1e-12), -np.inf)
    hi = np.where(ok, num / np.maximum(base - e, alpha) * (1.0 + 1e-12), -np.inf)
    order = np.argsort(-score)
    fin = np.isfinite(score[order])
    nf = fin.size if fin.all() else int(fin.argmin())
    beam = _beam1(order, nf, var_of, Phi)
    if len(beam) < BEAM:
        return None
    rank = np.empty(L, dtype=np.intp)
    rank[order] = np.arange(L)
    jb = None
    if novel is not None:
        hit = np.flatnonzero(novel[order[:nf]])
        jb = int(hit[0]) if hit.size else None
    else:
        pos, blk = (0, 8)
        while jb is None and pos < nf:
            seg = [int(l) for l in order[pos : min(pos + blk, nf)] if (int(l),) not in chosen]
            if seg:
                hit = np.flatnonzero(_novel_many(Z, Phi[:, seg]))
                if hit.size:
                    jb = int(rank[seg[int(hit[0])]])
            pos += blk
            blk = min(4 * blk, 256)
    best = None
    if jb is not None:
        l = int(order[jb])
        for c in np.flatnonzero(hi >= lo[l]).tolist():
            if (c,) in chosen or (c != l and rank[c] < jb):
                continue
            if novel is None and _nov_close(Z, Phi[:, c]):
                return None
            if c != l and (novel[c] if novel is not None else _novel(Z, Phi[:, c])):
                return None
        best = (float(score[l]), (l,), Phi[:, l])
    acc = [q[0][0] for q in beam]
    for a, b in zip(acc[:-1], acc[1:]):
        if not lo[a] > hi[b]:
            return None
    va = var_of[acc]
    for c in np.flatnonzero(hi >= lo[acc[-1]]).tolist():
        if c not in acc and np.count_nonzero((va == var_of[c]) & (lo[acc] > hi[c])) < BEAM_CAP:
            return None
    if best is None:
        return (best, beam, None, None)
    return (best, beam, float(lo[best[1][0]]), float(hi[best[1][0]]))


class _IncProj:
    """Explained parts in regression, kept while U' only gains rows.

    The caller sets ``Ut``, the matrix U', and ``p1``, the explained part of every single label,
    before each search. ``memo`` holds rule -> (rows of U' already counted, sums over these rows).
    """

    def __init__(self, Phi32, p1):
        self.Phi32 = Phi32
        self.p1 = p1
        self.Ut = None
        self.memo = {}

    def proj(self, beam, M):
        """Explained part of m_b phi_l, one row per rule of the beam and one column per label.

        Products are in float32, sums in float64.
        """
        k1 = self.Ut.shape[0]
        nb = len(beam)
        out = np.empty((nb, self.Phi32.shape[1]))
        blocks, cuts, owners = ([], [], [])
        for b in range(nb):
            r0, pv = self.memo.get(beam[b][0], (0, None))
            if r0 < k1:
                blocks.append(self.Ut[r0:k1].T * M[:, b : b + 1])
                cuts.append(k1 - r0)
                owners.append((b, pv))
            else:
                out[b] = pv
        if blocks:
            Pm = (np.hstack(blocks).astype(np.float32).T @ self.Phi32).astype(np.float64)
            sq = np.add.reduceat(Pm * Pm, np.cumsum([0] + cuts[:-1]), axis=0)
            for (b, pv), add in zip(owners, sq):
                pv = add if pv is None else pv + add
                self.memo[beam[b][0]] = (k1, pv)
                out[b] = pv
        return out
