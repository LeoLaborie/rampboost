"""The search for the next rule: a beam search over products of conditions.

The problem. A model holds the constant and some rules, whose memberships are the columns of Q. A
new rule is a product of up to ``depth`` conditions on different columns. There are far too many to
try them all. Which one lowers the penalised loss most, once all weights are fitted again?

A label is one candidate condition, such as high(2..5), given by its memberships phi_l on the rows.
g holds the errors of the model, y - F in regression and y - p in classification. h holds the row
weights, 1 in regression and p (1 - p) in classification, and H = diag(h). alpha is the ridge
penalty of a rule. The simple version:

    A = Q'HQ + D                                    D holds the penalties of the current weights
    score(m) = (m'g)^2 / (m'Hm + alpha - m'HQ A^-1 Q'Hm)
    size 1:  m = phi_l                              for every label l
    size s:  m = m_b * phi_l                        for the rules b of the beam, l on a new column
    allowed if   min_cov <= sum of m <= max_cov
    beam   = the ``BEAM`` best, at most ``BEAM_CAP`` for the same columns
    best_s = the best that is not in the model and brings something new (_novel)
    best = best_1, then for each size s = 2, 3...:
        best = best_s   if score(best_s) > (1 + ``DEPTH_PEN``) score(best)
                                           + (s - size of best) ``DEPTH_CHI2`` noise

What the score means. It is the gain of a rule, the word used in ``_config.py`` and ``_greedy.py``,
not the output F of the model for a row. In regression it is the exact drop of ||y - F||^2 +
penalties when the rule joins and all weights are fitted again. In classification it is twice the
drop promised by the quadratic approximation of the log loss, which is close to the real drop but
not equal to it. The last term of the denominator, the explained part, is what the current rules
already explain of m.

The caller can pass other errors as g. Regression models that grow past 100 rules can use
leave-one-row-out errors (the error on each row, for weights fitted without it). The score is then
no longer this exact drop.

Why a margin for longer rules. ``DEPTH_CHI2`` is 2 log(``BEAM``), and ``noise`` is about the average
score of a condition that has nothing to do with the target. The beam gives about ``BEAM`` times
more candidates of size 2 than of size 1, so the luckiest of them scores higher for no good reason.

Why a fast version. The explained part m'HQ A^-1 Q'Hm = ||U'm||^2, with the matrix U' of _ut in
``_linalg.py``, needs one product with all labels per rule of the beam and per column of Q. With
tens of rules in the model it takes most of the time. Four ways to spend less:

- float32 products for the explained parts, from size 2 on. With many rows, _search_hb also has them
  at size 1, and for most other products from size 2 on. _search_hinc stays in float64;
- regression: sums kept from one search to the next (``cert``, ``inc``, and _search_hinc);
- a smaller basis for the labels, see ``_hat.py`` (``hb``, _search_hb and _search_hinc);
- classification: at the last size, stop if a bound proves that no candidate passes the margin.

All read at most ``CANDIDATES_SCAN`` candidates per size from 2 on. ``tests/test_core_search.py``
checks the meaning of the score, and that every variant finds a rule with the same score.
"""

import math

import numpy as np
from scipy.linalg import solve_triangular

from ._candidates import (
    _beam1,
    _CertFail,
    _certify,
    _exact_rows,
    _first_novel,
    _level1,
    _novel_many,
    _pick,
    _var_mask,
)
from ._config import (
    BAR_REJ,
    BIG_ROWS,
    CANDIDATES_SCAN,
    CERT_FAIL,
    CERT_KAPPA,
    CERT_KMIN,
    DEPTH_CHI2,
    DEPTH_PEN,
    HQ_LOW_MAX,
)
from ._hat import _bar_hat, _bar_rej, _cov_bad, _hat_proj, _hat_sq, _hq_low
from ._linalg import _gemm_tile, _smm, _spm, _spv


def _um(M, Ut):
    """The products U' diag(m_b) for every rule b of the beam, in float32.

    ``M`` holds the memberships m_b, one per column. The result has the rows of U' for the first
    rule, then for the second, and so on: multiplied by the labels, it gives U'(m_b * phi_l).
    """
    nb, (k1, n) = (M.shape[1], Ut.shape)
    UM = np.empty((nb, k1, n), dtype=np.float32)
    np.multiply(np.ascontiguousarray(M.T)[:, None, :], Ut[None, :, :], out=UM, casting="unsafe")
    return UM.reshape(nb * k1, n)


def _search(
    Phi,
    Phi2,
    Phi32,
    cov1,
    var_of,
    g,
    h,
    Ut,
    Z,
    noise,
    alpha,
    depth,
    min_cov,
    max_cov,
    chosen,
    hb=None,
    inc=None,
    novel=None,
    cert=None,
    levels=None,
    bar_skip=False,
    haux=None,
    chb=None,
):
    """Find the next rule. Returns (score, labels, memberships), or None if there is none.

    The rule and its score are defined at the top of this file.

        Phi, Phi2, Phi32    memberships of the labels (rows x labels), their squares, a float32 copy
        cov1, var_of        sum of the memberships and column of the data, for each label
        g, h                errors and row weights
        Ut                  the matrix U' of _ut, for the explained parts
        Z                   orthonormal basis of the constant and of the rules of the model, by rows
        noise               average score of a condition that has nothing to do with the target
        alpha, depth        ridge penalty of a rule, largest number of conditions
        min_cov, max_cov    limits for the sum of the memberships of a rule
        chosen              the rules of the model, as tuples of labels

    The other arguments choose a faster way to the same rule:

        hb, haux    basis of the labels and its tables (_hat_design): products go through the basis
        inc         _IncProj: explained parts kept, U' only gains rows
        cert        _CertProj: explained parts kept, with estimates of their errors. Exact products
                    replace them where the choice is in doubt. _CertFail if the doubt remains
        novel       for each label, whether it is new and not in the model, if the caller knows
        levels      a list that receives the best rule after each size: what a search with this size
                    as its ``depth`` returns. Not with ``cert``
        bar_skip    at the last size, stop as soon as no candidate can pass the margin
        chb         a basis used for this proof only (_bar_rej)
    """
    n, L = Phi.shape
    if cert is not None and (cert.fail >= CERT_FAIL or Ut.shape[0] < CERT_KMIN):
        if cert.fail >= CERT_FAIL:
            cert.fail *= 0.95
        cert = None
    one = None
    if cert is not None:
        one = _level1(
            Phi, Phi2, cov1, var_of, g, h, Ut, Z, alpha, min_cov, max_cov, chosen, novel, cert
        )
    if one is not None:
        pass
    elif inc is not None:
        num = (g @ Phi) ** 2
        p1 = inc.p1
    elif hb is None:
        P = Ut @ Phi
        num = (g @ Phi) ** 2
        p1 = np.einsum("kl,kl->l", P, P)
    else:
        Hb, Hb32, _ = hb
        P = _spm(Ut @ Hb, haux["CT"])
        num = _spv(g @ Hb, haux["CT"]) ** 2
        p1 = np.einsum("kl,kl->l", P, P)
    best_level = 1
    if one is None:
        den = np.maximum(h @ Phi2 + alpha - p1, alpha)
        score = np.where((cov1 >= min_cov) & (cov1 <= max_cov), num / den, -np.inf)
        order = np.argsort(-score)
        fin = np.isfinite(score[order])
        nf = fin.size if fin.all() else int(fin.argmin())
        best = _first_novel(order, nf, novel, score, Phi)
        pos, blk = (0, 8)
        while best is None and novel is None and (pos < nf):
            seg = [int(l) for l in order[pos : min(pos + blk, nf)] if (int(l),) not in chosen]
            if seg:
                hit = np.flatnonzero(_novel_many(Z, Phi[:, seg]))
                if hit.size:
                    l = seg[int(hit[0])]
                    best = (float(score[l]), (l,), Phi[:, l])
            pos += blk
            blk = min(4 * blk, 256)
        beam = _beam1(order, nf, var_of, Phi)
        b_lo = b_hi = None if best is None else best[0]
    else:
        best, beam, b_lo, b_hi = one
    if levels is not None:
        levels.append(best)
    k1 = Ut.shape[0]
    # Each level adds one condition to the rules of the beam.
    for level in range(2, depth + 1):
        if not beam:
            break
        nb = len(beam)
        last = (
            bar_skip and cert is None and (inc is None) and (level == depth) and (best is not None)
        )
        bar = 0.0
        if last:
            bar = best[0] * (1.0 + DEPTH_PEN) + (level - best_level) * DEPTH_CHI2 * noise
        if cert is None and inc is None and (L > 1) and (hb is None or hb[0].shape[1] > 1):
            MT = np.array([b[1] for b in beam])
            M = MT.T
            W = MT * MT * h
            # At the last level in the basis, m'Hm waits: _hq_low may be enough.
            hq = None if last and hb is not None and (hb[0].size <= HQ_LOW_MAX) else W @ Phi2
        else:
            MT = None
            M = np.column_stack([b[1] for b in beam])
            hq = (M * M * h[:, None]).T @ Phi2
        if cert is not None:
            num = ((M * g[:, None]).T @ Phi) ** 2
            cov = M.T @ Phi
            bad = (cov < min_cov) | (cov > max_cov)
            for b in range(nb):
                for v in beam[b][2]:
                    bad[b] |= var_of == v
            pa, S = cert.proj(beam, M, Ut)
            pp = np.maximum(pa, 0.0)
            # Estimated error of the explained parts: float32 rounding, float64 rounding, and the
            # change of the old rows of U'. It is an estimate, not a proven bound.
            e = (
                CERT_KAPPA * 2.0 ** (-24) * math.sqrt(n) * (pp + S)
                + 1e-12 * hq
                + cert.drift * np.sqrt(hq) * (2.0 * np.sqrt(pp) + cert.drift * np.sqrt(hq))
            )
            base = hq + alpha - pa
            score = num / np.maximum(base, alpha)
            lo = num / np.maximum(base + e, alpha) * (1.0 - 1e-12)
            hi = num / np.maximum(base - e, alpha) * (1.0 + 1e-12)
            done = np.zeros(nb, dtype=bool)
            take = min(score.size, CANDIDATES_SCAN)
            ok = None
            # Choose, then check that the choice holds for every score between lo and hi. If not,
            # give the rules of the beam in doubt their exact products, and choose again.
            while True:
                for arr in (score, lo, hi):
                    arr[bad] = -np.inf
                flat = score.ravel()
                idx = np.argpartition(-flat, take - 1)[:take]
                idx = idx[np.argsort(-flat[idx])]
                track = []
                new_beam, lvl_best = _pick(
                    idx,
                    flat,
                    L,
                    beam,
                    Phi,
                    var_of,
                    chosen,
                    Z,
                    None if novel is None else (M.T, Phi.T),
                    track,
                )
                J, jb = track
                if jb == -2 or J >= take:
                    break
                ok = _certify(
                    idx,
                    J,
                    lo.ravel(),
                    hi.ravel(),
                    beam,
                    L,
                    Phi,
                    var_of,
                    Z,
                    chosen,
                    new_beam,
                    lvl_best,
                    level == depth,
                )
                if isinstance(ok, dict) or ok is None or _gemm_tile() is None:
                    break
                ok -= set(np.flatnonzero(done).tolist())
                if not ok or 2 * (done.sum() + len(ok)) > nb:
                    ok = None
                    break
                for b_, pr in _exact_rows(sorted(ok), M, Ut, Phi32, nb).items():
                    score[b_] = lo[b_] = hi[b_] = num[b_] / np.maximum(hq[b_] + alpha - pr, alpha)
                    done[b_] = True
                ok = None
            cert.fail = 0.9 * cert.fail + 0.1 * (not isinstance(ok, dict))
            if isinstance(ok, dict):
                cert.n_settled += 1
                l_lo = l_hi = None
                if lvl_best is not None:
                    l_lo, l_hi = ok[lvl_best[1]]
            else:
                UM = np.empty((nb, k1, n), dtype=np.float32)
                np.multiply(
                    np.ascontiguousarray(M.T)[:, None, :], Ut[None, :, :], out=UM, casting="unsafe"
                )
                UM = UM.reshape(nb * k1, n)
                Pm = (UM @ Phi32).astype(np.float64).reshape(nb, k1, L)
                del UM
                proj = np.einsum("bkl,bkl->bl", Pm, Pm)
                del Pm
                score = num / np.maximum(hq + alpha - proj, alpha)
                score[bad] = -np.inf
                flat = score.ravel()
                idx = np.argpartition(-flat, take - 1)[:take]
                idx = idx[np.argsort(-flat[idx])]
                new_beam, lvl_best = _pick(
                    idx,
                    flat,
                    L,
                    beam,
                    Phi,
                    var_of,
                    chosen,
                    Z,
                    None if novel is None else (M.T, Phi.T),
                )
                l_lo = l_hi = None if lvl_best is None else lvl_best[0]
            if lvl_best is not None:
                if best is None:
                    best, b_lo, b_hi = (lvl_best, l_lo, l_hi)
                    best_level = level
                else:
                    # Exact scores: compare them. Otherwise the margin must be passed, or missed,
                    # for every score between the bounds.
                    if l_lo == l_hi and b_lo == b_hi:
                        bar = (
                            best[0] * (1.0 + DEPTH_PEN) + (level - best_level) * DEPTH_CHI2 * noise
                        )
                        up = lvl_best[0] > bar
                    else:
                        add = (level - best_level) * DEPTH_CHI2 * noise
                        bar_lo = b_lo * (1.0 + DEPTH_PEN) + add
                        bar_hi = b_hi * (1.0 + DEPTH_PEN) + add
                        if l_lo > bar_hi * (1.0 + 1e-12):
                            up = True
                        elif l_hi < bar_lo * (1.0 - 1e-12):
                            up = False
                        else:
                            raise _CertFail()
                    if up:
                        best, b_lo, b_hi = (lvl_best, l_lo, l_hi)
                        best_level = level
            beam = new_beam
            continue
        if inc is not None:
            num = ((M * g[:, None]).T @ Phi) ** 2
            cov = M.T @ Phi
            proj = inc.proj(beam, M)
            bad = (cov < min_cov) | (cov > max_cov)
            for b in range(nb):
                for v in beam[b][2]:
                    bad[b] |= var_of == v
        else:
            Mg = (M * g[:, None]).T if MT is None else MT * g
            if hb is None:
                num = (Mg @ Phi) ** 2
            else:
                num = _spm(Mg @ Hb, haux["CT"]) ** 2
            del Mg
            if MT is not None and hb is not None:
                cov = None
                bad = _cov_bad(MT, Hb, haux, min_cov, max_cov, Phi)
            else:
                cov = M.T @ Phi
                bad = (cov < min_cov) | (cov > max_cov)
            bad |= _var_mask(beam, var_of)
            UM = _um(M, Ut)
            if hb is None:
                if (
                    last
                    and chb is not None
                    and (chb[0].shape[1] <= BAR_REJ * L)
                    and _bar_rej(UM, M, Ut, chb, L, num, hq, cov, bad, alpha, bar)
                ):
                    if levels is not None:
                        levels.append(best)
                    break
                Pm = (UM @ Phi32).astype(np.float64).reshape(nb, k1, L)
            else:
                Rh = (UM @ Hb32).astype(np.float64)
                if last:
                    if _bar_hat(
                        Rh,
                        nb,
                        haux,
                        L,
                        num,
                        _hq_low(W, Hb, haux) if hq is None else hq,
                        bad,
                        alpha,
                        bar,
                    ):
                        if levels is not None:
                            levels.append(best)
                        break
                    if hq is None:
                        hq = W @ Phi2
                Pm = np.ascontiguousarray(_spm(Rh, haux["CT"])).reshape(nb, k1, L)
                del Rh
            proj = np.einsum("bkl,bkl->bl", Pm, Pm)
        score = num / np.maximum(hq + alpha - proj, alpha)
        score[bad] = -np.inf
        flat = score.ravel()
        # No candidate passes the margin: the best rule stays as it is.
        if last and flat.max() <= bar:
            if levels is not None:
                levels.append(best)
            break
        take = min(flat.size, CANDIDATES_SCAN)
        idx = np.argpartition(-flat, take - 1)[:take]
        idx = idx[np.argsort(-flat[idx])]
        new_beam, lvl_best = _pick(
            idx, flat, L, beam, Phi, var_of, chosen, Z, None if novel is None else (M.T, Phi.T)
        )
        if lvl_best is not None:
            if best is None:
                best = lvl_best
                best_level = level
            else:
                bar = best[0] * (1.0 + DEPTH_PEN) + (level - best_level) * DEPTH_CHI2 * noise
                if lvl_best[0] > bar:
                    best = lvl_best
                    best_level = level
        beam = new_beam
        if levels is not None:
            levels.append(best)
    # The callers stop when the score is not above 1e-12, so this must be certain too.
    if cert is not None and best is not None and (b_lo != b_hi):
        if not (b_lo > 1e-12 * (1.0 + 1e-09) or b_hi < 1e-12 * (1.0 - 1e-09)):
            raise _CertFail()
    return best


def _search_hb(
    Phi,
    Phi2,
    Phi32,
    cov1,
    var_of,
    g,
    h,
    Ut,
    Z,
    noise,
    alpha,
    depth,
    min_cov,
    max_cov,
    chosen,
    hb,
    novel=None,
    levels=None,
    bar_skip=False,
):
    """_search with every product in the basis ``hb`` of the labels.

    The explained parts come from small matrices, one per column of the data (_hat_proj), and the
    squares and the sums of memberships from the tables of _hat_aux. ``Phi2`` can be None, and
    ``Phi32`` is not used.

    From size 2 on, the products for the explained parts are in float32. From ``BIG_ROWS`` rows on,
    this starts at size 1, and from size 2 on the other products are in float32 too, except a part
    of the squares. They then skip the rows where the rule of the beam is 0. ``Ut`` can then be the
    pair (Lc, hQ) of _ut_tri. Since U' = Lc^-1 hQ', the products are made with hQ', and Lc is solved
    at the end, on fewer columns.
    """
    n, L = Phi.shape
    Hb, Hb32, _, aux = hb
    big = n >= BIG_ROWS
    if big:
        if isinstance(Ut, tuple):
            Lc, hQ = Ut
        else:
            Lc, hQ = (None, Ut.T)
        k1 = hQ.shape[1]
        # The columns hQ, g, 1 and h side by side: one product per rule of the beam.
        Cb = np.empty((n, k1 + 3), dtype=np.float32)
        Cb[:, :k1] = hQ
        Cb[:, k1] = g
        Cb[:, k1 + 1] = 1.0
        Cb[:, k1 + 2] = h
        P1 = (Cb[:, :k1].T @ Hb32).astype(np.float64)
        if Lc is not None:
            P1 = solve_triangular(Lc, P1, lower=True, check_finite=False)
    else:
        P1 = Ut @ Hb
    num = _spv(g @ Hb, aux["CT"]) ** 2
    hq = h @ Phi2 if Phi2 is not None else _hat_sq(h, Hb, aux)
    den = np.maximum(hq + alpha - _hat_proj(P1, 1, aux, L)[0], alpha)
    del P1
    score = np.where((cov1 >= min_cov) & (cov1 <= max_cov), num / den, -np.inf)
    order = np.argsort(-score)
    fin = np.isfinite(score[order])
    nf = fin.size if fin.all() else int(fin.argmin())
    best = _first_novel(order, nf, novel, score, Phi)
    best_level = 1
    pos, blk = (0, 8)
    while best is None and novel is None and (pos < nf):
        seg = [int(l) for l in order[pos : min(pos + blk, nf)] if (int(l),) not in chosen]
        if seg:
            hit = np.flatnonzero(_novel_many(Z, Phi[:, seg]))
            if hit.size:
                l = seg[int(hit[0])]
                best = (float(score[l]), (l,), Phi[:, l])
        pos += blk
        blk = min(4 * blk, 256)
    beam = _beam1(order, nf, var_of, Phi)
    if levels is not None:
        levels.append(best)
    if not big:
        Ut = np.ascontiguousarray(Ut)
        k1 = Ut.shape[0]
    # Each level adds one condition to the rules of the beam.
    for level in range(2, depth + 1):
        if not beam:
            break
        nb = len(beam)
        if big:
            M = np.column_stack([b[1] for b in beam])
            Bw = Hb32.shape[1]
            Y = np.empty((k1 + 3, nb * Bw))
            for b in range(nb):
                S = np.flatnonzero(M[:, b])
                ms = M[S, b].astype(np.float32)
                V = np.take(Cb, S, axis=0)
                V *= ms[:, None]
                V[:, k1 + 2] *= ms
                Y[:, b * Bw : (b + 1) * Bw] = V.T @ np.take(Hb32, S, axis=0)
                del V
            Pk = Y[:k1]
            if Lc is not None:
                Pk = solve_triangular(Lc, Pk, lower=True, check_finite=False)
            Rb = np.ascontiguousarray(Pk.reshape(k1, nb, Bw).transpose(1, 0, 2)).reshape(
                nb * k1, Bw
            )
            proj = _hat_proj(Rb, nb, aux, L)
            del Rb, Pk
            X1 = np.vstack(
                [Y[k1].reshape(nb, Bw), Y[k1 + 1].reshape(nb, Bw), Y[k1 + 2].reshape(nb, Bw)]
            )
            del Y
            W3 = M * M * h[:, None]
        else:
            MT = np.array([b[1] for b in beam])
            M = MT.T
            UM = np.empty((nb, k1, n), dtype=np.float32)
            np.multiply(MT[:, None, :], Ut[None, :, :], out=UM, casting="unsafe")
            proj = _hat_proj((UM.reshape(nb * k1, n) @ Hb32).astype(np.float64), nb, aux, L)
            del UM
            if Hb.shape[1] > 1:
                WtT = np.concatenate([MT * g, MT, MT * MT * h])
                X1 = WtT @ Hb
                W3 = WtT[2 * nb :].T
            else:
                Mc = np.ascontiguousarray(M)
                Wt = np.column_stack([Mc * g[:, None], Mc, Mc * Mc * h[:, None]])
                X1 = Wt.T @ Hb
                W3 = Wt[:, 2 * nb :]
        nc = _spm(X1[: 2 * nb], aux["CT"])
        num = nc[:nb] ** 2
        cov = nc[nb:]
        X3 = X1[2 * nb :]
        hq = _spm(np.hstack([X3, X3 - _smm(aux["DT"], W3).T]), aux["S2T"])
        lo, hi = (1e-09 * min_cov, 1e-09 * max_cov)
        near = (cov > min_cov - lo) & (cov < min_cov + lo) | (cov > max_cov - hi) & (
            cov < max_cov + hi
        )
        # Too close to a limit for the products in the basis: sum the memberships themselves.
        if near.any():
            nb_, nl_ = np.nonzero(near)
            Mc = M if big else np.ascontiguousarray(M)
            cov[nb_, nl_] = np.einsum("ij,ij->j", Mc[:, nb_], Phi[:, nl_])
            del Mc
        den = hq + alpha - proj
        np.maximum(den, alpha, out=den)
        score = num / den
        score[(cov < min_cov) | (cov > max_cov)] = -np.inf
        score[_var_mask(beam, var_of)] = -np.inf
        flat = score.ravel()
        if bar_skip and level == depth and (best is not None):
            bar = best[0] * (1.0 + DEPTH_PEN) + (level - best_level) * DEPTH_CHI2 * noise
            # No candidate passes the margin: the best rule stays as it is.
            if flat.max() <= bar:
                if levels is not None:
                    levels.append(best)
                break
        take = min(flat.size, CANDIDATES_SCAN)
        idx = np.argpartition(-flat, take - 1)[:take]
        idx = idx[np.argsort(-flat[idx])]
        new_beam, lvl_best = _pick(idx, flat, L, beam, Phi, var_of, chosen, Z, (M.T, Phi.T))
        if lvl_best is not None:
            if best is None:
                best = lvl_best
                best_level = level
            else:
                bar = best[0] * (1.0 + DEPTH_PEN) + (level - best_level) * DEPTH_CHI2 * noise
                if lvl_best[0] > bar:
                    best = lvl_best
                    best_level = level
        beam = new_beam
        if levels is not None:
            levels.append(best)
    return best


def _search_hinc(
    Phi,
    Phi2,
    cov1,
    var_of,
    g,
    Ut,
    Z,
    noise,
    alpha,
    depth,
    min_cov,
    max_cov,
    chosen,
    hinc,
    p1=None,
    novel=None,
):
    """_search for a regression with many rows, in the basis of the labels.

    ``hinc`` is a _HatInc: it holds the basis, and the explained parts from one search to the next.
    ``p1`` is the explained part of every single label, computed here if None. ``Phi2`` is not used:
    ``hinc`` holds the sums of the squares.
    """
    n, L = Phi.shape
    Hb, _, Cs, aux = hinc.hb
    if p1 is None:
        P = Ut @ Phi
        p1 = np.einsum("kl,kl->l", P, P)
        del P
    num = (g @ Phi) ** 2
    best_level = 1
    den = np.maximum(hinc.sq1 + alpha - p1, alpha)
    score = np.where((cov1 >= min_cov) & (cov1 <= max_cov), num / den, -np.inf)
    order = np.argsort(-score)
    fin = np.isfinite(score[order])
    nf = fin.size if fin.all() else int(fin.argmin())
    best = _first_novel(order, nf, novel, score, Phi)
    pos, blk = (0, 8)
    while best is None and novel is None and (pos < nf):
        seg = [int(l) for l in order[pos : min(pos + blk, nf)] if (int(l),) not in chosen]
        if seg:
            hit = np.flatnonzero(_novel_many(Z, Phi[:, seg]))
            if hit.size:
                l = seg[int(hit[0])]
                best = (float(score[l]), (l,), Phi[:, l])
        pos += blk
        blk = min(4 * blk, 256)
    beam = _beam1(order, nf, var_of, Phi)
    labs = aux["labs"]
    # Each level adds one condition to the rules of the beam.
    for level in range(2, depth + 1):
        if not beam:
            break
        nb = len(beam)
        M = np.column_stack([b[1] for b in beam])
        W3 = M * M
        X1 = np.column_stack([M * g[:, None], M, W3]).T @ Hb
        nc = X1[: 2 * nb] @ Cs
        num = nc[:nb] ** 2
        cov = nc[nb:]
        X3 = X1[2 * nb :]
        hq = np.hstack([X3, X3 - (aux["DT"] @ W3).T]) @ aux["S2"]
        lo, hi = (1e-09 * min_cov, 1e-09 * max_cov)
        near = (cov > min_cov - lo) & (cov < min_cov + lo) | (cov > max_cov - hi) & (
            cov < max_cov + hi
        )
        # Too close to a limit for the products in the basis: sum the memberships themselves.
        if near.any():
            nb_, nl_ = np.nonzero(near)
            cov[nb_, nl_] = np.einsum("ij,ij->j", M[:, nb_], Phi[:, nl_])
        proj = hinc.proj(beam, M, Ut)
        score = num / np.maximum(hq + alpha - proj, alpha)
        score[(cov < min_cov) | (cov > max_cov)] = -np.inf
        for b in range(nb):
            for j in beam[b][2]:
                score[b, labs[j]] = -np.inf
        flat = score.ravel()
        take = min(flat.size, CANDIDATES_SCAN)
        idx = np.argpartition(-flat, take - 1)[:take]
        idx = idx[np.argsort(-flat[idx])]
        new_beam, lvl_best = _pick(
            idx, flat, L, beam, Phi, var_of, chosen, Z, None if novel is None else (M.T, Phi.T)
        )
        if lvl_best is not None:
            if best is None:
                best = lvl_best
                best_level = level
            else:
                bar = best[0] * (1.0 + DEPTH_PEN) + (level - best_level) * DEPTH_CHI2 * noise
                if lvl_best[0] > bar:
                    best = lvl_best
                    best_level = level
        beam = new_beam
    return best
