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
from ._linalg import GEMM_TILE, _smm, _spm, _spv


def _um(M, Ut):
    """(U o m_b)' in float32 for every beam member, laid out as _search multiplies it."""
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
    phi,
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
    """Beam search of the non-redundant conjunction with the best orthogonal Newton
    gain; deeper rules must beat shallower ones by the multiplicity allowance. With hb
    (_hat_design), the products with the labels go through the basis. levels (a list,
    no cert): the best after each level, i.e. what a search to that depth returns.
    bar_skip: at the last level, when no candidate can beat the depth bar (certified by
    bounds on the projections, haux: the hat Grams of hb; chb: a hat design used for
    these bounds only), the exact products, the sort and _pick are skipped; the best is
    the same."""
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
        Hb, Hb32, Cs = hb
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
    U = Ut.T
    k1 = U.shape[1]
    for level in range(2, depth + 1):
        if not beam:
            break
        nb = len(beam)
        last = (
            bar_skip and cert is None and (inc is None) and (level == depth) and (best is not None)
        )
        bar = 0.0
        if last:
            bar = best[0] * (1.0 + DEPTH_PEN) + (level - best_level) * DEPTH_CHI2 * phi
        if cert is None and inc is None and (L > 1) and (hb is None or hb[0].shape[1] > 1):
            MT = np.array([b[1] for b in beam])
            M = MT.T
            W = MT * MT * h
            hq = (
                None
                if last and hb is not None and (haux is not None) and (hb[0].size <= HQ_LOW_MAX)
                else W @ Phi2
            )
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
            cert.stats[0] += 1
            ok = None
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
                if isinstance(ok, dict) or ok is None or GEMM_TILE is None:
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
                cert.stats[1] += 1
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
                    if l_lo == l_hi and b_lo == b_hi:
                        bar = best[0] * (1.0 + DEPTH_PEN) + (level - best_level) * DEPTH_CHI2 * phi
                        up = lvl_best[0] > bar
                    else:
                        add = (level - best_level) * DEPTH_CHI2 * phi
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
            if levels is not None:
                levels.append(best)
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
            if MT is not None and hb is not None and (haux is not None):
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
                if last and haux is not None:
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
                bar = best[0] * (1.0 + DEPTH_PEN) + (level - best_level) * DEPTH_CHI2 * phi
                if lvl_best[0] > bar:
                    best = lvl_best
                    best_level = level
        beam = new_beam
        if levels is not None:
            levels.append(best)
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
    phi,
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
    """_search through a hat design (same choices): projections as quadratic forms of
    per-variable Grams, squares and coverages through the basis. Past BIG_ROWS: Ut may
    be (Lc, hQ), U' = Lc^-1 hQ'; float32, rows where the member is not zero."""
    n, L = Phi.shape
    Hb, Hb32, Cs, aux = hb
    big = n >= BIG_ROWS
    if big:
        if isinstance(Ut, tuple):
            Lc, hQ = Ut
        else:
            Lc, hQ = (None, Ut.T)
        k1 = hQ.shape[1]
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
    labs = aux["labs"]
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
            bar = best[0] * (1.0 + DEPTH_PEN) + (level - best_level) * DEPTH_CHI2 * phi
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
                bar = best[0] * (1.0 + DEPTH_PEN) + (level - best_level) * DEPTH_CHI2 * phi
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
    phi,
    alpha,
    depth,
    min_cov,
    max_cov,
    chosen,
    hinc,
    p1=None,
    novel=None,
):
    """_search (h = 1), deeper levels through the hat basis (_HatInc)."""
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
                bar = best[0] * (1.0 + DEPTH_PEN) + (level - best_level) * DEPTH_CHI2 * phi
                if lvl_best[0] > bar:
                    best = lvl_best
                    best_level = level
        beam = new_beam
    return best
