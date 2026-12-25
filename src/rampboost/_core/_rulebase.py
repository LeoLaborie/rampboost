import numpy as np

from ._config import MISSING, SHAPE
from ._labels import _label_values


def _lab_knots(lab):
    if lab[1] == SHAPE:
        return lab[2]
    if lab[1] == MISSING:
        return np.zeros(0)
    return np.array([lab[2], lab[3]], dtype=np.float64)


def _lab_values(lab, x):
    """Membership of a ramp, missing or piecewise-linear (shape) label on raw values."""
    if lab[1] != SHAPE:
        return _label_values(x, lab[1], lab[2], lab[3], lab[4])
    miss = np.isnan(x)
    out = np.interp(np.where(miss, lab[2][0], x), lab[2], lab[3])
    out[miss] = lab[4]
    return out


def _lab_missing(lab):
    return 1.0 if lab[1] == MISSING else float(lab[4])


def _sum_labels(labs, ids, ws):
    """Weighted sum of labels of one variable, a piecewise-linear function: its knots,
    its values there and its value for a missing input."""
    xs = np.unique(np.concatenate([_lab_knots(labs[l]) for l in ids]))
    if xs.size == 0:
        xs = np.zeros(1)
    g = np.zeros(xs.size)
    g_nan = 0.0
    for l, w in zip(ids, ws):
        g += w * _lab_values(labs[l], xs)
        g_nan += w * _lab_missing(labs[l])
    return (xs, g, float(g_nan))


def _flat(lo, hi):
    return not hi - lo > 1e-12 * max(1.0, abs(lo), abs(hi))


def _compact(specs, rules, weights, bias):
    """Same function, fewer rules (module docstring); if g changes sign, its minimum
    goes to a rule of the context alone, merged in turn. Labels, rules, weights, bias."""
    labs, ids_of, rl = ([], {}, [])
    for rule, w in zip(rules, weights):
        ids = []
        for l in rule:
            s = specs[l]
            key = (int(s[0]), int(s[1]), float(s[2]), float(s[3]), float(s[4]))
            if key not in ids_of:
                ids_of[key] = len(labs)
                labs.append(key)
            ids.append(ids_of[key])
        rl.append((float(w), tuple(sorted(ids))))
    bias = float(bias)
    for size in range(max(len(r[1]) for r in rl), 1, -1):
        pool = [r for r in rl if len(r[1]) == size]
        rest = [r for r in rl if len(r[1]) != size]
        done = []
        while len(pool) >= 2:
            groups = {}
            for i, (_, ids) in enumerate(pool):
                for p in range(size):
                    key = (ids[:p] + ids[p + 1 :], labs[ids[p]][0])
                    groups.setdefault(key, []).append((i, ids[p]))
            best_key, best = (None, None)
            for key, mem in groups.items():
                if len(mem) >= 2 and (best is None or len(mem) > len(best)):
                    best_key, best = (key, mem)
            if best is None:
                break
            ctx, j = best_key
            xs, g, g_nan = _sum_labels(labs, [l for _, l in best], [pool[i][0] for i, _ in best])
            taken = {i for i, _ in best}
            pool = [r for i, r in enumerate(pool) if i not in taken]
            lo = min(float(g.min()), g_nan)
            hi = max(float(g.max()), g_nan)
            if _flat(lo, hi):
                if lo != 0.0:
                    rest.append((lo, ctx))
                continue
            if lo >= 0.0:
                w_new, shift = (hi, 0.0)
            elif hi <= 0.0:
                w_new, shift = (lo, 0.0)
            else:
                w_new, shift = (hi - lo, lo)
            labs.append((j, SHAPE, xs, (g - shift) / w_new, (g_nan - shift) / w_new))
            done.append((w_new, tuple(sorted(ctx + (len(labs) - 1,)))))
            if shift != 0.0:
                rest.append((shift, ctx))
        rl = rest + done + pool
    singles, out = ({}, [])
    for w, ids in rl:
        if len(ids) == 1:
            singles.setdefault(labs[ids[0]][0], []).append((w, ids[0]))
        else:
            out.append((w, ids))
    for j, mem in singles.items():
        if len(mem) == 1:
            out.append((mem[0][0], (mem[0][1],)))
            continue
        xs, g, g_nan = _sum_labels(labs, [l for _, l in mem], [w for w, _ in mem])
        lo = min(float(g.min()), g_nan)
        hi = max(float(g.max()), g_nan)
        bias += lo
        if _flat(lo, hi):
            continue
        labs.append((j, SHAPE, xs, (g - lo) / (hi - lo), (g_nan - lo) / (hi - lo)))
        out.append((hi - lo, (len(labs) - 1,)))
    if not out:
        return None
    used = sorted({l for _, ids in out for l in ids})
    remap = {l: i for i, l in enumerate(used)}
    return (
        [labs[l] for l in used],
        [tuple(remap[l] for l in ids) for _, ids in out],
        np.array([w for w, _ in out], dtype=np.float64),
        bias,
    )


def _compact_values(X, labels, rules, weights, bias):
    cache = {}
    F = np.full(X.shape[0], bias)
    for rule, w in zip(rules, weights):
        m = np.ones(X.shape[0])
        for l in rule:
            if l not in cache:
                cache[l] = _lab_values(labels[l], X[:, labels[l][0]])
            m = m * cache[l]
        F = F + w * m
    return F
