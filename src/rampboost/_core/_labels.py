import numpy as np

from ._config import (
    COARSE,
    FINE,
    HIGH,
    LOW,
    MAX_COND,
    MIN_COV_ABS,
    MIN_MISSING,
    MISSING,
    P_COARSE,
    P_FINE,
    SPANS,
)


def _label_values(x, kind, a, b, fill):
    """Membership of one label on raw values x (NaN allowed)."""
    miss = np.isnan(x)
    if kind == MISSING:
        return miss.astype(np.float64)
    r = np.clip((np.where(miss, a, x) - a) / (b - a), 0.0, 1.0)
    if kind == LOW:
        r = 1.0 - r
    r[miss] = fill
    return r


def _pairs(knots, spans):
    """Knot pairs (a, b) of the ramps: given spans plus the full range, or all pairs."""
    m = knots.size
    pairs = set()
    if spans is None:
        for i in range(m - 1):
            for k in range(i + 1, m):
                pairs.add((i, k))
    else:
        for i in range(m - 1):
            for s in spans:
                if i + s < m:
                    pairs.add((i, i + s))
        if m >= 3:
            pairs.add((0, m - 1))
    return [(float(knots[i]), float(knots[k])) for i, k in sorted(pairs)]


def _build_labels(X):
    """Ramp labels of both vocabularies and missing flags: specs, training memberships
    (exact duplicates removed) and the indices of each vocabulary's labels."""
    n, d = X.shape
    raw = []
    for vocab, probs, spans in ((FINE, P_FINE, SPANS), (COARSE, P_COARSE, None)):
        for j in range(d):
            x = X[:, j]
            miss = np.isnan(x)
            xo = x[~miss]
            if xo.size >= 2:
                knots = np.unique(np.quantile(xo, probs))
                for a, b in _pairs(knots, spans):
                    r = np.clip((xo - a) / (b - a), 0.0, 1.0)
                    for kind, vals in ((HIGH, r), (LOW, 1.0 - r)):
                        fill = float(vals.mean())
                        col = np.empty(n)
                        col[~miss] = vals
                        col[miss] = fill
                        raw.append(((j, kind, a, b, fill), col, vocab))
            n_miss = int(miss.sum())
            if n_miss >= MIN_MISSING and n - n_miss >= MIN_MISSING:
                raw.append(((j, MISSING, 0.0, 1.0, 0.0), miss.astype(np.float64), vocab))
    specs, cols, flags, seen = ([], [], [], {})
    for spec, col, vocab in raw:
        if col.max() - col.min() < 1e-09:
            continue
        key = np.round(col, 9).tobytes()
        idx = seen.get(key)
        if idx is not None:
            flags[idx][vocab] = True
            continue
        seen[key] = len(specs)
        specs.append(spec)
        cols.append(col)
        fl = [False, False]
        fl[vocab] = True
        flags.append(fl)
    if not cols:
        empty = np.zeros(0, dtype=int)
        return ([], np.zeros((n, 0)), {FINE: empty, COARSE: empty})
    flags = np.array(flags, dtype=bool)
    members = {v: np.flatnonzero(flags[:, v]) for v in (FINE, COARSE)}
    return (specs, np.column_stack(cols), members)


def _context(cfg, P, var_of):
    """Arrays used by the search on the training rows of one vocabulary."""
    n = P.shape[0]
    min_cov = max(MIN_COV_ABS, cfg.min_cov_frac * n)
    return (P, P**2, P.astype(np.float32), var_of, P.sum(axis=0), min_cov, n - min_cov)


class _RowsPhi:
    """Phi[rows] read from PT (labels x rows), by columns."""

    def __init__(self, PT, rows, tr=False):
        self.PT = PT
        self.rows = rows
        self.tr = tr
        self.shape = (PT.shape[0], rows.size) if tr else (rows.size, PT.shape[0])
        if not tr:
            self.T = _RowsPhi(PT, rows, True)

    def __getitem__(self, key):
        l = key if self.tr else key[1]
        if isinstance(l, (int, np.integer)):
            return self.PT[l, self.rows]
        out = self.PT[np.ix_(np.asarray(l, dtype=np.intp), self.rows)]
        return out if self.tr else out.T


def _rule_rows(PT, rule, rows):
    R = np.ones(len(rows))
    for l in rule:
        R *= PT[l, rows]
    return R


def _rule_matrix(Phi, rules):
    R = np.ones((Phi.shape[0], len(rules)))
    for k, rule in enumerate(rules):
        for l in rule:
            R[:, k] *= Phi[:, l]
    return R


def _layout(rules, spec_of):
    """One entry per (rule, slot): variable, kind, endpoints, and slot -> condition map."""
    K = len(rules)
    width = max([MAX_COND] + [len(r) for r in rules])
    slot = np.full((K, width), -1, dtype=int)
    var, kind, a, b, rule_of, pos_of = ([], [], [], [], [], [])
    for k, rule in enumerate(rules):
        for s, l in enumerate(rule):
            j, kd, a0, b0, _ = spec_of(l)
            slot[k, s] = len(var)
            var.append(int(j))
            kind.append(int(kd))
            a.append(float(a0))
            b.append(float(b0))
            rule_of.append(k)
            pos_of.append(s)
    C = len(var)
    slot[slot < 0] = C
    return {
        "var": np.array(var, dtype=int),
        "kind": np.array(kind, dtype=int),
        "a": np.array(a, dtype=np.float64),
        "b": np.array(b, dtype=np.float64),
        "slot": slot,
        "rule": np.array(rule_of, dtype=int),
        "pos": np.array(pos_of, dtype=int),
    }


def _cond_data(X, var):
    Xc = X[:, var]
    obs = ~np.isnan(Xc)
    return (np.where(obs, Xc, 0.0), obs)


def _cond_mu(Xc, obs, kind, a, b, fill=None, grad=False):
    """Memberships of untied conditions (n x C), their missing-value fill and, if
    asked, the derivatives with respect to the endpoints a and b."""
    low = kind == LOW
    miss = kind == MISSING
    w = b - a
    z = (Xc - a) / w
    r = np.clip(z, 0.0, 1.0)
    mu = np.where(low, 1.0 - r, r)
    cnt = obs.sum(axis=0)
    den = np.maximum(cnt, 1)
    full = bool(obs.all())
    if fill is None:
        fill = np.where(cnt > 0, (mu if full else np.where(obs, mu, 0.0)).sum(axis=0) / den, 0.5)
        fill[miss] = 0.0
    if not full:
        mu = np.where(obs, mu, fill)
    if miss.any():
        mu[:, miss] = (~obs[:, miss]).astype(np.float64)
    if not grad:
        return (mu, fill)
    inside = (z > 0.0) & (z < 1.0)
    if not full:
        inside &= obs
    sign = np.where(low, -1.0, 1.0)
    dA = np.where(inside, (z - 1.0) / w, 0.0) * sign
    dB = np.where(inside, -z / w, 0.0) * sign
    if not full:
        dA = np.where(obs, dA, dA.sum(axis=0) / den)
        dB = np.where(obs, dB, dB.sum(axis=0) / den)
    if miss.any():
        dA[:, miss] = 0.0
        dB[:, miss] = 0.0
    return (mu, fill, dA, dB)


def _cond_design(mu, slot):
    """Design [1, rule memberships] and the per-slot memberships (n x K x MAX_COND)."""
    n = mu.shape[0]
    M = np.column_stack([mu, np.ones(n)])[:, slot]
    return (np.column_stack([np.ones(n), M.prod(axis=2)]), M)


class _Ctx(tuple):
    hb = None
