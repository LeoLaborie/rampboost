"""Conditions, and how well each row meets them.

A rule such as

    IF age is high(20..60) AND dose is low(1..5)

joins conditions on different columns. In the core, a condition is called a label. It gives every
value x of its column a membership, from 0 (the condition does not hold) to 1 (it holds fully):

    high(a..b):  clip((x - a) / (b - a), 0, 1)    a ramp: 0 up to a, 1 from b on, straight between
    low(a..b):   1 - high(a..b)
    missing:     1 if the value is missing, 0 otherwise

A row meets a rule to the extent of the product of its memberships in the conditions. If x is
missing, ``high`` and ``low`` give a fixed membership instead, called fill: the mean membership of
the training rows whose value is known. A missing value then counts as an average row.

A label is stored as a tuple (column, kind, a, b, fill), called its spec. This file has two parts.

1. The labels that a rule can use before any rule is known (``_build_labels``). Their ends a and b
   are quantiles of the column. Two sets of labels, called vocabularies, are built, and
   cross-validation later chooses one of them for the whole model:

       fine      ramps between 11 quantiles, 1, 2 or 4 steps wide, or as wide as possible
       coarse    ramps between any two of 5 quantiles

   The memberships of the training rows form a matrix with one row per row of data and one column
   per label, called Phi. A rule is a tuple of columns of Phi.

2. The conditions of rules that are already chosen (from ``_layout`` on). There, each condition of
   each rule has its own a and b, even if two rules started from the same label, because
   ``_refine.py`` moves the ends in each rule separately. It needs the memberships and their
   derivatives by a and by b.
"""

import numpy as np

from ._config import (
    COARSE,
    FINE,
    HIGH,
    LOW,
    MIN_COV_ABS,
    MIN_MISSING,
    MIN_PLACES,
    MISSING,
    P_COARSE,
    P_FINE,
    SPANS,
)

# ---- the labels that a rule can use


def _label_values(x, kind, a, b, fill):
    """Membership of each value of x (which can hold NaN) in the label (kind, a, b, fill)."""
    missing = np.isnan(x)
    if kind == MISSING:
        return missing.astype(np.float64)
    membership = np.clip((np.where(missing, a, x) - a) / (b - a), 0.0, 1.0)
    if kind == LOW:
        membership = 1.0 - membership
    membership[missing] = fill
    return membership


def _pairs(knots, spans):
    """The ends (a, b) of the ramps to build on the increasing values ``knots``.

    ``spans`` lists the numbers of steps between a and b. The widest ramp, from the first knot to
    the last, is always added. If ``spans`` is None, every pair of knots makes a ramp.
    """
    n_knots = knots.size
    pairs = set()
    if spans is None:
        for first in range(n_knots - 1):
            for last in range(first + 1, n_knots):
                pairs.add((first, last))
    else:
        for first in range(n_knots - 1):
            for span in spans:
                if first + span < n_knots:
                    pairs.add((first, first + span))
        if n_knots >= 3:
            pairs.add((0, n_knots - 1))
    return [(float(knots[first]), float(knots[last])) for first, last in sorted(pairs)]


def _column_labels(j, x, quantiles, spans):
    """The labels of column j, whose training values are x, as a list of (spec, memberships of the
    training rows).

    ``missing`` is a label only if at least MIN_MISSING values are missing and as many are known.
    """
    missing = np.isnan(x)
    known = x[~missing]
    labels = []
    if known.size >= 2:
        knots = np.unique(np.quantile(known, quantiles))
        for a, b in _pairs(knots, spans):
            high = np.clip((known - a) / (b - a), 0.0, 1.0)
            for kind, values in ((HIGH, high), (LOW, 1.0 - high)):
                fill = float(values.mean())
                membership = np.empty(x.size)
                membership[~missing] = values
                membership[missing] = fill
                labels.append(((j, kind, a, b, fill), membership))
    if x.size - known.size >= MIN_MISSING and known.size >= MIN_MISSING:
        labels.append(((j, MISSING, 0.0, 1.0, 0.0), missing.astype(np.float64)))
    return labels


def _build_labels(X):
    """All the labels that a rule can use, from the training table X.

    Returns
    - specs: the list of labels (column, kind, a, b, fill);
    - Phi: the memberships of the training rows, one column per label;
    - members: for FINE and for COARSE, the positions of the labels of this vocabulary in specs.

    A label with the same membership for all rows is left out. Labels that cannot be told apart on
    the training rows (same memberships to 9 decimals), even if they are about different columns,
    are kept once: the first one stands for all of them, in both vocabularies if needed.
    """
    n, d = X.shape
    specs, columns, in_vocabulary = ([], [], [])
    position = {}  # rounded memberships -> position in specs
    for vocabulary, quantiles, spans in ((FINE, P_FINE, SPANS), (COARSE, P_COARSE, None)):
        for j in range(d):
            for spec, membership in _column_labels(j, X[:, j], quantiles, spans):
                if membership.max() - membership.min() < 1e-09:
                    continue
                key = np.round(membership, 9).tobytes()
                if key not in position:
                    position[key] = len(specs)
                    specs.append(spec)
                    columns.append(membership)
                    in_vocabulary.append([False, False])
                in_vocabulary[position[key]][vocabulary] = True
    if not specs:
        nothing = np.zeros(0, dtype=int)
        return ([], np.zeros((n, 0)), {FINE: nothing, COARSE: nothing})
    in_vocabulary = np.array(in_vocabulary, dtype=bool)
    members = {v: np.flatnonzero(in_vocabulary[:, v]) for v in (FINE, COARSE)}
    return (specs, np.column_stack(columns), members)


def _context(cfg, P, var_of):
    """What the search for a rule reads again and again, for the training memberships P.

    ``var_of`` gives the column of the data that each label is about. Returns P, its squares, a
    copy in single precision, ``var_of``, the sum of each column of P (the coverage of the label),
    and the smallest and largest coverage allowed for a rule. A rule that covers almost no row, or
    almost all of them, would rest on a few rows only.
    """
    n = P.shape[0]
    min_cov = max(MIN_COV_ABS, cfg.min_cov_frac * n)
    return (P, P**2, P.astype(np.float32), var_of, P.sum(axis=0), min_cov, n - min_cov)


class _Ctx(tuple):
    """The tuple of ``_context``, with room for the ramp basis of ``_hat.py`` (large data only)."""

    hb = None


class _RowsPhi:
    """Some rows of Phi, read when they are needed: for large data, a copy per fold is too much.

    ``PT`` is Phi transposed (labels x all rows), so that the memberships of a label lie next to
    each other in memory. With view = _RowsPhi(PT, rows), view[:, l] stands for Phi[rows][:, l] and
    view.T[l] for its transpose, where l is one label or a list of labels.
    """

    def __init__(self, PT, rows, transposed=False):
        self.PT = PT
        self.rows = rows
        self.transposed = transposed
        self.shape = (PT.shape[0], rows.size) if transposed else (rows.size, PT.shape[0])
        if not transposed:
            self.T = _RowsPhi(PT, rows, True)

    def __getitem__(self, key):
        labels = key if self.transposed else key[1]
        if isinstance(labels, (int, np.integer)):
            return self.PT[labels, self.rows]
        values = self.PT[np.ix_(np.asarray(labels, dtype=np.intp), self.rows)]
        return values if self.transposed else values.T


def _rule_rows(PT, rule, rows):
    """Membership of the given rows in one rule. PT is Phi transposed (labels x rows)."""
    R = np.ones(len(rows))
    for l in rule:
        R *= PT[l, rows]
    return R


def _rule_matrix(Phi, rules):
    """Membership of every row of Phi in every rule (rows x rules): products of columns of Phi."""
    R = np.ones((Phi.shape[0], len(rules)))
    for k, rule in enumerate(rules):
        for l in rule:
            R[:, k] *= Phi[:, l]
    return R


# ---- the conditions of chosen rules, each with its own ends


def _layout(rules, spec_of):
    """List the conditions of the rules, one after the other, whatever labels they share.

    A rule is a tuple of label numbers, and ``spec_of(l)`` gives the spec (column, kind, a, b, fill)
    of label number l. Returns a dictionary. With one entry per condition c:

        var[c], kind[c], a[c], b[c]    its column, its kind and its ends
        rule[c], pos[c]                the rule it belongs to, and its place in this rule

    and slot[k, s], the condition at place s of rule k. All rules get the same number of places, at
    least MIN_PLACES. An empty place holds the number of conditions, one more than the last one: the
    membership there is 1 (see ``_cond_design``).
    """
    n_places = max([MIN_PLACES] + [len(rule) for rule in rules])
    slot = np.full((len(rules), n_places), -1, dtype=int)
    var, kind, a, b, rule_of, pos_of = ([], [], [], [], [], [])
    for k, rule in enumerate(rules):
        for place, l in enumerate(rule):
            column, label_kind, start, end, _ = spec_of(l)
            slot[k, place] = len(var)
            var.append(int(column))
            kind.append(int(label_kind))
            a.append(float(start))
            b.append(float(end))
            rule_of.append(k)
            pos_of.append(place)
    slot[slot < 0] = len(var)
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
    """The column of X that each condition reads (rows x conditions), with 0 for a missing value,
    and the mask of the values that are known."""
    Xc = X[:, var]
    obs = ~np.isnan(Xc)
    return (np.where(obs, Xc, 0.0), obs)


def _cond_mu(Xc, obs, kind, a, b, fill=None, grad=False):
    """Membership of every row in every condition (rows x conditions).

    ``Xc`` and ``obs`` come from ``_cond_data``; ``kind``, ``a`` and ``b`` have one value per
    condition. Without ``fill``, the membership of a missing value is the mean over the known values
    of this table (0.5 if there is none). To predict new rows, give the ``fill`` of the training
    rows.

    Returns the memberships and ``fill``. With ``grad``, also their derivatives by a and by b. On
    the slope of high(a..b), where the membership is m = (x - a) / (b - a),

        dm/da = (m - 1) / (b - a)        dm/db = -m / (b - a)

    and 0 on the flat parts. The signs change for low(a..b). For a missing value, m is a mean over
    the known rows, so its derivative is the mean of theirs.
    """
    low = kind == LOW
    is_flag = kind == MISSING
    width = b - a
    z = (Xc - a) / width
    high = np.clip(z, 0.0, 1.0)
    mu = np.where(low, 1.0 - high, high)
    count = obs.sum(axis=0)
    divisor = np.maximum(count, 1)
    all_known = bool(obs.all())
    if fill is None:
        total = (mu if all_known else np.where(obs, mu, 0.0)).sum(axis=0)
        fill = np.where(count > 0, total / divisor, 0.5)
        fill[is_flag] = 0.0
    if not all_known:
        mu = np.where(obs, mu, fill)
    if is_flag.any():
        mu[:, is_flag] = (~obs[:, is_flag]).astype(np.float64)
    if not grad:
        return (mu, fill)
    on_slope = (z > 0.0) & (z < 1.0)
    if not all_known:
        on_slope &= obs
    sign = np.where(low, -1.0, 1.0)
    dA = np.where(on_slope, (z - 1.0) / width, 0.0) * sign
    dB = np.where(on_slope, -z / width, 0.0) * sign
    if not all_known:
        dA = np.where(obs, dA, dA.sum(axis=0) / divisor)
        dB = np.where(obs, dB, dB.sum(axis=0) / divisor)
    if is_flag.any():
        dA[:, is_flag] = 0.0
        dB[:, is_flag] = 0.0
    return (mu, fill, dA, dB)


def _cond_design(mu, slot):
    """From conditions to rules. ``mu`` holds the memberships in the conditions, ``slot`` the
    conditions of each rule (see ``_layout``).

    Returns the design matrix [1, membership in each rule], and M, where M[i, k, s] is the
    membership of row i in the condition at place s of rule k (1 at an empty place).
    """
    n = mu.shape[0]
    M = np.column_stack([mu, np.ones(n)])[:, slot]
    return (np.column_stack([np.ones(n), M.prod(axis=2)]), M)


def _moved_designs(X, lay, a, b, tr, va):
    """The design matrices of the training rows ``tr`` and of the held-out rows ``va``, for the
    conditions ``lay`` with the ends a and b. In both, a missing value gets its membership from the
    training rows."""
    Xc, obs = _cond_data(X[tr], lay["var"])
    mu, fill = _cond_mu(Xc, obs, lay["kind"], a, b)
    Qtr, _ = _cond_design(mu, lay["slot"])
    Xc, obs = _cond_data(X[va], lay["var"])
    mu, _ = _cond_mu(Xc, obs, lay["kind"], a, b, fill=fill)
    Qva, _ = _cond_design(mu, lay["slot"])
    return (Qtr, Qva)
