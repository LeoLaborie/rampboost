"""The same model, written with fewer rules.

The search often finds several rules about the same column. Take

    R1  +2.0  IF age is high(20..40)
    R2  +1.5  IF age is high(30..60)
    R3  +3.0  IF age is low(50..80) AND dose is high(1..5)
    R4  -1.0  IF age is low(20..40) AND dose is high(1..5)

A membership is a broken line in age, so 2.0 x high(20..40) + 1.5 x high(30..60) is one too, with
its corners at the ends of the ramps: 0 up to 20, 1 at 30, 2.5 at 40, 3.5 from 60 on. One rule can
say the same as R1 and R2, with a condition that lists these corners:

    +3.5  IF age is shape(20: 0, 30: 0.286, 40: 0.714, 60: 1)

R3 and R4 differ only by their condition on age. The conditions they share are called the context.
In general, for rules k with weights w_k, the same context, and conditions m_k on the same column x,

    sum over k of w_k * context * m_k(x) = context * g(x)    with g(x) = sum over k of w_k * m_k(x)

and g is a broken line. A membership lies between 0 and 1, so g is written

    g(x) = shift + weight * shape(x)

If the shift is not 0, it becomes one more rule, made of the context alone (or a part of the
intercept, if there is no context). Merging rules this way does not change the predictions, except
for rounding errors.

This is done in full mode only, and only if no rule ends with a linear formula. With
``compact=True``, the rules stay as they were found: a single ramp is easier to read than a shape.

A ``shape`` label is a tuple (column, SHAPE, corners, memberships at the corners, membership of a
missing value). It is constant beyond the first and the last corner. The other labels are those of
``_labels.py``.
"""

import numpy as np

from ._config import MISSING, SHAPE
from ._labels import _label_values

# ---- labels as broken lines


def _lab_knots(lab):
    """The values of x where the membership can change its slope. There are none for ``missing``."""
    if lab[1] == SHAPE:
        return lab[2]
    if lab[1] == MISSING:
        return np.zeros(0)
    return np.array([lab[2], lab[3]], dtype=np.float64)


def _lab_values(lab, x):
    """Membership of each value of x (which can hold NaN) in a label of any kind."""
    if lab[1] != SHAPE:
        return _label_values(x, lab[1], lab[2], lab[3], lab[4])
    corners, memberships = (lab[2], lab[3])
    missing = np.isnan(x)
    values = np.interp(np.where(missing, corners[0], x), corners, memberships)
    values[missing] = lab[4]
    return values


def _lab_missing(lab):
    """Membership of a missing value."""
    return 1.0 if lab[1] == MISSING else float(lab[4])


def _sum_labels(labs, ids, weights):
    """The broken line g = sum of weight * label, for the labels ``ids``, all on one column.

    Returns its corners, its values there, its value for a missing x, and its smallest and largest
    values.
    """
    corners = np.unique(np.concatenate([_lab_knots(labs[l]) for l in ids]))
    if corners.size == 0:
        corners = np.zeros(1)
    g = np.zeros(corners.size)
    g_missing = 0.0
    for l, weight in zip(ids, weights):
        g += weight * _lab_values(labs[l], corners)
        g_missing += weight * _lab_missing(labs[l])
    g_missing = float(g_missing)
    return (corners, g, g_missing, min(float(g.min()), g_missing), max(float(g.max()), g_missing))


def _flat(lo, hi):
    """Whether a function that stays between lo and hi is constant, up to rounding errors."""
    return not hi - lo > 1e-12 * max(1.0, abs(lo), abs(hi))


# ---- the merge


def _merged_model(specs, rules, weights, bias):
    """Merge the rules of a model as long as two of them differ only by a condition on one column.

    The model is a list of labels ``specs``, the rules (tuples of positions in this list), their
    weights and the intercept ``bias``. The result has the same form: labels, rules, weights, bias.
    It is None if no rule is left, because the model is constant.

    The longest rules come first: the shift of a merge makes a rule with one condition less, which
    is then merged with the others of its length.
    """
    labs, terms = _distinct_labels(specs, rules, weights)
    for size in range(max(len(ids) for _, ids in terms), 1, -1):
        terms = _merge_contexts(terms, size, labs)
    terms, bias = _merge_columns(terms, float(bias), labs)
    if not terms:
        return None
    used = sorted({l for _, ids in terms for l in ids})
    position = {l: i for i, l in enumerate(used)}
    return (
        [labs[l] for l in used],
        [tuple(position[l] for l in ids) for _, ids in terms],
        np.array([weight for weight, _ in terms], dtype=np.float64),
        bias,
    )


def _distinct_labels(specs, rules, weights):
    """Give the same number to equal labels, so that equal contexts can be recognised.

    Returns the list of distinct labels, and the rules as pairs (weight, sorted label numbers).
    """
    labs, number_of, terms = ([], {}, [])
    for rule, weight in zip(rules, weights):
        ids = []
        for l in rule:
            column, kind, a, b, fill = specs[l]
            lab = (int(column), int(kind), float(a), float(b), float(fill))
            if lab not in number_of:
                number_of[lab] = len(labs)
                labs.append(lab)
            ids.append(number_of[lab])
        terms.append((float(weight), tuple(sorted(ids))))
    return (labs, terms)


def _merge_contexts(terms, size, labs):
    """Merge the rules with ``size`` conditions that differ only by one condition on one column.

    ``terms`` holds pairs (weight, label numbers). Returns the new ones. The new shapes are added to
    ``labs``. A rule can often be merged with several groups of others: the largest group is always
    merged first, which gives a short list, but not always the shortest one.
    """
    waiting = [term for term in terms if len(term[1]) == size]
    others = [term for term in terms if len(term[1]) != size]
    merged = []
    while len(waiting) >= 2:
        context, column, group = _largest_group(waiting, size, labs)
        if len(group) < 2:
            break
        corners, g, g_missing, lo, hi = _sum_labels(
            labs, [l for _, l in group], [waiting[i][0] for i, _ in group]
        )
        taken = {i for i, _ in group}
        waiting = [term for i, term in enumerate(waiting) if i not in taken]
        if _flat(lo, hi):
            if lo != 0.0:
                others.append((lo, context))
            continue
        if lo >= 0.0:
            weight, shift = (hi, 0.0)
        elif hi <= 0.0:
            weight, shift = (lo, 0.0)
        else:
            weight, shift = (hi - lo, lo)
        labs.append((column, SHAPE, corners, (g - shift) / weight, (g_missing - shift) / weight))
        merged.append((weight, tuple(sorted(context + (len(labs) - 1,)))))
        if shift != 0.0:
            others.append((shift, context))
    return others + merged + waiting


def _largest_group(terms, size, labs):
    """The context and the column shared by the most rules, all with ``size`` conditions.

    Returns the context (label numbers), the column, and the rules as pairs (position in ``terms``,
    number of the label on this column).
    """
    groups = {}
    for i, (_, ids) in enumerate(terms):
        for place in range(size):
            context = ids[:place] + ids[place + 1 :]
            column = labs[ids[place]][0]
            groups.setdefault((context, column), []).append((i, ids[place]))
    (context, column), group = max(groups.items(), key=lambda item: len(item[1]))
    return (context, column, group)


def _merge_columns(terms, bias, labs):
    """Merge the rules with a single condition: one rule per column is enough.

    The shift is the smallest value of the sum and goes to the intercept, so the weight of a merged
    rule is positive. Returns the new terms and the new intercept, and adds the shapes to ``labs``.
    """
    by_column = {}
    out = []
    for weight, ids in terms:
        if len(ids) == 1:
            by_column.setdefault(labs[ids[0]][0], []).append((weight, ids[0]))
        else:
            out.append((weight, ids))
    for column, group in by_column.items():
        if len(group) == 1:
            weight, l = group[0]
            out.append((weight, (l,)))
            continue
        corners, g, g_missing, lo, hi = _sum_labels(
            labs, [l for _, l in group], [weight for weight, _ in group]
        )
        bias += lo
        if _flat(lo, hi):
            continue
        labs.append((column, SHAPE, corners, (g - lo) / (hi - lo), (g_missing - lo) / (hi - lo)))
        out.append((hi - lo, (len(labs) - 1,)))
    return (out, bias)


# ---- predictions


def _merged_values(X, labels, rules, weights, bias):
    """Scores of the rows of X: bias + sum over the rules of weight * product of memberships. The
    arguments after X are what ``_merged_model`` returns."""
    memberships = {}
    F = np.full(X.shape[0], bias)
    for rule, weight in zip(rules, weights):
        in_rule = np.ones(X.shape[0])
        for l in rule:
            if l not in memberships:
                memberships[l] = _lab_values(labels[l], X[:, labels[l][0]])
            in_rule = in_rule * memberships[l]
        F = F + weight * in_rule
    return F
