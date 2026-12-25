"""Conditions, and the merge of rules that share columns.

A condition gives every value x of a column a membership between 0 and 1:

    high(a..b):  (x - a) / (b - a), cut to stay between 0 and 1
    low(a..b):   1 - high(a..b)
    missing:     1 if the value is missing, 0 otherwise

A rule multiplies the memberships of its conditions, and the model adds weight times product over
the rules. The conditions of one column are piecewise linear in x, so a weighted sum of them is
piecewise linear too. Rules that differ only by their condition on one column can therefore be
merged into a single rule, whose condition ``shape`` lists the points of the broken line. The merge
changes how the model is written, not the function: that is what the 200 random models below check.
"""

import numpy as np
import pytest

from rampboost._core._config import HIGH, LOW, MISSING, SHAPE
from rampboost._core._labels import _build_labels, _cond_data, _cond_mu, _label_values
from rampboost._core._rulebase import _merged_model, _merged_values

# Conditions.


def test_high_rises_in_a_straight_line_between_its_bounds():
    x = np.array([-50.0, 10.0, 12.5, 15.0, 20.0, 1e9])
    np.testing.assert_array_equal(
        _label_values(x, HIGH, 10.0, 20.0, 0.3), [0.0, 0.0, 0.25, 0.5, 1.0, 1.0]
    )


def test_low_is_one_minus_high():
    x = np.array([-50.0, 10.0, 12.5, 15.0, 20.0, 1e9])
    np.testing.assert_array_equal(
        _label_values(x, LOW, 10.0, 20.0, 0.3), [1.0, 1.0, 0.75, 0.5, 0.0, 0.0]
    )


@pytest.mark.parametrize("kind", [HIGH, LOW])
def test_a_missing_value_gets_the_membership_chosen_for_it(kind):
    assert _label_values(np.array([np.nan]), kind, 10.0, 20.0, 0.3) == 0.3


def test_missing_is_one_only_where_the_value_is_missing():
    x = np.array([np.nan, 0.0, -3.0])
    np.testing.assert_array_equal(_label_values(x, MISSING, 0.0, 1.0, 0.0), [1.0, 0.0, 0.0])


def training_table():
    """A continuous column, a column of whole numbers and a constant one, with missing values."""
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.normal(size=80), rng.integers(0, 4, 80), np.full(80, 7.0)])
    X[:10, 0] = np.nan
    X[5:25, 1] = np.nan
    return X


def test_training_memberships_are_between_zero_and_one():
    _, memberships, _ = _build_labels(training_table())
    assert memberships.min() == 0.0
    assert memberships.max() == 1.0


def test_some_conditions_cover_nearly_the_whole_column():
    """From the lowest to the highest quantile of each of the two sets of candidate bounds."""
    X = np.random.default_rng(0).normal(size=(200, 1))
    bounds = {label[2:4] for label in _build_labels(X)[0]}
    for lowest, highest in [(0.03, 0.97), (0.05, 0.95)]:
        assert tuple(float(np.quantile(X, q)) for q in (lowest, highest)) in bounds


def test_no_condition_on_a_constant_column():
    labels, _, _ = _build_labels(training_table())
    assert {label[0] for label in labels} == {0, 1}


def test_a_missing_value_counts_as_the_average_row():
    X = training_table()
    labels, memberships, _ = _build_labels(X)
    for (column, kind, _, _, if_missing), values in zip(labels, memberships.T, strict=True):
        if kind != MISSING:
            assert if_missing == pytest.approx(values[~np.isnan(X[:, column])].mean(), rel=1e-12)


def test_training_and_prediction_use_the_same_memberships():
    """The memberships of the training rows are computed by other functions than predictions."""
    X = training_table()
    labels, memberships, _ = _build_labels(X)
    columns, kinds, starts, ends, _ = (np.array(values) for values in zip(*labels, strict=True))
    adjusted, _ = _cond_mu(*_cond_data(X, columns.astype(int)), kinds, starts, ends)
    predicted = np.column_stack([_label_values(X[:, label[0]], *label[1:]) for label in labels])
    np.testing.assert_allclose(memberships, predicted, rtol=0, atol=1e-14)
    np.testing.assert_allclose(adjusted, predicted, rtol=0, atol=1e-14)


# The merge, on models small enough to check by hand. A condition is written (column, kind, start,
# end, membership of a missing value), a rule is a tuple of positions in the list of conditions.


def test_two_rules_on_one_column_become_one_shape():
    conditions = [(0, HIGH, 0.0, 1.0, 0.5), (0, HIGH, 1.0, 2.0, 0.25)]
    merged, rules, weights, start = _merged_model(conditions, [(0,), (1,)], [1.0, 3.0], 10.0)
    # The sum is 0 at x = 0, then 1 at x = 1, then 1 + 3 at x = 2. Missing: 1 x 0.5 + 3 x 0.25.
    [(column, kind, x, membership, if_missing)] = merged
    assert (column, kind, rules, start) == (0, SHAPE, [(0,)], 10.0)
    assert list(weights) == [4.0]
    assert (list(x), list(membership), if_missing) == ([0.0, 1.0, 2.0], [0.0, 0.25, 1.0], 0.3125)


def test_the_starting_value_takes_the_lowest_point_of_a_sum_that_changes_sign():
    conditions = [(0, HIGH, 0.0, 1.0, 0.5), (0, HIGH, 1.0, 2.0, 0.5)]
    merged, _, weights, start = _merged_model(conditions, [(0,), (1,)], [1.0, -3.0], 10.0)
    # The sum is 0, then 1, then 1 - 3 = -2: memberships must be positive, so 10 becomes 10 - 2.
    assert start == 8.0
    assert list(weights) == [3.0]
    np.testing.assert_allclose(merged[0][3], [2 / 3, 1.0, 0.0], rtol=1e-15)


def test_a_condition_shared_by_two_rules_is_kept_as_it_is():
    conditions = [(0, LOW, 0.0, 1.0, 0.5), (1, HIGH, 0.0, 1.0, 0.5), (1, HIGH, 1.0, 2.0, 0.5)]
    merged, rules, weights, _ = _merged_model(conditions, [(0, 1), (0, 2)], [2.0, 2.0], 0.0)
    assert list(weights) == [4.0]
    assert merged[0] == (0, LOW, 0.0, 1.0, 0.5)
    assert merged[1][:2] == (1, SHAPE)
    assert rules == [(0, 1)]


def test_rules_that_cancel_out_disappear():
    conditions = [(0, HIGH, 0.0, 1.0, 0.5), (0, LOW, 0.0, 1.0, 0.5), (1, HIGH, 0.0, 1.0, 0.5)]
    # high + low = 1 everywhere, so the first two rules only move the starting value.
    _, rules, weights, start = _merged_model(conditions, [(0,), (1,), (2,)], [2.0, 2.0, 5.0], 1.0)
    assert (len(rules), list(weights), start) == (1, [5.0], 3.0)


# The merge, on random models with missing values and up to three conditions per rule.


def random_model(rng, n_conditions=12, n_rules=20, n_columns=4):
    conditions = []
    for _ in range(n_conditions):
        column = int(rng.integers(n_columns))
        kind = int(rng.choice([HIGH, LOW, MISSING]))
        start, end = np.sort(rng.normal(size=2))
        if kind == MISSING:
            conditions.append((column, MISSING, 0.0, 1.0, 0.0))
        else:
            conditions.append((column, kind, float(start), float(end), float(rng.random())))
    rules = []
    while len(rules) < n_rules:
        rule = rng.choice(n_conditions, size=rng.integers(1, 4), replace=False).tolist()
        if len({conditions[i][0] for i in rule}) == len(rule):  # one condition per column at most
            rules.append(tuple(rule))
    return conditions, rules, rng.normal(size=n_rules)


def random_rows(rng, n_rows=100, n_columns=4):
    X = rng.normal(size=(n_rows, n_columns))
    X[rng.random(X.shape) < 0.1] = np.nan
    return X


def predict(X, conditions, rules, weights, start):
    """The model as the top of this file defines it, without the functions of the package."""

    def membership(column, kind, a, b, if_missing):
        x = X[:, column]
        if kind == MISSING:
            return np.isnan(x).astype(float)
        high = np.clip((x - a) / (b - a), 0, 1)
        return np.where(np.isnan(x), if_missing, high if kind == HIGH else 1 - high)

    values = np.column_stack([membership(*condition) for condition in conditions])
    return start + sum(
        w * values[:, rule].prod(axis=1) for w, rule in zip(weights, rules, strict=True)
    )


@pytest.fixture(scope="module")
def merged_models():
    """200 random models, each with rows to predict and its merged form."""
    models = []
    for seed in range(200):
        rng = np.random.default_rng(seed)
        conditions, rules, weights = random_model(rng)
        merged = _merged_model(conditions, rules, weights, 0.3)
        models.append((random_rows(rng), (conditions, rules, weights, 0.3), merged))
    return models


def test_merged_rules_predict_the_same(merged_models):
    for X, model, merged in merged_models:
        np.testing.assert_allclose(
            _merged_values(X, *merged), predict(X, *model), rtol=0, atol=1e-12
        )


def test_merged_memberships_are_between_zero_and_one(merged_models):
    for _, _, (conditions, _, _, _) in merged_models:
        for condition in conditions:
            if condition[1] == SHAPE:
                assert np.all((condition[3] >= 0) & (condition[3] <= 1))
                assert 0 <= condition[4] <= 1


def test_merge_never_adds_rules(merged_models):
    for _, (_, rules, _, _), (_, merged_rules, _, _) in merged_models:
        assert len(merged_rules) <= len(rules)
