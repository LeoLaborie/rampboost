"""Rows of one group are never split between the two sides of the internal cross-validation."""

import numpy as np
import pandas as pd
import pytest

from rampboost import RampBoostClassifier, RampBoostRegressor
from rampboost._core._config import _Settings
from rampboost._core._validation import _folds

rng = np.random.default_rng(0)
N_GROUPS, ROWS_PER_GROUP = 30, 6
GROUPS = np.repeat(np.arange(N_GROUPS), ROWS_PER_GROUP)

# Every row of a group has the same features, and a target that has nothing to do with them. The
# features only help to recognise a group already seen: good for rows of that group, useless for
# the others.
X = rng.normal(size=(N_GROUPS, 4))[GROUPS]
GROUP_EFFECT = rng.normal(size=N_GROUPS)[GROUPS]
Y = GROUP_EFFECT + 0.1 * rng.normal(size=len(GROUPS))


@pytest.mark.parametrize("task", ["regression", "binary"])
@pytest.mark.parametrize("n_groups", [2, 3, 30])
def test_no_group_is_on_both_sides_of_a_fold(task, n_groups):
    y = Y if task == "regression" else (np.arange(len(GROUPS)) % 2).astype(float)
    groups = GROUPS % n_groups
    folds = _folds(_Settings(task, 0), y, groups)
    assert len(folds) >= 2
    for train, held_out in folds:
        assert set(groups[train]).isdisjoint(groups[held_out])


def test_a_classifier_can_use_groups_on_a_few_rows():
    y = np.arange(8) % 2
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 4])  # 5 groups, but only 4 rows in each class
    folds = _folds(_Settings("binary", 0), y.astype(float), groups)
    assert len(folds) >= 2
    for train, held_out in folds:
        assert set(groups[train]).isdisjoint(groups[held_out])


@pytest.mark.parametrize(
    ("model", "y"),
    [(RampBoostRegressor(compact=True), Y), (RampBoostClassifier(compact=True), GROUP_EFFECT > 0)],
    ids=["regression", "classification"],
)
def test_groups_reveal_that_there_is_nothing_to_learn(model, y):
    without_groups = model.fit(X, y).n_rules_
    with_groups = model.fit(X, y, groups=GROUPS).n_rules_
    assert with_groups < without_groups / 2


@pytest.mark.parametrize("n_groups", [2, 3])
@pytest.mark.parametrize("compact", [False, True])
def test_fit_works_with_few_groups(n_groups, compact):
    X = rng.normal(size=(120, 3))
    y = X[:, 0] + 0.1 * rng.normal(size=120)
    model = RampBoostRegressor(compact=compact, max_rules=5)
    assert model.fit(X, y, groups=np.arange(120) % n_groups).score(X, y) > 0.8


DAYS = pd.Series(pd.date_range("2020", periods=N_GROUPS).to_numpy()[GROUPS])
TEXT = pd.Series([f"patient {group:02}" for group in GROUPS])


@pytest.mark.parametrize(
    "groups",
    [
        GROUPS.tolist(),
        TEXT,
        TEXT.astype("string"),
        TEXT.astype("category"),
        pd.Series(GROUPS, dtype="Int64"),
        DAYS,
        pd.Series(GROUPS, index=range(5, 5 + len(GROUPS))),
    ],
    ids=["list", "text", "string", "category", "Int64", "dates", "shifted index"],
)
def test_type_of_the_groups_does_not_change_the_model(groups):
    model = RampBoostRegressor(compact=True, max_rules=3)
    expected = model.fit(X, Y, groups=GROUPS).predict(X)
    np.testing.assert_array_equal(model.fit(X, Y, groups=groups).predict(X), expected)
