"""The choices of a whole fit: folds, number of rules, penalties, and the parts that are combined.

The other core tests check each function on its own. Here a complete model is fitted on data where
the right choice is known, or its weights are computed again from its rules.
"""

import numpy as np
import pytest
from sklearn.base import clone
from test_core_ridge import intercept_and, linear_design, logistic_ridge, ridge

from rampboost import RampBoostClassifier, RampBoostRegressor, _estimators
from rampboost._core import _kernel, _model, _slopes
from rampboost._core._conclusions import _slope_inputs
from rampboost._core._config import ALPHA_GRID, REPEAT_ROWS, _Settings
from rampboost._core._labels import _label_values
from rampboost._core._validation import _folds

# ---- cross-validation


def held_out_counts(folds, n_rows):
    return np.bincount(np.concatenate([test for _, test in folds]), minlength=n_rows)


@pytest.mark.parametrize("groups", [None, np.arange(103) // 4], ids=["rows", "groups"])
@pytest.mark.parametrize("task", ["regression", "binary"])
def test_every_row_is_held_out_once_in_each_of_the_two_repeats(task, groups):
    y = (np.arange(103) % 5 == 0).astype(float)
    folds = _folds(_Settings(task=task, seed=0), y, groups)
    assert len(folds) == 10
    assert all(len(np.intersect1d(train, test)) == 0 for train, test in folds)
    assert all(len(train) + len(test) == 103 for train, test in folds)
    np.testing.assert_array_equal(held_out_counts(folds[:5], 103), 1)
    np.testing.assert_array_equal(held_out_counts(folds[5:], 103), 1)


def test_every_fold_holds_out_rows_of_a_rare_class():
    y = (np.arange(100) < 10).astype(float)
    folds = _folds(_Settings(task="binary", seed=0), y)
    assert [y[test].sum() for _, test in folds] == [2] * 10


def test_many_rows_are_split_once():
    folds = _folds(_Settings(task="regression", seed=0), np.zeros(REPEAT_ROWS))
    assert held_out_counts(folds, REPEAT_ROWS).max() == 1
    assert len(folds) >= 3


# ---- size and penalties


@pytest.mark.parametrize("n_useful", [1, 2, 3])
def test_one_rule_for_each_useful_column_of_0_and_1(n_useful):
    """More rules would only follow the noise, so the smallest good model has no other rule."""
    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, (400, 4)).astype(float)
    y = X[:, :n_useful] @ np.array([3.0, 2.0, -2.0])[:n_useful] + 0.1 * rng.normal(size=400)
    assert RampBoostRegressor(compact=True, max_rules=10).fit(X, y).n_rules_ == n_useful


@pytest.mark.parametrize(("limit", "extended"), [(6, False), (3, True)])
def test_path_of_rules_is_extended_only_when_more_rules_help(limit, extended):
    """Five columns are useful. Both limits are close enough to 5 to try longer paths."""
    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, (300, 6)).astype(float)
    y = X @ np.array([3.0, 2.0, -2.0, 1.5, 1.0, 0.0]) + 0.1 * rng.normal(size=300)
    settings = _Settings("regression", 0, limit, 12, slope_grid=(), gp_on=False, log_target=False)
    core = _model._RuleBooster(settings)
    core.fit(X, y)
    assert core.extended_ == extended
    assert np.std(y - core.predict(X)) < 0.15


def test_noisy_classes_get_a_larger_penalty_than_the_smallest_one():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (200, 4))
    y = 2 * X[:, 0] + 2 * X[:, 1] + rng.logistic(size=200) > 0
    model = RampBoostClassifier(compact=True, max_rules=10).fit(X, y)
    assert model._model.alpha_ratio_ > ALPHA_GRID[0]


def test_class_1_needs_a_score_above_the_threshold():
    X = np.arange(40.0)[:, None]
    model = RampBoostClassifier(compact=True).fit(X, X[:, 0] > 20)
    core = model._model
    scores = core.decision_function(X)
    core.threshold_ = scores[30]
    np.testing.assert_array_equal(core.predict(X), scores > scores[30])


def memberships(core, X):
    columns = {
        label: _label_values(X[:, spec[0]], *spec[1:]) for label, spec in enumerate(core.specs_)
    }
    return np.column_stack(
        [np.prod([columns[label] for label in rule], axis=0) for rule in core.rules_]
    )


def expected_scores(core, X, y, binary):
    """Fit the weights again, with textbook formulas, from the rules and the chosen penalties."""
    per_unit = len(y) * (y.mean() * (1 - y.mean()) if binary else 1)
    M = memberships(core, X)
    Q, penalties = intercept_and(M, core.alpha_ratio_ * per_unit)
    if core.slopes_ is not None:
        Z = _slope_inputs(X, core.form_, core.zstats_, core.rstats_)
        centres = M.T @ Z / M.sum(axis=0)[:, None] * core.centred_
        Q = linear_design(M, Z, centres)
        slopes = np.full(Q.shape[1] - len(penalties), core.slope_ratio_ * per_unit)
        penalties = np.concatenate([penalties, slopes])
    return Q @ (logistic_ridge if binary else ridge)(Q, y, penalties)


def interactions(rng):
    X = rng.uniform(-1, 1, (200, 4))
    f = 2 * X[:, 0] + 8 * X[:, 1] * X[:, 2] * (X[:, 0] > 0)
    X[rng.random(X.shape) < 0.05] = np.nan
    return X, f


def two_planes(rng):
    X = rng.uniform(-1, 1, (100, 4))
    return X, X @ np.linspace(-1, 1, 4) * (1 + 2 * (X[:, 0] > 0))


def one_plane_in_many_columns(rng):
    X = rng.uniform(-1, 1, (60, 12))
    return X, X @ np.linspace(-1, 1, 12)


@pytest.mark.parametrize("binary", [False, True], ids=["regression", "binary"])
@pytest.mark.parametrize("make_data", [interactions, two_planes, one_plane_in_many_columns])
def test_weights_solve_the_penalised_problem_on_all_rows(make_data, binary):
    rng = np.random.default_rng(0)
    X, f = make_data(rng)
    noise = rng.logistic(size=len(X))
    y = (10 * f + noise > 0).astype(float) if binary else f + 0.03 * noise
    compact = make_data is interactions
    model_class = RampBoostClassifier if binary else RampBoostRegressor
    core = model_class(compact=compact, max_rules=6).fit(X, y)._model
    assert compact or core.slopes_ is not None
    scores = core.decision_function(X)
    gap = np.abs(scores - expected_scores(core, X, y, binary)).max()
    assert gap < 1e-4 * scores.std()


def test_slopes_get_the_penalty_with_the_smallest_held_out_loss(monkeypatch):
    """Without a penalty, linear formulas in 12 columns follow the noise of 60 rows."""
    monkeypatch.setattr(_estimators, "SLOPE_GRID", (1e-9, 0.1))
    rng = np.random.default_rng(0)
    X, f = one_plane_in_many_columns(rng)
    y = f + 0.3 * rng.normal(size=60)
    assert RampBoostRegressor(max_rules=6).fit(X, y)._model.slope_ratio_ == 0.1


@pytest.mark.parametrize("statistics", ["_z_stats", "_rank_stats"])
def test_slopes_are_chosen_without_the_rows_held_out(monkeypatch, statistics):
    """The mean, the scale and the ranks of a column come from the training rows of the fold."""
    compute, sizes = getattr(_slopes, statistics), []
    monkeypatch.setattr(_slopes, statistics, lambda X: sizes.append(len(X)) or compute(X))
    X, y = one_plane_in_many_columns(np.random.default_rng(0))
    RampBoostRegressor(max_rules=6).fit(X, y)
    assert set(sizes) == {48}


# ---- the parts of a full regression


def test_exponential_part_is_corrected_for_the_noise():
    """The exponential of a mean of logarithms is below the mean: by a factor exp(-1/2) here."""
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, (150, 3))
    y = np.exp(2 * X[:, 0] + X[:, 1] + rng.normal(size=150))
    model = RampBoostRegressor(max_rules=10).fit(X, y)
    assert model._model.log_model_ is not None
    assert model.predict(X).mean() == pytest.approx(y.mean(), rel=0.15)


def test_no_exponential_part_when_the_logarithm_does_not_help():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (150, 3))
    y = 1.01 + X[:, 0]
    assert RampBoostRegressor(max_rules=10).fit(X, y)._model.log_model_ is None


def smooth_target():
    X = np.random.default_rng(0).uniform(-1, 1, (120, 3))
    return X, np.sin(3 * X[:, 0]) + X[:, 1] * X[:, 2]


def test_each_part_is_multiplied_by_its_own_weight(monkeypatch):
    monkeypatch.setattr(_model, "nnls", lambda parts, y: (np.array([0.75, 0.25]), 0.0))
    X, y = smooth_target()
    core = RampBoostRegressor().fit(X, y)._model
    expected = 0.75 * core._predict_rules(X) + 0.25 * _kernel._gp_values(core.gp_, X)
    np.testing.assert_allclose(core.predict(X), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("seed", [149, 80])
def test_one_huge_target_does_not_multiply_all_predictions(seed):
    """It would decide the weights of the parts alone. These seeds give the same model with and
    without AVX-512, which changes the last digit of np.exp and np.log."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(100, 2))
    y = np.exp(3 * X[:, 0] + X[:, 1] + rng.normal(size=100))
    with pytest.warns(UserWarning, match="A few extreme values of y dominate the fit"):
        model = RampBoostRegressor().fit(X, y)
    assert model.score(X, y) > 0.5
    assert model._model.n_rules_ == model.n_rules_


@pytest.mark.parametrize("best", ["rules", "logarithm"])
def test_wrong_weights_leave_the_part_with_the_lowest_held_out_error(monkeypatch, best):
    monkeypatch.setattr(_model, "GP_TRIM", np.inf)  # always weigh the prototype rules...
    monkeypatch.setattr(_model, "nnls", lambda parts, y: (np.array([30.0, 0.25]), 0.0))  # ...badly
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (80, 2))
    signal = 2 * X[:, 0] + X[:, 1] + 0.1 * rng.normal(size=80)
    y = 10 + signal if best == "rules" else np.exp(signal)
    with pytest.warns(UserWarning, match="extreme values"):
        model = RampBoostRegressor(max_rules=40).fit(X, y)
    core = model._model
    assert core.gp_ is None
    if best == "rules":
        assert core.log_model_ is None
        expected = core.decision_function(X)
    else:
        expected = np.exp(core.log_model_.decision_function(X))
    np.testing.assert_allclose(model.predict(X), expected, rtol=1e-12)
    assert core.n_rules_ == model.n_rules_


def test_no_prototype_rules_when_they_do_not_predict_rows_held_out():
    """A jump at a corner is easy for ramps and hard for a smooth function."""
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (150, 3))
    y = 2.0 * (X[:, 0] > 0) * (X[:, 1] > 0.2) + 0.03 * rng.normal(size=150)
    assert RampBoostRegressor().fit(X, y)._model.gp_ is None


def rough_target():
    X = np.random.default_rng(0).uniform(-1, 1, (120, 2))
    return X, np.sin(6 * X[:, 0]) * np.cos(5 * X[:, 1])


@pytest.mark.parametrize(
    ("limit", "make_data"), [(60, smooth_target), (60, rough_target), (20, smooth_target)]
)
def test_prototype_rules_learned_from_a_sample_of_the_rows(monkeypatch, limit, make_data):
    """Above ``GP_NMAX`` rows, then above four times as many, parts of the fit use a sample."""
    monkeypatch.setattr(_kernel, "GP_NMAX", limit)
    monkeypatch.setattr(_model, "GP_NMAX", limit)
    X, y = make_data()
    core = RampBoostRegressor().fit(X, y)._model
    assert core.gp_ is not None
    assert np.std(_kernel._gp_values(core.gp_, X) - y) < 0.2 * np.std(y)


# ---- units


@pytest.mark.parametrize(
    ("estimator", "make_data", "part"),
    [
        (RampBoostRegressor(compact=True, max_rules=6), two_planes, "weights_"),
        (RampBoostRegressor(max_rules=6), two_planes, "slopes_"),
        (RampBoostClassifier(max_rules=6), two_planes, "slopes_"),
        (RampBoostRegressor(), lambda rng: smooth_target(), "gp_"),
    ],
    ids=["compact", "formulas", "formulas, binary", "prototypes"],
)
def test_model_does_not_depend_on_the_unit_of_the_columns(estimator, make_data, part):
    """A capacity can be of 1e-13 farads. The unit is a power of 2, so that nothing is rounded."""
    X, y = make_data(np.random.default_rng(0))
    y = y > 0 if isinstance(estimator, RampBoostClassifier) else y
    unit = 2.0**-45
    expected = clone(estimator).fit(X, y)
    assert getattr(expected._model, part) is not None
    found = clone(estimator).fit(unit * X, y)
    method = "predict" if isinstance(estimator, RampBoostRegressor) else "decision_function"
    np.testing.assert_array_equal(getattr(found, method)(unit * X), getattr(expected, method)(X))
