"""One ridge regression, solved in several ways.

Every weight of a model comes from a penalised least squares problem

    minimise over w:  ||y - Q w||^2 + w'D w,    D diagonal,

or from the same problem with the log loss. The package solves it in the form that costs least, and
these tests check that the form does not change the answer.

Primal and dual. With n rows and p columns, the solution can be written in two ways:

    w = (Q'Q + D)^-1 Q'y  =  D^-1 Q'a,    a = (Q D^-1 Q' + I)^-1 y.

The first inverts a p x p matrix, the second an n x n matrix. A rule with a linear formula as its
conclusion adds one column per feature, so p can be larger than n, and then the dual form is used.

Paths. Cross-validation needs the held-out loss after 1, 2, 3... rules, for several penalties. The
package updates one factorisation instead of starting again after each rule.

Rounded solutions. Some comparisons between candidate models use float32 products. When two
candidates are too close for this precision, the losses are computed again in float64.
"""

import numpy as np
import pytest

from rampboost import RampBoostRegressor
from rampboost._core import _conclusions as conclusions_module
from rampboost._core import _model as model_module
from rampboost._core import _slopes as slopes_module
from rampboost._core import _trackers as trackers_module
from rampboost._core._conclusions import (
    _dual_fast,
    _dual_ridge_coef,
    _formula_losses,
    _klr,
    _klr_exact,
    _plr,
    _plr_b,
    _press,
    _rank_stats,
    _z_stats,
)
from rampboost._core._config import ALPHA_GRID, PEN0, RAW, _Settings
from rampboost._core._linalg import _chol_inv, _gs_basis, _ridge_chol, _ut, _ut_tri
from rampboost._core._loss import _refit
from rampboost._core._trackers import _FastPaths, _LeanPaths, _LogitPaths, _RegPath
from rampboost._core._validation import _path_losses

# The reference: textbook formulas, always in float64 and from scratch.


def ridge(Q, y, penalties):
    return np.linalg.solve(Q.T @ Q + np.diag(penalties), Q.T @ y)


def logistic_gradient(Q, y, penalties, w):
    return Q.T @ (1 / (1 + np.exp(-Q @ w)) - y) + penalties * w


def logistic_ridge(Q, y, penalties):
    """Newton steps. Penalties are large enough here for full steps to converge."""
    w = np.zeros(Q.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-Q @ w))
        hessian = Q.T @ (Q * (p * (1 - p))[:, None]) + np.diag(penalties)
        w = w - np.linalg.solve(hessian, logistic_gradient(Q, y, penalties, w))
    return w


def log_loss(y, F):
    return np.sum(np.logaddexp(0, F) - y * F)


def intercept_and(columns, penalty):
    """The design [1, columns] and its penalties. The intercept is almost free."""
    Q = np.column_stack([np.ones(len(columns)), columns])
    return Q, np.array([PEN0] + [penalty] * columns.shape[1])


# Rules with linear conclusions: rule k predicts m_k (w_k + s_k'(z - c_k)).


def linear_rules(n_rows, n_rules, n_features, centred):
    rng = np.random.default_rng(0)
    M = rng.random((n_rows, n_rules))
    Z = rng.normal(size=(n_rows, n_features))
    centres = M.T @ Z / M.sum(axis=0)[:, None] if centred else np.zeros((n_rules, n_features))
    y = 5 + Z[:, 0] * M[:, 0] + 0.1 * rng.normal(size=n_rows)
    return M, Z, centres, y


def linear_design(M, Z, centres):
    """One column per weight w_k, then one per slope s_kj, rule after rule."""
    slopes = [M[:, k] * (z - centres[k, j]) for k in range(M.shape[1]) for j, z in enumerate(Z.T)]
    return np.column_stack([np.ones(len(M)), M, *slopes])


SHAPES = [
    pytest.param(30, 4, 10, id="more columns than rows"),
    pytest.param(90, 4, 10, id="more rows than columns"),
]


@pytest.mark.parametrize("centred", [False, True])
@pytest.mark.parametrize(("n_rows", "n_rules", "n_features"), SHAPES)
def test_dual_coefficients_equal_primal_coefficients(n_rows, n_rules, n_features, centred):
    M, Z, centres, y = linear_rules(n_rows, n_rules, n_features, centred)
    dual = _dual_ridge_coef(M, Z, centres if centred else None, y, 0.3, 0.7, PEN0)
    penalties = np.array([PEN0] + [0.3] * n_rules + [0.7] * n_rules * n_features)
    primal = ridge(linear_design(M, Z, centres), y, penalties)
    np.testing.assert_allclose(dual, primal, rtol=0, atol=1e-8)


@pytest.mark.parametrize("centred", [False, True])
@pytest.mark.parametrize(("n_rows", "n_rules", "n_features"), SHAPES)
def test_held_out_loss_of_linear_rules(n_rows, n_rules, n_features, centred):
    """``_formula_losses`` chooses the form itself, from the numbers of rows and columns."""
    M, X, _, y = linear_rules(n_rows + 20, n_rules, n_features, centred)
    train, test = np.arange(n_rows), np.arange(n_rows, n_rows + 20)
    cfg = _Settings(task="regression", seed=0)
    design = (M[train], M[test], _z_stats(X[train]), _rank_stats(X[train]))
    result = _formula_losses(cfg, X, y, (train, test), design, (RAW, centred), [5], 0.01, 1.0)

    # Features are kept inside the training range and standardised. Column 5 of the table of losses
    # is the fifth penalty of the slopes, 0.01 per row. The weights have the same penalty here.
    inside = np.clip(X, X[train].min(axis=0), X[train].max(axis=0))
    Z = (inside - X[train].mean(axis=0)) / X[train].std(axis=0)
    centres = M[train].T @ Z[train] / M[train].sum(axis=0)[:, None] * centred
    penalties = np.array([PEN0] + [0.01 * n_rows] * (n_rules + n_rules * n_features))
    w = ridge(linear_design(M[train], Z[train], centres), y[train], penalties)
    expected = np.sum((y[test] - linear_design(M[test], Z[test], centres) @ w) ** 2)
    assert result[5][0] == pytest.approx(expected, rel=1e-8)


def test_leave_one_out_error_without_fitting_n_times():
    rng = np.random.default_rng(0)
    Q, y = rng.normal(size=(25, 4)), rng.normal(size=25) + 3
    penalties = np.array([0.5, 0.5, 2.0, 2.0])
    errors = []
    for i in range(25):
        others = np.arange(25) != i
        # The intercept is free: centre the columns and the target.
        mean, y_mean = Q[others].mean(axis=0), y[others].mean()
        w = ridge(Q[others] - mean, y[others] - y_mean, penalties)
        errors.append(y[i] - y_mean - (Q[i] - mean) @ w)
    kernel = Q / penalties @ Q.T
    assert _press(kernel, y) == pytest.approx(np.mean(np.square(errors)), rel=1e-10)


# Solutions that start from a float32 factorisation.


def test_float32_primal_solution_is_refined_to_float64():
    rng = np.random.default_rng(0)
    Q, penalties = intercept_and(rng.random((200, 20)), 0.1)
    y = rng.normal(size=200)
    w = _ridge_chol(Q.T @ Q, Q.T @ y, penalties)
    np.testing.assert_allclose(w, ridge(Q, y, penalties), rtol=1e-8)


def test_float32_dual_solution_is_refined_to_float64():
    rng = np.random.default_rng(0)
    Q, y = rng.random((60, 100)), 5 + rng.normal(size=60)
    train, test = slice(0, 40), slice(40, 60)
    predicted = _dual_fast(Q[train] @ Q[train].T / 0.1, y[train], Q[test] @ Q[train].T / 0.1, PEN0)
    design, penalties = intercept_and(Q, 0.1)
    np.testing.assert_allclose(
        predicted, design[test] @ ridge(design[train], y[train], penalties), rtol=1e-8
    )


# Classification: the minimum is the only point where the gradient is 0.


def classes(n_rows, n_columns):
    rng = np.random.default_rng(0)
    columns = rng.random((n_rows, n_columns))
    y = (4 * columns[:, 0] - 2 + rng.logistic(size=n_rows) > 0).astype(float)
    return *intercept_and(columns, 0.5), y


@pytest.mark.parametrize("solver", ["_refit", "_plr", "_plr_b"])
def test_gradient_is_zero_at_the_primal_weights(solver):
    Q, penalties, y = classes(150, 8)
    if solver == "_refit":
        w = _refit(_Settings(task="binary", seed=0), Q, y, penalties, np.zeros(9))
    elif solver == "_plr":
        w = _plr(Q, y, penalties)
    else:
        w = _plr_b(Q, y, penalties, None, None, Q, y)[0]
    assert np.abs(logistic_gradient(Q, y, penalties, w)).max() < 1e-4


@pytest.mark.parametrize("solver", [_klr, _klr_exact])
def test_gradient_is_zero_at_the_dual_weights(solver):
    Q, penalties, y = classes(40, 60)
    a = solver(Q / penalties @ Q.T, y)
    w = Q.T @ a / penalties
    assert np.abs(logistic_gradient(Q, y, penalties, w)).max() < 1e-4


# Held-out losses along a path of rules.

N_RULES = 6


def path_problem(task):
    """Memberships of 6 rules, a target, and three folds of different sizes."""
    rng = np.random.default_rng(0)
    R = rng.random((100, N_RULES))
    y = 3 * R[:, 0] - 2 * R[:, 3] + rng.normal(size=100)
    if task == "binary":
        y = (y > y.mean()).astype(float)
    parts = np.split(rng.permutation(100), [30, 64])
    folds = [(np.setdiff1d(np.arange(100), part), np.sort(part)) for part in parts]
    return R, y, folds


def expected_path_losses(task, R, y, train, test):
    """One fit from scratch per number of rules and per penalty."""
    losses = np.empty((N_RULES, len(ALPHA_GRID)))
    for k in range(N_RULES):
        for i, ratio in enumerate(ALPHA_GRID):
            Q, penalties = intercept_and(R[:, : k + 1], ratio * len(train))
            if task == "regression":
                w = ridge(Q[train], y[train], penalties)
                losses[k, i] = np.sum((y[test] - Q[test] @ w) ** 2)
            else:
                w = logistic_ridge(Q[train], y[train], penalties)
                losses[k, i] = log_loss(y[test], Q[test] @ w)
    return losses


@pytest.mark.parametrize("task", ["regression", "binary"])
def test_path_losses_equal_fits_from_scratch(task):
    R, y, folds = path_problem(task)
    cfg = _Settings(task=task, seed=0, max_rules=N_RULES)
    for train, test in folds:
        losses = _path_losses(cfg, R[train], y[train], R[test], y[test], len(train))
        expected = expected_path_losses(task, R, y, train, test)
        np.testing.assert_allclose(losses, expected, rtol=1e-7)


def test_float32_path_losses_equal_fits_from_scratch():
    R, y, folds = path_problem("regression")
    cfg = _Settings(task="regression", seed=0, max_rules=N_RULES)
    for train, test in folds:
        path = _RegPath(cfg, y[train], y[test], [ratio * len(train) for ratio in ALPHA_GRID])
        losses = [path.add(column[train], column[test]) for column in R.T]
        expected = expected_path_losses("regression", R, y, train, test)
        np.testing.assert_allclose(losses, expected, rtol=1e-4)


def grow_all_folds(path_class):
    """Losses of all folds, computed together. Shorter folds are padded with zeros."""
    R, y, folds = path_problem("binary")
    penalties = [[ratio * len(train) for ratio in ALPHA_GRID] for train, _ in folds]
    path = path_class(folds, y, penalties, N_RULES)
    results = []
    for k, column in enumerate(R.T):
        train_columns = np.zeros((3, max(len(train) for train, _ in folds)))
        test_columns = np.zeros((3, max(len(test) for _, test in folds)))
        for f, (train, test) in enumerate(folds):
            train_columns[f, : len(train)] = column[train]
            test_columns[f, : len(test)] = column[test]
            if path_class is _LeanPaths:  # it does not copy the training columns
                path.store(f, len(train))(k + 2)[:, k + 1] = column[train]
        results.append(path.add(train_columns, test_columns, np.ones(3, dtype=bool)))
    expected = [expected_path_losses("binary", R, y, train, test) for train, test in folds]
    return results, np.stack(expected, axis=1)


def test_losses_of_all_folds_together_equal_fits_from_scratch():
    losses, expected = grow_all_folds(_LogitPaths)
    np.testing.assert_allclose(losses, expected, rtol=1e-7)


@pytest.mark.parametrize("path_class", [_FastPaths, _LeanPaths])
def test_rounded_losses_stay_within_their_announced_error(monkeypatch, path_class):
    monkeypatch.setattr(trackers_module, "LEAN_CAP", 2)  # _LeanPaths must then grow its arrays
    results, expected = grow_all_folds(path_class)
    losses, errors = (np.array(values) for values in zip(*results, strict=True))
    assert np.all(np.abs(losses - expected) <= errors)
    assert errors.max() < 0.01 * expected.min()


# Matrix routines.


@pytest.mark.parametrize("routine", [_ut, _ut_tri])
def test_explained_part_of_a_column(routine):
    """||U'q||^2 = b'A^-1 b with A = Q'HQ + D and b = Q'Hq, for diagonal H and any column q."""
    rng = np.random.default_rng(0)
    Q, penalties = intercept_and(rng.random((50, 6)), 0.2)
    h, q = rng.random(50), rng.random(50)
    A, b = Q.T @ (Q * h[:, None]) + np.diag(penalties), Q.T @ (h * q)
    explained = np.sum((routine(Q, h, penalties) @ q) ** 2)
    assert explained == pytest.approx(b @ np.linalg.solve(A, b), rel=1e-10)


def test_basis_of_the_columns_leaves_out_a_repeated_one():
    rng = np.random.default_rng(0)
    Q = rng.random((30, 4))
    basis = _gs_basis(np.column_stack([Q, Q[:, 0] + Q[:, 1]]))
    np.testing.assert_allclose(basis @ basis.T, np.eye(4), atol=1e-12)
    np.testing.assert_allclose(basis.T @ (basis @ Q), Q, rtol=1e-12)


def test_inverse_from_a_cholesky_factor_by_blocks():
    A = np.random.default_rng(0).normal(size=(300, 300))
    A = A @ A.T + 300 * np.eye(300)
    factor = np.linalg.cholesky(A)
    _chol_inv(factor)  # the first call of each size only checks that blocks are safe to use
    np.testing.assert_allclose(_chol_inv(factor) @ A, np.eye(300), atol=1e-10)


# Whole fits.


def linear_target(n_rows, n_features):
    """A linear target, which a few rules cannot follow without linear conclusions."""
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, (n_rows, n_features))
    return X, X @ np.linspace(-1, 1, n_features) + 0.05 * rng.normal(size=n_rows)


def assert_same_predictions(model, other, X):
    predicted = model.predict(X)
    np.testing.assert_allclose(other.predict(X), predicted, rtol=0, atol=1e-6 * predicted.std())


def test_fit_with_more_slopes_than_rows_is_the_same_without_the_dual_form(monkeypatch):
    X, y = linear_target(60, 12)
    model = RampBoostRegressor(max_rules=6).fit(X, y)
    assert model._model.slopes_.size > len(X)

    skipped = []

    def no_coefficients(*args):
        skipped.append("all rows")

    def no_losses(cfg, X, y, fold, design, form, columns, *args):
        skipped.append("fold")
        return {column: (np.inf, None) for column in columns}

    # Both failures are allowed: the primal form then takes over.
    monkeypatch.setattr(model_module, "_dual_ridge_coef", no_coefficients)
    monkeypatch.setattr(conclusions_module, "_formula_losses_by_rows", no_losses)
    primal = RampBoostRegressor(max_rules=6).fit(X, y)
    assert set(skipped) == {"all rows", "fold"}
    assert_same_predictions(model, primal, X)


@pytest.mark.parametrize(("choice", "n_arguments"), [("pick_of", 1), ("pick_among", 2)])
@pytest.mark.parametrize(
    ("n_rows", "n_features"),
    [pytest.param(150, 8, id="primal"), pytest.param(60, 12, id="dual")],
)
def test_nearly_tied_linear_forms_are_compared_again_in_float64(
    monkeypatch, n_rows, n_features, choice, n_arguments
):
    """Real data almost never gives a near tie, so this test declares one at every comparison."""
    X, y = linear_target(n_rows, n_features)
    monkeypatch.setattr(model_module, "BIG_REG_ROWS", 50)  # float32 is only used on many rows
    model = RampBoostRegressor(max_rules=6).fit(X, y)
    assert model._model.slopes_ is not None

    pick = getattr(slopes_module._SlopeSelector, choice)
    declared = []

    def nearly_tied(self, *args):
        if len(args) > n_arguments:  # the last argument asks for a choice that rounding is sure of
            declared.append(choice)
            raise slopes_module._Unsure
        return pick(self, *args)

    monkeypatch.setattr(slopes_module._SlopeSelector, choice, nearly_tied)
    compared_again = RampBoostRegressor(max_rules=6).fit(X, y)
    assert declared
    assert_same_predictions(model, compared_again, X)
