"""The gradients given to the optimisers.

The bounds of the ramps and the widths of the prototype rules are found by L-BFGS-B, which needs
the gradient of what it minimises. A wrong gradient raises no error: the optimiser stops early and
the model is only less accurate. So every gradient is compared with a difference quotient,

    f'(x) = (f(x + e) - f(x - e)) / (2 e)    when e is small.

Bounds of the ramps. The loss is J(a, b) = min over w of ||y - Q(a, b) w||^2 + w'D w, divided by the
number of rows (for classification, the log loss and w'D w / 2). The weights w move with the
bounds, but at the minimum the derivative of the loss by w is 0. So the gradient of J is the
derivative of the loss by the bounds alone, with w held fixed. J has a kink where a bound meets a
value of the data. A small e makes it unlikely that a kink lies between x - e and x + e.

Prototype rules. They come from a Gaussian process with kernel

    k(u, v) = exp(-||u - v||^2 / 2)    on columns multiplied by a width.

The widths, the variance of the signal and the variance of the noise minimise minus the log density
of the target, plus a penalty on each width. A prototype rule at u has the kernel as its membership
and a linear formula as its conclusion, that is a mix of k(., u) and of its derivatives by u.
"""

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from rampboost._core import _refine as refine_module
from rampboost._core._config import HIGH, LOW, MISSING, _Settings
from rampboost._core._kernel import _gp_block, _gp_cross, _gp_nlml, _gp_select
from rampboost._core._labels import _layout
from rampboost._core._refine import _refine_path


def difference_quotient(f, x, e):
    """Derivative of f (a number or an array) by every coordinate of x, along the first axis."""
    steps = e * np.eye(len(x))
    return np.array([(f(x + step) - f(x - step)) / (2 * e) for step in steps])


# Bounds of the ramps.

CONDITIONS = [  # column, kind, start, end, membership of a missing value (computed again here)
    (0, HIGH, -0.5, 0.5, 0.5),
    (1, LOW, -0.7, 0.2, 0.5),
    (2, HIGH, -0.2, 0.9, 0.5),
    (3, LOW, -0.9, 0.8, 0.5),
    (1, MISSING, 0.0, 1.0, 0.0),
]
RULES = [(0,), (1, 2), (0, 1, 2), (0, 1, 2, 3), (2, 4)]


def captured_objective(monkeypatch, task):
    """The function that ``_refine_path`` gives to the optimiser, and its starting point."""
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (150, 4))
    y = X[:, 0] + X[:, 1] * X[:, 2] + 0.3 * rng.normal(size=150)
    if task == "binary":
        y = (y > 0).astype(float)
    X[rng.random(X.shape) < 0.1] = np.nan
    captured = []
    monkeypatch.setattr(refine_module, "minimize", lambda f, x0, **_: captured.append((f, x0)))
    penalties = np.array([1e-6] + [0.5] * len(RULES))
    layout = _layout(RULES, CONDITIONS.__getitem__)
    _refine_path(_Settings(task=task, seed=0), X, y, layout, penalties, (0, 10))
    [(objective, start)] = captured
    return objective, start


@pytest.mark.parametrize("task", ["regression", "binary"])
def test_gradient_of_the_loss_by_the_bounds(monkeypatch, task):
    objective, start = captured_objective(monkeypatch, task)
    point = start + 0.1 * np.random.default_rng(1).normal(size=len(start))
    expected = difference_quotient(lambda x: objective(x)[0], point, 1e-6)
    assert np.abs(expected).max() > 1e-3
    np.testing.assert_allclose(
        objective(point)[1], expected, rtol=0, atol=1e-4 * np.abs(expected).max()
    )


@pytest.mark.parametrize("bounds", [(-0.3, 0.9), (0.4, 0.9)], ids=["move up", "move down"])
def test_optimiser_finds_the_bounds_that_made_the_target(bounds):
    x = np.linspace(-1, 1, 200)
    y = 5 + 3 * np.clip((x - 0.2) / 0.4, 0, 1)  # high(0.2..0.6)
    layout = _layout([(0,)], [(0, HIGH, *bounds, 0.5)].__getitem__)
    [(start, end)] = _refine_path(
        _Settings(task="regression", seed=0), x[:, None], y, layout, np.full(2, 1e-6), (80,)
    )
    np.testing.assert_allclose([start[0], end[0]], [0.2, 0.6], atol=1e-3)


# Prototype rules.


def kernel_problem():
    """Parameters (log signal variance, log width of each column, log noise variance), data and
    the centre of the penalty on the log widths."""
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(40, 3))
    target = np.sin(2 * Z[:, 0]) + Z[:, 1] + 0.3 * rng.normal(size=40)
    return np.array([-0.4, 0.3, -1.1, -2.5, -1.2]), Z, target, -1.5


def test_kernel_objective_is_minus_the_log_density_plus_the_penalty():
    parameters, Z, target, centre = kernel_problem()
    signal, noise = np.exp(parameters[0]), np.exp(parameters[-1])
    distances = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2 * np.exp(parameters[1:-1]), axis=2)
    covariance = signal * np.exp(-distances / 2) + noise * np.eye(40)
    log_density = multivariate_normal.logpdf(target, np.zeros(40), covariance)
    penalty = np.sum((parameters[1:-1] - centre) ** 2) / 2
    # The constant of the normal density, 20 log(2 pi) for 40 rows, is left out.
    expected = -log_density - 20 * np.log(2 * np.pi) + penalty
    assert _gp_nlml(parameters, Z, target, centre)[0] == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("triangular_inverse", [False, True])
def test_gradient_of_the_kernel_objective(triangular_inverse):
    parameters, *data = kernel_problem()
    data.append(triangular_inverse)  # how the inverse of the covariance is computed
    expected = difference_quotient(lambda x: _gp_nlml(x, *data)[0], parameters, 1e-5)
    np.testing.assert_allclose(_gp_nlml(parameters, *data)[1], expected, rtol=1e-6)


def kernel(u, v):
    return np.exp(-np.sum((u - v) ** 2) / 2)


def test_columns_of_a_prototype_rule_are_the_kernel_and_its_derivatives():
    u, row = np.array([0.3, -0.5]), np.array([1.1, 0.4])
    derivatives = difference_quotient(lambda centre: kernel(row, centre), u, 1e-5)
    np.testing.assert_allclose(
        _gp_block(row[None, :], u), [[kernel(row, u), *derivatives]], rtol=1e-8
    )


def test_products_between_two_prototype_rules_are_derivatives_of_the_kernel():
    """In the space of the kernel, the product of k(., u) and k(., v) is k(u, v)."""
    u, v = np.array([0.3, -0.5]), np.array([1.1, 0.4])

    def by_v(centre):
        """k(centre, v) and its derivatives by v."""
        derivatives = difference_quotient(lambda w: kernel(centre, w), v, e)
        return np.array([kernel(centre, v), *derivatives])

    e = 1e-4
    expected = np.vstack([by_v(u), difference_quotient(by_v, u, e)])
    np.testing.assert_allclose(_gp_cross(u, v[None, :]), expected, rtol=0, atol=1e-6)


def test_prototypes_are_added_until_they_explain_the_kernel():
    _, Z, _, _ = kernel_problem()
    exact = np.array([[kernel(u, v) for v in Z] for u in Z])
    rows, _, features = _gp_select(Z, len(Z), 0.01)
    unexplained = np.diag(exact - features.T @ features)
    assert len(rows) < len(Z)
    assert unexplained.mean() <= 0.01


def test_the_kernel_is_exact_on_the_prototype_rows():
    _, Z, _, _ = kernel_problem()
    exact = np.array([[kernel(u, v) for v in Z] for u in Z])
    rows, _, features = _gp_select(Z, 5, 0.0)
    np.testing.assert_allclose((features.T @ features)[rows], exact[rows], rtol=0, atol=1e-8)
