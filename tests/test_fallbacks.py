"""A numerical step that fails is skipped with a warning. A bug in the code still stops fit.

Three calls to scipy improve a model that works without them: they move the ends of the ramps,
choose the widths of the prototype rules, and choose the weight of these rules in the sum. Each one
is broken here in turn.
"""

import warnings

import numpy as np
import pytest

from rampboost import RampBoostRegressor, _estimators
from rampboost._core import _kernel, _model, _refine
from rampboost._core._config import _Settings

# Name of the step in the warning: the module and the function that break
STEPS = {
    "ends of the ramps": (_refine, "minimize"),
    "widths of the prototype rules": (_kernel, "minimize"),
    "weight of the prototype rules": (_model, "nnls"),
}
rng = np.random.default_rng(1)
X = rng.uniform(-1, 1, (80, 2))
Y = np.sin(3 * X[:, 0]) + X[:, 0] * X[:, 1] + 0.05 * rng.normal(size=80)


def fit_with_a_broken_step(monkeypatch, step, error):
    """The rules, and the (category, text, file) of each warning."""

    def broken(*args, **kwargs):
        raise error("no solution")

    with monkeypatch.context() as patch, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        patch.setattr(*STEPS[step], broken)
        rules = RampBoostRegressor().fit(X, Y).export_rules()
    return rules, [(w.category, str(w.message), w.filename) for w in caught]


@pytest.mark.parametrize("error", [np.linalg.LinAlgError, ZeroDivisionError, RuntimeError])
@pytest.mark.parametrize("step", STEPS)
def test_failed_step_gives_one_warning(monkeypatch, step, error):
    """A single one, although the step runs again in each fold of the cross-validation."""
    _, found = fit_with_a_broken_step(monkeypatch, step, error)
    text = (
        f"A fitting step failed and was skipped ({step}: no solution). The model works but may be "
        "less accurate. Please report this."
    )
    assert found == [(RuntimeWarning, text, __file__)]


@pytest.fixture(scope="module")
def normal_rules():
    return RampBoostRegressor().fit(X, Y).export_rules()


def turn_off(monkeypatch, step):
    if step == "widths of the prototype rules":
        monkeypatch.setattr(_model, "GP_ITER", 0)
        monkeypatch.setattr(_model, "GP_FOLD_ITER", 0)
        return
    changed = {"refine_checks": ()} if step == "ends of the ramps" else {"gp_on": False}
    monkeypatch.setattr(
        _estimators, "_Settings", lambda **settings: _Settings(**{**settings, **changed})
    )


@pytest.mark.parametrize("step", STEPS)
def test_failed_step_gives_the_same_model_as_no_step(monkeypatch, normal_rules, step):
    rules, _ = fit_with_a_broken_step(monkeypatch, step, ValueError)
    turn_off(monkeypatch, step)
    assert rules == RampBoostRegressor().fit(X, Y).export_rules()
    assert rules != normal_rules  # so the step matters on these data


@pytest.mark.parametrize("step", STEPS)
def test_bug_stops_fit(monkeypatch, step):
    with pytest.raises(TypeError, match="no solution"):
        fit_with_a_broken_step(monkeypatch, step, TypeError)
