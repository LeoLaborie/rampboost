"""Nine small models must not change by accident.

``reference/`` holds one file per model: its number of rules, and its outputs for 50 rows that it
was not trained on.

    python tests/test_reference.py --write

fits the models again and rewrites the files of those that changed.
"""

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy
import sklearn
from sklearn.datasets import load_breast_cancer, load_diabetes

from rampboost import RampBoostClassifier, RampBoostRegressor

FOLDER = Path(__file__).parent / "reference"
N_NEW_ROWS = 50

# Largest change of an output, in standard deviations of the recorded outputs. Library versions and
# processors do not round the same way, so the last digits of a model depend on them.
#
# This is not enough when two rules have the same score on the training rows. Rounding, or the way
# numpy sorts equal numbers, then decides which one is used, and the model can really differ. The
# data below were chosen without such ties. If a test fails on one kind of machine only, look for a
# tie before you change the tolerance.
TOLERANCE = 1e-5


# ---- data ------------------------------------------------------------------------------------


def random_numbers(seed):
    """RandomState, because numpy promises that its numbers never change. It does not promise this
    for ``default_rng``."""
    return np.random.RandomState(seed)


def rounded(values):
    """Six decimals. The last digit of a sine or of a sum depends on the processor, but the data
    must be the same everywhere."""
    return np.round(values, 6)


def curves(X):
    return 3 * np.sin(2 * X[:, 0]) + 2 * X[:, 1] * X[:, 2] + X[:, 3] ** 2 - X[:, 4]


def classes(signal, rng):
    """Class 1 is more likely when the signal is high."""
    return (rng.uniform(size=len(signal)) < 1 / (1 + np.exp(-signal))).astype(int)


def with_missing_values(X, rng):
    """The first column becomes whole numbers, then 8% of all values are removed."""
    X = np.column_stack([np.round(2 * X[:, 0]), X[:, 1:]])
    return np.where(rng.uniform(size=X.shape) < 0.08, np.nan, X)


# ---- the models: (estimator, X, y). The last 50 rows are not used for training. ---------------


def compact_regression():
    return RampBoostRegressor(compact=True), *load_diabetes(return_X_y=True, scaled=False)


def compact_classification():
    return RampBoostClassifier(compact=True), *load_breast_cancer(return_X_y=True)


def regression():
    rng = random_numbers(1)
    X = rounded(rng.uniform(-1, 1, (350, 5)))
    return RampBoostRegressor(), X, rounded(curves(X) + 0.3 * rng.normal(size=350))


def regression_of_a_positive_target():
    rng = random_numbers(1)
    X = rounded(rng.uniform(-1, 1, (350, 5)))
    log_y = 0.5 + 1.2 * X[:, 0] + 0.8 * X[:, 1] * X[:, 2] - 0.7 * np.abs(X[:, 3])
    return RampBoostRegressor(), X, rounded(np.exp(log_y + 0.15 * rng.normal(size=350)))


def regression_with_missing_values():
    """The target is higher where the second column has no value."""
    rng = random_numbers(0)
    X = rounded(rng.uniform(-1, 1, (350, 6)))
    y = curves(X) + 0.4 * rng.normal(size=350)
    X = with_missing_values(X, rng)
    return RampBoostRegressor(), X, rounded(y + 4 * np.isnan(X[:, 1]))


def regression_with_more_slopes_than_rows():
    """Two planes, one for each sign of the first column."""
    rng = random_numbers(0)
    X = rounded(rng.uniform(-1, 1, (170, 12)))
    first, second = rng.normal(size=(2, 12))
    y = np.where(X[:, 0] > 0, X @ first, X @ second) + 0.05 * rng.normal(size=170)
    return RampBoostRegressor(max_rules=30), X, rounded(y)


def classification_with_a_tuned_threshold():
    rng = random_numbers(11)
    X = rounded(rng.normal(size=(550, 5)))
    signal = np.sin(2 * X[:, 0]) + X[:, 1] * (X[:, 2] > 0) - 0.5 * X[:, 3] ** 2 + 0.4
    return RampBoostClassifier(threshold="f1_macro"), X, classes(signal, rng)


def classification_with_missing_values():
    rng = random_numbers(7)
    X = rounded(rng.normal(size=(350, 5)))
    signal = 4 * X[:, 0] + 2 * X[:, 1] - 2 * X[:, 2] + 4 * X[:, 3] * (X[:, 0] > 0)
    y = classes(signal, rng)
    return RampBoostClassifier(), with_missing_values(X, rng), y


def classification_with_6_rows_of_class_1():
    """They are drawn among the 30 rows with the highest signal."""
    rng = random_numbers(14)
    X = rounded(rng.normal(size=(350, 4)))
    signal = X[:300, 0] + X[:300, 1] * X[:300, 2]
    y = np.zeros(350, dtype=int)
    y[rng.choice(np.argsort(signal)[-30:], 6, replace=False)] = 1
    return RampBoostClassifier(), X, y


CASES = [
    compact_regression,
    compact_classification,
    regression,
    regression_of_a_positive_target,
    regression_with_missing_values,
    regression_with_more_slopes_than_rows,
    classification_with_a_tuned_threshold,
    classification_with_missing_values,
    classification_with_6_rows_of_class_1,
]


# ---- records ---------------------------------------------------------------------------------


def file_of(case):
    return FOLDER / f"{case.__name__}.json"


def fit(case):
    model, X, y = case()
    model.fit(X[:-N_NEW_ROWS], y[:-N_NEW_ROWS])
    new_rows = X[-N_NEW_ROWS:]
    if isinstance(model, RampBoostRegressor):
        return {"n_rules": model.n_rules_, "outputs": model.predict(new_rows).tolist()}
    return {
        "n_rules": model.n_rules_,
        "threshold": model.threshold_,
        "outputs": model.decision_function(new_rows).tolist(),
    }


def change(found, recorded):
    """What changed since the record, or None."""
    if found["n_rules"] != recorded["n_rules"]:
        return f"{found['n_rules']} rules instead of {recorded['n_rules']}"
    if abs(found.get("threshold", 0) - recorded.get("threshold", 0)) > TOLERANCE:
        return f"threshold {found['threshold']} instead of {recorded['threshold']}"
    outputs, expected = np.array(found["outputs"]), np.array(recorded["outputs"])
    gap = np.max(np.abs(outputs - expected)) / np.std(expected)
    return None if gap <= TOLERANCE else f"an output moved by {gap:.1e} standard deviations"


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.__name__)
def test_model_is_the_recorded_one(case):
    recorded = json.loads(file_of(case).read_text())
    assert change(fit(case), recorded) is None, f"recorded with {recorded['versions']}"


def write_records():
    versions = {
        "machine": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
    }
    for case in CASES:
        found, file = fit(case), file_of(case)
        if not file.exists() or change(found, json.loads(file.read_text())):
            file.write_text(json.dumps({"versions": versions, **found}, indent=1) + "\n")
            print("written:", file.name)


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: python tests/test_reference.py --write")
    write_records()
