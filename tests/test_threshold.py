"""The threshold changes predict, and nothing else."""

import numpy as np
import pytest
from sklearn.metrics import f1_score

from rampboost import RampBoostClassifier

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 3))
# About 20% of positive rows, hard to predict: the F1 score of class 1 is far below 0.8.
WEAK = np.where(rng.random(500) < 1 / (1 + np.exp(1.7 - X[:, 0])), "yes", "no")
CLEAR = np.where(X[:, 0] > 0, "yes", "no")


def fit(y, **parameters):
    return RampBoostClassifier(compact=True, max_rules=5, **parameters).fit(X, y)


@pytest.fixture(scope="module")
def default():
    return fit(WEAK)


@pytest.fixture(scope="module")
def tuned():
    return fit(WEAK, threshold="f1_macro")


@pytest.fixture(scope="module")
def fixed():
    return fit(WEAK, threshold=0.3)


def test_default_threshold_is_one_half(default):
    assert default.threshold_ == 0.5


def test_f1_macro_moves_the_threshold_of_a_weak_model(tuned):
    assert 0 < tuned.threshold_ < 0.5


def test_f1_macro_does_not_depend_on_which_class_comes_first():
    """The rare class is now ``classes_[0]``, and the F1 score of the other one is above 0.8."""
    renamed = np.where(WEAK == "yes", "a rare class", "common")
    default, tuned = (fit(renamed, threshold=threshold) for threshold in (0.5, "f1_macro"))
    assert f1_score(renamed, default.predict(X), pos_label="common") > 0.8
    assert 0.5 < tuned.threshold_ < 1
    scores = [f1_score(renamed, model.predict(X), average="macro") for model in (default, tuned)]
    assert scores[1] > scores[0]


def test_f1_macro_keeps_one_half_for_a_good_model():
    assert fit(CLEAR, threshold="f1_macro").threshold_ == 0.5


def test_f1_macro_improves_the_score_it_aims_at(default, tuned):
    scores = [f1_score(WEAK, model.predict(X), average="macro") for model in (default, tuned)]
    assert scores[1] > scores[0]


def test_threshold_attribute_is_the_given_probability(fixed):
    assert fixed.threshold_ == pytest.approx(0.3, rel=1e-12)


@pytest.mark.parametrize("name", ["default", "tuned", "fixed"])
def test_predict_compares_the_probability_with_the_threshold(name, request):
    model = request.getfixturevalue(name)
    above = model.predict_proba(X)[:, 1] > model.threshold_
    assert set(above) == {False, True}
    np.testing.assert_array_equal(model.predict(X), np.where(above, "yes", "no"))


def test_probability_equal_to_the_threshold_gives_the_first_class():
    """As many rows of each class and nothing to learn: the probability is 0.5."""
    constant = np.zeros((100, 1))
    model = RampBoostClassifier(compact=True).fit(constant, np.arange(100) % 2)
    assert model.predict_proba(constant[:1]).tolist() == [[0.5, 0.5]]
    assert model.predict(constant[:1]).tolist() == [0]


@pytest.mark.parametrize("name", ["tuned", "fixed"])
def test_threshold_does_not_change_the_scores(name, default, request):
    model = request.getfixturevalue(name)
    np.testing.assert_array_equal(model.decision_function(X), default.decision_function(X))
