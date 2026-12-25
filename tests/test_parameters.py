"""max_rules is a ceiling, and compact=True keeps its promises."""

import numpy as np
import pytest

from rampboost import RampBoostClassifier, RampBoostRegressor

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (300, 5))
SMOOTH = 3 * np.sin(2 * X[:, 0]) + 2 * X[:, 1] * X[:, 2] + X[:, 3] ** 2 + 0.2 * rng.normal(size=300)
WAVES = 3 * np.sin(5 * X[:, 0]) * np.cos(4 * X[:, 1]) + 2 * np.sin(6 * X[:, 2] * X[:, 3])
LINEAR = X[:, 0] + X[:, 1] * X[:, 2] + 0.1 * np.cos(9 * X[:, 3])
PRODUCT = 4 * X[:, 0] * X[:, 1] + 0.3 * rng.normal(size=300)
POSITIVE = np.exp(0.5 + 1.2 * X[:, 0] + 0.8 * X[:, 1] * X[:, 2] + 0.1 * rng.normal(size=300))
HOLES = np.where(rng.random(X.shape) < 0.1, np.nan, X)
CLASSES = 2 * np.sin(4 * X[:, 0]) + 3 * X[:, 1] * (X[:, 2] > 0) + rng.logistic(size=300) > 0


def all_rules(model):
    exported = model.export_rules()
    return exported["rules"] + exported.get("exp_part", {}).get("rules", [])


# Ceilings below and above the size that cross-validation would choose. SMOOTH leads to prototype
# rules, POSITIVE to rules in the exponential part.
@pytest.mark.parametrize("max_rules", [1, 5, 30, 120])
@pytest.mark.parametrize("y", [WAVES, POSITIVE], ids=["waves", "positive"])
def test_max_rules_in_a_full_regression(y, max_rules):
    model = RampBoostRegressor(max_rules=max_rules).fit(X, y)
    assert len(all_rules(model)) <= max_rules


def test_max_rules_counts_prototype_rules():
    model = RampBoostRegressor(max_rules=30).fit(X[:150], SMOOTH[:150])
    rules = all_rules(model)
    assert any(condition["kind"] == "near" for rule in rules for condition in rule["conditions"])
    assert len(rules) <= 30


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("max_rules", [1, 3])
def test_max_rules_in_a_classification(max_rules, compact):
    model = RampBoostClassifier(compact=compact, max_rules=max_rules).fit(X, CLASSES)
    assert len(all_rules(model)) <= max_rules


@pytest.mark.parametrize("compact", [False, True])
def test_n_rules_is_the_number_of_exported_rules(compact):
    model = RampBoostRegressor(compact=compact, max_rules=30).fit(X, POSITIVE)
    assert model.n_rules_ == len(all_rules(model))


COMPACT_CASES = {
    "many rules": (RampBoostRegressor(compact=True), X, WAVES),
    "linear effects": (RampBoostRegressor(compact=True), X, LINEAR),
    "few rows": (RampBoostRegressor(compact=True), X[:50], PRODUCT[:50]),
    "positive target": (RampBoostRegressor(compact=True), X, POSITIVE),
    "missing values": (RampBoostClassifier(compact=True), HOLES, CLASSES),
}


@pytest.fixture(scope="module", params=COMPACT_CASES)
def compact_model(request):
    """Data that lead the full mode to more rules, or to other kinds of rules."""
    model, features, y = COMPACT_CASES[request.param]
    return model.fit(features, y)


def test_compact_has_at_most_30_rules(compact_model):
    assert compact_model.n_rules_ <= 30


def test_compact_has_at_most_3_conditions_per_rule(compact_model):
    assert max(len(rule["conditions"]) for rule in all_rules(compact_model)) <= 3


def test_compact_only_uses_ramps_and_missing_values(compact_model):
    conditions = [c for rule in all_rules(compact_model) for c in rule["conditions"]]
    assert {condition["kind"] for condition in conditions} <= {"high", "low", "missing"}


def test_compact_gives_each_rule_one_fixed_number(compact_model):
    assert all(rule.keys() == {"conditions", "weight"} for rule in all_rules(compact_model))


def test_compact_has_no_exponential_part(compact_model):
    assert "exp_part" not in compact_model.export_rules()


def test_random_state_accepts_a_generator():
    fits = [
        RampBoostRegressor(compact=True, max_rules=5, random_state=np.random.RandomState(3))
        for _ in range(2)
    ]
    first, second = (model.fit(X, WAVES).export_rules() for model in fits)
    assert first == second
