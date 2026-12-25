"""The text of rules_text() and explain_text().

Most tests write a small exported model by hand, so the expected text can be checked without
fitting anything. The last ones fit two small models and compare the outputs with each other.
"""

import math
import re

import numpy as np
import pandas as pd
import pytest

from rampboost import RampBoostClassifier, RampBoostRegressor
from rampboost._export import row_to_text, rules_to_text


def ramp(feature, kind, start, end, if_missing=0.5):
    return {
        "feature": feature,
        "kind": kind,
        "start": start,
        "end": end,
        "if_missing": if_missing,
    }


def shape(feature, x, membership):
    return {"feature": feature, "kind": "shape", "x": x, "membership": membership, "if_missing": 0}


def rule(weight, *conditions, **more):
    return {"weight": weight, "conditions": list(conditions), **more}


PROTOTYPE = rule(9.0, {"feature": "a", "kind": "near", "center": 0.0, "width": 1.0})
SLOPES = [{"feature": "a", "on": "value", "slope": 1.0}]


def regression(*rules, intercept=1.0, names=("a", "b", "c"), **more):
    features = [{"name": name} for name in names]
    return {
        "task": "regression",
        "features": features,
        "intercept": intercept,
        "rules": rules,
        **more,
    }


def classification(*rules, threshold=0.0, **more):
    more = {"classes": ["no", "yes"], "score_threshold": threshold, **more}
    return {**regression(*rules, **more), "task": "binary"}


def rule_lines(exported, two_values=None, had_missing=None, compact=True):
    return rules_to_text(exported, two_values or {}, had_missing or {}, compact).splitlines()


def condition_text(condition, two_values=None, had_missing=None):
    exported = regression(rule(2.0, condition), names=[condition["feature"]])
    return rule_lines(exported, two_values, had_missing)[1].removeprefix("R1  +2.00  IF ")


def explanation(exported, row, two_values=None, predicted=None):
    return row_to_text(exported, row, two_values or {}, {}, predicted).splitlines()


# ---- first line ----------------------------------------------------------------------------------


def test_first_line_of_a_regression_model():
    exported = regression(rule(20.0, ramp("a", "high", 0, 1)), intercept=55.52)
    assert rule_lines(exported)[0] == "prediction = 55.5 + the points of each rule."


@pytest.mark.parametrize(
    ("intercept", "weight", "start"),
    [(101325.4, -480, "101325"), (293.1531, 0.05, "293.153"), (12345678, 900, "1.234568e+07")],
    ids=["pascals", "kelvins", "more than 10 million"],
)
def test_starting_value_is_precise_enough_for_small_points(intercept, weight, start):
    exported = regression(rule(weight, ramp("a", "high", 0, 1)), intercept=intercept)
    assert rule_lines(exported)[0] == f"prediction = {start} + the points of each rule."


def test_first_line_of_a_classification_model():
    exported = classification(rule(1.0, ramp("a", "high", 0, 1)), intercept=0.4361)
    assert rule_lines(exported)[0] == (
        "score = 0.436 + the points of each rule. Above 0: class 'yes'."
    )


@pytest.mark.parametrize(
    ("score", "text"),
    [
        (-1.0459685551826876, "Above -1.05 (probability 0.26)"),
        (-6.906754778648554, "Above -6.91 (probability 0.001)"),
        (5.293304824724492, "Above 5.29 (probability 0.995)"),
        (6.906754778648554, "Above 6.91 (probability 0.999)"),
        (11.512915464920228, "Above 11.5 (probability 0.99999)"),
    ],
)
def test_threshold_probability_is_never_rounded_to_1(score, text):
    first = rule_lines(classification(threshold=score))[0]
    assert first == f"score = 1.00 + the points of each rule. {text}: class 'yes'."


# ---- one rule per line ---------------------------------------------------------------------------


def test_rules_are_numbered_and_aligned():
    rules = [rule(-12.345, ramp("a", "high", 0, 2)) for _ in range(9)]
    last = rule(3.8712, ramp("b", "low", 1, 2), ramp("c", "high", 0, 2))
    lines = rule_lines(regression(*rules, last))
    assert lines[1] == "R1   -12.3  IF a is high(0..2)"
    assert lines[10] == "R10  +3.87  IF b is low(1..2) AND c is high(0..2)"


@pytest.mark.parametrize(
    ("weight", "text"),
    [
        (0.00123456, "+0.00123"),
        (0.4361, "+0.436"),
        (-12.94, "-12.9"),
        (1239.6, "+1240"),
        (1234567.0, "+1234567"),
        (12345678.0, "+1.23e+07"),
        (0.000123456, "+0.000123"),
        (-0.0000123456, "-1.23e-05"),
    ],
)
def test_points_have_3_significant_digits_and_a_sign(weight, text):
    lines = rule_lines(regression(rule(weight, ramp("a", "high", 0, 1))))
    assert lines[1] == f"R1  {text}  IF a is high(0..1)"


@pytest.mark.parametrize(
    ("start", "end", "text"),
    [
        (516.825, 1087.0, "517..1087"),
        (0.09887, 0.16136, "0.0989..0.1614"),
        (1000.12, 1000.98, "1000.12..1000.98"),
        (1e-12, 5.0, "0..5"),
        (-1500000.0, 2500000.0, "-1500000..2500000"),
    ],
)
def test_bounds_are_within_half_a_percent_of_the_ramp_width(start, end, text):
    assert condition_text(ramp("a", "high", start, end)) == f"a is high({text})"


# ---- columns with two values ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "start", "end", "text"),
    [
        ("low", 0, 1, "d = 0"),
        ("low", 0, 0.5, "d = 0"),
        ("high", 0, 1, "d = 1"),
        ("high", 0, 0.5, "d = 1"),
        ("high", 0.5, 1, "d = 1"),
    ],
)
def test_condition_met_by_one_of_two_values_is_an_equality(kind, start, end, text):
    assert condition_text(ramp("d", kind, start, end), {"d": (0.0, 1.0)}) == text


@pytest.mark.parametrize(
    ("kind", "start", "end", "text"),
    [("high", 0, 2, "d is high(0..2)"), ("low", -1, 1, "d is low(-1..1)")],
)
def test_condition_met_in_part_by_one_of_two_values_keeps_its_ramp(kind, start, end, text):
    assert condition_text(ramp("d", kind, start, end), {"d": (0.0, 1.0)}) == text


# ---- missing values ------------------------------------------------------------------------------


def test_missing_membership_is_shown_if_the_column_had_missing_values():
    age = ramp("age", "high", 19.9, 79, if_missing=0.5061)
    assert condition_text(age, had_missing={"age": True}) == "age is high(19.9..79, missing: 0.51)"


def test_missing_membership_is_hidden_if_the_column_had_no_missing_value():
    age = ramp("age", "high", 19.9, 79, if_missing=0.5061)
    assert condition_text(age, had_missing={"age": False}) == "age is high(19.9..79)"


def test_missing_membership_is_shown_after_an_equality():
    d = ramp("d", "low", 0, 0.5, if_missing=0.25)
    assert condition_text(d, {"d": (0.0, 1.0)}, {"d": True}) == "d = 0 (missing: 0.25)"


def test_condition_on_a_missing_value():
    assert condition_text({"feature": "a", "kind": "missing"}) == "a is missing"


# ---- column names --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("weight (kg)", "weight (kg)"),
        ("weight\n(kg)", r"'weight\n(kg)'"),
        ("a\t b", r"'a\t b'"),
        ("a ", "'a '"),
        ("", "''"),
        (" ", "' '"),
    ],
    ids=["plain", "line break", "tab", "space at the end", "empty", "space"],
)
def test_column_name_stays_on_one_line_and_visible(name, text):
    exported = regression(rule(2.0, ramp(name, "high", 0, 2)), names=[name])
    assert rule_lines(exported)[1:] == [f"R1  +2.00  IF {text} is high(0..2)"]
    assert explanation(exported, [1.0])[2:] == [
        f"R1     +1.00  = 0.500 x +2.00   {text} = 1, high(0..2)"
    ]


# ---- parts of a full model -----------------------------------------------------------------------


def test_shape_with_5_points_lists_them():
    condition = shape("a", [0, 1, 2, 3, 4.5], [0, 0.254, 1, 0.5, 0])
    assert condition_text(condition) == "a is shape(0: 0, 1: 0.25, 2: 1, 3: 0.5, 4.5: 0)"


def test_shape_with_more_than_5_points_is_shortened():
    condition = shape("a", [19.6, 20, 21, 22, 23, 35.4], [0, 1, 0, 1, 0, 1])
    assert condition_text(condition) == "a is shape(6 points from 19.6 to 35.4)"


def test_full_model_starts_with_a_warning_that_it_is_a_summary():
    assert rule_lines(regression(rule(2.0, ramp("a", "high", 0, 2))), compact=False) == [
        "Summary of a full model: 1 rule, rounded and shortened.",
        "Exact model: export_rules(). Rules to check by hand: compact=True.",
        "prediction = 1.00 + the value of each rule.",
        "R1  +2.00  IF a is high(0..2)",
    ]


def test_linear_formulas_are_mentioned():
    exported = regression(rule(2.0, ramp("a", "high", 0, 2), slopes=SLOPES))
    assert rule_lines(exported, compact=False)[2] == (
        "prediction = 1.00 + the value of each rule. "
        "Each rule also ends with a linear formula, not shown."
    )


def test_linear_formulas_of_the_exponential_part_are_mentioned():
    rules = [rule(0.5, ramp("a", "high", 0, 2), slopes=SLOPES)]
    part = {"factor": 1.5, "low": -1.0, "high": 1.0, "intercept": 0.0, "rules": rules}
    assert rule_lines(regression(exp_part=part), compact=False)[3].endswith(
        "the value of each rule below). Each rule also ends with a linear formula, not shown."
    )


@pytest.mark.parametrize(
    ("prototypes", "text"),
    [(1, "R2: prototype rule, not shown."), (3, "R2 to R4: prototype rules, not shown.")],
)
def test_prototype_rules_are_counted(prototypes, text):
    exported = regression(rule(2.0, ramp("a", "high", 0, 2)), *[PROTOTYPE] * prototypes)
    assert rule_lines(exported, compact=False)[4:] == [text]


def test_rules_of_the_exponential_part_continue_the_numbers():
    part = {
        "factor": 0.4721,
        "low": -5.0,
        "high": 5.0,
        "intercept": -0.834,
        "rules": [rule(0.25, ramp("b", "low", 0, 2)), rule(-0.125, ramp("c", "high", 0, 2))],
    }
    exported = regression(rule(2.0, ramp("a", "high", 0, 2)), PROTOTYPE, PROTOTYPE, exp_part=part)
    lines = rule_lines(exported, compact=False)
    assert lines[0] == "Summary of a full model: 5 rules, rounded and shortened."
    assert lines[3:] == [
        "R1  +2.00  IF a is high(0..2)",
        "R2 to R3: prototype rules, not shown.",
        "plus 0.472 x exp(-0.834 + the value of each rule below).",
        "R4  +0.250  IF b is low(0..2)",
        "R5  -0.125  IF c is high(0..2)",
    ]


def test_model_without_rules_says_why():
    assert rule_lines(regression(intercept=-0.16923)) == [
        "prediction = -0.1692 + the points of each rule.",
        "No rule: the target is constant, no column varies enough, or none helps.",
    ]


# ---- explanation of one row ----------------------------------------------------------------------


def test_explanation_lists_the_largest_change_first():
    exported = classification(
        rule(-3.0, ramp("a", "low", 0, 4)),
        rule(2.0, ramp("b", "high", 0, 2), ramp("c", "high", 0, 2)),
        rule(1.0, ramp("a", "high", 2, 3)),
        intercept=0.5,
    )
    # -3 x (1 - 3/4) = -0.75, 2 x 1 x 1/2 = 1, 1 x 1 = 1; 0.5 - 0.75 + 1 + 1 = 1.75
    assert explanation(exported, [3.0, 5.0, 1.0], predicted="yes") == [
        "score +1.75, probability of class 'yes' 0.85, predicted class 'yes'",
        "start  +0.500",
        "R2      +1.00  = 0.500 x +2.00   b = 5, high(0..2); c = 1, high(0..2)",
        "R3      +1.00  = 1.000 x +1.00   a = 3, high(2..3)",
        "R1     -0.750  = 0.250 x -3.00   a = 3, low(0..4)",
    ]


def test_explanation_multiplies_the_conditions_of_a_rule():
    exported = regression(rule(4.0, ramp("a", "high", 0, 2), ramp("b", "low", 0, 2)))
    line = explanation(exported, [1.0, 1.5, 0.0])[2]
    assert line == "R1     +0.500  = 0.125 x +4.00   a = 1, high(0..2); b = 1.5, low(0..2)"


def test_explanation_of_a_regression_model_starts_with_the_prediction():
    exported = regression(rule(200.0, ramp("a", "high", 0, 2)), intercept=52.06)
    assert explanation(exported, [1.0, 0.0, 0.0])[0] == "prediction 152.1"


def test_explanation_lists_the_rules_without_effect():
    rules = [rule(1.0, ramp(name, "high", 0, 2)) for name in "abc"]
    assert explanation(regression(*rules), [0.0, 1.0, -1.0])[-1] == "no effect: R1, R3"


def test_explanation_of_a_row_that_meets_no_rule():
    exported = regression(rule(2.0, ramp("a", "high", 0, 2)))
    assert explanation(exported, [-1.0, 0.0, 0.0]) == [
        "prediction 1.000",
        "start  +1.00",
        "No rule applies to this row: the result is the starting value.",
    ]


def test_start_of_a_model_without_rules_equals_its_outcome():
    row = [0.0, 0.0, 0.0]
    last = "No rule applies to this row: the result is the starting value."
    assert explanation(regression(intercept=293.1531), row) == [
        "prediction 293.2",
        "start  +293.2",
        last,
    ]
    assert explanation(classification(intercept=0.43612), row, predicted="yes") == [
        "score +0.436, probability of class 'yes' 0.61, predicted class 'yes'",
        "start  +0.436",
        last,
    ]


@pytest.mark.parametrize(
    ("condition", "text"),
    [
        (
            ramp("a", "high", 0, 2, if_missing=0.5167),
            "0.517 x +2.00   a is missing, counted as 0.517",
        ),
        ({"feature": "a", "kind": "missing"}, "1.000 x +2.00   a is missing"),
    ],
    ids=["ramp", "is missing"],
)
def test_explanation_of_a_missing_value(condition, text):
    line = explanation(regression(rule(2.0, condition)), [math.nan, 0.0, 0.0])[2]
    assert line.split(" = ")[1] == text


def test_explanation_of_a_column_with_two_values_shows_no_ramp():
    exported = regression(rule(2.0, ramp("a", "low", 0, 0.5)))
    line = explanation(exported, [0.0, 0.0, 0.0], {"a": (0.0, 1.0)})[2]
    assert line == "R1     +2.00  = 1.000 x +2.00   a = 0"


# ---- fitted models -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def table():
    """200 rows: a column of 0 and 1, a column with missing values, and a complete one."""
    generator = np.random.default_rng(1)
    X = pd.DataFrame(generator.uniform(0, 10, (200, 2)), columns=["age", "dose"])
    X["site"] = generator.integers(0, 2, 200)
    X.loc[generator.random(200) < 0.1, "age"] = np.nan
    y = 2 * X["site"] + X["age"].fillna(3) - 0.5 * X["dose"] * X["site"]
    return X, y + generator.normal(size=200)


@pytest.fixture(scope="module")
def regressor(table):
    X, y = table
    return RampBoostRegressor(compact=True, max_rules=8).fit(X, y)


@pytest.fixture(scope="module")
def classifier(table):
    X, y = table
    return RampBoostClassifier(compact=True, max_rules=8).fit(X, y > y.median())


def test_text_numbers_the_rules_in_the_order_of_the_export(regressor):
    rules = regressor.export_rules()["rules"]
    lines = regressor.rules_text().splitlines()[1:]
    assert len(lines) == len(rules)
    for number, (line, exported) in enumerate(zip(lines, rules, strict=True), 1):
        label, points = line.split()[:2]
        assert label == f"R{number}"
        assert float(points) == pytest.approx(exported["weight"], rel=0.005)


def test_explanation_numbers_the_rules_in_the_order_of_the_export(regressor, table):
    rules = regressor.export_rules()["rules"]
    text = regressor.explain_text(table[0].iloc[[0]])
    found = re.findall(r"^R(\d+) .* x (\S+) ", text, flags=re.MULTILINE)
    assert found
    for number, points in found:
        assert float(points) == pytest.approx(rules[int(number) - 1]["weight"], rel=0.005)


def test_conditions_on_a_fitted_column_of_0_and_1_are_equalities(regressor):
    lines = regressor.rules_text().splitlines()[1:]
    conditions = [text for line in lines for text in line.split(" IF ")[1].split(" AND ")]
    on_site = {text for text in conditions if text.startswith("site")}
    assert on_site
    assert on_site <= {"site = 0", "site = 1"}


def test_equality_on_a_fitted_column_of_0_and_1_with_missing_values():
    column = np.tile([0.0, 1.0, 1.0, 0.0, np.nan], 20)
    model = RampBoostRegressor(compact=True, max_rules=1).fit(column[:, None], column == 1)
    condition = model.rules_text().splitlines()[1].split(" IF ")[1]
    assert re.fullmatch(r"x0 = [01] \(missing: 0\.\d\d\)", condition)


def test_only_the_fitted_column_with_missing_values_shows_them(regressor):
    shown = re.findall(r"(\w+) is \w+\([^)]*missing: ", regressor.rules_text())
    assert set(shown) == {"age"}


@pytest.mark.parametrize(
    ("intercept", "weight"), [(101325.0, -480.0), (293.15, 0.05), (0.004, 0.00005)]
)
def test_explained_prediction_is_the_sum_of_the_lines(intercept, weight):
    """Also if the starting value is far larger than the points, as with a pressure in pascals."""
    exported = regression(rule(weight, ramp("a", "high", 0, 1)), intercept=intercept)
    shown = set()
    for value in (0.1, 0.35, 0.6):
        first, start, points = explanation(exported, [value, 0.0, 0.0])[:3]
        total = float(first.removeprefix("prediction "))
        lines = float(start.split()[1]) + float(points.split()[1])
        assert total == pytest.approx(lines, abs=0.02 * abs(weight))
        assert total == pytest.approx(intercept + value * weight, abs=0.005 * abs(weight))
        shown.add(total)
    assert len(shown) == 3


def test_explained_prediction_is_the_prediction(regressor, table):
    rows = table[0].iloc[:20]
    first_lines = [regressor.explain_text(rows.iloc[[i]]).splitlines()[0] for i in range(20)]
    explained = [float(line.removeprefix("prediction ")) for line in first_lines]
    assert explained == pytest.approx(regressor.predict(rows), rel=0.0006)


def test_explained_class_is_the_predicted_class(classifier, table):
    rows = table[0].iloc[:20]
    for i, (label, score) in enumerate(
        zip(classifier.predict(rows), classifier.decision_function(rows), strict=True)
    ):
        first_line = classifier.explain_text(rows.iloc[[i]]).splitlines()[0]
        assert first_line.endswith(f"predicted class {bool(label)}")
        assert float(first_line.split()[1].rstrip(",")) == pytest.approx(score, rel=0.006)
