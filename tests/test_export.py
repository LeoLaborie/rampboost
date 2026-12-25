"""export_rules() holds the whole model, and the example script reads it correctly."""

import csv
import json
import math
import subprocess
import sys
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from json_reader import read_scores

import rampboost
from rampboost import RampBoostClassifier, RampBoostRegressor
from rampboost._export import _feature_list

SCRIPT = Path(__file__).parents[1] / "examples" / "score_from_json.py"


# ---- six fitted models that use every part of the format --------------------------------------


def make_rows(n_rows, seed, missing_share=0.0):
    generator = np.random.default_rng(seed)
    X = generator.uniform(-1, 1, (n_rows, 4))
    noise = generator.normal(size=n_rows)
    missing = generator.random(X.shape) < missing_share
    return X, noise, missing


def full_regression_of_a_positive_target():
    X, noise, _ = make_rows(100, seed=1)
    y = np.exp(2 * X[:, 0] + X[:, 1] * X[:, 2] + 0.1 * noise)
    # No rule uses a constant column, but it shifts the positions of the others.
    return RampBoostRegressor(), np.column_stack([np.full(len(X), 7.0), X]), y


def full_regression_with_huge_and_missing_values():
    generator = np.random.default_rng(0)
    X = generator.normal(size=(120, 4))
    y = np.sin(2 * X[:, 0]) + X[:, 1] * X[:, 2]
    X[:4, 3] = 1.7e308  # their sum is too large for a float
    X[5:9, 3] = np.nan
    return RampBoostRegressor(), X, y


def full_classification_with_missing_values():
    X, noise, missing = make_rows(120, seed=0, missing_share=0.1)
    signal = 2 * np.sin(3 * X[:, 0]) + 2 * X[:, 1] * X[:, 2]
    y = np.where(missing[:, 0], 1, signal + X[:, 3]) + 0.3 * noise > 0
    return RampBoostClassifier(), np.where(missing, np.nan, X), y


def full_classification_with_a_tuned_threshold():
    X, noise, _ = make_rows(120, seed=0)
    y = 3 * np.abs(X[:, 0]) + X[:, 1] + noise > 2.5
    return RampBoostClassifier(max_rules=12, threshold="f1_macro"), X, y.astype(int)


def compact_regression_with_missing_values():
    X, noise, missing = make_rows(200, seed=0, missing_share=0.1)
    y = np.where(missing[:, 0], 2, 3 * X[:, 0]) + X[:, 1] + 0.05 * noise
    return RampBoostRegressor(compact=True, max_rules=6), np.where(missing, np.nan, X), y


def compact_classification_of_text_labels():
    X, noise, missing = make_rows(200, seed=1, missing_share=0.1)
    above = np.sin(3 * X[:, 0]) + X[:, 1] * X[:, 2] + 0.3 * noise > 0
    y = np.where(above, "yes", "no")
    return RampBoostClassifier(compact=True), np.where(missing, np.nan, X), y


CASES = [
    full_regression_of_a_positive_target,
    full_regression_with_huge_and_missing_values,
    full_classification_with_missing_values,
    full_classification_with_a_tuned_threshold,
    compact_regression_with_missing_values,
    compact_classification_of_text_labels,
]
every_case = pytest.mark.parametrize("case", CASES, ids=lambda case: case.__name__)


@cache
def fitted(case):
    """The model, its rules read back from JSON, and rows to score.

    The rows are training rows. One in 7 becomes empty, and another one in 7 is multiplied by 5
    to leave the range of the training values.
    """
    model, X, y = case()
    model.fit(X, y)
    exported = json.loads(json.dumps(model.export_rules()))
    rows = X.copy()
    rows[::7] = np.nan
    rows[1::7] = np.clip(rows[1::7], -1e300, 1e300) * 5
    return model, exported, rows


def model_output(model, rows):
    """The number that the rules add up to: a prediction, or a score."""
    if isinstance(model, RampBoostRegressor):
        return model.predict(rows)
    return model.decision_function(rows)


def largest_gap(found, expected):
    """In standard deviations. A gap relative to each value would explode near 0."""
    return np.max(np.abs(found - expected)) / np.std(expected)


def all_rules(exported):
    return exported["rules"] + exported.get("exp_part", {"rules": []})["rules"]


# ---- the content of the export -----------------------------------------------------------------


@every_case
def test_rules_give_the_output_of_the_model(case):
    model, exported, rows = fitted(case)
    assert largest_gap(read_scores(exported, rows), model_output(model, rows)) <= 1e-9


def test_the_six_models_use_every_part_of_the_format():
    used = set()
    for case in CASES:
        _, exported, _ = fitted(case)
        used |= {"exp_part"} & set(exported)
        for rule in all_rules(exported):
            used |= {condition["kind"] for condition in rule["conditions"]}
            used |= {slope["on"] for slope in rule.get("slopes", [])}
    kinds = {"high", "low", "missing", "shape", "near"}
    assert used == kinds | {"value", "rank", "offset"} | {"exp_part"}


@every_case
def test_export_has_no_infinity_and_no_nan(case):
    model, _, _ = fitted(case)
    json.dumps(model.export_rules(), allow_nan=False)  # raises an error if it finds one


@every_case
def test_export_is_unchanged_by_a_trip_through_json(case):
    model, exported, _ = fitted(case)
    assert model.export_rules() == exported


@every_case
def test_rules_have_only_the_documented_fields(case):
    documented = {
        "high": {"feature", "kind", "start", "end", "if_missing"},
        "low": {"feature", "kind", "start", "end", "if_missing"},
        "missing": {"feature", "kind"},
        "shape": {"feature", "kind", "x", "membership", "if_missing"},
        "near": {"feature", "kind", "center", "width"},
    }
    _, exported, _ = fitted(case)
    for rule in all_rules(exported):
        assert set(rule) - {"slopes"} == {"conditions", "weight"}
        for condition in rule["conditions"]:
            assert set(condition) == documented[condition["kind"]]
        for slope in rule.get("slopes", []):
            assert set(slope) == {"feature", "on", "slope"}


@every_case
def test_rules_are_sorted_by_weight_with_prototypes_last(case):
    _, exported, _ = fitted(case)
    keys = [
        (rule["conditions"][0]["kind"] == "near", -abs(rule["weight"]))
        for rule in exported["rules"]
    ]
    assert keys == sorted(keys)


def test_compact_model_exports_nothing_but_names_about_the_columns():
    _, exported, _ = fitted(compact_regression_with_missing_values)
    assert exported["features"] == [{"name": "x0"}, {"name": "x1"}, {"name": "x2"}, {"name": "x3"}]


def test_prototype_rules_alone_need_the_mean_of_each_column():
    """The six models never have prototype rules without slopes on the values."""
    stats = {"mean": 2.0, "min": 1.0, "max": 3.0}
    assert _feature_list(["a"], [stats], {"offset"}, ()) == [{"name": "a", **stats}]


def test_regression_header():
    _, exported, _ = fitted(compact_regression_with_missing_values)
    assert exported["format"] == "rampboost-rules"
    assert exported["format_version"] == 1
    assert exported["rampboost_version"] == rampboost.__version__
    assert exported["task"] == "regression"
    assert not {"classes", "score_threshold"} & set(exported)


def test_classification_header():
    _, exported, _ = fitted(compact_classification_of_text_labels)
    assert exported["task"] == "binary"
    assert exported["classes"] == ["no", "yes"]
    assert exported["score_threshold"] == 0


def test_score_threshold_separates_the_predicted_classes():
    model, exported, rows = fitted(full_classification_with_a_tuned_threshold)
    assert exported["score_threshold"] < 0  # tuned: 0 is the default
    above = read_scores(exported, rows) > exported["score_threshold"]
    np.testing.assert_array_equal(above.astype(int), model.predict(rows))


def test_column_names_are_exported_exactly():
    names = ["weight\n(kg)", " ", "", "a\t b"]
    X = np.random.default_rng(0).normal(size=(60, 4))
    model = RampBoostRegressor(compact=True, max_rules=4)
    model.fit(pd.DataFrame(X, columns=names), X @ [3, 2, 2, 1.5])
    exported = model.export_rules()
    assert [feature["name"] for feature in exported["features"]] == names
    assert {c["feature"] for rule in exported["rules"] for c in rule["conditions"]} <= set(names)


# ---- class labels --------------------------------------------------------------------------------


def fit_two_classes(first, second, dtype=None):
    X = np.random.default_rng(0).normal(size=(60, 2))
    y = pd.Series(np.where(X[:, 0] > 0, second, first), dtype=dtype)
    return RampBoostClassifier(compact=True, max_rules=1).fit(X, y), X


@pytest.mark.parametrize(
    ("first", "second", "dtype"),
    [(False, True, None), (0, 1, None), (0.0, 1.0, None), ("u", "v", None), ("u", "v", "category")],
    ids=["bool", "int", "float", "text", "category"],
)
def test_plain_class_labels_keep_their_type(first, second, dtype):
    model, _ = fit_two_classes(first, second, dtype)
    classes = model.export_rules()["classes"]
    assert classes == [first, second]
    assert [type(label) for label in classes] == [type(first), type(second)]


@pytest.mark.parametrize(
    ("unit", "time"),
    [("D", ""), ("s", "T00:00:00"), ("us", "T00:00:00.000000"), ("ns", "T00:00:00.000000000")],
)
def test_date_labels_are_written_like_the_predictions(unit, time):
    X = np.random.default_rng(0).normal(size=(60, 2))
    dates = np.array(["2020-01-01", "2021-01-01"], dtype=f"datetime64[{unit}]")
    model = RampBoostClassifier(compact=True, max_rules=1).fit(X, dates[(X[:, 0] > 0).astype(int)])
    expected = [f"2020-01-01{time}", f"2021-01-01{time}"]
    assert model.export_rules()["classes"] == expected
    assert {str(label) for label in model.predict(X)} == set(expected)
    assert model.rules_text().splitlines()[0].endswith(f"class {expected[1]!r}.")
    row = X[[np.argmax(X[:, 0])]]
    assert model.explain_text(row).splitlines()[0].endswith(f"predicted class {expected[1]!r}")


# ---- examples/score_from_json.py -----------------------------------------------------------------


def run_script(*arguments):
    # -I ignores the folders and settings of Python packages: the script must not need any
    command = [sys.executable, "-I", str(SCRIPT), *map(str, arguments)]
    return subprocess.run(command, capture_output=True, text=True, check=False)


def score_file(folder, exported, header, rows):
    """The lines printed for one JSON file and one CSV file."""
    (folder / "rules.json").write_text(json.dumps(exported), encoding="utf-8")
    with open(folder / "rows.csv", "w", encoding="utf-8", newline="") as file:
        csv.writer(file).writerows([header, *rows])
    result = run_script(folder / "rules.json", folder / "rows.csv")
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()


def one_rule(condition, **more):
    """A regression model written by hand: 1 + 2 x one condition on the column "a"."""
    return {
        "format": "rampboost-rules",
        "format_version": 1,
        "task": "regression",
        "features": [{"name": "a", "mean": 0.0, "min": -1.0, "max": 1.0}],
        "intercept": 1.0,
        "rules": [{"weight": 2.0, "conditions": [{"feature": "a", **condition}]}],
        **more,
    }


HIGH = {"kind": "high", "start": 0.0, "end": 1.0, "if_missing": 0.25}


@every_case
def test_script_prints_the_output_of_the_model(case, tmp_path):
    model, exported, rows = fitted(case)
    header = [feature["name"] for feature in exported["features"]]
    cells = [["" if math.isnan(x) else repr(x) for x in row] for row in rows.tolist()]
    lines = [line.split() for line in score_file(tmp_path, exported, header, cells)]
    scores = np.array([float(line[0]) for line in lines])
    assert largest_gap(scores, model_output(model, rows)) <= 1e-9
    if exported["task"] == "binary":
        assert [line[1] for line in lines] == [str(label) for label in model.predict(rows)]


def test_script_without_arguments_runs_its_small_example():
    assert run_script().stdout.splitlines() == ["0.875 yes", "-0.75 no"]


def test_script_reads_the_true_and_false_cells_of_pandas(tmp_path):
    (tmp_path / "rules.json").write_text(json.dumps(one_rule(HIGH)), encoding="utf-8")
    pd.DataFrame({"a": [True, False]}).to_csv(tmp_path / "rows.csv", index=False)
    result = run_script(tmp_path / "rules.json", tmp_path / "rows.csv")
    assert result.stdout.splitlines() == ["3.0", "1.0"], result.stderr


def test_script_reads_the_true_and_false_cells_of_polars(tmp_path):
    assert score_file(tmp_path, one_rule(HIGH), ["a"], [["true"], ["false"]]) == ["3.0", "1.0"]


def test_script_accepts_a_value_whose_square_is_too_large(tmp_path):
    near = {"kind": "near", "center": 0.0, "width": 1.0}
    assert score_file(tmp_path, one_rule(near), ["a"], [["1e300"], ["-1e200"]]) == ["1.0", "1.0"]


def test_script_ignores_the_slopes_of_a_rule_that_is_not_met(tmp_path):
    """A value of 1e300 is far from the prototype, and its product with the slope is infinite."""
    near = {"kind": "near", "center": 0.0, "width": 1.0}
    model = one_rule(near)
    model["rules"][0]["slopes"] = [{"feature": "a", "on": "offset", "slope": 1e10}]
    assert score_file(tmp_path, model, ["a"], [["1e300"], ["0"]]) == ["1.0", "3.0"]


def test_script_keeps_the_exponent_between_its_bounds(tmp_path):
    rule = {"weight": 10.0, "conditions": [{"feature": "a", **HIGH}]}
    part = {"factor": 1.0, "low": -2.0, "high": 3.0, "intercept": -5.0, "rules": [rule]}
    model = one_rule(HIGH, intercept=0.0, rules=[], exp_part=part)
    lines = score_file(tmp_path, model, ["a"], [["0"], ["0.5"], ["1"]])
    assert [float(line) for line in lines] == pytest.approx([math.exp(-2), 1.0, math.exp(3)])


def test_script_gives_the_first_class_when_the_score_equals_the_threshold(tmp_path):
    model = one_rule(HIGH, task="binary", classes=["no", "yes"], score_threshold=2.0)
    assert score_file(tmp_path, model, ["a"], [["0.5"], ["0.75"]]) == ["2.0 no", "2.5 yes"]


def test_script_refuses_another_format_version(tmp_path):
    rules = tmp_path / "rules.json"
    rules.write_text(json.dumps(one_rule(HIGH, format_version=2)), encoding="utf-8")
    (tmp_path / "rows.csv").write_text("a\n1\n", encoding="utf-8")
    result = run_script(rules, tmp_path / "rows.csv")
    assert result.returncode != 0
    assert "This is not a rampboost-rules file of version 1." in result.stderr
