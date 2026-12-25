"""Compute rampboost scores from exported rules, with the Python standard library only.

    python score_from_json.py rules.json rows.csv

``rules.json`` holds ``json.dumps(model.export_rules())``. ``rows.csv`` has a header with the
column names used in the rules. An empty cell is a missing value, and True and False, or true and
false, count as 1 and 0. The script prints one line per row: the prediction, or the score and the class. Without
arguments it runs a small example.

The format is described in docs/guide.md, under "Rules as JSON".
"""

import csv
import json
import math
import sys


def interpolate(x, xs, ys):
    """Straight lines between the points, constant beyond the first and the last."""
    if x <= xs[0]:
        return ys[0]
    for x0, x1, y0, y1 in zip(xs, xs[1:], ys, ys[1:], strict=False):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return ys[-1]


def membership(condition, x, feature):
    """How much the value x meets one condition, from 0 to 1."""
    kind, missing = condition["kind"], math.isnan(x)
    if kind == "missing":
        return float(missing)
    if kind == "near":
        x = feature["mean"] if missing else x
        z = (x - condition["center"]) / condition["width"]
        return math.exp(-z * z / 2)  # z ** 2 would raise an error for a huge z
    if missing:
        return condition["if_missing"]
    if kind == "shape":
        return interpolate(x, condition["x"], condition["membership"])
    share = (x - condition["start"]) / (condition["end"] - condition["start"])
    share = min(max(share, 0.0), 1.0)
    return {"high": share, "low": 1.0 - share}[kind]


def slope_input(slope, x, feature, conditions):
    """The number that one slope of a full model multiplies."""
    missing = math.isnan(x)
    if slope["on"] == "offset":
        near = next(c for c in conditions if c["feature"] == slope["feature"])
        return (feature["mean"] if missing else x) - near["center"]
    if missing:
        return 0.0
    if slope["on"] == "rank":
        return interpolate(x, feature["rank"]["x"], feature["rank"]["score"])
    return min(max(x, feature["min"]), feature["max"]) - feature["mean"]


def add_rules(intercept, rules, row, features):
    parts = [intercept]
    for rule in rules:
        share = 1.0
        for condition in rule["conditions"]:
            name = condition["feature"]
            share *= membership(condition, row[name], features[name])
        if share == 0:
            continue  # with a huge x, the slopes can give an infinite value, and 0 x inf is NaN
        value = rule["weight"]
        for slope in rule.get("slopes", ()):
            name = slope["feature"]
            x = slope_input(slope, row[name], features[name], rule["conditions"])
            value += slope["slope"] * x
        parts.append(share * value)
    return math.fsum(parts)


def score(model, row):
    """The prediction (regression) or the score (two classes) of one row, a dict of floats."""
    if model.get("format") != "rampboost-rules" or model.get("format_version") != 1:
        raise ValueError("This is not a rampboost-rules file of version 1.")
    features = {feature["name"]: feature for feature in model["features"]}
    total = add_rules(model["intercept"], model["rules"], row, features)
    part = model.get("exp_part")
    if part:
        inner = add_rules(part["intercept"], part["rules"], row, features)
        total += part["factor"] * math.exp(min(max(inner, part["low"]), part["high"]))
    return total


EXAMPLE = {
    "format": "rampboost-rules",
    "format_version": 1,
    "task": "binary",
    "classes": ["no", "yes"],
    "score_threshold": 0.0,
    "features": [{"name": "age"}, {"name": "dose"}],
    "intercept": -1.0,
    "rules": [
        {
            "weight": 2.5,
            "conditions": [
                {"feature": "age", "kind": "high", "start": 40, "end": 60, "if_missing": 0.4}
            ],
        },
        {
            "weight": -1.5,
            "conditions": [
                {"feature": "dose", "kind": "low", "start": 1, "end": 3, "if_missing": 0.5}
            ],
        },
    ],
}
EXAMPLE_ROWS = [{"age": "55", "dose": "4"}, {"age": "", "dose": "2"}]


def read_cell(text):
    """The number in one cell of the CSV file. A yes/no column holds True and False if pandas wrote
    the file, true and false if polars did."""
    words = {"": math.nan, "true": 1.0, "false": 0.0}
    word = text.lower()
    return words[word] if word in words else float(text)


def main(arguments):
    if arguments:
        rules_path, rows_path = arguments
        with open(rules_path, encoding="utf-8") as file:
            model = json.load(file)
        with open(rows_path, encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
    else:
        model, rows = EXAMPLE, EXAMPLE_ROWS
    names = [feature["name"] for feature in model["features"]]
    for row in rows:
        total = score(model, {name: read_cell(row[name]) for name in names})
        if model["task"] == "binary":
            print(total, model["classes"][int(total > model["score_threshold"])])
        else:
            print(total)


if __name__ == "__main__":
    main(sys.argv[1:])
