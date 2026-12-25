"""A second reader of the JSON format, written from its description in docs/guide.md.

It uses numpy only and imports nothing from rampboost, so that the tests can check that the
exported rules are enough to compute the predictions. An unknown word in the file is a KeyError.
"""

import numpy as np


def read_scores(exported, X):
    """The prediction (regression) or the score (two classes) of each row of X."""
    columns = {feature["name"]: X[:, j] for j, feature in enumerate(exported["features"])}
    features = {feature["name"]: feature for feature in exported["features"]}
    with np.errstate(over="ignore"):  # a huge x gives an infinite ramp, which is then clipped
        scores = _sum_of_rules(exported, columns, features)
        if "exp_part" in exported:
            part = exported["exp_part"]
            exponent = np.clip(_sum_of_rules(part, columns, features), part["low"], part["high"])
            scores = scores + part["factor"] * np.exp(exponent)
    return scores


def _sum_of_rules(part, columns, features):
    """intercept + sum of product(memberships) * (weight + sum of slope * input)"""
    n_rows = len(next(iter(columns.values())))
    total = np.full(n_rows, part["intercept"])
    for rule in part["rules"]:
        strength, conclusion = np.ones(n_rows), np.full(n_rows, rule["weight"])
        for condition in rule["conditions"]:
            name = condition["feature"]
            strength *= _membership(condition, columns[name], features[name])
        for slope in rule.get("slopes", []):
            name = slope["feature"]
            centers = {c["feature"]: c.get("center") for c in rule["conditions"]}
            inputs = _slope_input(slope["on"], columns[name], features[name], centers.get(name))
            conclusion += slope["slope"] * inputs
        total += strength * conclusion
    return total


def _membership(condition, x, feature):
    missing = np.isnan(x)
    kind = condition["kind"]
    if kind == "missing":
        return missing.astype(float)
    if kind == "near":
        filled = np.where(missing, feature["mean"], x)
        return np.exp(-(((filled - condition["center"]) / condition["width"]) ** 2) / 2)
    if kind == "shape":
        known = np.interp(x, condition["x"], condition["membership"])
    else:
        ramp = np.clip((x - condition["start"]) / (condition["end"] - condition["start"]), 0, 1)
        known = {"high": ramp, "low": 1 - ramp}[kind]
    return np.where(missing, condition["if_missing"], known)


def _slope_input(on, x, feature, center):
    if on == "offset":
        return np.where(np.isnan(x), feature["mean"], x) - center
    if on == "rank":
        known = np.interp(x, feature["rank"]["x"], feature["rank"]["score"])
    else:
        known = {"value": np.clip(x, feature["min"], feature["max"]) - feature["mean"]}[on]
    return np.where(np.isnan(x), 0, known)
