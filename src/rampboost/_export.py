"""A fitted model as plain data, and as text.

``rules_to_dict`` reads the core. The texts are written from that dictionary alone, so the rule
numbers are the same in ``export_rules``, ``rules_text`` and ``explain_text``.
"""

import math

import numpy as np

from ._core._config import HIGH, LOW, MISSING, RANK, RAW, SHAPE, _counted

FORMAT_VERSION = 1
_KINDS = {HIGH: "high", LOW: "low", MISSING: "missing", SHAPE: "shape"}


# ---- model to dictionary ---------------------------------------------------------------------


def rules_to_dict(model, column_stats, names, **header):
    """The whole model as numbers, strings, lists and dictionaries.

    A full regression model can have three parts, each one a list of rules::

        rule_weight * (add_weight * rules + log_factor * exp(rules of the log model))
        + kernel_weight * prototype rules

    These factors are multiplied into the weights, so a reader only has to add up.
    """
    rule_weight, kernel_weight = model.gp_w_
    log_model = model.log_model_
    rules, intercept, exp_part = [], 0.0, None
    scale = rule_weight * (1.0 if log_model is None else model.add_weight_)
    if scale > 0:
        rules, intercept = _rule_list(model, names, scale)
    if log_model is not None and rule_weight > 0:
        log_rules, log_intercept = _rule_list(log_model, names, 1.0)
        exp_part = {
            "factor": float(rule_weight * model.log_factor_),
            "low": float(model.log_lo_),
            "high": float(model.log_hi_),
            "intercept": log_intercept,
            "rules": log_rules,
        }
    if model.gp_ is not None:
        prototypes, prototype_intercept = _prototype_list(model.gp_, names, kernel_weight)
        rules, intercept = rules + prototypes, intercept + prototype_intercept

    all_rules = rules + (exp_part["rules"] if exp_part else [])
    slope_inputs = {slope["on"] for rule in all_rules for slope in rule.get("slopes", ())}
    exported = {
        "format": "rampboost-rules",
        "format_version": FORMAT_VERSION,
        **header,
        "features": _feature_list(names, column_stats, slope_inputs, (model, log_model)),
        "intercept": intercept,
        "rules": rules,
    }
    if exp_part:
        exported["exp_part"] = exp_part
    return exported


def _feature_list(names, column_stats, slope_inputs, models):
    """Name of each column, plus the numbers that the slopes of this model need."""
    features = [{"name": name} for name in names]
    if slope_inputs & {"value", "offset"}:
        for feature, stats in zip(features, column_stats, strict=True):
            feature.update(stats)
    if "rank" in slope_inputs:
        # Both models saw the same X, so their tables are equal.
        tables = next(m.rstats_ for m in models if m is not None and m.rstats_)
        for feature, table in zip(features, tables, strict=True):
            if table is not None:
                x, score = table
                feature["rank"] = {"x": x.tolist(), "score": score.tolist()}
    return features


def _rule_list(model, names, scale):
    """Rules and intercept of one rule set, multiplied by scale, largest weight first."""
    if model.c_labels_ is not None:  # rules on the same columns were merged
        labels, rules = model.c_labels_, model.c_rules_
        weights, intercept = model.c_weights_, model.c_bias_
    else:
        labels, rules = model.specs_, model.rules_
        weights, intercept = model.weights_, model.bias_
    exported = []
    for k, (rule, weight) in enumerate(zip(rules, weights, strict=True)):
        item = {
            "conditions": [_condition(labels[label], names) for label in rule],
            "weight": float(scale * weight),
        }
        if model.slopes_ is not None:
            item["slopes"] = _slope_list(model, model.slopes_[k], names, scale)
        elif weight == 0.0:
            continue  # what the core returns when no feature helps
        exported.append(item)
    return _by_weight(exported), float(scale * intercept)


def _condition(label, names):
    column, kind = int(label[0]), _KINDS[int(label[1])]
    condition = {"feature": names[column], "kind": kind}
    if kind == "missing":
        return condition
    if kind == "shape":
        condition["x"] = [float(v) for v in label[2]]
        condition["membership"] = [float(v) for v in label[3]]
    else:
        condition["start"], condition["end"] = float(label[2]), float(label[3])
    condition["if_missing"] = float(label[4])
    return condition


def _slope_list(model, slopes, names, scale):
    """Slopes of one rule: on the values, on the ranks, or on the values then the ranks."""
    exported = []
    if model.form_ != RANK:
        _, sd, low, high = model.zstats_  # the core learns on standardised values
        exported += [
            {"feature": name, "on": "value", "slope": float(scale * slopes[j] / sd[j])}
            for j, name in enumerate(names)
            if high[j] > low[j]
        ]
    if model.form_ != RAW:
        rank_slopes = slopes[-len(names) :]
        exported += [
            {"feature": name, "on": "rank", "slope": float(scale * rank_slopes[j])}
            for j, name in enumerate(names)
            if model.rstats_[j] is not None
        ]
    return exported


def _prototype_list(kernel, names, scale):
    """Rules "IF the row is near this training row" of the Gaussian process, and its mean.

    The core stores centers and slopes in columns divided by their width. They are converted
    back to the units of the data.
    """
    mean, sd, usable = kernel["st"]
    columns = np.flatnonzero(usable)[kernel["act"]]
    mean, sd = mean[columns], sd[columns]
    centers = mean + sd * kernel["U"] / kernel["sw"]
    widths = (sd / kernel["sw"]).tolist()
    weights = scale * kernel["coef"][:, 0]
    slopes = scale * kernel["coef"][:, 1:] * kernel["sw"] / sd
    features = [names[j] for j in columns]
    exported = [
        {
            "conditions": [
                {"feature": feature, "kind": "near", "center": center, "width": width}
                for feature, center, width in zip(features, row_centers, widths, strict=True)
            ],
            "weight": weight,
            "slopes": [
                {"feature": feature, "on": "offset", "slope": slope}
                for feature, slope in zip(features, row_slopes, strict=True)
            ],
        }
        for row_centers, weight, row_slopes in zip(
            centers.tolist(), weights.tolist(), slopes.tolist(), strict=True
        )
    ]
    return _by_weight(exported), float(scale * kernel["mu"])


def _by_weight(rules):
    return sorted(rules, key=lambda rule: -abs(rule["weight"]))


# ---- dictionary to text ----------------------------------------------------------------------


def rules_to_text(exported, two_values, had_missing, compact):
    """All rules, one per line. For a full model, a summary that says it is one."""
    rules = [rule for rule in exported["rules"] if not _is_prototype(rule)]
    lines = [_first_line(exported, "points" if compact else "value") + _slope_note(rules)]
    lines += _rule_lines(rules, 1, two_values, had_missing)
    count = len(exported["rules"])
    if count == len(rules) + 1:
        lines.append(f"R{count}: prototype rule, not shown.")
    elif count > len(rules):
        lines.append(f"R{len(rules) + 1} to R{count}: prototype rules, not shown.")
    if "exp_part" in exported:
        part = exported["exp_part"]
        lines.append(
            f"plus {_number(part['factor'])} x exp({_unsigned(part['intercept'])}"
            f" + the value of each rule below).{_slope_note(part['rules'])}"
        )
        lines += _rule_lines(part["rules"], count + 1, two_values, had_missing)
        count += len(part["rules"])
    if count == 0:
        lines.append("No rule: the target is constant, no column varies enough, or none helps.")
    if not compact:
        lines = [
            f"Summary of a full model: {_counted(count, 'rule')}, rounded and shortened.",
            "Exact model: export_rules(). Rules to check by hand: compact=True.",
            *lines,
        ]
    return "\n".join(lines)


def _is_prototype(rule):
    return rule["conditions"][0]["kind"] == "near"


def _first_line(exported, word):
    """How to add up the rules and, for two classes, how to read the score."""
    total = f"{_start(exported).removeprefix('+')} + the {word} of each rule."
    if exported["task"] == "regression":
        return f"prediction = {total}"
    threshold = exported["score_threshold"]
    chance = f" (probability {_chance(_sigmoid(threshold))})" if threshold else ""
    return f"score = {total} Above {_number(threshold)}{chance}: class {exported['classes'][1]!r}."


def _start(exported):
    """The starting value. In a regression model without rules, it is also the prediction, so it
    has as many digits."""
    alone = exported["task"] == "regression" and not exported["rules"]
    return _points(exported["intercept"], _error(exported), digits=4 if alone else 3)


def _slope_note(rules):
    if any("slopes" in rule for rule in rules):
        return " Each rule also ends with a linear formula, not shown."
    return ""


def _rule_lines(rules, first, two_values, had_missing):
    """One line per rule, numbered from first."""
    weights = [_points(rule["weight"]) for rule in rules]
    number_width = len(f"R{first + len(rules) - 1}")
    weight_width = max(map(len, weights), default=0)
    lines = []
    for number, (rule, weight) in enumerate(zip(rules, weights, strict=True), first):
        conditions = " AND ".join(
            _condition_text(condition, two_values, had_missing) for condition in rule["conditions"]
        )
        label = f"R{number}"
        lines.append(f"{label:<{number_width}}  {weight:>{weight_width}}  IF {conditions}")
    return lines


def _condition_text(condition, two_values, had_missing):
    name, kind = _one_line(condition["feature"]), condition["kind"]
    if kind == "missing":
        return f"{name} is missing"
    if kind == "shape":
        return f"{name} is shape({_shape_points(condition['x'], condition['membership'])})"
    start, end = condition["start"], condition["end"]
    had_some = had_missing.get(condition["feature"])
    missing = f"missing: {condition['if_missing']:.2f}" if had_some else ""
    met_by = _only_value(condition, two_values)
    if met_by is not None:
        text = f"{name} = {_number(met_by)}"
        return f"{text} ({missing})" if missing else text
    ramp = f"{_number(start, end - start)}..{_number(end, end - start)}"
    return f"{name} is {kind}({ramp}, {missing})" if missing else f"{name} is {kind}({ramp})"


def _one_line(name):
    """A column name on one line. Quoted if it is empty, or if it has spaces that are hard to see:
    "age" and "age " can be two columns."""
    return name if name and name == " ".join(name.split()) else repr(name)


def _only_value(condition, two_values):
    """In a column of two values, the one that meets the condition if the other does not at all.

    The bounds do not matter: for the values 0 and 1, low(0..1) and low(0..0.5) both mean 0.
    """
    values = two_values.get(condition["feature"], ())
    memberships = [_membership(condition, value) for value in values]
    return values[memberships.index(1.0)] if sorted(memberships) == [0.0, 1.0] else None


def _shape_points(x, membership):
    if len(x) > 5:
        return f"{len(x)} points from {_number(x[0])} to {_number(x[-1])}"
    points = zip(x, membership, strict=True)
    return ", ".join(f"{_number(a)}: {_number(m, digits=2)}" for a, m in points)


def row_to_text(exported, x, two_values, had_missing, predicted):
    """What each rule of a compact model adds to the score of one row."""
    names = [feature["name"] for feature in exported["features"]]
    values = dict(zip(names, map(float, x), strict=True))
    active, idle = [], []
    for number, rule in enumerate(exported["rules"], 1):
        membership = math.prod(_membership(c, values[c["feature"]]) for c in rule["conditions"])
        if membership:
            active.append((membership * rule["weight"], f"R{number}", membership, rule))
        else:
            idle.append(f"R{number}")
    active.sort(key=lambda item: -abs(item[0]))

    total = exported["intercept"] + math.fsum(points for points, *_ in active)
    start = _start(exported)
    label_width = max(len("start"), len(f"R{len(exported['rules'])}"))
    points_width = max(map(len, [start, *(_points(points) for points, *_ in active)]))
    lines = [
        _outcome_line(exported, total, predicted),
        f"{'start':<{label_width}}  {start:>{points_width}}",
    ]
    for points, label, membership, rule in active:
        readings = "; ".join(
            _reading(condition, values[condition["feature"]], two_values)
            for condition in rule["conditions"]
        )
        lines.append(
            f"{label:<{label_width}}  {_points(points):>{points_width}}"
            f"  = {membership:.3f} x {_points(rule['weight'])}   {readings}"
        )
    if not active:
        lines.append("No rule applies to this row: the result is the starting value.")
    elif idle:
        lines.append("no effect: " + ", ".join(idle))
    return "\n".join(lines)


def _outcome_line(exported, total, predicted):
    if exported["task"] == "regression":
        return f"prediction {_unsigned(total, _error(exported), digits=4)}"
    return (
        f"score {_points(total, _error(exported))}, probability of class {exported['classes'][1]!r} "
        f"{_sigmoid(total):.2f}, predicted class {predicted!r}"
    )


def _reading(condition, value, two_values):
    """The value of one row, next to a condition that it meets at least in part."""
    name = _one_line(condition["feature"])
    if math.isnan(value):
        if condition["kind"] == "missing":
            return f"{name} is missing"
        return f"{name} is missing, counted as {condition['if_missing']:.3g}"
    text = f"{name} = {_number(value, digits=4)}"
    if _only_value(condition, two_values) is not None:
        return text
    ramp = _condition_text(condition, two_values, {}).removeprefix(f"{name} is ")
    return f"{text}, {ramp}"


def _membership(condition, value):
    """How much a value meets a condition of a compact model, from 0 to 1."""
    if condition["kind"] == "missing":
        return float(math.isnan(value))
    if math.isnan(value):
        return condition["if_missing"]
    height = (value - condition["start"]) / (condition["end"] - condition["start"])
    height = min(max(height, 0.0), 1.0)
    return 1.0 - height if condition["kind"] == "low" else height


def _sigmoid(score):
    return 1.0 / (1.0 + math.exp(-min(max(score, -700.0), 700.0)))


def _chance(probability):
    """2 significant digits, or as many as it takes not to round up to 1: 0.26, 0.999."""
    for count in range(2, 17):
        text = f"{probability:.{count}g}"
        if float(text) < 1:
            break
    return text


def _number(x, ramp_width=None, digits=3):
    """At least 3 significant digits. With a ramp width, an error of at most 0.5 % of it."""
    if x == 0 or (ramp_width is not None and abs(x) < 1e-9 * ramp_width):
        return "0"
    for count in range(digits, 17):
        text = f"{x:.{count}g}"
        if ramp_width is None or abs(float(text) - x) <= 0.005 * ramp_width:
            break
    if "e" in text and 1e-4 <= abs(x) < 1e15:
        text = f"{float(text):.0f}"
    return text


def _points(x, error=math.inf, digits=3):
    """Signed, 3 significant digits, no exponent for usual sizes: +0.436, -12.9, +1240. More digits
    if it takes more to be within ``error`` of x."""
    for count in range(digits, 17):
        if x == 0 or not 1e-3 <= abs(x) < 1e7:
            text = f"{x:+.{count}g}"
        else:
            text = f"{x:+.{max(0, count - 1 - math.floor(math.log10(abs(x))))}f}"
        if abs(float(text) - x) <= error:
            break
    return text


def _unsigned(x, error=math.inf, digits=3):
    """Like _points, without the plus sign."""
    return _points(x, error, digits).removeprefix("+")


def _error(exported):
    """Largest rounding error of the starting value and of the total. Next to 101325, the points of
    a rule can be small, and must still be seen."""
    return 0.005 * max((abs(rule["weight"]) for rule in exported["rules"]), default=math.inf)
