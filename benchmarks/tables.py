"""Make every table of the benchmark from the files in results/.

python benchmarks/tables.py            the tables of the benchmark page and of the guide
python benchmarks/tables.py --readme   the numbers in the text of the two README files, by name
python benchmarks/tables.py --check    only check that the files are complete and by one version
"""

import argparse
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict

import numpy as np
from models import MODELS
from run import COST, HERE, N_FOLDS, NOT_FINAL, NOT_RUN, read_rows
from timing import DATA

TIE = 0.005  # a smaller difference in R² or macro F1 is a tie; set before the scores
FULL, COMPACT = "rampboost", "rampboost-compact"
MODES = {FULL: "Full mode", COMPACT: "Compact mode"}
OTHERS = {
    "linear": "linear model",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "ebm": "EBM",
    "kumo": "Kumo Tabular",
}
# Simulated regressions with a table of their own: the formulas of Friedman and of Strogatz
FORMULAS = re.compile(r"_fri_c|^strogatz_")


def problems(rows, names):
    """Reasons not to trust scores.csv: lines missing, repeated, incomplete or not final."""
    found = []
    lines = Counter((row["dataset"], row["fold"], row["model"]) for row in rows)
    expected = {(name, str(k), model) for name in names for k in range(N_FOLDS) for model in COST}
    for key in sorted(expected | set(lines)):
        if key not in expected:
            found.append(f"unknown line: {' '.join(key)}")
        elif lines[key] != 1:
            found.append(f"{lines[key]} lines instead of 1: {' '.join(key)}")
    for row in rows:
        key = f"{row['dataset']} {row['fold']} {row['model']}"
        if bool(row["r2"] or row["f1_macro"]) == bool(row["reason"]):
            found.append(f"needs a score or a reason, not both: {key}")
        if row["reason"].endswith(NOT_FINAL):
            found.append(f"to run again alone, with run.py: {key}")
    return found


def mixed_versions(rows):
    """Packages with several versions in the result files."""
    versions = defaultdict(set)
    for row in rows:
        versions[MODELS[row["model"]][1]].add(row["version"])
    return [
        f"several versions of {package}: {', '.join(sorted(seen - {''}))}"
        for package, seen in versions.items()
        if len(seen - {""}) > 1
    ]


def median_scores(rows):
    """Median of the folds, by dataset and model. None if one fold has no score."""
    folds = defaultdict(list)
    for row in rows:
        folds[row["dataset"], row["model"]].append(row["r2"] or row["f1_macro"])
    return {
        key: statistics.median(map(float, values)) if all(values) else None
        for key, values in folds.items()
    }


def compare(scores, ours, other, names):
    """The text "better / tied / worse", and the differences on the datasets both finished.

    A dataset that only the other model finished is a loss. One that it did not finish is not
    counted.
    """
    if all(scores[name, other] is None for name in names):
        return "no score", []
    better = tied = worse = 0
    differences = []
    for name in names:
        our_score, other_score = scores[name, ours], scores[name, other]
        if other_score is None:
            continue
        if our_score is None:
            worse += 1
            continue
        difference = round(our_score - other_score, 9)  # in floats, 0.015 - 0.01 is below 0.005
        differences.append(difference)
        if abs(difference) < TIE:
            tied += 1
        elif difference > 0:
            better += 1
        else:
            worse += 1
    return f"{better} / {tied} / {worse}", differences


def percentile(differences, level):
    return f"{np.percentile(differences, level):+.3f}" if differences else "none"


def sign_test(count):
    """How likely are counts at least this uneven, if each model wins half of the untied datasets?"""
    better, _, worse = map(int, count.split(" / "))
    untied = better + worse
    tail = sum(math.comb(untied, k) for k in range(min(better, worse) + 1))
    return min(1.0, 2 * tail / 2**untied)


def groups(datasets):
    """The three groups of the protocol, each with its metric and datasets."""
    regression = [dataset for dataset in datasets if dataset["task"] == "regression"]
    formulas = [dataset for dataset in regression if FORMULAS.search(dataset["name"])]
    binary = [dataset for dataset in datasets if dataset["task"] == "binary"]
    return [
        ("Regression", "R²", [dataset for dataset in regression if dataset not in formulas]),
        ("Simulated regression", "R²", formulas),
        ("Binary classification", "macro F1", binary),
    ]


def print_table(header, lines):
    print("| " + " | ".join(map(str, header)) + " |")
    print("|" + "---|" * len(header))
    for line in lines:
        print("| " + " | ".join(map(str, line)) + " |")
    print()


def print_counts(datasets, scores):
    print("Each cell counts the datasets where rampboost was better / tied / worse. The sign test")
    print("gives the probability of counts at least this uneven if both models were equally good,")
    print("without the ties. Above 0.05, the counts do not show which model is better.\n")
    for title, metric, group in groups(datasets):
        everything = [dataset["name"] for dataset in group]
        parts = [("", everything)]
        for column, label in (("synthetic", "simulated"), ("used_to_develop", "used to develop")):
            others = [dataset["name"] for dataset in group if dataset[column] == "no"]
            if 0 < len(others) < len(everything):  # else, no dataset, or the same line twice
                parts.append((f", the {len(others)} not {label}", others))
        lines = []
        for label, names in parts:
            for ours, mode in MODES.items():
                cells = [compare(scores, ours, other, names)[0] for other in OTHERS]
                lines.append([mode + label, *cells])
        for ours, mode in MODES.items():
            gaps = [compare(scores, ours, other, everything)[1] for other in OTHERS]
            lines.append([f"{mode}, median difference", *(percentile(gap, 50) for gap in gaps)])
        for ours, mode in MODES.items():
            counts = [compare(scores, ours, other, everything)[0] for other in OTHERS]
            chances = [sign_test(count) for count in counts]
            cells = ["< 0.001" if chance < 0.001 else f"{chance:.3f}" for chance in chances]
            lines.append([f"{mode}, sign test", *cells])
        print(f"### {title}: {len(group)} datasets, {metric}\n")
        print_table(["", *(f"vs {name}" for name in OTHERS.values())], lines)
        print_unfinished(scores, everything)
        change = compare(scores, COMPACT, FULL, everything)[1]
        median, low, high = (percentile(change, level) for level in (50, 10, 90))
        print(f"From full to compact mode, {metric} changed by {median} in the median.")
        print(f"For 80% of the datasets, the change was between {low} and {high}.\n")


def print_unfinished(scores, names):
    """Why the cells of one column do not add up to the number of datasets."""
    unfinished = {model: sum(scores[name, model] is None for name in names) for model in COST}
    absent = [
        f"{unfinished[other]} for {name}" for other, name in OTHERS.items() if unfinished[other]
    ]
    if absent:
        print(f"Datasets not counted, because the other model has no score: {', '.join(absent)}.")
    print(
        "Datasets that rampboost did not finish, counted as worse than each model that did: "
        f"{unfinished[FULL]} in full mode, {unfinished[COMPACT]} in compact mode.\n"
    )


def print_failures(rows):
    run = [row for row in rows if row["reason"] != NOT_RUN]
    folds = defaultdict(list)
    for row in run:
        if row["reason"]:
            folds[row["model"], row["dataset"], row["reason"]].append(row["fold"])
    print(f"### Fits without a score: {sum(map(len, folds.values()))} of {len(run)}\n")
    if len(run) < len(rows):
        print(f"{len(rows) - len(run)} other fits were not run.\n")
    lines = [[model, name, " ".join(k), why] for (model, name, why), k in sorted(folds.items())]
    print_table(["Model", "Dataset", "Folds", "Reason"], lines)


def print_datasets(datasets, scores):
    print("### Every dataset\n")
    print("Median of the 4 folds. A dash means that at least one fold has no score.\n")
    models = MODES | OTHERS
    for title, metric, group in groups(datasets):
        lines = []
        for dataset in group:
            found = [scores[dataset["name"], model] for model in models]
            cells = ["-" if score is None else f"{score:.3f}" for score in found]
            details = [dataset[key] for key in ("name", "rows", "columns", "used_to_develop")]
            lines.append(details + cells)
        print(f"**{title}, {metric}**\n")
        print_table(["Dataset", "Rows", "Columns", "Used to develop", *models.values()], lines)


def print_speed(timing, cpu):
    print(f"### Training time and memory of one fit, on one core of an {cpu}\n")
    print("- XGBoost and EBM run once with default settings, without tuning. The scores above are")
    print("  those of a tuned XGBoost, which fits 51 models.")
    print("- A fit under one minute is run three times, and the median is shown.")
    print("- `friedman` is `make_friedman1` of scikit-learn, a simulated regression, and")
    print("  `classification` is its `make_classification`, two simulated classes. The name gives")
    print("  rows x columns. `spambase` is a table of PMLB: spam emails, two classes.\n")
    lines = [
        [row["data"], row["model"], seconds(row), row["peak_gb"], row["runs"]] for row in timing
    ]
    print_table(["Data", "Model", "Seconds", "Peak memory (GB)", "Runs"], lines)


def print_max_rules(rows):
    print("### Score of the compact mode by `max_rules`\n")
    cells = defaultdict(list)
    for row in rows:
        cells[f"{row['data']} ({row['metric']})"].append(f"{float(row['score']):#.3g}")
    sizes = list(dict.fromkeys(row["max_rules"] for row in rows))
    print_table(["Data", *sizes], [[data, *scores] for data, scores in cells.items()])


def seconds(row):
    value = float(row["seconds"])
    return f"{value:.1f}" if value < 10 else f"{value:,.0f}"


def print_readme_numbers(datasets, rows, scores, timing, cpu):
    """The numbers in the text of the two README files, by name."""
    numbers = {"CPU_NAME": cpu}
    markers = {"linear": "LIN", "xgboost": "XGB", "lightgbm": "LGBM", "ebm": "EBM", "kumo": "KUMO"}
    (_, _, regression), _, (_, _, binary) = groups(datasets)
    for task, (_, _, group) in zip(("REG", "SYN", "BIN"), groups(datasets), strict=True):
        names = [dataset["name"] for dataset in group]
        numbers[f"{task}_N"] = len(names)
        for other, marker in markers.items():
            numbers[f"{task}_{marker}"], differences = compare(scores, FULL, other, names)
            numbers[f"{task}_{marker}_MEDIAN_GAP"] = percentile(differences, 50)
            numbers[f"{task}_{marker}_SIGN_TEST"] = f"{sign_test(numbers[f'{task}_{marker}']):.3f}"
            numbers[f"{task}C_{marker}"] = compare(scores, COMPACT, other, names)[0]
        change = compare(scores, COMPACT, FULL, names)[1]
        for name, level in (("MEDIAN", 50), ("P10", 10), ("P90", 90)):
            numbers[f"COMPACT_{task}_{name}"] = percentile(change, level)
    numbers["REG_KUMO_LOSSES"] = numbers["REG_KUMO"].split(" / ")[-1]
    for marker, ours in (("N_UNFINISHED", FULL), ("N_UNFINISHED_COMPACT", COMPACT)):
        numbers[marker] = sum(scores[dataset["name"], ours] is None for dataset in datasets)

    models = {COMPACT: "COMPACT", FULL: "FULL", "xgboost": "XGB", "ebm": "EBM"}
    for row in timing:
        numbers[f"T{list(DATA).index(row['data']) + 1}_{models[row['model']]}"] = seconds(row)
    full = [row for row in timing if row["model"] == FULL]
    largest = max((row for row in full if "friedman" in row["data"]), key=lambda r: int(r["rows"]))
    numbers["MEM_ROWS"], numbers["MEM_GB"] = f"{int(largest['rows']):,}", largest["peak_gb"]
    # The table of the README leaves out the second group
    in_table = {dataset["name"]: int(dataset["rows"]) for dataset in regression + binary}
    minutes = [
        float(row["cpu_seconds"]) / 60
        for row in rows
        if row["model"] == FULL and 1000 <= in_table.get(row["dataset"], 0) <= 10_000
    ]
    numbers["FULL_MEDIAN_MINUTES"] = f"{np.median(minutes):.0f}"
    numbers["FULL_P90_MINUTES"] = math.floor(np.percentile(minutes, 90))
    numbers["FULL_MAX_MINUTES"] = f"{max(minutes):.0f}"
    total = Counter()
    for row in rows:
        if row["dataset"] in in_table:
            total[row["model"]] += float(row["cpu_seconds"])
    numbers["FULL_TIMES_XGB"] = f"{total[FULL] / total['xgboost']:.0f}"
    numbers["CPU_HOURS"] = f"{sum(float(row['cpu_seconds']) for row in rows) / 3600:.0f}"
    for name, value in numbers.items():
        print(name, "=", value)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--readme", action="store_true")
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    results = HERE / "results"
    datasets, rows = read_rows(HERE / "datasets.csv"), read_rows(results / "scores.csv")
    timing, max_rules = read_rows(results / "timing.csv"), read_rows(results / "max_rules.csv")
    found = problems(rows, [dataset["name"] for dataset in datasets])
    found += mixed_versions(rows + timing + max_rules)
    if found:
        sys.exit("\n".join([f"{len(found)} problems in results/:", *found[:20]]))
    if arguments.check:
        print(f"{len(rows)} lines, each with a score or a reason.")
        return
    scores = median_scores(rows)
    cpu = json.loads((results / "environment.json").read_text())["cpu"]
    if arguments.readme:
        print_readme_numbers(datasets, rows, scores, timing, cpu)
        return
    print_counts(datasets, scores)
    print_failures(rows)
    print_datasets(datasets, scores)
    print_speed(timing, cpu)
    print_max_rules(max_rules)


if __name__ == "__main__":
    main()
