"""Score of the compact mode by max_rules, on five small datasets: results/max_rules.csv."""

import statistics

from models import model_version
from run import HERE, write_rows
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    load_wine,
    make_classification,
    make_friedman1,
)
from sklearn.metrics import f1_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from rampboost import RampBoostClassifier, RampBoostRegressor


def load_data():
    wine_X, wine_y = load_wine(return_X_y=True)
    return {
        "breast cancer": load_breast_cancer(return_X_y=True),
        "wine, class_1 or not": (wine_X, wine_y == 1),
        "simulated classes, 800 rows": make_classification(
            800, 10, n_informative=5, flip_y=0.05, random_state=0
        ),
        "diabetes": load_diabetes(return_X_y=True),
        "simulated regression, 500 rows": make_friedman1(500, noise=1.0, random_state=0),
    }


def mean_score(X, y, max_rules):
    """Mean over 5 splits, 75% of the rows for training: macro F1, or RMSE in regression."""
    binary = len(set(y)) == 2
    model = RampBoostClassifier if binary else RampBoostRegressor
    scores = []
    for seed in range(5):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, random_state=seed, stratify=y if binary else None
        )
        fitted = model(compact=True, max_rules=max_rules).fit(X_train, y_train)
        prediction = fitted.predict(X_test)
        if binary:
            scores.append(f1_score(y_test, prediction, average="macro"))
        else:
            scores.append(root_mean_squared_error(y_test, prediction))
    return {"score": f"{statistics.mean(scores):.4f}", "metric": "macro F1" if binary else "RMSE"}


def main():
    compact = {"model": "rampboost-compact", "version": model_version("rampboost-compact")}
    rows = []
    for data, (X, y) in load_data().items():
        for max_rules in (3, 6, 10, 30):
            row = {"data": data, "max_rules": max_rules} | mean_score(X, y, max_rules) | compact
            rows.append(row)
            print(*rows[-1].values(), flush=True)
    write_rows(HERE / "results" / "max_rules.csv", list(rows[0]), rows)


if __name__ == "__main__":
    main()
