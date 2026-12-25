"""The models of the benchmark and their settings. Run as a script, it fits one model on one fold.

    python benchmarks/models.py <dataset> <fold> <model>

Each fit_ function takes the training rows and the task, "regression" or "binary". It returns a
fitted model with predict in regression and predict_proba in classification. Classes are 0 and 1.
The model packages are imported inside the functions, because Kumo Tabular has its own environment.
"""

import csv
import hashlib
import json
import platform
import sys
from functools import partial
from importlib.metadata import distributions
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
from folds import folds
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import f1_score, r2_score, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
SEED = 2025  # the seed of the folds, used wherever a competitor needs one


def fit_rampboost(X, y, task, compact=False):
    from rampboost import RampBoostClassifier, RampBoostRegressor

    model = RampBoostRegressor if task == "regression" else RampBoostClassifier
    return model(compact=compact).fit(X, y)


def fit_linear(X, y, task):
    if task == "regression":
        # 17 penalties, wide enough for 40 to 17,000 rows. RidgeCV leaves out one row at a time.
        model = RidgeCV(alphas=np.logspace(-3, 5, 17))
    else:
        model = LogisticRegressionCV(
            Cs=10,  # the default grid: 10 penalties from 1e-4 to 1e4
            l1_ratios=(0,),  # ridge penalty, as in regression
            cv=StratifiedKFold(5, shuffle=True, random_state=SEED),  # some tables are sorted
            scoring="neg_log_loss",  # accuracy would tie many penalties on small tables
            max_iter=10_000,  # the default, 100, stops too early on wide tables
            use_legacy_attributes=False,  # no effect on the model, avoids a warning
        )
    return make_pipeline(StandardScaler(), model).fit(X, y)


def fit_xgboost(X, y, task):
    from xgboost import XGBClassifier, XGBRegressor

    def space(trial):
        return shared_space(trial) | {
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 5),
        }

    model = XGBRegressor if task == "regression" else XGBClassifier
    return tune(partial(model, n_jobs=1, random_state=SEED), space, X, y, task)


def fit_lightgbm(X, y, task):
    from lightgbm import LGBMClassifier, LGBMRegressor

    def space(trial):
        return shared_space(trial) | {
            "num_leaves": trial.suggest_int("num_leaves", 2, 32),
            "min_child_samples": trial.suggest_int("min_child_samples", 2, 20),
        }

    model = LGBMRegressor if task == "regression" else LGBMClassifier
    # subsample_freq=1: without it, LightGBM ignores subsample.
    fixed = {"n_jobs": 1, "random_state": SEED, "subsample_freq": 1, "verbose": -1}
    return tune(partial(model, **fixed), space, X, y, task)


def shared_space(trial):
    """Settings that XGBoost and LightGBM have in common, with the same names and ranges.

    The ranges are our choice, not those of a paper. They were fixed before any score of this
    version, and they are the same for every dataset.
    """
    return {
        "n_estimators": trial.suggest_int("n_estimators", 25, 800),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_categorical("reg_lambda", [0.0, 1.0, 10.0]),
    }


def tune(make_model, space, X, y, task):
    """Keep the best of 50 Optuna trials on one 67/33 split, then fit it on all training rows."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.ERROR)
    X_fit, X_check, y_fit, y_check = train_test_split(
        X, y, test_size=0.33, random_state=SEED, stratify=None if task == "regression" else y
    )

    def objective(trial):
        model = make_model(**space(trial)).fit(X_fit, y_fit)
        scores = evaluate(model, X_check, y_check, task)
        return scores["r2"] if task == "regression" else scores["f1_macro"]

    sampler = optuna.samplers.TPESampler(seed=SEED)  # Optuna's default search method
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=50)
    return make_model(**study.best_params).fit(X, y)


def fit_ebm(X, y, task):
    from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor

    regression = task == "regression"
    model = ExplainableBoostingRegressor if regression else ExplainableBoostingClassifier
    return model(n_jobs=1).fit(X, y)  # one thread, like every model; the rest is the default


class KumoModel:
    """Kumo Tabular with the two methods that evaluate() needs.

    It has no training: it reads the training rows together with the rows to predict. Its own fit
    and predict give the same output, but keep the 8 estimators in memory at once. A direct call
    takes them one by one, and needs less than half the memory on large tables.
    """

    def __init__(self, X, y, task):
        import torch
        from sdm.models import KumoTabular

        torch.set_num_threads(1)
        # The smallest of three sizes, to keep the CPU time low. The default is "large".
        self.model = KumoTabular(size="small", device="cpu")
        self.X = torch.as_tensor(X, dtype=torch.float32)
        y_type = torch.float32 if task == "regression" else torch.int64
        self.y = torch.as_tensor(y, dtype=y_type).reshape(-1, 1)

    def predict_proba(self, X):
        import torch

        output = self.model(
            self.X,
            self.y,
            torch.as_tensor(X, dtype=torch.float32),
            num_estimators=8,  # the number used in its paper for this size
            generator=torch.Generator().manual_seed(SEED),
        )
        return output.numerical.numpy()

    def predict(self, X):
        # In regression, the output is 999 quantiles. Their mean suits a squared error, as in R².
        return self.predict_proba(X).mean(axis=1, dtype=float)


# Name in scores.csv: fit function, package whose version is recorded.
MODELS = {
    "linear": (fit_linear, "scikit-learn"),
    "xgboost": (fit_xgboost, "xgboost-cpu"),
    "lightgbm": (fit_lightgbm, "lightgbm"),
    "ebm": (fit_ebm, "interpret-core"),
    "kumo": (KumoModel, "structured-data-models"),
    "rampboost-compact": (partial(fit_rampboost, compact=True), "rampboost"),
    "rampboost": (fit_rampboost, "rampboost"),
}


def evaluate(model, X, y, task):
    if task == "regression":
        prediction = model.predict(X)
        return {
            "r2": r2_score(y, prediction),
            "rmse": root_mean_squared_error(y, prediction),
        }
    probability = model.predict_proba(X)[:, 1]
    return {
        "f1_macro": f1_score(y, probability > 0.5, average="macro"),
        "auc": roc_auc_score(y, probability),
    }


def load_fold(name, fold):
    """Training and test data of one fold, and the task."""
    with open(HERE / "datasets.csv", newline="") as file:
        task = next(row["task"] for row in csv.DictReader(file) if row["name"] == name)
    table = pd.read_csv(HERE / "data" / f"{name}.tsv.gz", sep="\t")
    X_train, y_train, X_test, y_test = list(folds(table, task))[fold]
    if task == "binary":  # class 1 is the larger label
        label = y_train.max()
        y_train, y_test = (y_train == label).astype(int), (y_test == label).astype(int)
    return X_train, y_train, X_test, y_test, task


def installed():
    """The Python version and the version of every package, for environment.json.

    That of rampboost ends with a checksum of its code, which can change under one number.
    """
    packages = {package.name: package.version for package in distributions()}
    if "rampboost" in packages:
        folder = Path(find_spec("rampboost").origin).parent
        code = b"".join(path.read_bytes() for path in sorted(folder.rglob("*.py")))
        packages["rampboost"] += f"+{hashlib.sha256(code).hexdigest()[:8]}"
    return {"python": platform.python_version(), "packages": dict(sorted(packages.items()))}


def model_version(name):
    """The version of the package that a model of MODELS comes from."""
    return installed()["packages"][MODELS[name][1]]


def report(**values):
    """One line on the standard output, which run.py reads."""
    print("result", json.dumps(values), flush=True)


def main():
    name, fold, model_name = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    fit, _ = MODELS[model_name]
    try:
        report(version=model_version(model_name))
        X_train, y_train, X_test, y_test, task = load_fold(name, fold)
        scores = evaluate(fit(X_train, y_train, task), X_test, y_test, task)
        report(**{key: round(float(value), 6) for key, value in scores.items()})
    except Exception as error:
        report(reason=" ".join(f"{type(error).__name__}: {error}".split())[:300])
        raise


if __name__ == "__main__":
    main()
