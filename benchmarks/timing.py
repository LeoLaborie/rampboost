"""Measure training time and memory by size of the data, one fit at a time.

    python benchmarks/timing.py [name of the data ...]

Run it on a quiet machine. Each fit has a fresh process and one thread. A fit under one minute is
run three times, and the median is kept. Lines already in results/timing.csv are not run again.
"""

import argparse
import multiprocessing
import os
import resource
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import pandas as pd
from models import fit_ebm, fit_rampboost, model_version
from run import GB, HERE, ONE_THREAD, read_rows, write_rows
from sklearn.datasets import make_classification, make_friedman1
from sklearn.model_selection import train_test_split

COLUMNS = "data rows columns model version seconds peak_gb runs".split()


def regression(rows, columns):
    # Drawn with 10,000 more rows, then cut: the first rows do not depend on the size asked for.
    X, y = make_friedman1(rows + 10_000, n_features=columns, noise=1.0, random_state=0)
    return X[:rows], y[:rows], "regression"


def classification(rows, columns):
    X, y = make_classification(
        rows + 10_000,
        n_features=columns,
        n_informative=5,
        n_redundant=2,
        flip_y=0.1,
        random_state=0,
    )
    return X[:rows], y[:rows], "binary"


def spambase():
    table = pd.read_csv(HERE / "data" / "spambase.tsv.gz", sep="\t")
    X, y = table.drop(columns="target").to_numpy(float), table["target"].to_numpy()
    X_train, _, y_train, _ = train_test_split(X, y, random_state=0)
    return X_train, y_train, "binary"


def fit_xgboost(X, y, task):
    """One fit with default settings, not the 50 trials of the benchmark."""
    from xgboost import XGBClassifier, XGBRegressor

    return (XGBRegressor if task == "regression" else XGBClassifier)(n_jobs=1).fit(X, y)


DATA = {
    "friedman-1000x10": partial(regression, 1_000, 10),
    "spambase-3450x57": spambase,
    "friedman-8000x10": partial(regression, 8_000, 10),
    "friedman-8000x50": partial(regression, 8_000, 50),
    "classification-50000x20": partial(classification, 50_000, 20),
    "friedman-10000x20": partial(regression, 10_000, 20),
    "friedman-50000x20": partial(regression, 50_000, 20),
}
MEMORY_ONLY = ("friedman-10000x20", "friedman-50000x20")  # full mode, to see the memory grow
FITS = {
    "rampboost-compact": partial(fit_rampboost, compact=True),
    "rampboost": fit_rampboost,
    "xgboost": fit_xgboost,
    "ebm": fit_ebm,
}


def one_fit(data, model):
    """Runs in its own process: seconds, peak memory in GB, shape of the data."""
    X, y, task = DATA[data]()
    FITS[model](X[:100], y[:100], task)  # imports the package, which is not training time
    start = time.perf_counter()
    FITS[model](X, y, task)
    seconds = time.perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GB
    return seconds, peak, X.shape


def measure(data, model):
    # "spawn" starts a new Python, so the memory of one fit does not count in the next one.
    new_process = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=new_process, max_tasks_per_child=1) as pool:
        runs = [pool.submit(one_fit, data, model).result()]
        if runs[0][0] < 60:
            runs += [pool.submit(one_fit, data, model).result() for _ in range(2)]
    seconds, peaks, shapes = zip(*runs, strict=True)
    return {
        "data": data,
        "rows": shapes[0][0],
        "columns": shapes[0][1],
        "model": model,
        "version": model_version(model),
        "seconds": f"{statistics.median(seconds):.2f}",
        "peak_gb": f"{max(peaks):.2f}",
        "runs": len(runs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", nargs="*", help="default: " + ", ".join(DATA))
    names = parser.parse_args().data or list(DATA)
    os.environ.update(ONE_THREAD)
    path = HERE / "results" / "timing.csv"
    rows = read_rows(path)
    if any(row["version"] != model_version(row["model"]) for row in rows):
        sys.exit(f"{path} has lines by another version. Delete them first.")
    done = {(row["data"], row["model"]) for row in rows}
    for data in names:
        for model in ["rampboost"] if data in MEMORY_ONLY else FITS:
            if (data, model) not in done:
                rows.append(measure(data, model))
                write_rows(path, COLUMNS, rows)
                print(data, model, rows[-1]["seconds"], "s", rows[-1]["peak_gb"], "GB", flush=True)


if __name__ == "__main__":
    main()
