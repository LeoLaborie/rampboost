"""Folds of the PMLB benchmark: the preparation described by Billa et al. (arXiv 2601.00428)."""

import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import RobustScaler

SEED, N_FOLDS = 2025, 4


def clean(table):
    """Drop columns with more than 30 % missing values, then rows with a missing value."""
    table = table.loc[:, table.isna().mean() <= 0.3]
    return table.dropna()


def is_category(column):
    """Whole numbers with at most 10 different values count as categories."""
    values = column.unique()
    return len(values) <= 10 and all(float(v).is_integer() for v in values)


def folds(table, task):
    """Yield X_train, y_train, X_test, y_test for each fold. The target column is "target".

    Categories become 0/1 columns, without the first level. The other columns, and the target
    in regression, are centered on the median and divided by the interquartile range of the
    training rows. Column order: scaled columns, then 0/1 columns in the order of the table.
    """
    table = clean(table)
    y = table["target"].to_numpy()
    X = table.drop(columns="target")
    categories = [name for name in X if is_category(X[name])]
    n_scaled = X.shape[1] - len(categories)
    X = pd.get_dummies(X, columns=categories, drop_first=True).to_numpy(float)  # 0/1 columns last
    splitter = KFold if task == "regression" else StratifiedKFold
    for train, test in splitter(N_FOLDS, shuffle=True, random_state=SEED).split(X, y):
        Xs, ys = X.copy(), y
        if n_scaled:
            scaler = RobustScaler().fit(X[train, :n_scaled])
            Xs[:, :n_scaled] = scaler.transform(X[:, :n_scaled])
        if task == "regression":
            ys = RobustScaler().fit(y[train][:, None]).transform(y[:, None])[:, 0]
        yield Xs[train], ys[train], Xs[test], ys[test]
