"""What users read when something is wrong with their data or their parameters.

The full texts are compared: a message gives the fact, then what to do about it.
"""

import datetime

import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy import sparse

import rampboost
from rampboost import RampBoostClassifier, RampBoostRegressor, _estimators

GUIDE = "https://github.com/LeoLaborie/rampboost/blob/main/docs/guide.md"

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 3))
Y = X[:, 0] + 0.1 * rng.normal(size=100)
LABELS = (X[:, 0] > 0).astype(int)
TABLE = pd.DataFrame(X, columns=["a", "b", "c"])


def message(function, *args, error=ValueError, **kwargs):
    with pytest.raises(error) as caught:
        function(*args, **kwargs)
    return str(caught.value)


@pytest.fixture(scope="module")
def regressor():
    return RampBoostRegressor(compact=True, max_rules=2).fit(TABLE, Y)


# ---- target ----------------------------------------------------------------------------------


def test_three_classes():
    assert message(RampBoostClassifier().fit, X, np.arange(100) % 3) == (
        "Only binary classification is supported, and y has 3 classes. Train one model per class "
        "with sklearn.multiclass.OneVsRestClassifier(RampBoostClassifier(compact=True)). "
        f"Recipe: {GUIDE}#more-than-two-classes"
    )


def test_one_class():
    assert message(RampBoostClassifier().fit, X, ["x"] * 100) == (
        "y contains only one class ('x'). RampBoostClassifier needs two."
    )


def test_continuous_target_in_a_classifier():
    assert "Unknown label type: continuous" in message(RampBoostClassifier().fit, X, Y)


def test_missing_target():
    assert "contains NaN" in message(RampBoostRegressor().fit, X, np.where(Y > 1, np.nan, Y))


def test_target_of_another_length():
    assert "inconsistent numbers of samples: [100, 99]" in message(
        RampBoostRegressor().fit, X, Y[:99]
    )


DATES = np.append(np.arange(99).astype("M8[D]"), np.datetime64("NaT", "D"))


@pytest.mark.parametrize(
    "y",
    [DATES, DATES - DATES[0], list(DATES), pd.Series(DATES), pl.Series(DATES)],
    ids=["array", "durations", "list", "pandas", "polars"],
)
def test_target_of_dates(y):
    """numpy would turn a missing date into -9.2e18."""
    assert message(RampBoostRegressor().fit, X, y) == (
        "y holds dates or durations. Turn them into numbers first, for example the number of days "
        "since a start date."
    )


# ---- columns ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "column",
    [
        pd.Series(["north", "south"] * 50),
        pd.Series(["north", "south"] * 50, dtype="category"),
        pd.Series([1, 2] * 50, dtype="category"),
        pd.Series([pd.Timestamp("2020-01-01")] * 100),
        pd.Series([1.0, None] * 50, dtype=object),
    ],
    ids=["text", "category", "category of numbers", "date", "numbers stored as objects"],
)
def test_column_that_is_not_numeric(column):
    assert message(RampBoostRegressor().fit, TABLE.assign(site=column), Y) == (
        "These columns are not numeric: site. If they hold numbers, convert them with "
        "pandas.to_numeric. If they hold dates, turn them into numbers, such as days since a "
        "start date. Otherwise encode them, for example with sklearn.preprocessing.OneHotEncoder. "
        f"Recipe: {GUIDE}#text-and-category-columns"
    )


@pytest.mark.parametrize(
    "column",
    [
        pl.Series(["10", "2"] * 50),
        pl.Series(["10", "2"] * 50, dtype=pl.Categorical),
        pl.Series(["2020-01-01", None] * 50).str.to_date(),
        pl.Series([datetime.timedelta(1), None] * 50),
    ],
    ids=["text", "category", "date", "duration"],
)
def test_polars_column_that_is_not_numeric(column):
    table = pl.DataFrame(TABLE.to_dict("list")).with_columns(site=column)
    assert message(RampBoostRegressor().fit, table, Y) == (
        "These columns are not numeric: site. If they hold numbers, convert them with "
        "polars.DataFrame.cast. If they hold dates, turn them into numbers, such as days since a "
        "start date. Otherwise encode them, for example with sklearn.preprocessing.OneHotEncoder. "
        f"Recipe: {GUIDE}#text-and-category-columns"
    )


def test_numbers_of_a_polars_data_frame():
    """The missing value of an integer or boolean column is read as NaN."""
    table = pl.DataFrame(
        {"whole": [1, 2, None, 4] * 25, "yes": [True, None] * 50, "empty": [None] * 100}
    )
    same = pd.DataFrame(
        {"whole": [1, 2, np.nan, 4] * 25, "yes": [1, np.nan] * 50, "empty": [np.nan] * 100}
    )
    models = [RampBoostRegressor(compact=True, max_rules=2).fit(X, Y) for X in (table, same)]
    np.testing.assert_array_equal(models[0].predict(table), models[1].predict(same))
    assert models[0].feature_names_in_.tolist() == ["whole", "yes", "empty"]


@pytest.mark.parametrize("unit", ["M8[D]", "m8[D]"], ids=["dates", "durations"])
def test_array_of_dates(unit):
    """numpy would turn a missing date into -9.2e18."""
    dates = np.arange(100).astype(unit)[:, None]
    dates[3] = "NaT"
    assert message(RampBoostRegressor().fit, dates, Y) == (
        "X holds dates or durations. Turn them into numbers first, for example the number of days "
        "since a start date."
    )


def test_only_five_column_names_are_listed():
    table = pd.DataFrame({f"c{i}": ["a"] * 100 for i in range(7)})
    assert message(RampBoostRegressor().fit, table, Y).startswith(
        "These columns are not numeric: c0, c1, c2, c3, c4 and 2 more. If they hold"
    )


def test_text_column_in_predict(regressor):
    assert message(regressor.predict, TABLE.assign(b="north")).startswith(
        "These columns are not numeric: b. If they hold"
    )


def test_array_of_text():
    text = np.array([["north"], ["south"]] * 50)
    assert "could not convert string to float" in message(RampBoostRegressor().fit, text, Y)


def test_numbers_in_an_array_of_text_are_converted():
    model = RampBoostRegressor(compact=True, max_rules=2)
    expected = model.fit(X, Y).predict(X)
    np.testing.assert_array_equal(model.fit(X.astype(str), Y).predict(X), expected)


def test_infinite_value_in_fit():
    assert "contains infinity" in message(RampBoostRegressor().fit, np.where(X > 2, np.inf, X), Y)


def test_infinite_value_in_predict(regressor):
    assert "contains infinity" in message(regressor.predict, TABLE.replace(X[0, 0], np.inf))


def test_columns_in_another_order(regressor):
    assert "must be in the same order" in message(regressor.predict, TABLE[["b", "a", "c"]])


def test_column_absent_in_predict(regressor):
    assert "seen at fit time, yet now missing:\n- c" in message(
        regressor.predict, TABLE[["a", "b"]]
    )


def test_sparse_matrix():
    text = message(RampBoostRegressor().fit, sparse.csr_array(X), Y, error=TypeError)
    assert "Sparse data was passed" in text


def test_one_dimensional_table():
    assert "Expected 2D array, got 1D array instead" in message(
        RampBoostRegressor().fit, X[:, 0], Y
    )


def test_four_rows():
    assert message(RampBoostRegressor().fit, X[:4], Y[:4]) == (
        "n_samples=4 is too small: at least 5 rows are needed, because the model size is chosen "
        "by 5-fold cross-validation."
    )


def test_five_rows_are_enough():
    assert np.isfinite(RampBoostRegressor(compact=True).fit(X[:5], Y[:5]).predict(X)).all()


# ---- parameters ------------------------------------------------------------------------------


WRONG_PARAMETERS = [
    (
        RampBoostRegressor(compact=True, max_rules=50),
        "max_rules must be None or an integer from 1 to 30 when compact=True, got 50.",
    ),
    (
        RampBoostRegressor(max_rules=0),
        "max_rules must be None or an integer from 1 to 200, got 0.",
    ),
    (
        RampBoostRegressor(max_rules=6.0),
        "max_rules must be None or an integer from 1 to 200, got 6.0.",
    ),
    (
        RampBoostRegressor(max_rules=True),
        "max_rules must be None or an integer from 1 to 200, got True.",
    ),
    (
        RampBoostClassifier(max_rules=150),
        "max_rules must be None or an integer from 1 to 100, got 150.",
    ),
    (RampBoostClassifier(compact="yes"), "compact must be True or False, got 'yes'."),
    (
        RampBoostClassifier(threshold=2),
        "threshold must be a number between 0 and 1, or 'f1_macro', got 2.",
    ),
    (
        RampBoostClassifier(threshold=0),
        "threshold must be a number between 0 and 1, or 'f1_macro', got 0.",
    ),
    (
        RampBoostClassifier(threshold="f1"),
        "threshold must be a number between 0 and 1, or 'f1_macro', got 'f1'.",
    ),
    (
        RampBoostClassifier(threshold=None),
        "threshold must be a number between 0 and 1, or 'f1_macro', got None.",
    ),
]


@pytest.mark.parametrize(
    ("model", "expected"), WRONG_PARAMETERS, ids=[str(model) for model, _ in WRONG_PARAMETERS]
)
def test_wrong_parameter(model, expected):
    assert message(model.fit, X, LABELS) == expected


def test_negative_seed():
    assert "Seed must be" in message(RampBoostRegressor(random_state=-1).fit, X, Y)


@pytest.mark.parametrize("n_threads", [0, -1, "z", 1.5])
@pytest.mark.parametrize("method", ["fit", "predict", "decision_function", "predict_proba"])
def test_wrong_n_threads(method, n_threads):
    """set_params can change it after fit, so every method that computes checks it."""
    model = RampBoostClassifier(compact=True, max_rules=1)
    if method != "fit":
        model.fit(X, LABELS)
    model.set_params(n_threads=n_threads)
    args = (X, LABELS) if method == "fit" else (X,)
    assert message(getattr(model, method), *args) == (
        f"n_threads must be None or a positive integer, got {n_threads!r}."
    )


@pytest.mark.parametrize(
    "extra",
    [{"sample_weight": np.ones(100)}, {"check_input": False}],
    ids=lambda kw: next(iter(kw)),
)
def test_unknown_fit_argument(extra):
    assert "unexpected keyword argument" in message(
        RampBoostRegressor().fit, X, Y, error=TypeError, **extra
    )


def test_groups_must_be_named():
    """The estimators of scikit-learn take sample_weight in that place."""
    assert "positional argument" in message(
        RampBoostRegressor().fit, X, Y, np.ones(100), error=TypeError
    )


# ---- groups ----------------------------------------------------------------------------------

GROUPS = np.arange(100) % 7
GROUP_NAMES = pd.Series(GROUPS.astype(str))
IN_GROUP_3 = GROUPS == 3


@pytest.mark.parametrize(
    "groups",
    [
        [
            np.nan if missing else name
            for name, missing in zip(GROUP_NAMES, IN_GROUP_3, strict=True)
        ],
        [None if missing else name for name, missing in zip(GROUP_NAMES, IN_GROUP_3, strict=True)],
        [pd.NA if missing else name for name, missing in zip(GROUP_NAMES, IN_GROUP_3, strict=True)],
        np.where(IN_GROUP_3, np.nan, GROUPS),
        GROUP_NAMES.astype(object).where(~IN_GROUP_3, None),
        GROUP_NAMES.astype("string").where(~IN_GROUP_3),
        GROUP_NAMES.astype("category").where(~IN_GROUP_3),
        pd.Series(GROUPS, dtype="Int64").where(~IN_GROUP_3),
        pd.Series(pd.date_range("2020", periods=7).to_numpy()[GROUPS]).where(~IN_GROUP_3),
        np.where(
            IN_GROUP_3,
            np.datetime64("NaT", "D"),
            np.datetime64("2020-01-01") + GROUPS.astype("m8[D]"),
        ),
    ],
    ids=[
        "list with nan",
        "list with None",
        "list with pandas.NA",
        "float array",
        "object series",
        "string series",
        "category series",
        "Int64 series",
        "date series",
        "date array",
    ],
)
def test_missing_group(groups):
    assert message(RampBoostRegressor().fit, X, Y, groups=groups) == (
        "groups contains NaN. Give every row a group."
    )


@pytest.mark.parametrize(
    ("groups", "shape"),
    [
        ("patient", "()"),
        (np.column_stack([GROUPS, GROUPS]), "(100, 2)"),
        ([(group, group) for group in GROUPS], "(100, 2)"),
    ],
    ids=["column name", "two columns", "list of pairs"],
)
def test_groups_with_a_wrong_shape(groups, shape):
    assert message(RampBoostRegressor().fit, X, Y, groups=groups) == (
        f"groups must be one-dimensional, with one value per row, got shape {shape}."
    )


def test_groups_of_mixed_types():
    groups = np.array([1 if group == 3 else str(group) for group in GROUPS], dtype=object)
    assert message(RampBoostRegressor().fit, X, Y, groups=groups) == (
        "groups mixes values that cannot be sorted together, such as numbers and text."
    )


def test_groups_of_another_length():
    assert "inconsistent numbers of samples: [100, 9]" in message(
        RampBoostRegressor().fit, X, Y, groups=np.arange(9)
    )


def test_a_single_group():
    assert message(RampBoostRegressor().fit, X, Y, groups=np.zeros(100)) == (
        "groups has a single value. At least 2 different groups are needed: one part of the "
        "groups trains the model, the other checks it."
    )


def test_class_in_a_single_group():
    half = np.repeat([0, 1], 50)
    assert message(RampBoostClassifier().fit, X, half, groups=half) == (
        "groups cannot be used: each class needs rows in at least two groups."
    )


# ---- explain_text ----------------------------------------------------------------------------


def test_explain_a_full_model():
    model = RampBoostRegressor(max_rules=1).fit(X, Y)
    assert message(model.explain_text, X[:1]) == (
        "explain_text() needs a compact model. A full model can add linear formulas and "
        "prototype rules, which do not fit in a short list. Fit again with compact=True."
    )


def test_explain_two_rows(regressor):
    assert message(regressor.explain_text, TABLE[:2]) == (
        "explain_text() explains one row at a time, got 2. Pass a single row, for example "
        "X.iloc[[0]] or X[:1]."
    )


@pytest.mark.parametrize("row", [TABLE.iloc[0], X[0]], ids=["series", "array"])
def test_explain_a_row_that_is_not_a_table(regressor, row):
    assert message(regressor.explain_text, row) == (
        "explain_text() reads one row given as a table: X.iloc[[0]] for a data frame, X[:1] for "
        "an array."
    )


# ---- warnings --------------------------------------------------------------------------------


@pytest.mark.parametrize(("n_rows", "text"), [(1, "1 row"), (3, "3 rows")])
def test_warning_for_a_rare_class(n_rows, text):
    with pytest.warns(UserWarning) as caught:
        RampBoostClassifier(compact=True, max_rules=1).fit(X, np.arange(100) < n_rows)
    assert [str(warning.message) for warning in caught] == [
        f"Class True has only {text}. The internal 5-fold cross-validation cannot judge the "
        "model well."
    ]


ALTERNATING = np.tile([-1.0, 1.0], 50)  # mean 0, standard deviation 1


@pytest.mark.parametrize(
    ("y", "problem"),
    [
        (ALTERNATING * 1e-7, "a standard deviation of 1e-07"),
        (ALTERNATING * 1e10, "a standard deviation of 1e+10"),
        (ALTERNATING + 1e9, "a mean of 1e+09 for a standard deviation of 1"),
    ],
    ids=["tiny", "huge", "far from zero"],
)
def test_warning_for_an_unusual_scale(y, problem):
    with pytest.warns(UserWarning) as caught:
        RampBoostRegressor(compact=True, max_rules=1).fit(X, y)
    assert [str(warning.message) for warning in caught] == [
        f"y has {problem}. The model may be poor. Rescale y, for example with "
        "sklearn.compose.TransformedTargetRegressor and StandardScaler."
    ]


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("y", [ALTERNATING * 1e-3, ALTERNATING * 1e7, ALTERNATING + 1e4])
def test_no_warning_for_a_scale_that_the_model_can_handle(y):
    RampBoostRegressor(compact=True, max_rules=1).fit(X, y)


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("n_wrong", [1, 5])
def test_warning_for_a_few_extreme_targets(n_wrong, compact):
    """Kilograms, with a few values typed in grams."""
    y = 10 + ALTERNATING
    y[:n_wrong] = [11000, 9000, 9000, 9000, 9000][:n_wrong]
    with pytest.warns(UserWarning) as caught:
        RampBoostRegressor(compact=compact, max_rules=1).fit(X, y)
    assert str(caught[0].message) == (
        "A few values of y, such as 11000, make up more than 90% of its variance. They can decide "
        "the model alone. Check them. If they are right and y is positive, try fitting its "
        "logarithm, for example with sklearn.compose.TransformedTargetRegressor."
    )


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "y",
    [np.exp(Y), np.where(np.arange(100) < 5, 10.0, Y), np.arange(1000) < 30],
    ids=["skewed", "far values", "rare events"],
)
def test_no_warning_for_large_values_that_leave_a_share_to_the_others(y):
    RampBoostRegressor(compact=True, max_rules=1).fit(np.resize(X, (len(y), 3)), y)


@pytest.mark.filterwarnings("error")
def test_no_warning_for_a_class_of_five_rows():
    RampBoostClassifier(compact=True, max_rules=1).fit(X, np.arange(100) < 5)


def test_warning_for_a_model_saved_by_another_version(regressor, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(_estimators, "__version__", "0.0.9")
        state = regressor.__getstate__()
    with pytest.warns(UserWarning) as caught:
        RampBoostRegressor().__setstate__(state)
    assert [str(warning.message) for warning in caught] == [
        "This model was saved with rampboost 0.0.9 and is loaded with "
        f"{rampboost.__version__}. Its predictions may be wrong. Fit it again, or install the "
        "version that saved it."
    ]
