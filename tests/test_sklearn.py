"""The estimators work with the tools of scikit-learn."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.compose import make_column_transformer
from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.estimator_checks import parametrize_with_checks

from rampboost import RampBoostClassifier, RampBoostRegressor

rng = np.random.default_rng(0)
X = rng.normal(size=(150, 3))
Y = X[:, 0] + X[:, 1] * X[:, 2] + 0.1 * rng.normal(size=150)


# Only with the default threshold: check_classifiers_train wants predict to return the most
# probable class, which another threshold does not do. scikit-learn's own FixedThresholdClassifier
# fails that check too.
@parametrize_with_checks(
    [
        RampBoostClassifier(compact=True),
        RampBoostRegressor(compact=True),
        RampBoostClassifier(),
        RampBoostRegressor(),
    ]
)
def test_scikit_learn_check(estimator, check):
    check(estimator)


@pytest.mark.parametrize(
    "model",
    [
        RampBoostRegressor(compact=True, max_rules=7, random_state=3, n_threads=2, verbose=1),
        RampBoostClassifier(
            compact=True, max_rules=7, threshold=0.3, random_state=3, n_threads=2, verbose=1
        ),
    ],
    ids=["regressor", "classifier"],
)
def test_clone_keeps_every_parameter(model):
    assert clone(model).get_params() == model.get_params()


def test_pipeline_with_an_encoded_text_column():
    site = np.where(rng.random(150) < 0.5, "north", "south")
    table = pd.DataFrame({"age": X[:, 0], "site": site})
    encoder = make_column_transformer(
        (OneHotEncoder(sparse_output=False), ["site"]),
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    model = make_pipeline(encoder, RampBoostRegressor(compact=True, max_rules=2))
    model.fit(table, X[:, 0] + 5 * (site == "north"))
    assert model[-1].feature_names_in_.tolist() == ["site_north", "site_south", "age"]
    assert model.score(table, X[:, 0] + 5 * (site == "north")) > 0.8


def test_grid_search_on_max_rules():
    search = GridSearchCV(RampBoostRegressor(compact=True), {"max_rules": [1, 8]}, cv=3)
    search.fit(X, Y)
    assert search.best_params_ == {"max_rules": 8}


def test_more_than_two_classes_with_one_vs_rest():
    iris = load_iris(as_frame=True)
    model = OneVsRestClassifier(RampBoostClassifier(compact=True, max_rules=5))
    assert model.fit(iris.data, iris.target).score(iris.data, iris.target) > 0.9


@pytest.mark.parametrize(
    "model",
    [
        RampBoostRegressor(max_rules=5, verbose=1),
        RampBoostClassifier(compact=True, max_rules=3, threshold=0.3),
    ],
    ids=["full, verbose", "compact, threshold"],
)
def test_pickle_gives_the_same_model_back(model):
    positive = np.exp(Y)  # the full mode then also has a model of the logarithm
    model.fit(X, positive if isinstance(model, RampBoostRegressor) else positive > 1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        copy = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(copy.predict(X), model.predict(X))
    assert copy.rules_text() == model.rules_text()
