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


def test_parameters_can_be_numpy_numbers():
    """A search over np.arange(...) or a table of results gives such numbers."""
    plain = {"compact": True, "max_rules": 5, "threshold": 0.25, "random_state": 3, "n_threads": 1}
    typed = {
        "compact": np.True_,
        "max_rules": np.int64(5),
        "threshold": np.float32(0.25),
        "random_state": np.int64(3),
        "n_threads": np.int64(1),
    }
    models = [RampBoostClassifier(**parameters).fit(X, Y > 0) for parameters in (plain, typed)]
    assert models[0].export_rules()["rules"] == models[1].export_rules()["rules"]
    assert models[1].threshold_ == pytest.approx(0.25, rel=1e-6)
    assert models[1]._model.seed == 3


def test_set_params_changes_nothing_before_the_next_fit():
    model = RampBoostClassifier(max_rules=5).fit(X, Y > 0)
    predictions, text = model.predict(X), model.rules_text()
    model.set_params(compact=True, threshold=0.01)
    np.testing.assert_array_equal(model.predict(X), predictions)
    assert model.rules_text() == text
    with pytest.raises(ValueError, match="needs a compact model"):
        model.explain_text(X[:1])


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


def test_fitted_model_does_not_keep_the_predictions_made_for_cross_validation():
    """They would make the saved file grow with the number of rows."""
    model = RampBoostRegressor(max_rules=5).fit(X, np.exp(Y))
    parts = [model._model, model._model.log_model_]
    assert all(part is not None and part.oof_ is None and part.coof_ is None for part in parts)
