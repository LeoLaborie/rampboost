"""Boosted fuzzy IF-THEN rules for tabular regression and binary classification."""

from ._estimators import RampBoostClassifier, RampBoostRegressor, __version__

__all__ = ["RampBoostClassifier", "RampBoostRegressor", "__version__"]
