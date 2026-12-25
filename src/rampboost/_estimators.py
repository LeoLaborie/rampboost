"""RampBoostRegressor and RampBoostClassifier: input checks, settings and scikit-learn conventions.

The computation is in ``_core``, which only sees checked float64 arrays.
"""

import dataclasses
import math
import time
import warnings
from contextlib import contextmanager
from importlib.metadata import version
from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils import check_random_state
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import (
    check_consistent_length,
    check_is_fitted,
    validate_data,
)

from ._core._config import CV_FOLDS, SLOPE_GRID, _counted, _Monitor, _Settings
from ._core._model import _RuleBooster
from ._export import row_to_text, rules_to_dict, rules_to_text
from ._threads import blas_threads, check_float32_products

__version__ = version("rampboost")
_GUIDE = "https://github.com/LeoLaborie/rampboost/blob/main/docs/guide.md"


class _BaseRampBoost(BaseEstimator):
    """Code shared by the two estimators."""

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    def __sklearn_is_fitted__(self):
        """What check_is_fitted asks. A fit that stopped early can have set other attributes."""
        return hasattr(self, "n_rules_")

    def __getstate__(self):
        return {**super().__getstate__(), "_rampboost_version": __version__}

    def __setstate__(self, state):
        state = dict(state)
        saved = state.pop("_rampboost_version", "unknown")
        if saved != __version__:
            warnings.warn(
                f"This model was saved with rampboost {saved} and is loaded with {__version__}. "
                "Its predictions may be wrong. Fit it again, or install the version that saved it.",
                UserWarning,
                stacklevel=2,
            )
        super().__setstate__(state)

    def rules_text(self):
        """Return the rules as text, for reading.

        Rules are numbered by decreasing size of their weight, as in :meth:`export_rules`
        and :meth:`explain_text`. Numbers are rounded, so use :meth:`export_rules` to
        compute with the rules.

        If ``X`` was an array, or a data frame without any text column name, the rules call
        its columns x0, x1... by position. ``predict`` can then not check their order.
        ``X.columns = X.columns.astype(str)`` turns numbers into names.

        Returns
        -------
        text : str
            One line for the starting value, then one line per rule. For a model that is
            not compact, the text starts by saying that it is a summary: linear formulas
            are not shown and prototype rules are only counted.
        """
        return rules_to_text(
            self.export_rules(), self._two_values, self._had_missing, self._compact
        )

    def export_rules(self):
        """Return the whole model as a dictionary that ``json.dump`` accepts.

        Numbers are exact: predictions can be computed again from this dictionary alone.
        The format is described in the guide, under "Rules as JSON".

        Returns
        -------
        rules : dict
            The features, the starting value and the rules.

        Notes
        -----
        Every model can contain values from the training data: the ends of a ramp are often
        values of a column, and pickle files keep the minimum and maximum of each column. A
        model that is not compact can also contain the sorted distinct values of a column,
        and the rows used as centers of prototype rules. Do not share a model if the
        training data must stay private.
        """
        check_is_fitted(self)
        return rules_to_dict(
            self._model,
            self._stats,
            self._names(),
            rampboost_version=__version__,
            **self._task_header(),
        )

    def explain_text(self, X):
        """Show what each rule adds to the prediction of one row.

        Parameters
        ----------
        X : array-like of shape (1, n_features)
            One row, for example ``X.iloc[[0]]``.

        Returns
        -------
        text : str
            The starting value, then the rules that change this prediction, largest change
            first. For a classifier the amounts add up to ``decision_function``, not to
            a probability.

        Raises
        ------
        ValueError
            If the model was not fitted with ``compact=True``, or if ``X`` does not have
            exactly one row.
        """
        check_is_fitted(self)
        if not self._compact:
            raise ValueError(
                "explain_text() needs a compact model. A full model can add linear formulas and "
                "prototype rules, which do not fit in a short list. Fit again with compact=True."
            )
        if np.ndim(X) == 1:
            raise ValueError(
                "explain_text() reads one row given as a table: X.iloc[[0]] for a data frame, "
                "X[:1] for an array."
            )
        checked = self._check_new_rows(X)
        if len(checked) != 1:
            raise ValueError(
                f"explain_text() explains one row at a time, got {len(checked)}. Pass a single "
                "row, for example X.iloc[[0]] or X[:1]."
            )
        predicted = _plain_labels(self.predict(X))[0]
        return row_to_text(
            self.export_rules(), checked[0], self._two_values, self._had_missing, predicted
        )

    def _start_fit(self, task):
        """Check the parameters, then forget the previous fit.

        A wrong parameter leaves the fitted model as it was. After that, a fit that stops early,
        on wrong data or on Ctrl-C, leaves no model: the old rules would otherwise answer under
        the new class labels or column names.
        """
        _check_n_threads(self.n_threads)
        settings = self._settings(task)
        vars(self).pop("n_rules_", None)  # the mark of a fitted model
        return settings

    def _settings(self, task):
        """Translate the constructor parameters for the core."""
        if not isinstance(self.compact, bool | np.bool_):
            raise ValueError(f"compact must be True or False, got {self.compact!r}.")
        full = not self.compact
        largest = {"regression": 200, "binary": 100}[task] if full else 30
        max_rules = largest if self.max_rules is None else self.max_rules
        if (
            not isinstance(max_rules, Integral)
            or isinstance(max_rules, bool)
            or not 1 <= max_rules <= largest
        ):
            raise ValueError(
                f"max_rules must be None or an integer from 1 to {largest}"
                f"{'' if full else ' when compact=True'}, got {max_rules!r}."
            )
        max_rules = int(max_rules)
        return _Settings(
            task=task,
            seed=self._seed(),
            # The core first compares lists of up to 100 rules. In regression, it can then
            # extend the best list up to ext_rules, with one more condition allowed per rule.
            max_rules=min(max_rules, 100),
            ext_rules=max_rules,
            stack_rules=max_rules,
            slope_grid=SLOPE_GRID if full else (),
            binary_slopes=full,
            gp_on=full and task == "regression",
            log_target=full and task == "regression",
            merge_rules=full,
        )

    def _seed(self):
        """random_state if it is an integer, otherwise an integer drawn from it."""
        generator = check_random_state(self.random_state)
        if isinstance(self.random_state, Integral):
            return int(self.random_state)
        return int(generator.randint(2**31 - 1))

    def _fit(self, settings, X, y, groups):
        """The part of fit that both estimators share. X and y are already checked.

        Returns the number of rules. The caller stores it last, because it marks a complete fit.
        """
        if len(X) < CV_FOLDS:
            raise ValueError(
                f"n_samples={len(X)} is too small: at least {CV_FOLDS} rows are needed, because "
                f"the model size is chosen by {CV_FOLDS}-fold cross-validation."
            )
        if groups is not None:
            groups = _check_groups(groups, X)

        monitor = _Monitor(_progress_printer() if self.verbose else None)
        core = _RuleBooster(dataclasses.replace(settings, monitor=monitor))
        with _computing(self.n_threads):
            check_float32_products()
            core.fit(X, y, groups)
        for failure in dict.fromkeys(monitor.failures):  # the same one can come back in each fold
            warnings.warn(
                f"A fitting step failed and was skipped ({failure}). The model works but may be "
                "less accurate. Please report this.",
                RuntimeWarning,
                stacklevel=3,
            )
        if core.weights_left_out_:
            warnings.warn(
                "A few extreme values of y dominate the fit. The model may be poor. If y is positive, "
                "try fitting its logarithm, for example with "
                "sklearn.compose.TransformedTargetRegressor.",
                UserWarning,
                stacklevel=3,
            )

        _drop_fit_leftovers(core, settings)
        self._model = core
        self._compact = bool(self.compact)
        self._describe_columns(X)
        exported = rules_to_dict(core, self._stats, self._names())
        n_rules = len(exported["rules"]) + len(exported.get("exp_part", {}).get("rules", ()))
        monitor.step(f"done: {_counted(n_rules, 'rule')}")
        return n_rules

    def _describe_columns(self, X):
        """Keep what the texts and the export need to know about the training columns."""
        self._stats, self._two_values, self._had_missing = [], {}, {}
        for name, column in zip(self._names(), X.T, strict=True):
            seen = column[~np.isnan(column)]
            self._had_missing[name] = len(seen) < len(column)
            if len(seen) == 0:
                seen = np.zeros(1)
            low, high = float(seen.min()), float(seen.max())
            mean = float((seen / len(seen)).sum())  # the plain sum of huge values would overflow
            self._stats.append({"mean": mean, "min": low, "max": high})
            if low < high and np.all((seen == low) | (seen == high)):
                self._two_values[name] = (low, high)

    def _names(self):
        """Column names of the training data frame, or x0, x1... if missing or repeated."""
        names = list(getattr(self, "feature_names_in_", ()))
        if names and len(set(names)) == len(names):
            return names
        return [f"x{j}" for j in range(self.n_features_in_)]

    def _check_new_rows(self, X):
        check_is_fitted(self)
        _check_columns(X)
        return validate_data(self, X, reset=False, dtype=np.float64, ensure_all_finite="allow-nan")


class RampBoostRegressor(RegressorMixin, _BaseRampBoost):
    """Boosted fuzzy IF-THEN rules for regression.

    The model is a sum of rules such as ``IF age is high(40..60) THEN +2.5``. The
    condition ``high(40..60)`` is 0 below 40, 1 above 60, and rises in a straight line in
    between. Rules are added one at a time, and all weights are fitted again after each
    one. Cross-validation inside ``fit`` chooses the number of rules, so there is
    usually nothing to tune.

    Parameters
    ----------
    compact : bool, default=False
        If True, build a short model for reading: at most 30 rules, at most 3 conditions
        per rule, and one fixed number as the conclusion of each rule. If False, build
        the model for accuracy: more rules, up to 4 conditions per rule, linear formulas
        as conclusions, a model of the logarithm of the target, and prototype rules ("IF
        the row is near this training row") that use many features at once.
    max_rules : int, default=None
        Largest number of rules, all kinds included. From 1 to 200, or from 1 to 30 with
        ``compact=True``. None means the largest allowed value. Cross-validation may keep
        fewer rules.
    random_state : int, RandomState instance or None, default=0
        Seed of the cross-validation splits. The same data in the same row order, with the
        same settings, seed, library versions and machine, give the same model. None gives
        a new seed at each call to ``fit``.
    n_threads : int or None, default=1
        Largest number of threads for each linear algebra library during ``fit`` and
        ``predict``. numpy and scipy often use two separate libraries, so values above 1
        can use more cores than ``n_threads``. It can lower their current setting, not
        raise it. The limit applies to the whole Python process while the call runs, so numpy
        also slows down in the other Python threads. When calls overlap, the limit of the first
        one applies to all. None sets no limit. More threads are rarely faster on small data.
        On macOS with Apple Accelerate, 1 needs macOS 15 or later, and larger values let
        Accelerate decide.
    verbose : int, default=0
        If not 0, print progress lines during ``fit``. Results do not change.

    Attributes
    ----------
    n_rules_ : int
        Number of rules in the fitted model, as counted by ``export_rules``. It is 0 when
        the target is constant, or when every column is constant or almost constant. A
        model can have rules even if no feature helps.
    n_features_in_ : int
        Number of features seen during ``fit``.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Feature names seen during ``fit``. Only defined when ``X`` is a data frame whose
        column names are all strings.

    See Also
    --------
    RampBoostClassifier : The same method for two classes.

    Notes
    -----
    Features must be numeric. Missing values (NaN) are accepted, so you do not need to fill
    them in first. Encode text columns, for example with
    :class:`~sklearn.preprocessing.OneHotEncoder`.

    When all targets are positive and ``compact=False``, ``fit`` also tries a model of the
    logarithm of the target, and keeps it if it lowers the cross-validation error.

    Examples
    --------
    >>> from sklearn.datasets import load_diabetes
    >>> from rampboost import RampBoostRegressor
    >>> X, y = load_diabetes(return_X_y=True, as_frame=True)
    >>> model = RampBoostRegressor(compact=True, max_rules=5).fit(X, y)
    >>> model.n_rules_ <= 5
    True
    """

    def __init__(self, *, compact=False, max_rules=None, random_state=0, n_threads=1, verbose=0):
        self.compact = compact
        self.max_rules = max_rules
        self.random_state = random_state
        self.n_threads = n_threads
        self.verbose = verbose

    def fit(self, X, y, *, groups=None):
        """Fit the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training rows, at least 5. Values must be numbers or NaN, not infinity.
        y : array-like of shape (n_samples,)
            Target values.
        groups : array-like of shape (n_samples,), default=None
            Group of each row. Rows of one group are never split between the two sides of
            the internal cross-validation. Use it when rows are not independent, such as
            repeated measurements of the same sample. At least 2 groups are needed.
            ``cross_val_score(..., groups=g)`` and ``GridSearchCV.fit(..., groups=g)`` use the
            groups for their own splits only: see "Repeated measurements" in the guide to pass
            them on. With ``compact=False``, three steps ignore the groups: the widths of the
            prototype rules are learned on all rows, and a model that grows past 100 rules has
            two steps that use a leave-one-row-out error. ``max_rules=100`` avoids these two.

        Returns
        -------
        self : RampBoostRegressor
            The fitted estimator.
        """
        settings = self._start_fit("regression")
        _check_columns(X)
        _refuse_dates(np.asarray(y), "y")
        X, y = validate_data(
            self, X, y, dtype=np.float64, ensure_all_finite="allow-nan", y_numeric=True
        )
        y = np.asarray(y, dtype=np.float64)
        _warn_about_scale(y)
        _warn_about_extreme_values(y)
        self.n_rules_ = self._fit(settings, X, y, groups)
        return self

    def predict(self, X):
        """Predict the target.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to predict.

        Returns
        -------
        y : ndarray of shape (n_samples,)
            Predicted values.
        """
        X = self._check_new_rows(X)
        with _computing(self.n_threads):
            return self._model.predict(X)

    def _task_header(self):
        return {"task": "regression"}


class RampBoostClassifier(ClassifierMixin, _BaseRampBoost):
    """Boosted fuzzy IF-THEN rules for two-class problems.

    The model is a score, computed as a sum of rules such as
    ``IF age is high(40..60) THEN +1.2``. The condition ``high(40..60)`` is 0 below 40, 1
    above 60, and rises in a straight line in between. The probability of the second
    class is ``1 / (1 + exp(-score))``. Cross-validation inside ``fit`` chooses the number
    of rules, so there is usually nothing to tune.

    Parameters
    ----------
    compact : bool, default=False
        If True, build a short model for reading: at most 30 rules, at most 3 conditions
        per rule, and one fixed number as the conclusion of each rule. If False, build
        the model for accuracy: more rules and linear conclusions.
    max_rules : int, default=None
        Largest number of rules. From 1 to 100, or from 1 to 30 with ``compact=True``.
        None means the largest allowed value. Cross-validation may keep fewer rules.
    threshold : float or "f1_macro", default=0.5
        Probability of the second class above which ``predict`` returns it. With
        "f1_macro", ``fit`` may choose another threshold that aims at a better macro F1
        score. It does so only when the cross-validated F1 score of one of the two classes
        is below 0.8, and uses 0.5 otherwise.
    random_state : int, RandomState instance or None, default=0
        Seed of the cross-validation splits. The same data in the same row order, with the
        same settings, seed, library versions and machine, give the same model. None gives
        a new seed at each call to ``fit``.
    n_threads : int or None, default=1
        Largest number of threads for each linear algebra library during ``fit`` and
        ``predict``. numpy and scipy often use two separate libraries, so values above 1
        can use more cores than ``n_threads``. It can lower their current setting, not
        raise it. The limit applies to the whole Python process while the call runs, so numpy
        also slows down in the other Python threads. When calls overlap, the limit of the first
        one applies to all. None sets no limit. More threads are rarely faster on small data.
        On macOS with Apple Accelerate, 1 needs macOS 15 or later, and larger values let
        Accelerate decide.
    verbose : int, default=0
        If not 0, print progress lines during ``fit``. Results do not change.

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
        Class labels, sorted. The score and the threshold are about ``classes_[1]``.
    threshold_ : float
        Probability of ``classes_[1]`` above which ``predict`` returns it.
    n_rules_ : int
        Number of rules in the fitted model, as counted by ``export_rules``. It is 0 when
        every column is constant or almost constant. A model can have rules even if no
        feature helps.
    n_features_in_ : int
        Number of features seen during ``fit``.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Feature names seen during ``fit``. Only defined when ``X`` is a data frame whose
        column names are all strings.

    See Also
    --------
    RampBoostRegressor : The same method for regression.

    Notes
    -----
    Features must be numeric. Missing values (NaN) are accepted, so you do not need to fill
    them in first. For more than two classes, use
    :class:`~sklearn.multiclass.OneVsRestClassifier`. It compares the scores of the models,
    so ``threshold`` has no effect there.

    With a threshold other than 0.5, ``predict`` no longer returns the most probable
    class. ``predict_proba`` and ``decision_function`` do not depend on the threshold.

    The fit is not symmetric. The number of rules is chosen with more tolerance when the
    cross-validated F1 score of the second class is below 0.8, so swapping the names of the
    two classes can give a different model.

    Examples
    --------
    >>> from sklearn.datasets import load_breast_cancer
    >>> from rampboost import RampBoostClassifier
    >>> X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    >>> model = RampBoostClassifier(compact=True, max_rules=5).fit(X, y)
    >>> model.n_rules_ <= 5
    True
    """

    def __init__(
        self,
        *,
        compact=False,
        max_rules=None,
        threshold=0.5,
        random_state=0,
        n_threads=1,
        verbose=0,
    ):
        self.compact = compact
        self.max_rules = max_rules
        self.threshold = threshold
        self.random_state = random_state
        self.n_threads = n_threads
        self.verbose = verbose

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def fit(self, X, y, *, groups=None):
        """Fit the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training rows, at least 5. Values must be numbers or NaN, not infinity.
        y : array-like of shape (n_samples,)
            Class labels, with exactly two different values.
        groups : array-like of shape (n_samples,), default=None
            Group of each row. Rows of one group are never split between the two sides of
            the internal cross-validation. Use it when rows are not independent, such as
            several visits of the same patient. Each class needs rows in at least 2
            groups. ``cross_val_score(..., groups=g)`` and ``GridSearchCV.fit(..., groups=g)``
            use the groups for their own splits only: see "Repeated measurements" in the guide
            to pass them on.

        Returns
        -------
        self : RampBoostClassifier
            The fitted estimator.
        """
        _check_threshold(self.threshold)
        settings = self._start_fit("binary")
        _check_columns(X)
        X, y = validate_data(self, X, y, dtype=np.float64, ensure_all_finite="allow-nan")
        self.classes_, codes = _two_classes(y)
        n_rules = self._fit(settings, X, codes.astype(np.float64), groups)
        if self.threshold == "f1_macro":
            self._score_threshold = float(self._model.threshold_)
        else:
            self._score_threshold = float(np.log(self.threshold) - np.log1p(-self.threshold))
        self.threshold_ = float(1.0 / (1.0 + np.exp(-self._score_threshold)))
        self.n_rules_ = n_rules
        return self

    def decision_function(self, X):
        """Compute the score of each row, before the threshold.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to score.

        Returns
        -------
        score : ndarray of shape (n_samples,)
            Log-odds of ``classes_[1]``. A positive score means a probability above 0.5.
        """
        X = self._check_new_rows(X)
        with _computing(self.n_threads):
            return self._model.decision_function(X)

    def predict_proba(self, X):
        """Predict class probabilities.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to predict.

        Returns
        -------
        proba : ndarray of shape (n_samples, 2)
            Probability of each class, in the order of ``classes_``. The values are the
            output of the model as it is, without a separate calibration step.
        """
        score = np.clip(self.decision_function(X), -700.0, 700.0)  # exp overflows past 709
        positive = 1.0 / (1.0 + np.exp(-score))
        return np.column_stack([1.0 - positive, positive])

    def predict(self, X):
        """Predict class labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to predict.

        Returns
        -------
        y : ndarray of shape (n_samples,)
            Class labels, chosen with ``threshold_``.
        """
        above = self.decision_function(X) > self._score_threshold
        return self.classes_[above.astype(int)]

    def _task_header(self):
        return {
            "task": "binary",
            "classes": _plain_labels(self.classes_),
            "score_threshold": self._score_threshold,
        }


def _check_columns(X):
    """Refuse text, category and date columns of a data frame, by name, and arrays of dates.

    numpy would turn text such as "10" and the codes of a category into numbers without a message.
    """
    _refuse_dates(X, "X")
    bad, convert = _not_numeric(X)
    if bad:
        shown = ", ".join(bad[:5]) + (f" and {len(bad) - 5} more" if len(bad) > 5 else "")
        raise ValueError(
            f"These columns are not numeric: {shown}. If they hold numbers, convert them with "
            f"{convert}. If they hold dates, turn them into numbers, such as days since a start "
            "date. Otherwise encode them, for example with sklearn.preprocessing.OneHotEncoder. "
            f"Recipe: {_GUIDE}#text-and-category-columns"
        )


def _refuse_dates(values, name):
    """numpy would turn a missing date into -9.2e18."""
    if getattr(getattr(values, "dtype", None), "kind", None) in ("m", "M"):  # durations, dates
        raise ValueError(
            f"{name} holds dates or durations. Turn them into numbers first, for example the "
            "number of days since a start date."
        )


def _not_numeric(X):
    """The columns of a data frame that are not booleans, integers or floats, and the function that
    converts them. pandas and polars are optional, so they are not imported."""
    if hasattr(X, "iloc") and hasattr(X, "columns"):
        kinds = zip(X.columns, X.dtypes, strict=True)
        bad = [str(name) for name, dtype in kinds if getattr(dtype, "kind", "O") not in "biuf"]
        return bad, "pandas.to_numeric"
    if type(X).__module__.startswith("polars.") and type(X).__name__ == "DataFrame":
        accepted = ("Boolean", "Null")  # Null: a column without any value
        kinds = X.schema.items()
        bad = [name for name, kind in kinds if not (kind.is_numeric() or str(kind) in accepted)]
        return bad, "polars.DataFrame.cast"
    return [], None


def _check_n_threads(n_threads):
    if n_threads is not None and not (isinstance(n_threads, Integral) and n_threads >= 1):
        raise ValueError(f"n_threads must be None or a positive integer, got {n_threads!r}.")


def _check_threshold(threshold):
    if isinstance(threshold, str):
        valid = threshold == "f1_macro"
    else:
        valid = isinstance(threshold, Real) and 0 < threshold < 1
    if not valid:
        raise ValueError(
            f"threshold must be a number between 0 and 1, or 'f1_macro', got {threshold!r}."
        )


def _check_groups(groups, X):
    """Group of each row, as integers from 0."""
    if np.ndim(groups) != 1:
        raise ValueError(
            f"groups must be one-dimensional, with one value per row, got shape {np.shape(groups)}."
        )
    check_consistent_length(X, groups)
    # Before the conversion to an array, which can turn NaN into the text "nan"
    if any(_is_missing(group) for group in groups):
        raise ValueError("groups contains NaN. Give every row a group.")
    try:
        values, codes = np.unique(np.asarray(groups), return_inverse=True)
    except TypeError as error:
        raise ValueError(
            "groups mixes values that cannot be sorted together, such as numbers and text."
        ) from error
    if len(values) < 2:
        raise ValueError(
            "groups has a single value. At least 2 different groups are needed: one part of the "
            "groups trains the model, the other checks it."
        )
    return codes


def _is_missing(value):
    """True for None, NaN, NaT and pandas.NA."""
    try:
        return value is None or bool(value != value)  # NaN and NaT differ from themselves
    except TypeError:  # pandas.NA refuses to be True or False
        return True


def _two_classes(y):
    """The two sorted class labels, and the position (0 or 1) of each row's label."""
    check_classification_targets(y)
    classes, codes = np.unique(y, return_inverse=True)
    labels = _plain_labels(classes)
    if len(labels) > 2:
        raise ValueError(
            f"Only binary classification is supported, and y has {len(labels)} classes. Train "
            "one model per class with sklearn.multiclass.OneVsRestClassifier("
            f"RampBoostClassifier(compact=True)). Recipe: {_GUIDE}#more-than-two-classes"
        )
    if len(labels) < 2:
        raise ValueError(
            f"y contains only one class ({labels[0]!r}). RampBoostClassifier needs two."
        )
    counts = np.bincount(codes)
    if counts.min() < CV_FOLDS <= len(y):
        warnings.warn(
            f"Class {labels[counts.argmin()]!r} has only {_counted(counts.min(), 'row')}. The "
            f"internal {CV_FOLDS}-fold cross-validation cannot judge the model well.",
            UserWarning,
            stacklevel=3,
        )
    return classes, codes


def _plain_labels(labels):
    """Class labels as numbers or text, which JSON accepts."""
    if labels.dtype.kind in "mM":  # tolist() turns some dates into integers
        labels = labels.astype(str)
    return [c if isinstance(c, int | float | str) else str(c) for c in labels.tolist()]


def _warn_about_scale(y):
    """The core uses a few absolute tolerances: very unusual scales give poor models."""
    if np.all(y == y[0]):
        return
    spread, mean = float(np.std(y)), float(np.mean(y))
    if not 1e-4 <= spread <= 1e8:
        problem = f"a standard deviation of {spread:.2g}"
    elif abs(mean) > 1e5 * spread:
        problem = f"a mean of {mean:.2g} for a standard deviation of {spread:.2g}"
    else:
        return
    warnings.warn(
        f"y has {problem}. The model may be poor. Rescale y, for example with "
        "sklearn.compose.TransformedTargetRegressor and StandardScaler.",
        UserWarning,
        stacklevel=3,
    )


def _warn_about_extreme_values(y):
    """A few wrong values, such as grams among kilograms, can decide the whole model. The
    cross-validation error does not show it, because it comes from the same rows."""
    distances = np.abs(y - y.mean())
    if not distances.any():
        return
    squares = np.sort((distances / distances.max()) ** 2)
    few = min(10, math.ceil(0.05 * len(y)))
    if squares[-few:].sum() > 0.9 * squares.sum():
        warnings.warn(
            f"A few values of y, such as {y[distances.argmax()]:.6g}, make up more than 90% of its "
            "variance. They can decide the model alone. Check them. If they are right and y is "
            "positive, try fitting its logarithm, for example with "
            "sklearn.compose.TransformedTargetRegressor.",
            UserWarning,
            stacklevel=3,
        )


@contextmanager
def _computing(n_threads):
    """Limit the threads. Silence numpy: on macOS it can warn about errors that did not occur."""
    _check_n_threads(n_threads)  # it may have changed since fit
    with blas_threads(n_threads), np.errstate(all="ignore"):
        yield


def _progress_printer():
    """A function that prints a line after the time elapsed since this call."""
    start = time.perf_counter()

    def say(text):
        print(f"[rampboost {time.perf_counter() - start:7.1f} s] {text}", flush=True)

    return say


def _drop_fit_leftovers(core, settings):
    """Remove what only fit needs: the print function cannot be pickled, the rest is large."""
    for model in (core, core.log_model_):
        if model is not None:
            model.cfg = settings
            model.oof_ = model.coof_ = None
