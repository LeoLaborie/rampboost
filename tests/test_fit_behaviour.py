"""What fit does besides building a model: same result twice, clean failures, thread limits."""

import json
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_info

import rampboost
from rampboost import RampBoostClassifier, RampBoostRegressor, _estimators, _threads

rng = np.random.default_rng(0)
X = rng.normal(size=(80, 3))
Y = X[:, 0] + X[:, 1] * X[:, 2] + 0.1 * rng.normal(size=80)


def small_regressor(**parameters):
    return RampBoostRegressor(compact=True, **{"max_rules": 2, **parameters})


# ---- the model -------------------------------------------------------------------------------


MODELS = {
    "full regressor": (RampBoostRegressor, {}, Y),
    "compact regressor": (RampBoostRegressor, {"compact": True, "max_rules": 5}, Y),
    "full classifier": (RampBoostClassifier, {}, Y > 0),
    "compact classifier": (RampBoostClassifier, {"compact": True, "max_rules": 5}, Y > 0),
}


@pytest.fixture(scope="module", params=MODELS)
def first_fit(request):
    """One fit of each kind, the data given to it and the warnings it gave."""
    estimator, parameters, y = MODELS[request.param]
    given = X.copy(), y.copy()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = estimator(**parameters).fit(*given)
        model.predict(X)
    return SimpleNamespace(model=model, given=given, y=y, warnings=caught)


def test_two_fits_give_the_same_model(first_fit):
    again = clone(first_fit.model).fit(X, first_fit.y)
    assert again.export_rules() == first_fit.model.export_rules()


def test_verbose_does_not_change_the_model(first_fit):
    loud = clone(first_fit.model).set_params(verbose=1).fit(X, first_fit.y)
    assert loud.export_rules() == first_fit.model.export_rules()


def test_fit_does_not_modify_the_data(first_fit):
    given_X, given_y = first_fit.given
    np.testing.assert_array_equal(given_X, X)
    np.testing.assert_array_equal(given_y, first_fit.y)


def test_no_warning_from_our_code(first_fit):
    """Those of numpy and scipy about our calls count too: they name the file that calls."""
    ours = (str(Path(rampboost.__file__).parent), __file__)
    messages = [str(w.message) for w in first_fit.warnings if w.filename.startswith(ours)]
    assert messages == []


def test_clear_signal_is_learned():
    X = np.random.default_rng(1).normal(size=(200, 3))
    y = X[:, 0] + X[:, 1] * X[:, 2]
    assert RampBoostRegressor().fit(X[:100], y[:100]).score(X[100:], y[100:]) > 0.8


def test_missing_value_in_a_column_that_had_none():
    row = X[:1].copy()
    row[0, 0] = np.nan
    assert np.isfinite(small_regressor().fit(X, Y).predict(row)).all()


def test_nullable_pandas_column_equals_a_float_column():
    table = pd.DataFrame(np.round(3 * X), columns=list("abc"))
    table.loc[::7, "a"] = np.nan
    nullable = table.astype({"a": "Int64"})
    np.testing.assert_array_equal(
        small_regressor().fit(nullable, Y).predict(nullable),
        small_regressor().fit(table, Y).predict(table),
    )


def test_column_of_true_and_false_equals_a_column_of_1_and_0():
    table = pd.DataFrame({"a": X[:, 0], "b": X[:, 1] > 0})
    y = X[:, 0] + 3 * table["b"]
    numbers = table.astype(float)
    np.testing.assert_array_equal(
        small_regressor().fit(table, y).predict(table),
        small_regressor().fit(numbers, y).predict(numbers),
    )


@pytest.mark.parametrize("seeds", [[0, 1, 2], [None] * 3], ids=["three seeds", "None"])
def test_random_state_changes_the_cross_validation(seeds):
    """On so few rows, the splits decide how many rules are kept."""
    np.random.seed(0)  # the source of the seeds when random_state is None
    y = Y + 0.5 * np.random.default_rng(1).normal(size=80)
    models = [RampBoostRegressor(compact=True, random_state=seed).fit(X, y) for seed in seeds]
    assert len({model.n_rules_ for model in models}) > 1


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("value", [0.0, 3.0, 0.1, 1 / 3, -7.3, 1e9 + 0.1])
def test_constant_target_gives_that_constant(value, compact):
    model = RampBoostRegressor(compact=compact)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.fit(X, np.full(80, value))
    assert model.n_rules_ == 0
    assert (model.predict(X) == value).all()


# ---- progress lines --------------------------------------------------------------------------


def progress_lines(capsys, max_rules):
    small_regressor(max_rules=max_rules, verbose=1).fit(X, Y)
    return capsys.readouterr().out.splitlines()


def test_nothing_is_printed_by_default(capsys):
    small_regressor().fit(X, Y)
    assert capsys.readouterr().out == ""


def test_progress_lines_give_the_elapsed_time(capsys):
    lines = progress_lines(capsys, max_rules=2)
    assert len(lines) >= 3
    assert all(re.match(r"\[rampboost +\d+\.\d s\] \S", line) for line in lines)


def test_progress_lines_in_the_plural(capsys):
    assert progress_lines(capsys, max_rules=2)[-1].endswith("] done: 2 rules")


def test_progress_lines_in_the_singular(capsys):
    lines = progress_lines(capsys, max_rules=1)
    assert any("] chosen: 1 rule, at most " in line for line in lines)
    assert lines[-1].endswith("] done: 1 rule")


LONG_STEPS = {
    "full regressor": ["linear formulas: fold 10 of 10", "prototype rules: setting 4 of 4"],
    "full classifier": ["linear formulas: form 6 of 6"],
}


@pytest.mark.parametrize("kind", LONG_STEPS)
def test_long_steps_say_how_far_they_are(capsys, kind):
    estimator, parameters, y = MODELS[kind]
    estimator(**parameters, verbose=1).fit(X, y)
    printed = capsys.readouterr().out
    expected = ["rule paths: 10 rules", *LONG_STEPS[kind]]
    assert [text for text in expected if f"] {text}\n" not in printed] == []


def test_compact_fit_does_not_mention_the_steps_it_skips(capsys):
    printed = " ".join(progress_lines(capsys, max_rules=2))
    assert "linear" not in printed
    assert "prototype" not in printed


def test_a_step_that_failed_gives_a_warning(monkeypatch):
    core_fit = _estimators._RuleBooster.fit

    def fit_with_a_failed_step(core, *data):
        core_fit(core, *data)
        core.cfg.monitor.failed("prototype rules", ValueError("no solution"))

    monkeypatch.setattr(_estimators._RuleBooster, "fit", fit_with_a_failed_step)
    message = r"A fitting step failed and was skipped \(prototype rules: no solution\)\. The model "
    with pytest.warns(RuntimeWarning, match=message):
        model = small_regressor().fit(X, Y)
    assert np.isfinite(model.predict(X)).all()


# ---- a second fit of the same object ---------------------------------------------------------


def other_table():
    """Fewer columns, another name, no column of two values, and missing values in another column."""
    table = pd.DataFrame({"height": 100 + 20 * X[:, 0], "weight": 60 + 9 * X[:, 1]})
    table.loc[::9, "height"] = np.nan
    return table


@pytest.mark.parametrize("compact", [False, True])
def test_second_fit_keeps_nothing_of_the_first(compact):
    """It gives the same model and the same texts as a new object."""
    height = np.where(X[:, 1] > 0, 300.0, 0.0)  # two values around the second table
    first = pd.DataFrame({"a": X[:, 0], "height": height, "weight": X[:, 2]})
    first.loc[::7, "a"] = np.nan
    second, y = other_table(), np.sin(2 * X[:, 0]) + X[:, 1]
    model = RampBoostRegressor(compact=not compact, max_rules=20).fit(first, height)
    model.set_params(compact=compact, random_state=1).fit(second, y)
    new = RampBoostRegressor(compact=compact, max_rules=20, random_state=1).fit(second, y)

    exported = new.export_rules()
    assert compact or "mean" in exported["features"][0]
    assert model.export_rules() == exported
    assert model.rules_text() == new.rules_text()
    np.testing.assert_array_equal(model.predict(second), new.predict(second))
    assert vars(model).keys() == vars(new).keys()
    if compact:
        assert model.explain_text(second[:1]) == new.explain_text(second[:1])


def test_second_fit_of_a_classifier_forgets_the_labels_and_the_threshold():
    model = RampBoostClassifier(compact=True, max_rules=5, threshold=0.9).fit(X, Y > 0)
    model.set_params(threshold=0.5).fit(X, np.where(Y > 0, "ill", "healthy"))
    assert model.threshold_ == 0.5
    assert model.classes_.tolist() == ["healthy", "ill"]
    assert set(model.predict(X)) == {"healthy", "ill"}


# ---- a second fit that fails -----------------------------------------------------------------

NAMED = pd.DataFrame(X, columns=list("abc"))
RENAMED = pd.DataFrame(X, columns=list("efg"))
NEW_LABELS = np.where(Y > 0, "ill", "healthy")


@pytest.fixture
def fitted():
    return RampBoostClassifier(compact=True, max_rules=2).fit(NAMED, Y > 0)


def assert_no_model(model):
    for method, args in (
        (check_is_fitted, (model,)),
        (check_is_fitted, (make_pipeline(model),)),
        (model.predict, (NAMED,)),
        (model.rules_text, ()),
        (model.export_rules, ()),
    ):
        with pytest.raises(NotFittedError):
            method(*args)


@pytest.mark.parametrize(
    "wrong",
    [
        {"max_rules": 99},
        {"threshold": 3},
        {"n_threads": 0},
        {"compact": "yes"},
        {"random_state": -1},
    ],
    ids=lambda parameter: next(iter(parameter)),
)
def test_refused_parameter_keeps_the_fitted_model(fitted, wrong):
    before = fitted.get_params()
    predictions, text = fitted.predict(NAMED), fitted.rules_text()
    with pytest.raises(ValueError):
        fitted.set_params(**wrong).fit(RENAMED, NEW_LABELS)
    fitted.set_params(**before)
    np.testing.assert_array_equal(fitted.predict(NAMED), predictions)
    assert fitted.rules_text() == text


@pytest.mark.parametrize(
    ("X", "y"),
    [(NAMED[["a"]], np.zeros(80)), (NAMED.assign(a="text"), Y > 0), (NAMED[:4], Y[:4] > 0)],
    ids=["one class", "text column", "four rows"],
)
def test_refused_data_leave_no_model(fitted, X, y):
    """Otherwise the old rules would answer under the new column names or class labels."""
    with pytest.raises(ValueError):
        fitted.fit(X, y)
    assert_no_model(fitted)


def interrupt_the_next_fit(monkeypatch, error):
    """Raise error inside fit, once the thread limit is set and before the model is stored."""

    def stop():
        raise error

    monkeypatch.setattr(_estimators, "check_float32_products", stop)


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_interrupted_fit_leaves_no_model(fitted, monkeypatch, error):
    interrupt_the_next_fit(monkeypatch, error)
    with pytest.raises(error):
        fitted.fit(RENAMED, NEW_LABELS)
    assert_no_model(fitted)


def test_fit_works_again_after_an_interruption(fitted, monkeypatch):
    with monkeypatch.context() as patch:
        interrupt_the_next_fit(patch, KeyboardInterrupt)
        with pytest.raises(KeyboardInterrupt):
            fitted.fit(RENAMED, NEW_LABELS)
    assert set(fitted.fit(RENAMED, NEW_LABELS).predict(RENAMED)) == {"ill", "healthy"}


# ---- broken linear algebra -------------------------------------------------------------------


class BrokenInFloat32(np.ndarray):
    """An array that loses its values when it is converted to float32."""

    def astype(self, dtype, *args, **kwargs):
        return np.zeros(self.shape, dtype)


def test_wrong_float32_products_stop_fit(monkeypatch):
    normal = np.random.default_rng(0).standard_normal

    class Generator:
        def standard_normal(self, shape):
            return normal(shape).view(BrokenInFloat32)

    monkeypatch.setattr(np.random, "default_rng", lambda seed: Generator())
    _threads.check_float32_products.cache_clear()  # an earlier fit may have passed the check
    with pytest.raises(RuntimeError) as caught:
        small_regressor().fit(X, Y)
    assert str(caught.value) == (
        "The linear algebra library of this machine gives wrong float32 products. Update numpy "
        "and scipy, then try again."
    )


# ---- threads ---------------------------------------------------------------------------------

THREAD_REPORT = """
import json, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits
from rampboost import RampBoostRegressor, _estimators
from rampboost._threads import blas_threads

def blas():
    return sorted({d["num_threads"] for d in threadpool_info() if d["user_api"] == "blas"})

def in_a_new_thread(function):
    result = []
    thread = threading.Thread(target=lambda: result.append(function()))
    thread.start()
    thread.join()
    return result[0]

rng = np.random.default_rng(0)
X = rng.normal(size=(80, 3))
y = X[:, 0] + X[:, 1] * X[:, 2] + 0.1 * rng.normal(size=80)

# The core of fit starts with this check, so it sees the threads that the core gets.
inside = []
check = _estimators.check_float32_products
def spy():
    inside.append(blas())
    check()
_estimators.check_float32_products = spy

def fit(max_rules=2):
    return RampBoostRegressor(compact=True, max_rules=max_rules).fit(X, y)

report = {"start": blas()}
def note(name):
    report[name] = {"inside": inside[-1], "after": blas()}

model = fit()
note("fit")

core_predict = model._model.predict
def spy_on_predict(X):
    inside.append(blas())
    return core_predict(X)
model._model.predict = spy_on_predict
model.predict(X)
note("predict")

in_a_new_thread(fit)
note("fit in another thread")

def fail():
    inside.append(blas())
    raise RuntimeError
_estimators.check_float32_products = fail
try:
    fit()
except RuntimeError:
    note("fit that fails")
_estimators.check_float32_products = spy

def limited():
    with threadpool_limits(1):
        return blas()
report["another library in another thread"] = in_a_new_thread(limited)

with ThreadPoolExecutor(2) as pool:
    list(pool.map(fit, [1, 20]))
    note("two fits at the same time")

# A starts, B starts, A ends, B ends
b_started, a_ended = threading.Event(), threading.Event()
def b():
    with blas_threads(1):
        b_started.set()
        a_ended.wait()
        inside.append(blas())
thread = threading.Thread(target=b)
with blas_threads(1):
    thread.start()
    b_started.wait()
a_ended.set()
thread.join()
note("the call that started first ends first")

def measured_fit():
    cpu, wall = time.process_time(), time.perf_counter()
    predictions = RampBoostRegressor().fit(X, y).predict(X)
    ratio = (time.process_time() - cpu) / (time.perf_counter() - wall)
    return predictions.tolist(), ratio
(here, ratio_here), (there, ratio_there) = measured_fit(), in_a_new_thread(measured_fit)
report["same model in another thread"] = here == there
report["cores used"] = [ratio_here, ratio_there]
print(json.dumps(report))
"""


def run_python(code, openblas_threads):
    """Run code in a new process: OpenBLAS reads its number of threads once, when it is loaded."""
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    environment = {name: value for name, value in os.environ.items() if name not in names}
    environment["OPENBLAS_NUM_THREADS"] = str(openblas_threads)
    result = subprocess.run(
        [sys.executable, "-c", code], env=environment, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.fixture(scope="module")
def threads():
    report = run_python(THREAD_REPORT, openblas_threads=4)
    if not report["start"]:
        pytest.skip("threadpoolctl sees no BLAS library here, as with Apple Accelerate")
    if report["start"] == [1]:
        pytest.skip("this machine gives one thread to BLAS, so there is nothing to limit")
    return report


THREAD_CASES = [
    "fit",
    "predict",
    "fit in another thread",
    "fit that fails",
    "two fits at the same time",
    "the call that started first ends first",
]


@pytest.mark.parametrize("case", THREAD_CASES)
def test_blas_is_limited_to_one_thread(threads, case):
    assert threads[case]["inside"] == [1]


@pytest.mark.parametrize("case", THREAD_CASES)
def test_blas_gets_its_threads_back(threads, case):
    assert threads[case]["after"] == threads["start"]


def test_other_libraries_can_still_set_their_limit(threads):
    assert threads["another library in another thread"] == [1]


def test_fit_in_another_thread_gives_the_same_model(threads):
    assert threads["same model in another thread"]


@pytest.mark.skipif(sys.platform != "linux", reason="process times are only compared on Linux")
def test_fit_uses_one_core(threads):
    assert max(threads["cores used"]) < 1.5


@pytest.mark.parametrize("in_place", [1, 2])
def test_n_threads_never_raises_the_setting_in_place(in_place):
    """With scipy 1.15, giving OpenBLAS more threads than it started with crashes Python."""
    code = """
import json
import numpy as np
from threadpoolctl import threadpool_info
from rampboost import RampBoostRegressor
from rampboost._threads import blas_threads

def blas():
    return [d["num_threads"] for d in threadpool_info() if d["user_api"] == "blas"]

X = np.random.default_rng(0).normal(size=(200, 3))
before = blas()
with blas_threads(4):
    inside = blas()
RampBoostRegressor(compact=True, max_rules=2, n_threads=4).fit(X, X[:, 0])
print(json.dumps([before, inside, blas()]))
"""
    before, inside, after = run_python(code, openblas_threads=in_place)
    assert max(before, default=0) <= in_place
    assert inside == before
    assert after == before


def test_n_threads_in_parallel_processes():
    """joblib gives one BLAS thread to each process, and the model asks for four."""
    grid = GridSearchCV(small_regressor(n_threads=4), {"max_rules": [1, 2]}, cv=2)
    with joblib.parallel_config("loky", n_jobs=2, inner_max_num_threads=1):
        grid.fit(X, Y)
    assert grid.best_params_ == {"max_rules": 2}


def test_n_threads_none_changes_nothing(monkeypatch):
    seen = []
    monkeypatch.setattr(
        _estimators, "check_float32_products", lambda: seen.append(threadpool_info())
    )
    before = threadpool_info()
    small_regressor(n_threads=None).fit(X[:20], Y[:20])  # small, as every core may be used
    assert seen == [before]


class FakeAccelerate:
    """The switch of Apple Accelerate: 0 for many threads, 1 for a single one."""

    def __init__(self):
        self.value = 0

    def set(self, value):
        self.value = value

    def get(self):
        return self.value


@pytest.mark.parametrize(("n_threads", "expected"), [(1, 1), (2, 0), (None, 0)])
def test_accelerate_switch(monkeypatch, n_threads, expected):
    """Accelerate only knows one thread or as many as it likes."""
    accelerate, seen = FakeAccelerate(), []
    monkeypatch.setattr(_threads, "_accelerate_switch", lambda: (accelerate.set, accelerate.get))
    monkeypatch.setattr(
        _estimators, "check_float32_products", lambda: seen.append(accelerate.get())
    )
    small_regressor(n_threads=n_threads).fit(X[:20], Y[:20])
    assert seen == [expected]
    assert accelerate.get() == 0


@pytest.mark.parametrize("method", ["predict", "predict_proba", "decision_function"])
def test_every_prediction_of_a_classifier_limits_the_threads(monkeypatch, fitted, method):
    accelerate, seen = FakeAccelerate(), []
    monkeypatch.setattr(_threads, "_accelerate_switch", lambda: (accelerate.set, accelerate.get))
    score = fitted._model.decision_function
    monkeypatch.setattr(
        fitted._model, "decision_function", lambda X: seen.append(accelerate.get()) or score(X)
    )
    getattr(fitted, method)(NAMED)
    assert seen == [1]


@pytest.mark.skipif(sys.platform != "darwin", reason="Accelerate only exists on macOS")
def test_real_accelerate_switch(monkeypatch):
    switch = _threads._accelerate_switch()
    if switch is None:
        pytest.skip("this version of macOS has no switch")
    _, get_threading = switch
    before, seen = get_threading(), []
    monkeypatch.setattr(_estimators, "check_float32_products", lambda: seen.append(get_threading()))
    small_regressor().fit(X, Y)
    assert seen == [1]
    assert get_threading() == before
