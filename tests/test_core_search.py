"""The search for the next rule.

A model with rules m_1..m_K predicts F = b + w_1 m_1 + ... + w_K m_K, where m_k holds the
membership of every row in rule k, between 0 and 1. The weights w minimise a penalised loss.

Regression. The loss is ||y - F||^2 + alpha (w_1^2 + ... + w_K^2). If a rule m joins the model and
all weights are fitted again, the loss drops by exactly

    score(m) = (m'g)^2 / (m'm + alpha - m'Q (Q'Q + D)^-1 Q'm)

where Q = [1, m_1..m_K], D holds the penalties and g = y - F holds the residuals. The search
announces the score of the rule it returns, so it can be checked by fitting the ridge regression
twice. It returns the best rule it meets, but a longer rule must win by a margin: 2 % of the score,
plus a multiple of the noise.

Classification. The same formula, with row weights h = p (1 - p), gives twice the drop of the
quadratic approximation of the log loss, that is the drop promised by one Newton step. It is not
the drop of the log loss itself.

The package has several ways to compute this score. One uses plain matrix products. The others
reuse earlier products, or write the ramps in a smaller basis. They must all find a rule with the
same score.

``high(a..b)`` and ``low(a..b)`` add up to 1, so next to the intercept they are worth exactly the
same, and rounding would decide which one a search continues with. To compare searches, the list of
conditions of these tests has only one of the two for each ramp.
"""

import importlib
import pkgutil
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pytest

import rampboost._core
from rampboost import RampBoostClassifier, RampBoostRegressor
from rampboost._core import _search as search_module
from rampboost._core._candidates import _CertFail, _CertProj, _IncProj
from rampboost._core._config import FINE, HIGH, LOW, MISSING, _Settings
from rampboost._core._greedy import _grow
from rampboost._core._grow import _grow_lean, _grow_steps, _swap
from rampboost._core._hat import _hat_design, _HatInc, _lean_context
from rampboost._core._labels import _build_labels, _context, _rule_matrix
from rampboost._core._search import _search, _search_hb, _search_hinc

INTERCEPT_PENALTY = 1e-6


# The model around the search, written with plain linear algebra.


def make_problem(task, missing=False, n_columns=5, two_values=False):
    """Data, and the conditions that a rule can use (the columns of ``memberships``)."""
    rng = np.random.default_rng(0)
    n_rows = 300
    X = rng.uniform(-1, 1, (n_rows, 5))
    signal = 2 * X[:, 0] + 8 * X[:, 1] * X[:, 2] * (X[:, 0] > 0)
    if task == "regression":
        y = signal + 0.5 * rng.normal(size=n_rows)
    else:
        y = (signal + rng.logistic(size=n_rows) > 0).astype(float)
    if missing:
        X[rng.random(X.shape) < 0.1] = np.nan
    if two_values:
        X = np.sign(X)
    X = X[:, :n_columns]
    labels, memberships, vocabularies = _build_labels(X)
    ramps, kept = {}, []
    for i in vocabularies[FINE]:
        column, kind, start, end, _ = labels[i]
        rank = ramps.setdefault((column, start, end), len(ramps))
        if kind == MISSING or kind == (HIGH, LOW)[rank % 2]:  # high for every second ramp
            kept.append(i)
    labels = [labels[i] for i in kept]
    memberships = memberships[:, kept]
    columns = np.array([label[0] for label in labels])
    cfg = _Settings(task=task, seed=0)
    context = _context(cfg, memberships, columns)
    return SimpleNamespace(
        cfg=cfg,
        X=X,
        y=y,
        regression=task == "regression",
        alpha=0.005 * n_rows * (1.0 if task == "regression" else 0.25),
        labels=labels,
        columns=columns,
        memberships=memberships,
        context=context,
        limits=context[-2:],  # smallest and largest sum of memberships allowed for a rule
    )


def fit_weights(problem, Q):
    """Weights that minimise the penalised loss, their penalties, and the loss."""
    y = problem.y
    penalties = np.full(Q.shape[1], problem.alpha)
    penalties[0] = INTERCEPT_PENALTY
    if problem.regression:
        w = np.linalg.solve(Q.T @ Q + np.diag(penalties), Q.T @ y)
        return w, penalties, np.sum((y - Q @ w) ** 2) + penalties @ w**2
    w = np.zeros(Q.shape[1])
    for _ in range(25):
        p = 1 / (1 + np.exp(-Q @ w))
        hessian = Q.T @ (Q * (p * (1 - p))[:, None]) + np.diag(penalties)
        w = w - np.linalg.solve(hessian, Q.T @ (p - y) + penalties * w)
    F = Q @ w
    return w, penalties, np.sum(np.logaddexp(0, F) - y * F) + penalties @ w**2 / 2


def search_inputs(problem, rules, Q):
    """The positional arguments of the search functions for a model with these rules."""
    w, penalties, _ = fit_weights(problem, Q)
    if problem.regression:
        g, h = problem.y - Q @ w, np.ones(len(Q))
        noise = np.mean(g**2)
    else:
        p = 1 / (1 + np.exp(-Q @ w))
        g, h = problem.y - p, p * (1 - p)
        noise = 1.0
    factor = np.linalg.cholesky(Q.T @ (Q * h[:, None]) + np.diag(penalties))
    return SimpleNamespace(
        g=g,
        h=h,
        projector=np.linalg.solve(factor, (Q * h[:, None]).T),
        span=np.linalg.qr(Q)[0].T,
        noise=noise,
        rules=set(rules),
    )


def plain_search(problem, step, depth=3, search=_search, **options):
    """The reference: every score from plain matrix products. ``options`` select a fast path."""
    P, P2, P32, columns, coverage, low, high = problem.context
    return search(
        P, P2, P32, coverage, columns, step.g, step.h, step.projector, step.span, step.noise,
        problem.alpha, depth, low, high, step.rules, **options,
    )  # fmt: skip


def exact_score(problem, step, rule):
    """The formula at the top of this file."""
    m = np.prod(problem.memberships[:, rule], axis=1)
    explained = step.projector @ m  # its squared norm is m'HQ (Q'HQ + D)^-1 Q'Hm
    return (m @ step.g) ** 2 / (step.h @ m**2 + problem.alpha - explained @ explained)


def assert_as_good(problem, step, found):
    """A fast search found a rule as good as the plain one, and announces its true score."""
    score, rule, _ = found
    assert exact_score(problem, step, rule) == pytest.approx(
        exact_score(problem, step, step.rule), rel=1e-4
    )
    assert score == pytest.approx(exact_score(problem, step, rule), rel=1e-4)


@lru_cache
def grown_path(task, n_rules=12, **data):
    """A model grown by the plain search: the inputs and the result of every step."""
    problem = make_problem(task, **data)
    Q, rules, steps = np.ones((len(problem.y), 1)), [], []
    for _ in range(n_rules):
        step = search_inputs(problem, rules, Q)
        found = plain_search(problem, step)
        if found is None:
            break
        step.Q = Q
        step.score, step.rule, step.membership = found
        steps.append(step)
        rules.append(step.rule)
        Q = np.column_stack([Q, step.membership])
    return problem, steps


# The score.


@pytest.mark.parametrize("missing", [False, True])
def test_score_is_the_drop_of_the_penalised_squared_loss(missing):
    problem, steps = grown_path("regression", missing=missing)
    for step in steps:
        before = fit_weights(problem, step.Q)[2]
        after = fit_weights(problem, np.column_stack([step.Q, step.membership]))[2]
        assert step.score == pytest.approx(before - after, rel=1e-4)


@pytest.mark.parametrize("missing", [False, True])
def test_score_is_twice_the_drop_promised_by_a_newton_step(missing):
    problem, steps = grown_path("binary", missing=missing)
    for step in steps:
        w, penalties, _ = fit_weights(problem, step.Q)
        w, penalties = np.append(w, 0.0), np.append(penalties, problem.alpha)
        Q = np.column_stack([step.Q, step.membership])
        p = 1 / (1 + np.exp(-Q @ w))
        gradient = Q.T @ (p - problem.y) + penalties * w
        hessian = Q.T @ (Q * (p * (1 - p))[:, None]) + np.diag(penalties)
        drop = gradient @ np.linalg.solve(hessian, gradient) / 2
        assert step.score == pytest.approx(2 * drop, rel=1e-4)


def test_membership_of_a_rule_is_the_product_of_its_conditions():
    problem, steps = grown_path("regression")
    for step in steps:
        product = np.prod(problem.memberships[:, step.rule], axis=1)
        np.testing.assert_allclose(step.membership, product, rtol=1e-14)
    assert max(len(step.rule) for step in steps) == 3
    table = _rule_matrix(problem.memberships, [step.rule for step in steps])
    np.testing.assert_allclose(table, np.column_stack([s.membership for s in steps]), rtol=1e-14)


# What the search may return.


def test_first_condition_is_the_best_of_all_conditions():
    problem = make_problem("regression")
    alone = np.ones((len(problem.y), 1))
    before = fit_weights(problem, alone)[2]
    low, high = problem.limits
    drops = [
        before - fit_weights(problem, np.column_stack([alone, m]))[2] if low <= m.sum() <= high
        else -np.inf
        for m in problem.memberships.T
    ]  # fmt: skip
    _, rule, _ = plain_search(problem, search_inputs(problem, [], alone), depth=1)
    assert rule == (np.argmax(drops),)


def plant(problem, conditions, noise):
    """Replace the target by one rule plus noise, and return the inputs of the first search."""
    problem.y = 3 * np.prod(problem.memberships[:, conditions], axis=1)
    problem.y += noise * np.random.default_rng(1).normal(size=len(problem.y))
    return search_inputs(problem, [], np.ones((len(problem.y), 1)))


def ramp_starting_near(problem, column, start):
    """The ``high`` condition of this column whose ramp starts nearest to ``start``."""
    distance = [
        abs(label[2] - start) if label[:2] == (column, HIGH) else np.inf for label in problem.labels
    ]
    return int(np.argmin(distance))


def test_two_conditions_are_found_when_the_target_needs_both():
    problem = make_problem("regression")
    conditions = [ramp_starting_near(problem, 0, 0.0), ramp_starting_near(problem, 2, 0.0)]
    _, rule, _ = plain_search(problem, plant(problem, conditions, noise=0.2))
    assert sorted(problem.columns[list(rule)]) == [0, 2]


def test_no_second_condition_when_it_only_follows_the_noise():
    """Thousands of longer rules are tried, so the best of them often scores a bit higher."""
    problem = make_problem("regression")
    step = plant(problem, [ramp_starting_near(problem, 1, 0.0)], noise=2.0)
    _, rule, _ = plain_search(problem, step)
    assert list(problem.columns[list(rule)]) == [1]


def test_a_rule_uses_a_column_at_most_once():
    problem, steps = grown_path("regression")
    for step in steps:
        used = problem.columns[list(step.rule)]
        assert len(set(used)) == len(used)


def test_a_rule_is_never_found_twice():
    _, steps = grown_path("regression", n_rules=40)
    assert len({step.rule for step in steps}) == 40


def test_search_ends_when_the_model_tells_all_rows_apart():
    """Three columns of 2 values make 8 kinds of rows: the intercept and 7 rules are enough."""
    _, steps = grown_path("regression", n_rules=20, n_columns=3, two_values=True)
    assert len(steps) == 7


def test_a_deep_search_also_gives_the_results_of_the_shallower_ones():
    problem, steps = grown_path("binary")
    for step in steps:
        levels = []
        plain_search(problem, step, depth=3, levels=levels)
        shallow = [plain_search(problem, step, depth=depth)[1] for depth in (1, 2, 3)]
        assert [rule for _, rule, _ in levels] == shallow


def swap(problem, rules):
    return _swap(problem.cfg, problem.context, problem.y, rules, 3, problem.alpha)


def test_swaps_lower_the_penalised_loss():
    problem = make_problem("regression")
    start = [(0,), (1,), (2,)]  # three poor rules

    def loss(rules):
        memberships = [np.prod(problem.memberships[:, rule], axis=1) for rule in rules]
        return fit_weights(problem, np.column_stack([np.ones(len(problem.y)), *memberships]))[2]

    assert loss(swap(problem, start)) < loss(start)


def test_swaps_keep_the_number_of_rules():
    assert len(swap(make_problem("regression"), [(0,), (1,), (2,)])) == 3


def test_swaps_stop_when_no_exchange_lowers_the_loss():
    problem = make_problem("regression")
    settled = swap(problem, [(0,), (1,), (2,)])
    assert swap(problem, settled) == settled


# Fast searches.


@pytest.mark.parametrize("task", ["regression", "binary"])
def test_search_with_a_list_of_new_conditions_finds_an_equal_rule(task):
    """A rule must bring something new: 2 % of its variation is outside the span of the model.

    This can be known in advance for the rules of one condition. Longer rules are then tested in
    groups, in float32 first. Here most of them soon bring nothing new, because 5 columns of 2
    values make only 32 kinds of rows.
    """
    problem, steps = grown_path(task, n_rules=20, two_values=True)
    P = problem.memberships
    for step in steps:
        outside = np.sum(P**2, axis=0) - np.sum((step.span @ P) ** 2, axis=0)
        new = outside > 0.02 * len(P) * P.var(axis=0)
        assert_as_good(problem, step, plain_search(problem, step, novel=new))


# Regression: the rows of ``projector`` never change when a rule joins the model,
# they only grow in number, so the products with the earlier rows can be kept.


def test_search_with_error_bounds_finds_an_equal_rule(monkeypatch):
    """Kept products are rounded: either their error bounds settle the choice, or it gives up."""
    monkeypatch.setattr(search_module, "CERT_KMIN", 1)  # it usually starts after 31 rules
    problem, steps = grown_path("regression", missing=True)
    kept = _CertProj(problem.context[2], problem.context[1])
    settled = 0
    for step in steps:
        before = kept.n_settled
        try:
            found = plain_search(problem, step, cert=kept)
        except _CertFail:
            continue
        settled += kept.n_settled > before
        assert_as_good(problem, step, found)
    assert settled > 0


def test_search_with_kept_products_finds_an_equal_rule():
    problem, steps = grown_path("regression", missing=True)
    kept = _IncProj(problem.context[2], None)
    for step in steps:
        kept.Ut = step.projector
        kept.p1 = np.sum((step.projector @ problem.memberships) ** 2, axis=0)
        assert_as_good(problem, step, plain_search(problem, step, inc=kept))


def ramp_basis(problem):
    """The ramps as sums of a few unit ramps, one between each two neighbouring bounds."""
    return _hat_design(problem.X, problem.memberships, problem.labels)


@pytest.mark.parametrize("missing", [False, True])
def test_ramp_basis_gives_back_every_condition(missing):
    problem = make_problem("regression", missing)
    basis, _, coefficients, _ = ramp_basis(problem)
    assert basis.shape[1] < problem.memberships.shape[1] / 2
    np.testing.assert_allclose(
        basis @ coefficients.toarray(), problem.memberships, rtol=0, atol=1e-9
    )


def test_search_with_kept_products_in_the_ramp_basis_finds_an_equal_rule():
    problem, steps = grown_path("regression", missing=True)
    P, P2, _, columns, coverage, low, high = problem.context
    kept = _HatInc(ramp_basis(problem), P2)
    for step in steps:
        found = _search_hinc(
            P, P2, coverage, columns, step.g, step.projector, step.span, step.noise,
            problem.alpha, 3, low, high, step.rules, kept,
        )  # fmt: skip
        assert_as_good(problem, step, found)


# Classification: the row weights h change at every step, so nothing can be kept. The ramp basis
# makes the products smaller, and the last level stops early if no long rule can win.


@pytest.mark.parametrize("variant", ["matrix", "matrix, bounds in the ramp basis", "ramp basis"])
def test_search_that_stops_early_finds_an_equal_rule(variant):
    problem, steps = grown_path("binary", missing=True)
    basis, basis32, coefficients, tables = ramp_basis(problem)
    options = {
        "matrix": {},
        "matrix, bounds in the ramp basis": {"chb": (basis, basis32, coefficients, tables)},
        "ramp basis": {"hb": (basis, basis32, coefficients), "haux": tables},
    }[variant]
    assert {len(step.rule) for step in steps} >= {1, 3}  # the long rule loses, or wins
    for step in steps:
        assert_as_good(problem, step, plain_search(problem, step, bar_skip=True, **options))


@pytest.mark.parametrize("many_rows", [False, True])
def test_search_in_the_ramp_basis_only_finds_an_equal_rule(many_rows, monkeypatch):
    if many_rows:  # it then works in float32, and leaves out the rows where a rule is 0
        monkeypatch.setattr(search_module, "BIG_ROWS", 0)
    problem, steps = grown_path("binary")
    basis = ramp_basis(problem)
    assert {len(step.rule) for step in steps} >= {1, 3}
    for step in steps:
        found = plain_search(problem, step, search=_search_hb, hb=basis, bar_skip=True)
        assert_as_good(problem, step, found)


# Many rows. Above 3000 rows (regression) or from 10,000 rows (classification), other functions grow
# the rules. Lower limits select them on a small table.


def set_limits(monkeypatch, **limits):
    """Change constants of ``_config.py`` in every module that imports them."""
    changed = set()
    for module in pkgutil.iter_modules(rampboost._core.__path__, "rampboost._core."):
        module = importlib.import_module(module.name)
        for name, value in limits.items():
            if hasattr(module, name):
                monkeypatch.setattr(module, name, value)
                changed.add(name)
    assert changed == set(limits)


def assert_best_at_every_step(problem, rules, n_given=0):
    """Each rule is as good as the one that the plain search adds to the rules before it."""
    memberships = [np.prod(problem.memberships[:, rule], axis=1) for rule in rules]
    Q = np.column_stack([np.ones(len(problem.y)), *memberships])
    for k in range(n_given, len(rules)):
        step = search_inputs(problem, rules[:k], Q[:, : k + 1])
        _, best, _ = plain_search(problem, step)
        assert exact_score(problem, step, rules[k]) == pytest.approx(
            exact_score(problem, step, best), rel=1e-4
        )


@pytest.mark.parametrize("little_memory", [False, True])
def test_every_step_adds_the_best_rule_in_classification(monkeypatch, little_memory):
    set_limits(monkeypatch, BIG_ROWS=50)
    problem = make_problem("binary", missing=True)
    basis = ramp_basis(problem)
    if little_memory:  # the memberships are then stored once and read by rows
        rows = np.arange(len(problem.y))
        context, basis = _lean_context(
            problem.cfg, problem.memberships.T, basis, rows, problem.columns
        )
        Q = np.ones((len(rows), 12), order="F")
        path = _grow_lean(
            problem.cfg, context, problem.y, 3, 10, problem.alpha, basis, lambda k: Q[:, :k]
        )
    else:
        path = _grow_steps(problem.cfg, problem.context, problem.y, 3, 10, problem.alpha, basis)
    rules = list(path)
    assert len(rules) == 10
    assert_best_at_every_step(problem, rules)


def test_every_step_adds_the_best_rule_when_a_regression_path_is_continued():
    problem = make_problem("regression", missing=True)
    start = [(0,), (1,)]
    arguments = (problem.cfg, problem.context, problem.y, [3] * 10, problem.alpha)
    rules = _grow(*arguments, start=start, many_rows=True)
    assert (rules[:2], len(rules)) == (start, 10)
    assert_best_at_every_step(problem, rules, n_given=2)


@pytest.mark.parametrize("missing", [False, True])
def test_same_regression_model_with_the_functions_for_many_rows(monkeypatch, missing):
    problem = make_problem("regression", missing)
    model = RampBoostRegressor(max_rules=6).fit(problem.X, problem.y)
    set_limits(monkeypatch, BIG_REG_ROWS=50)
    other = RampBoostRegressor(max_rules=6).fit(problem.X, problem.y)
    predicted = model.predict(problem.X)
    np.testing.assert_allclose(
        other.predict(problem.X), predicted, rtol=0, atol=1e-5 * predicted.std()
    )


@pytest.mark.parametrize("memory", [None, 0.0])
def test_as_good_a_classifier_with_the_functions_for_many_rows(monkeypatch, memory):
    """The two classifiers can differ, because here the package uses both ``high`` and ``low``."""
    problem = make_problem("binary")

    def log_loss():
        model = RampBoostClassifier(max_rules=6).fit(problem.X, problem.y)
        F = model.decision_function(problem.X)
        return np.mean(np.logaddexp(0, F) - problem.y * F)

    loss = log_loss()
    assert loss < 0.65  # it would be 0.69 without any rule
    set_limits(monkeypatch, BIG_ROWS=50, **({} if memory is None else {"ES_MEM": memory}))
    assert log_loss() == pytest.approx(loss, abs=0.05)
