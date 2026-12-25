"""Grow a list of rules, one rule at a time: the plain version.

A rule has a membership ``m(x)``, from 0 to 1: how much row x meets its conditions. The model adds
up the rules::

    F(x) = b + m_1(x) w_1 + m_2(x) w_2 + ...

On the training rows this is a linear model. Column 0 of its matrix Q is all ones, column k holds
the memberships of rule k, and theta = (b, w_1, w_2, ...). Each step adds a column:

1. Compute the errors g and the curvature h of the loss at the current output F. In regression,
   ``g = y - F`` and ``h = 1``. In classification, ``g = y - p`` and ``h = p (1 - p)``, where
   ``p = 1 / (1 + exp(-F))``.
2. Search for the rule with the largest gain. For a candidate with memberships q::

       gain = (q'g)^2 / (q'Hq + alpha - b'A^-1 b)
       H = diag(h),  A = Q'HQ + penalties,  b = Q'Hq

   ``alpha`` is the penalty on the squares of the weights. In regression, the gain is the drop of
   the penalised squared error when the rule comes in and all weights are fitted again. In
   classification, half the gain is the drop of a quadratic approximation of the penalised log loss.
3. Add the rule, and fit all weights again.

The search needs ``b'A^-1 b`` for many candidates at once. With a Cholesky factor ``A = LL'`` and
``U' = L^-1 Q'H``, it is ``||U'q||^2``.

``_grow.py`` has faster versions of the same steps for special cases.
"""

import math

import numpy as np
from scipy.linalg import solve_triangular

from ._candidates import _CertFail, _CertProj, _IncProj
from ._config import LEV_MAX, LEV_POWER, NOVELTY_MIN, PEN0
from ._hat import _HatInc
from ._labels import _Ctx, _rule_matrix
from ._linalg import _gs_add, _ut
from ._loss import _bias0, _dispersion, _gh, _refit
from ._search import _search, _search_hinc


def _weight_penalties(n_weights, alpha):
    """The penalty of each weight: almost none for the intercept, alpha for the rules."""
    penalties = np.full(n_weights, alpha)
    penalties[0] = PEN0
    return penalties


class _Span:
    """Orthonormal vectors that span the columns of a model, extended with each new column."""

    def __init__(self, n_rows, capacity):
        self.vectors = np.empty((capacity, n_rows))
        self.vectors[0] = 1.0 / math.sqrt(n_rows)
        self.size = 1

    def basis(self):
        return self.vectors[: self.size]

    def add(self, column):
        """The new vector, or None if the column is a combination of the others."""
        size = self.size
        self.size = _gs_add(self.vectors, size, column)
        return self.vectors[size] if self.size > size else None


class _Novelty:
    """Which single conditions would still add something to the model.

    A condition would if at least ``NOVELTY_MIN`` of its variation is left once the columns of the
    model are regressed out. With q its memberships, and e_1, e_2... the vectors of the span, the
    variation is ``||q - mean(q)||^2`` and what is left is ``||q||^2 - sum of (e_i'q)^2``. That sum
    only gains a term when a rule comes in, so it is kept up to date for all conditions.
    """

    def __init__(self, ctx, span, rules):
        self.memberships, squares, _, _, coverage, _, _ = ctx
        total = squares.sum(axis=0)
        variation = total - coverage * coverage / len(squares)
        self.unused = variation > 1e-12 * np.maximum(total, 1e-300)
        for rule in rules:
            self._use(rule)
        self.limit = total - NOVELTY_MIN * variation
        projections = span.basis() @ self.memberships
        self.explained = np.einsum("kl,kl->l", projections, projections)

    def _use(self, rule):
        if len(rule) == 1:
            self.unused[rule[0]] = False

    def mask(self):
        return self.unused & (self.explained < self.limit)

    def add(self, rule, vector):
        """A rule came in. ``vector`` is what ``_Span.add`` returned for it."""
        self._use(rule)
        if vector is not None:
            self.explained = self.explained + (vector @ self.memberships) ** 2


def _leave_one_out(errors, Ut):
    """The error of each row in a ridge regression fitted without that row.

    It is ``errors[i] / (1 - l_i)``, where the leverage ``l_i = q_i'A^-1 q_i`` says how much row i
    pulls its own prediction. Leverages are capped at ``LEV_MAX``. A rule that only follows the
    noise of a few rows makes their errors small, but not their leave-one-out errors.

    The current columns cannot use the change of the errors: what they would explain of it is taken
    out, since ``UU'y`` are the fitted values of y.
    """
    leverage = np.einsum("ki,ki->i", Ut, Ut)
    held_out = errors * (1.0 - np.minimum(leverage, LEV_MAX)) ** LEV_POWER
    return held_out - Ut.T @ (Ut @ (held_out - errors))


def _depths(depth, n_first, late_depth, n_rules):
    """At most ``depth`` conditions in the first rules, then at most ``late_depth``."""
    return [depth if k < n_first else late_depth for k in range(n_rules)]


def _grow(
    cfg,
    ctx,
    y,
    depths,
    alpha,
    start=(),
    leave_one_out=False,
    track_novelty=False,
    many_rows=False,
):
    """The rules of ``start``, then new ones, up to ``len(depths)`` rules in all.

    A rule is a tuple of condition numbers. The list is shorter if no candidate is left with a
    positive gain.

    - ``ctx``: the memberships of the candidate conditions (see ``_context``).
    - ``depths[k]``: the largest number of conditions of rule k.
    - ``leave_one_out`` (regression): search with the errors of ``_leave_one_out``.
    - ``track_novelty``: update what ``_Novelty`` needs at each step instead of computing it again.
      Only rounding differs.
    - ``many_rows`` (regression): use ``_grow_many_rows``. Only rounding differs.
    """
    if many_rows:
        return _grow_many_rows(cfg, ctx, y, depths, alpha, start, leave_one_out, track_novelty)
    return [*start, *_new_rules(cfg, ctx, y, depths, alpha, start, leave_one_out, track_novelty)]


def _new_rules(cfg, ctx, y, depths, alpha, start=(), leave_one_out=False, track_novelty=False):
    """Yield the rules that ``_grow`` adds to ``start``, each one as soon as it is found."""
    Phi, Phi2, Phi32, var_of, cov1, min_cov, max_cov = ctx
    regression = cfg.task == "regression"
    chosen = set(start)
    Q = np.ones((len(y), 1))
    theta = np.array([_bias0(cfg, y)])
    span = _Span(len(y), 2 + max(len(depths), len(start)))
    if start:
        Q = np.column_stack([Q, _rule_matrix(Phi, start)])
        for column in Q.T[1:]:
            span.add(column)
        theta = np.append(theta, np.zeros(len(start)))
        theta = _refit(cfg, Q, y, _weight_penalties(Q.shape[1], alpha), theta)
    novelty = _Novelty(ctx, span, start) if track_novelty else None
    # Regression: keep the float32 products of earlier steps, with a bound on their error.
    shortcut = {"cert": _CertProj(Phi32, Phi2)} if regression else {"bar_skip": True}
    for depth in depths[len(start) :]:
        g, h = _gh(cfg, y, Q @ theta)
        Ut = _ut(Q, h, _weight_penalties(Q.shape[1], alpha))
        if leave_one_out and regression:
            g = _leave_one_out(g, Ut)
        candidates = (Phi, Phi2, Phi32, cov1, var_of)
        noise = _dispersion(cfg, g)
        limits = (alpha, depth, min_cov, max_cov, chosen)
        arguments = (*candidates, g, h, Ut, span.basis(), noise, *limits)
        novel = novelty.mask() if track_novelty else None
        try:
            best = _search(*arguments, novel=novel, **shortcut)
        except _CertFail:  # the bound was too wide to be sure of the best rule
            best = _search(*arguments, novel=novel)
        if best is None or not best[0] > 1e-12:
            return
        _, rule, memberships = best
        chosen.add(rule)
        Q = np.column_stack([Q, memberships])
        vector = span.add(memberships)
        if track_novelty:
            novelty.add(rule, vector)
        penalties = _weight_penalties(Q.shape[1], alpha)
        theta = _refit(cfg, Q, y, penalties, np.append(theta, 0.0))
        yield rule


def _grow_many_rows(cfg, ctx, y, depths, alpha, start, leave_one_out, track_novelty):
    """``_grow`` in regression, where each rule updates the last solution instead of a new fit.

    With ``A = Q'Q + penalties = LL'`` and ``U' = L^-1 Q'``, the fitted values are ``U z`` with
    ``z = U'y``. A new column q adds one row u to U'::

        v = U'q,  d^2 = q'q + alpha - v'v,  u = (q - U v) / d

    The weights are never needed. If rounding makes ``d^2`` useless, the plain version goes on.
    """
    Phi, Phi2, Phi32, var_of, cov1, min_cov, max_cov = ctx
    n = len(y)
    rules = list(start)
    chosen = set(rules)
    Q = np.ones((n, 1))
    if rules:
        Q = np.column_stack([Q, _rule_matrix(Phi, rules)])
    size = Q.shape[1]
    try:
        factor = np.linalg.cholesky(Q.T @ Q + np.diag(_weight_penalties(size, alpha)))
    except np.linalg.LinAlgError:
        return _grow(cfg, ctx, y, depths, alpha, rules, leave_one_out, track_novelty)
    capacity = size + max(len(depths) - len(rules), 0)
    U = np.empty((capacity, n))
    U[:size] = solve_triangular(factor, Q.T, lower=True, check_finite=False)
    z = np.empty(capacity)
    z[:size] = U[:size] @ y
    del Q, factor
    span = _Span(n, capacity + 1)
    for rule in rules:
        span.add(_rule_matrix(Phi, [rule])[:, 0])
    projections = U[:size] @ Phi
    # ||U'q||^2 for all conditions, and for the candidates of earlier steps
    explained = _IncProj(Phi32, np.einsum("kl,kl->l", projections, projections))
    del projections
    novelty = _Novelty(ctx, span, rules) if track_novelty else None
    ones = np.ones(n)
    basis = ctx.hb if isinstance(ctx, _Ctx) else None
    in_basis = _HatInc(basis, Phi2) if basis is not None else None
    for depth in depths[len(rules) :]:
        Ut = U[:size]
        g = y - _bias0(cfg, y) if size == 1 else y - Ut.T @ z[:size]
        if leave_one_out:
            g = _leave_one_out(g, Ut)
        explained.Ut = Ut
        noise = _dispersion(cfg, g)
        limits = (alpha, depth, min_cov, max_cov, chosen)
        novel = novelty.mask() if track_novelty else None
        if in_basis is not None:
            arguments = (Phi, Phi2, cov1, var_of, g, Ut, span.basis(), noise, *limits, in_basis)
            best = _search_hinc(*arguments, p1=explained.p1, novel=novel)
        else:
            arguments = (Phi, Phi2, Phi32, cov1, var_of, g, ones, Ut, span.basis(), noise, *limits)
            best = _search(*arguments, inc=explained, novel=novel)
        if best is None or not best[0] > 1e-12:
            break
        _, rule, memberships = best
        v = Ut @ memberships
        own = float(memberships @ memberships) + alpha
        left = own - float(v @ v)
        if not left > 1e-10 * own:
            return _grow(cfg, ctx, y, depths, alpha, rules, leave_one_out, track_novelty)
        rules.append(rule)
        chosen.add(rule)
        u = (memberships - Ut.T @ v) / math.sqrt(left)
        U[size] = u
        z[size] = float(u @ y)
        size += 1
        explained.p1 = explained.p1 + (u @ Phi) ** 2
        vector = span.add(memberships)
        if track_novelty:
            novelty.add(rule, vector)
    return rules
