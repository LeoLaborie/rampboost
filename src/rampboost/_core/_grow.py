"""Grow lists of rules in faster ways, and swap the rules of a finished list.

``_greedy.py`` explains what a path of rules is, and grows one in the plain way: search for the rule
with the largest gain, add it, fit all weights again. In classification, this file has three
shortcuts that find the same rules, up to rounding:

- one search for several paths. The cross-validation grows paths with at most 1, 2 and 3 conditions
  in a rule. They often begin with the same rules. A search goes through all sizes, so the one for 3
  conditions also finds the best rule with at most 1 or 2. ``_DepthFamily`` makes the paths share
  their searches for as long as they agree;
- one Cholesky factor for the search and for the fit that follows (``_refit_lag``), with many rows;
- products in a smaller basis than the memberships of all candidates (see ``_hat.py``).

In regression, ``_grow_inc`` makes a path longer.

``_swap`` corrects a finished list: a rule that was the best one when it came in may be of little
use once the others are there.
"""

from dataclasses import dataclass, field, replace

import numpy as np

from ._config import BIG_ROWS, MAX_SWAPS, SWAP_TOL, SWAP_TRY
from ._greedy import _depths, _grow_many_rows, _Novelty, _start_novelty
from ._hat import _HatInc
from ._labels import _Ctx, _rule_matrix
from ._linalg import _gs_add, _gs_basis, _spm, _ut, _ut_tri
from ._loss import _bias0, _dispersion, _gh, _objective, _penalties, _refit, _refit_lag
from ._search import _search, _search_hb, _search_hinc


def _usable(best):
    """What a search found, or None if its score is not above 0, up to rounding."""
    return best if best is not None and best[0] > 1e-12 else None


# ---- classification


@dataclass
class _PathState:
    """The rules of a path so far, and what the search for the next one needs.

    ``add`` returns a new state and leaves this one as it is, so several paths can share a state.
    """

    # The same in all states of a path
    cfg: object
    ctx: tuple  # the candidate conditions (see ``_context``)
    y: np.ndarray
    alpha: float  # penalty of the weights
    basis: tuple | None  # basis of the memberships (see ``_hat_design``)
    basis_for_bound: tuple | None  # a larger one, only used to end a search early
    in_basis: bool  # whether all products of the search go through ``basis``
    keep_factor: bool  # whether ``add`` uses the Cholesky factor of ``search``
    store: object  # None, or a function that gives the first k columns of Q in a shared table
    # The rules
    chosen: set
    Q: np.ndarray | None  # ones, then the memberships of each rule; None with ``store``
    QT: np.ndarray | None  # Q', stored row by row
    theta: np.ndarray  # the intercept and the weights
    span: np.ndarray  # orthonormal rows with the same span as the columns of Q
    novelty: _Novelty
    # Left by ``search`` for ``add``
    factor: list | None = field(default=None, init=False)

    def size(self):
        return len(self.theta) - 1

    def search(self, depth):
        """The best rule with at most 1, 2... ``depth`` conditions: a list of (score, rule,
        memberships). It is shorter if the search ends before."""
        n_columns = len(self.theta)
        Q = self.Q if self.store is None else self.store(n_columns)
        g, h = _gh(self.cfg, self.y, Q @ self.theta)
        penalties = _penalties(n_columns, self.alpha)
        if not self.in_basis:
            Ut = _ut(Q, h, penalties, QT=self.QT)
        elif self.keep_factor:
            Ut, *self.factor = _ut_tri(Q, h, penalties, keep=True)
        else:
            Ut = _ut_tri(Q, h, penalties, QT=self.QT)
        memberships, squares, memberships32, columns, coverage, min_cov, max_cov = self.ctx
        candidates = (memberships, squares, memberships32, coverage, columns)
        noise = _dispersion(self.cfg, g)
        limits = (self.alpha, depth, min_cov, max_cov, self.chosen)
        arguments = (*candidates, g, h, Ut, self.span, noise, *limits)
        levels = []
        options = {"novel": self.novelty.mask(), "levels": levels, "bar_skip": True}
        if self.in_basis:
            _search_hb(*arguments, self.basis, **options)
        elif self.basis is not None:
            _search(*arguments, self.basis[:3], haux=self.basis[3], **options)
        else:
            _search(*arguments, chb=self.basis_for_bound, **options)
        return levels

    def add(self, best):
        """The state with one more rule. ``best`` is one of the results of ``search``."""
        _, rule, memberships = best
        n_columns = len(self.theta) + 1
        if self.store is None:
            Q = np.column_stack([self.Q, memberships])
            QT = np.vstack([self.QT, memberships])
        else:
            Q, QT = self.store(n_columns), None
            Q[:, -1] = memberships
        penalties = _penalties(n_columns, self.alpha)
        start = np.append(self.theta, 0.0)
        if self.factor is None:
            theta = _refit(self.cfg, Q, self.y, penalties, start, QT=QT)
        else:
            theta = _refit_lag(self.cfg, Q, self.y, penalties, start, *self.factor)
        span = np.vstack([self.span, np.empty(len(self.y))])
        span = span[: _gs_add(span, len(self.span), memberships)]
        vector = span[-1] if len(span) > len(self.span) else None
        return replace(
            self,
            chosen=self.chosen | {rule},
            Q=Q if self.store is None else None,  # the table can move
            QT=QT,
            theta=theta,
            span=span,
            novelty=self.novelty.after(rule, vector),
        )


def _start_path(cfg, ctx, y, alpha, basis=None, basis_for_bound=None):
    """The state of a path without rules, for a classifier."""
    n = len(y)
    span = np.full((1, n), 1.0 / np.sqrt(n))
    in_basis = basis is not None and not basis[3]["own"].size
    return _PathState(
        cfg=cfg,
        ctx=ctx,
        y=y,
        alpha=alpha,
        basis=basis,
        basis_for_bound=basis_for_bound,
        in_basis=in_basis,
        keep_factor=n >= BIG_ROWS,
        store=None,
        chosen=set(),
        Q=np.ones((n, 1)),
        QT=np.ones((1, n)),
        theta=np.array([_bias0(cfg, y)]),
        span=span,
        novelty=_start_novelty(ctx, span),
    )


class _DepthFamily:
    """The paths of one vocabulary in one fold, one per limit on the number of conditions (depth).

    Paths with the same rules so far share one state. ``next`` searches once for all of them, up to
    the largest depth. Those that take the same rule then share the next state too.
    """

    def __init__(self, state, depths, max_rules):
        self.max_rules = max_rules
        self.states = {depth: state for depth in depths}  # without the paths that have ended
        self.waiting = {}  # depth -> a rule found by the search of another path; None: the end
        self.wanted = set(depths)  # the paths that the caller moves on at this step

    def next(self, depth):
        """The next rule of a path, or None if it has ended."""
        if depth in self.waiting:
            return self.waiting.pop(depth)
        state = self.states.get(depth)
        if state is None:
            return None
        together = [
            other
            for other in sorted(self.states)
            if self.states[other] is state
            and (other == depth or (other in self.wanted and other not in self.waiting))
        ]
        levels = state.search(max(together)) if state.size() < self.max_rules else [None]
        after = {}  # rule -> state
        for other in together:
            best = _usable(levels[min(other, len(levels)) - 1])
            if best is None:
                self.waiting[other] = None
                del self.states[other]
                continue
            self.waiting[other] = rule = best[1]
            if rule not in after:
                after[rule] = state.add(best)
            self.states[other] = after[rule]
        return self.waiting.pop(depth)

    def steps(self, depth):
        """Yield the rules of a path."""
        while (rule := self.next(depth)) is not None:
            yield rule


def _replay_steps(rules, path):
    """Yield the rules that a path has already given, then the next ones."""
    yield from list(rules)
    yield from path


def _path_steps(state, depth, max_rules):
    """Yield the rules of a path that shares nothing."""
    while state.size() < max_rules:
        state, rule = _step(state, depth)
        if rule is None:
            return
        yield rule


def _step(state, depth):
    """The next state and its new rule. A function, so that its large arrays do not live on while
    ``_path_steps`` waits."""
    best = _usable(state.search(depth)[-1])
    return (state, None) if best is None else (state.add(best), best[1])


def _grow_steps(cfg, ctx, y, depth, kmax, alpha, hb):
    """Yield the rules of a classifier with many rows: at most ``kmax``, with at most ``depth``
    conditions. ``hb`` is the basis of the memberships."""
    state = replace(_start_path(cfg, ctx, y, alpha, hb), in_basis=True)
    return _path_steps(state, depth, kmax)


def _grow_lean(cfg, ctx, y, depth, kmax, alpha, hb, store):
    """``_grow_steps`` with less memory, for the cross-validation.

    ``ctx`` and ``hb`` come from ``_lean_context``: the memberships of the candidates are not copied
    for each fold, and ``ctx`` has the sums of their squares only. ``store(k)`` gives the first k
    columns of Q, in a table that the caller owns. The columns of the rules are written there.
    """
    memberships, totals, _, *others = ctx
    H, tables = hb[0], hb[3]
    n = len(y)
    span = np.full((1, n), 1.0 / np.sqrt(n))
    novelty = _start_novelty(
        ctx, span, totals=totals, product=lambda rows: _spm(rows @ H, tables["CT"])
    )
    state = _PathState(
        cfg=cfg,
        ctx=(memberships, None, None, *others),
        y=y,
        alpha=alpha,
        basis=hb,
        basis_for_bound=None,
        in_basis=True,
        keep_factor=True,
        store=store,
        chosen=set(),
        Q=None,
        QT=None,
        theta=np.array([_bias0(cfg, y)]),
        span=span,
        novelty=novelty,
    )
    return _path_steps(state, depth, kmax)


# ---- regression


def _grow_inc(cfg, ctx, y, depth, kmax, alpha, start, depth2, switch):
    """Make a path longer, in regression: the rules of ``start``, then new ones, up to ``kmax``.

    The rules have at most ``depth`` conditions, then ``depth2`` from rule number ``switch`` on
    (counted from 0). This is ``_grow`` with the updates of ``_grow_many_rows``, for any number of
    rows.
    """
    n_first = kmax if switch is None else switch
    depths = _depths(depth, n_first, depth2, kmax)
    return _grow_many_rows(cfg, ctx, y, depths, alpha, start, False, False)


# ---- swaps


def _swap(cfg, ctx, y, rules, depth, alpha, hb=None):
    """Replace the weakest rules by better ones, for the same number of rules.

    One of the ``SWAP_TRY`` weakest rules leaves. The other weights are fitted again, the best new
    rule comes in, and all weights are fitted again. The swap is kept if the penalised loss on the
    training rows gets lower. This goes on until no swap is kept, or for ``MAX_SWAPS`` swaps.

    ``hb`` is the basis of the memberships, in classification with many rows. Returns the rules, new
    ones last.
    """
    rules = list(rules)
    if not rules:
        return rules
    penalties = _penalties(len(rules) + 1, alpha)
    Q = np.column_stack([np.ones(len(y)), _rule_matrix(ctx[0], rules)])
    start = np.zeros(len(rules) + 1)
    start[0] = _bias0(cfg, y)
    theta = _refit(cfg, Q, y, penalties, start)
    loss = _objective(cfg, Q, y, penalties, theta)
    for _ in range(MAX_SWAPS):
        for place in _weakest(cfg, Q, y, penalties, theta):
            others = np.array([k for k in range(len(theta)) if k != place + 1], dtype=int)
            Q_others = Q[:, others]
            theta_others = _refit(cfg, Q_others, y, penalties[others], theta[others])
            # The rule that leaves is still in ``rules``, so that it cannot come back.
            limits = (alpha, depth, set(rules))
            best = _best_to_add(cfg, ctx, y, Q_others, theta_others, penalties[others], limits, hb)
            if best is None:
                continue
            _, rule, memberships = best
            Q_new = np.column_stack([Q_others, memberships])
            theta_new = _refit(cfg, Q_new, y, penalties, np.append(theta_others, 0.0))
            loss_new = _objective(cfg, Q_new, y, penalties, theta_new)
            if loss_new < loss - SWAP_TOL * (1.0 + abs(loss)):
                del rules[place]
                rules.append(rule)
                Q, theta, loss = Q_new, theta_new, loss_new
                break
        else:
            break  # no swap was kept
    return rules


def _weakest(cfg, Q, y, penalties, theta):
    """The places of the ``SWAP_TRY`` rules whose loss would cost least, the cheapest first.

    If rule k leaves and the other weights are fitted again, the penalised loss goes up by

        theta_k^2 / (A^-1)_kk    A = Q'HQ + penalties

    in regression. In classification, this is twice the rise of a quadratic approximation.
    """
    _, h = _gh(cfg, y, Q @ theta)
    A = Q.T @ (Q * h[:, None]) + np.diag(penalties)
    try:
        inverse = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return []
    cost = theta[1:] ** 2 / np.maximum(np.diag(inverse)[1:], 1e-300)
    return np.argsort(cost)[:SWAP_TRY].tolist()


def _best_to_add(cfg, ctx, y, Q, theta, penalties, limits, basis):
    """The best rule to add to a model, as (score, rule, memberships), or None. ``limits`` holds the
    penalty of its weight, its largest number of conditions, and the rules that it cannot be."""
    memberships, squares, memberships32, columns, coverage, min_cov, max_cov = ctx
    alpha, depth, excluded = limits
    g, h = _gh(cfg, y, Q @ theta)
    span = _gs_basis(Q)
    limits = (_dispersion(cfg, g), alpha, depth, min_cov, max_cov, excluded)
    if basis is None and isinstance(ctx, _Ctx) and ctx.hb is not None:  # regression, many rows
        candidates = (memberships, squares, coverage, columns)
        sums = _HatInc(ctx.hb, squares)
        return _usable(_search_hinc(*candidates, g, _ut(Q, h, penalties), span, *limits, sums))
    candidates = (memberships, squares, memberships32, coverage, columns)
    skip = cfg.task == "binary"
    if basis is None:
        Ut = _ut(Q, h, penalties)
        return _usable(_search(*candidates, g, h, Ut, span, *limits, bar_skip=skip))
    Ut = _ut_tri(Q, h, penalties)
    return _usable(_search_hb(*candidates, g, h, Ut, span, *limits, basis, bar_skip=skip))
