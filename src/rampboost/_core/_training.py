"""What the steps of one fit share: the training data, and the choices made so far."""

from dataclasses import dataclass, field

import numpy as np

from ._config import HATS_MAX, VOCABS
from ._hat import _big_hb, _hat_design
from ._labels import _build_labels, _context, _Ctx, _layout, _rule_matrix
from ._validation import _path_losses


class _Training:
    """The rows, the folds and the candidate conditions of one fit (labels, in ``_labels.py``).

    ``conditions`` lists the candidates of both vocabularies, each one as ``(column, kind, a, b,
    membership of a missing value)``. The other tables have one entry per vocabulary v, for its
    own candidates:

    - ``numbers[v]``: their places in ``conditions``;
    - ``columns[v]``: their columns in X;
    - ``memberships[v]``: a matrix, rows x candidates.

    A rule is a tuple of columns of ``memberships[v]``. ``folds`` is a list of pairs: the training
    rows and the held-out rows.
    """

    def __init__(self, cfg, X, y, folds, many_rows):
        self.cfg = cfg
        self.task = cfg.task
        self.X = X
        self.y = y
        self.folds = folds
        self.many_rows = many_rows
        self.conditions, memberships, self.numbers = _build_labels(X)
        self.vocabularies = [v for v in VOCABS if self.numbers[v].size > 0]
        self.memberships = {v: memberships[:, self.numbers[v]] for v in self.vocabularies}
        columns = np.array([condition[0] for condition in self.conditions], dtype=int)
        self.columns = {v: columns[self.numbers[v]] for v in self.vocabularies}
        self.row_curvature = 1.0
        if self.task == "binary":
            share = float(np.clip(np.mean(y), 0.01, 0.99))
            self.row_curvature = share * (1.0 - share)

    def curvature(self, n_rows):
        """The curvature of the loss over some rows, before any rule. Times a penalty ratio, it
        gives a penalty."""
        return n_rows * self.row_curvature

    def described(self, vocabulary):
        """The conditions of one vocabulary, in the order of its other tables."""
        return [self.conditions[int(number)] for number in self.numbers[vocabulary]]

    def layout(self, vocabulary, rules):
        """The tables that ``_refine_path`` needs to move the ends of the ramps."""
        numbers = self.numbers[vocabulary]
        return _layout(rules, lambda place: self.conditions[int(numbers[place])])

    def context(self, vocabulary, rows=None):
        """What the search for rules needs to know about the candidates, on some of the rows."""
        X, memberships = self.X, self.memberships[vocabulary]
        if rows is not None:
            X, memberships = X[rows], memberships[rows]
        context = _Ctx(_context(self.cfg, memberships, self.columns[vocabulary]))
        if self.many_rows:
            described = self.described(vocabulary)
            basis = _hat_design(X, memberships, described)
            if basis[0].shape[1] <= HATS_MAX * len(described):
                context.hb = basis
        return context

    def ramp_basis(self, vocabulary, context, rows=None):
        """Classification with many rows: the basis that makes the search faster, or None."""
        X = self.X if rows is None else self.X[rows]
        return _big_hb(self.cfg, X, context[0], self.numbers[vocabulary], self.conditions)

    def losses(self, vocabulary, rules, fold, max_rules=None):
        """Held-out loss of the first k rules with each penalty ratio: ``losses[k - 1, ratio]``."""
        train, held_out = self.folds[fold]
        R = _rule_matrix(self.memberships[vocabulary], rules)
        curvature = self.curvature(len(train))
        y = self.y
        return _path_losses(
            self.cfg, R[train], y[train], R[held_out], y[held_out], curvature, max_rules
        )


@dataclass
class _Choices:
    """What the cross-validation has chosen so far. Each step of the fit reads it and adds to it."""

    vocabulary: int
    depth: int  # most conditions in a rule
    size: int  # number of rules in the folds
    ratio: float  # penalty ratio of the weights
    fold_rules: list  # the rules of each fold
    # Longer paths
    late_depth: int  # most conditions in the rules that they add
    final_size: int  # number of rules on all rows
    extended: bool = False
    # Swaps
    swaps: bool = False
    # Ends of the ramps
    refine_steps: int = 0  # steps of the optimiser; 0 leaves the ends alone
    refine_checks: tuple = ()  # the numbers of steps that were compared
    fold_ends: list = field(default_factory=list)  # per fold: None, or (layout, ends per check)


@dataclass
class _Formulas:
    """What ``_SlopeSelector.run`` returns: the linear formulas chosen by cross-validation.

    In the tables, a form is a pair: what the slopes multiply (``RAW``, ``RANK`` or ``BOTH``), and
    whether it is centred. A choice is a number: 0 for no slopes, else 1 + the place of its
    penalty ratio in ``slope_grid``.
    """

    weight_factor: float  # multiplies the penalty of the weights
    approximate: dict  # per form: places in ``used_folds`` with less precise outputs
    dual_folds: dict  # per form: folds with less precise outputs too
    used_folds: list  # the folds that have rules
    outputs: dict  # outputs[form][place in used_folds][choice]: held-out predictions
    choose_again: bool  # whether the penalty of the slopes is chosen again on all rows
    choices: dict  # choices[form][0]: the best choice
    form: tuple
    lowest_factor: float  # with choose_again: the lowest factor to try for this penalty
    ratio: float | None  # penalty ratio of the slopes; None if the rules have no slopes
    designs: dict  # designs[fold]: what ``_tsk_exact`` needs to compute an output again
