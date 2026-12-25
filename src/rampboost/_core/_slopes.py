"""Choose the linear formulas at the end of the rules, by cross-validation.

With a linear formula, a rule k adds m_k(x) (w_k + v_k'z(x)) to the output instead of m_k(x) w_k
(see ``_conclusions.py``). Three questions are answered here, for all rules together:

- what are the inputs z(x)? A form is a pair: ``RAW``, ``RANK`` or ``BOTH`` (the columns, their
  ranks, or both), and whether each rule first subtracts the mean of the inputs over its rows.
  This makes 6 forms;
- how large is the penalty on the slopes v? ``slope_grid`` lists 10 ratios, from weak to strong;
- are the formulas worth it at all?

The rules do not change: each fold keeps those that were found on its training rows, and only the
weights and slopes are fitted. ``losses[form][place][choice]`` is the loss on the held-out rows of
a fold. ``place`` is the place of the fold in the list of those that have rules. Choice 0 is the
model without slopes, and choice c > 0 has the penalty ratio ``slope_grid[c - 1]``.

    1. For each form (``pick_of``): keep the choices whose total loss is lower than that of choice 0
       by more than a share ``SLOPE_TOL``, and whose loss is lower in a share ``SLOPE_WIN`` of the
       folds or more. Find the lowest total. Take the strongest penalty whose total is at most a
       share ``SLOPE_SE`` above it: the slopes are smaller, for about the same loss.
    2. Between forms (``pick_among``): take the lowest total. A form can beat the plain columns,
       ``PLAIN``, only if its loss is also lower in a share ``FORM_WIN`` of the folds or more.

Three ways to do less work, with the same choice at the end:

- a penalty that has lost to choice 0 in too many folds to be chosen is not fitted any more. In
  classification, it still is if a weaker penalty can win, because each solution is the first guess
  for the next one. In regression, all penalties are fitted if ``lowest_factor`` needs them;
- in classification, a form is dropped once it has lost to ``PLAIN`` in too many folds;
- in regressions with many rows, the losses come from systems solved in float32, with a margin for
  their error. A comparison that is closer than this margin raises ``_Unsure``: the losses are then
  computed again in float64.
"""

import math
from dataclasses import dataclass

import numpy as np

from ._conclusions import (
    _centres,
    _dual_solve,
    _formula_losses,
    _klr,
    _plr,
    _plr_b,
    _rank_stats,
    _slope_gram,
    _slope_inputs,
    _tsk_design,
    _tsk_pen,
    _z_stats,
)
from ._config import (
    BIG_ROWS,
    CENTRES,
    EXTRAP_MIN,
    EXTRAP_REPS,
    FOLD_PRIMAL_RATIO,
    FOLD_SLOW_BIG,
    FOLD_TOL_BIG,
    FORM_WIN,
    KLR_SLOW,
    KLR_TOL,
    PEN0,
    RAW,
    SLOPE_FORMS,
    SLOPE_SE,
    SLOPE_TOL,
    SLOPE_WIN,
    TRANSFER_MAX_N,
)
from ._labels import _moved_designs, _rule_matrix
from ._linalg import _float32_margin
from ._loss import _bias0, _loss, _penalties, _refit
from ._trackers import _Unsure
from ._training import _Formulas

PLAIN = (RAW, False)


@dataclass
class _RuleFold:
    """A fold and its model without slopes."""

    number: int  # its place in the list of all folds
    train: np.ndarray  # rows
    held_out: np.ndarray
    # Memberships of the training rows and of the held-out rows, then ``_z_stats`` and
    # ``_rank_stats`` of the training rows
    design: tuple
    theta: np.ndarray  # the intercept and the weights
    loss: float  # on the held-out rows


class _SlopeSelector:
    """The losses of all forms and penalties, and the choice between them."""

    def __init__(self, training, choices, leave_one_out):
        self.training = training
        self.cfg = training.cfg
        self.ratio = choices.ratio
        regression = training.task == "regression"
        self.after_leave_one_out = choices.extended and leave_one_out
        # On few rows, a penalty chosen on the rows of a fold can be too strong for all rows. After
        # paths grown with leave-one-out errors, it is chosen again there: see ``lowest_factor``.
        few_rows = len(training.y) <= TRANSFER_MAX_N
        self.choose_again = regression and self.after_leave_one_out and few_rows
        self.fast = training.many_rows and not self.choose_again
        self.forms = [(inputs, centred) for inputs in SLOPE_FORMS for centred in CENTRES]
        self.folds = []
        self.losses = {form: [] for form in self.forms}
        self.outputs = {form: [] for form in self.forms}  # held-out outputs, or None
        self.errors = {form: [] for form in self.forms}  # margins of the losses, 0 if exact
        self.lost = {form: np.zeros(len(self.cfg.slope_grid)) for form in self.forms}
        self.picks = {}  # form -> (its best choice, its losses, their margins)

    def run(self, choices):
        """Compare all forms and penalties. Returns a ``_Formulas``."""
        formulas = _Formulas(self.choose_again)
        regression = self.training.task == "regression"
        if not self.cfg.slope_grid or not (regression or self.cfg.binary_slopes):
            return formulas
        self.cfg.monitor.step("trying linear formulas")
        self.folds = [
            self.start_fold(number, choices)
            for number, rules in enumerate(choices.fold_rules)
            if rules
        ]
        if not self.folds:
            return formulas
        dropped = set()
        if regression:
            self.fit_regressions()
        else:
            dropped = self.fit_classifications()
        for form in self.forms:
            if form not in dropped:
                choice = self.sure_pick(form)
                if choice > 0:
                    self.picks[form] = (choice, *self.tables(form))
        form = self.sure_among(self.forms, PLAIN)
        if form is None:
            return formulas
        choice = self.picks[form][0]
        formulas.form = form
        formulas.ratio = float(self.cfg.slope_grid[choice - 1])
        if self.choose_again and len(self.folds) == len(self.training.folds):
            formulas.lowest_factor = self.lowest_factor(form)
        if not self.after_leave_one_out:
            formulas.outputs = self.exact_outputs(form, choice)
        return formulas

    # ---- The losses

    def penalty(self, ratio, n_rows):
        """The penalty for a ratio and a number of training rows."""
        return ratio * n_rows * self.training.row_curvature

    def start_fold(self, number, choices):
        """The memberships of a fold, and its model without slopes."""
        training, y = self.training, self.training.y
        train, held_out = training.folds[number]
        rules, ends = choices.fold_rules[number], choices.fold_ends[number]
        if choices.refine_steps > 0 and ends is not None:
            layout, ends_after = ends
            a, b = ends_after[choices.refine_checks.index(choices.refine_steps)]
            designs = _moved_designs(training.X, layout, a, b, train, held_out)
            M, M_held_out = (Q[:, 1:] for Q in designs)
        else:
            memberships = _rule_matrix(training.memberships[choices.vocabulary], rules)
            M, M_held_out = memberships[train], memberships[held_out]
        Q, Q_held_out = (np.column_stack([np.ones(len(part)), part]) for part in (M, M_held_out))
        penalties = _penalties(Q.shape[1], self.penalty(self.ratio, len(train)))
        start = np.zeros(Q.shape[1])
        start[0] = _bias0(self.cfg, y[train])
        theta = _refit(self.cfg, Q, y[train], penalties, start)
        loss = _loss(self.cfg, y[held_out], Q_held_out @ theta)
        X_train = training.X[train]
        design = (M, M_held_out, _z_stats(X_train), _rank_stats(X_train))
        return _RuleFold(number, train, held_out, design, theta, loss)

    def can_win(self, form):
        """Which penalties of a form can still beat choice 0 in enough folds."""
        return (len(self.folds) - self.lost[form]) / len(self.folds) >= SLOPE_WIN

    def record(self, form, fold, results, rounded=False):
        """Write what was fitted in a fold: ``results[choice]`` is (loss, held-out outputs)."""
        n_choices = 1 + len(self.cfg.slope_grid)
        losses, errors = np.full(n_choices, np.inf), np.zeros(n_choices)
        losses[0] = fold.loss
        outputs = [None] * n_choices
        for choice, (loss, output) in results.items():
            if np.isfinite(loss):
                losses[choice], outputs[choice] = loss, output
                errors[choice] = _float32_margin(loss, output) if rounded else 0.0
        self.losses[form].append(losses)
        self.outputs[form].append(outputs)
        self.errors[form].append(errors)
        self.lost[form] += ~(losses[1:] < losses[0])

    def fit_regressions(self):
        """All forms in one fold, then in the next one."""
        n_folds = len(self.training.folds)
        for fold in self.folds:
            self.cfg.monitor.step(f"linear formulas: fold {fold.number + 1} of {n_folds}")
            for form in self.forms:
                # ``lowest_factor`` needs the losses of all penalties.
                useful = self.choose_again | self.can_win(form)
                choices = (1 + np.flatnonzero(useful)).tolist()
                rounded = self.fast
                results = self.fit_regression(fold, form, choices, fast=rounded)
                if rounded and any(
                    not abs(loss - fold.loss) > _float32_margin(loss, output)
                    for loss, output in results.values()
                ):
                    # Too close to choice 0 to say which one is better
                    rounded = False
                    results = self.fit_regression(fold, form, choices)
                self.record(form, fold, results, rounded)

    def fit_regression(self, fold, form, choices, fast=False):
        """``{choice: (loss, held-out outputs)}``. With ``fast``, in float32 and then corrected."""
        training = self.training
        rows = (fold.train, fold.held_out)
        ratios = (self.ratio, training.row_curvature)
        arguments = (self.cfg, training.X, training.y, rows, fold.design, form, choices, *ratios)
        return _formula_losses(*arguments, fast) if choices else {}

    def fit_classifications(self):
        """All folds with one form, then with the next one. Returns the forms that were dropped.

        A form is dropped when each of its penalties has a higher loss than the choice of ``PLAIN``
        in so many folds that ``pick_among`` cannot take it.
        """
        dropped = set()
        reference = None
        n_folds = len(self.folds)
        for number, form in enumerate(self.forms):
            self.cfg.monitor.step(f"linear formulas: form {number + 1} of {len(self.forms)}")
            lost = np.zeros(len(self.cfg.slope_grid))
            for place, fold in enumerate(self.folds):
                useful = np.flatnonzero(self.can_win(form))
                results = self.fit_classification(fold, form, useful[0]) if useful.size else {}
                if any(loss == fold.loss for loss, _ in results.values()):
                    # The fit did not move from its first guess, the model without slopes: the
                    # slopes change nothing in this fold. For example, S is 0 if X has one column
                    # and the only rule is "x is missing". A fit from another first guess gives the
                    # same model up to rounding, and rounding decides which of the two losses is
                    # lower.
                    results = self.fit_classification(fold, form, useful[0], from_zero=True)
                self.record(form, fold, results)
                if reference is not None:
                    lost += self.losses[form][place][1:] > reference[place]
                    if np.all((n_folds - lost) / n_folds < FORM_WIN):
                        dropped.add(form)
                        break
            if form == PLAIN:
                choice = self.sure_pick(form)
                if choice > 0:
                    reference = [losses[choice] for losses in self.losses[form]]
        return dropped

    def fit_classification(self, fold, form, weakest, from_zero=False):
        """``{choice: (loss, held-out outputs)}``, for the penalties from place ``weakest`` on.

        The strongest penalty comes first. By columns, the fit starts from the model without slopes,
        which is the closest to this solution, or from weights of 0 with ``from_zero``, which also
        computes the Hessians in float64. By rows, it always starts from 0. Each solution is the
        first guess for the next penalty.

        The limit between a fit by columns and by rows is higher than for a single fit
        (``FOLD_PRIMAL_RATIO``, not ``PRIMAL_RATIO``), because the products Q'HQ also serve for the
        next penalties.
        """
        X, y, grid = self.training.X, self.training.y, self.cfg.slope_grid
        y_train, y_held_out = y[fold.train], y[fold.held_out]
        M, M_held_out, zstats, rstats = fold.design
        inputs, centred = form
        Z = _slope_inputs(X[fold.train], inputs, zstats, rstats)
        Z_held_out = _slope_inputs(X[fold.held_out], inputs, zstats, rstats)
        C = _centres(M, Z) if centred else None
        (n, n_rules), n_inputs = M.shape, Z.shape[1]
        alpha = self.penalty(self.ratio, n)
        penalties = [(place + 1, self.penalty(ratio, n)) for place, ratio in enumerate(grid)]
        penalties = penalties[weakest:][::-1]
        results = {}
        if 1 + n_rules + n_rules * n_inputs <= FOLD_PRIMAL_RATIO * n:
            Q, Q_held_out = _tsk_design(M, Z, C), _tsk_design(M_held_out, Z_held_out, C)
            many_rows = len(y) >= BIG_ROWS
            limits = (FOLD_TOL_BIG, FOLD_SLOW_BIG) if many_rows else (KLR_TOL, KLR_SLOW)
            theta = None if from_zero else np.append(fold.theta, np.zeros(n_rules * n_inputs))
            products = None
            for choice, lam in penalties:
                pen = _tsk_pen(n_rules, n_inputs, alpha, lam)
                if from_zero:
                    theta = _plr(Q, y_train, pen, theta)
                    output = Q_held_out @ theta
                    loss = _loss(self.cfg, y_held_out, output)
                else:
                    theta, output, loss, products = _plr_b(
                        Q, y_train, pen, theta, products, Q_held_out, y_held_out, *limits
                    )
                results[choice] = (loss, output)
            return results
        # By rows (see the top of ``_conclusions.py``): G = G_weights + S S' / lam. Only the last
        # term changes with the penalty.
        G_weights = 1.0 / PEN0 + M @ M.T / alpha
        G_weights_held_out = 1.0 / PEN0 + M_held_out @ M.T / alpha
        SS = _slope_gram(M, Z, M, Z, C)
        SS_held_out = _slope_gram(M_held_out, Z_held_out, M, Z, C)
        a = None
        for choice, lam in penalties:
            a = _klr(G_weights + SS / lam, y_train, a)
            output = (G_weights_held_out + SS_held_out / lam) @ a
            results[choice] = (_loss(self.cfg, y_held_out, output), output)
        return results

    def compute_again(self, form):
        """Replace the rounded losses of a form by exact ones."""
        for place, fold in enumerate(self.folds):
            rounded = np.flatnonzero(self.errors[form][place]).tolist()
            results = self.fit_regression(fold, form, rounded)
            for choice, (loss, output) in results.items():
                self.losses[form][place][choice] = loss
                self.outputs[form][place][choice] = output
                self.errors[form][place][choice] = 0.0

    def exact_outputs(self, form, choice):
        """The held-out outputs of one choice, for each fold that has rules."""
        outputs = {}
        for place, fold in enumerate(self.folds):
            output = self.outputs[form][place][choice]
            if self.errors[form][place][choice] > 0.0:
                _, output = self.fit_regression(fold, form, [choice])[choice]
            outputs[fold.number] = output
        return outputs

    # ---- The choice

    def tables(self, form):
        """The losses of a form and their margins, folds x choices."""
        return np.array(self.losses[form]), np.array(self.errors[form])

    def pick_of(self, losses, errors=None):
        """Choose a penalty for one form (step 1 above). Returns a choice, 0 for no slopes.

        With ``errors``, raises ``_Unsure`` if a comparison is closer than the margins.
        """
        sure = errors is not None
        total = losses.sum(axis=0)
        margin = errors.sum(axis=0) if sure else np.zeros(len(total))
        bar = total[0] * (1.0 - SLOPE_TOL)
        wins = np.mean(losses < losses[:, :1], axis=0) >= SLOPE_WIN
        wins[0] = False
        if sure and np.any(wins & (np.abs(total - bar) <= margin)):
            raise _Unsure
        good = np.flatnonzero(wins & (total < bar))
        if good.size == 0:
            return 0
        best = good[np.argmin(total[good])]
        others = good[good != best]
        if sure and np.any(np.abs(total[others] - total[best]) <= margin[others] + margin[best]):
            raise _Unsure
        # The place of a choice grows with its penalty.
        bar = total[best] * (1.0 + SLOPE_SE)
        for choice in others[others > best][::-1]:
            if sure and abs(total[choice] - bar) <= margin[choice] + 2.0 * margin[best]:
                raise _Unsure
            if total[choice] <= bar:
                return int(choice)
        return int(best)

    def sure_pick(self, form):
        """``pick_of``, on exact losses if the rounded ones do not decide."""
        losses, errors = self.tables(form)
        if not self.fast:
            return self.pick_of(losses)
        try:
            return self.pick_of(losses, errors)
        except _Unsure:
            self.compute_again(form)
            return self.pick_of(self.tables(form)[0])

    def pick_among(self, forms, base, sure=False):
        """Choose a form (step 2 above) among ``self.picks``, starting from ``base``. None if no
        form has a pick. With ``sure``, raises ``_Unsure`` like ``pick_of``."""
        chosen, lowest, margin = None, np.inf, 0.0
        if base in self.picks:
            choice, losses, errors = self.picks[base]
            reference, reference_error = losses[:, choice], errors[:, choice]
            chosen, lowest, margin = base, float(reference.sum()), float(reference_error.sum())
        for form in forms:
            if form == base or form not in self.picks:
                continue
            choice, losses, errors = self.picks[form]
            loss, error = losses[:, choice], errors[:, choice]
            if base in self.picks:
                both = error + reference_error
                surely = np.mean(loss < reference - both) >= FORM_WIN
                perhaps = np.mean(loss <= reference + both) >= FORM_WIN
                if sure and perhaps and not surely:
                    raise _Unsure
                if np.mean(loss < reference) < FORM_WIN:
                    continue
            total = float(loss.sum())
            if sure and abs(total - lowest) <= float(error.sum()) + margin:
                raise _Unsure
            if total < lowest:
                chosen, lowest, margin = form, total, float(error.sum())
        return chosen

    def sure_among(self, forms, base):
        """``pick_among``, on exact losses if the rounded ones do not decide."""
        if not self.fast:
            return self.pick_among(forms, base)
        try:
            return self.pick_among(forms, base, True)
        except _Unsure:
            picks, self.picks = self.picks, {}
            for form in picks:
                self.compute_again(form)
                losses, errors = self.tables(form)
                choice = self.pick_of(losses)
                if choice > 0:
                    self.picks[form] = (choice, losses, errors)
            return self.pick_among(forms, base)

    # ---- From the rows of a fold to all rows

    def lowest_factor(self, form):
        """How much lower the penalty ratio of the slopes could be on all rows than in the folds.

        The best ratio changes with the number of rows. ``self.losses`` tells which one is best for
        models fitted on the n_fold training rows of a fold. Here, models are fitted on random
        samples of n_fold * n_fold / n of these rows. The step between the two best ratios is then
        expected again from n_fold rows to n rows.

        Returns a factor for the chosen ratio, from ``EXTRAP_MIN`` to n_fold / n. The last value
        gives the same penalty as in the folds.
        """
        training, grid = self.training, self.cfg.slope_grid
        X, y, n = training.X, training.y, len(training.y)
        losses = np.sum(self.losses[form], axis=0)[1:]
        sample_losses = np.zeros(len(grid))
        inputs, centred = form
        for fold in self.folds:
            train, held_out = fold.train, fold.held_out
            M_train, M_held_out, zstats, rstats = fold.design
            Z_train = _slope_inputs(X[train], inputs, zstats, rstats)
            Z_held_out = _slope_inputs(X[held_out], inputs, zstats, rstats)
            size = int(max(min(round(len(train) * len(train) / float(n)), len(train)), 2))
            for repeat in range(EXTRAP_REPS):
                rng = np.random.default_rng([self.cfg.seed, 104729, fold.number, repeat])
                sample = np.sort(rng.permutation(len(train))[:size])
                M, Z = M_train[sample], Z_train[sample]
                C = _centres(M, Z) if centred else None
                alpha = self.penalty(self.ratio, size)
                G_weights, G_weights_held_out = M @ M.T / alpha, M_held_out @ M.T / alpha
                SS = _slope_gram(M, Z, M, Z, C)
                SS_held_out = _slope_gram(M_held_out, Z_held_out, M, Z, C)
                for place, ratio in enumerate(grid):
                    lam = self.penalty(ratio, size)
                    solved = _dual_solve(G_weights + SS / lam, y[train][sample], 0.0)
                    if solved is None:
                        sample_losses[place] = np.inf
                        continue
                    a, b = solved
                    output = (G_weights_held_out + SS_held_out / lam) @ a + b
                    sample_losses[place] += float(np.sum((y[held_out] - output) ** 2))
        highest = float(np.mean([len(fold.train) for fold in self.folds])) / n
        if not (np.all(np.isfinite(sample_losses)) and np.all(np.isfinite(losses))):
            return highest
        log_grid = np.log(np.array(grid, dtype=np.float64))
        step = _lowest_point(log_grid, losses) - _lowest_point(log_grid, sample_losses)
        return float(min(max(math.exp(step), EXTRAP_MIN), highest))


def _lowest_point(x, values):
    """Where a curve is lowest, from its ``values`` at the increasing points ``x``.

    This is the lowest point of the parabola through the lowest value and its two neighbours. If the
    lowest value is the first or the last one, it is its own place.
    """
    i = int(np.argmin(values))
    if i == 0 or i == len(values) - 1:
        return float(x[i])
    left, middle, right = (float(point) for point in x[i - 1 : i + 2])
    slope_left = (float(values[i]) - float(values[i - 1])) / (middle - left)
    slope_right = (float(values[i + 1]) - float(values[i])) / (right - middle)
    curvature = (slope_right - slope_left) / (right - left)
    if not curvature > 0.0:
        return middle
    lowest = 0.5 * (left + middle) - slope_left / (2.0 * curvature)
    return float(min(max(lowest, left), right))
