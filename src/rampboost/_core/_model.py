"""The model, and the steps of ``fit`` from top to bottom.

Rule k has a membership m_k(x), from 0 to 1: the product of the memberships of its conditions. It
also has a weight w_k and, if linear formulas help, slopes v_k. The output for a row x is

    F(x) = b + sum of m_k(x) (w_k + v_k'z(x))

where z(x) holds the columns of x on a standard scale, their ranks, or both. In regression, F(x)
is the prediction. In classification, 1 / (1 + exp(-F(x))) is the probability of class 1.

A regression model can have two more parts, both built from rules:

    R(x) = a F(x) + c exp(F2(x))              F2 is a second model like F, fitted to log(y)
    prediction = s R(x) + t G(x)              G is a Gaussian process (see ``_kernel.py``)

``_fit_rules`` finds F. First, a cross-validation makes the choices, one after the other: the
number of rules, their penalty, and which improvements to use. Then the rules are searched again on
all rows with these choices. ``fit`` then tries the two other parts, on the same folds.

Main names:

- X, y: the training rows (n rows) and their targets, 0 or 1 in classification;
- M: the memberships, rows x rules. Q is M with a column of ones in front;
- Z: the values of z(x), rows x inputs;
- C: rules x inputs. Slopes can apply to z(x) - C[k] instead of z(x), which changes what the penalty
  on the slopes means;
- penalty: what multiplies the squares of the weights in the loss.
"""

import math

import numpy as np
from scipy.optimize import nnls

from ._conclusions import (
    _centres,
    _dual_ridge_coef,
    _dual_solve,
    _klr_exact,
    _lowest_point,
    _plr,
    _press,
    _primal,
    _rank_stats,
    _slope_gram,
    _slope_inputs,
    _tsk_design,
    _tsk_exact,
    _tsk_pen,
    _z_stats,
)
from ._config import (
    ALPHA_GEN,
    ALPHA_GRID,
    BIG_REG_ROWS,
    BIG_ROWS,
    COMPACT_TOL,
    EXTRAP_MIN,
    EXTRAP_REPS,
    GP_FOLD_ITER,
    GP_ITER,
    GP_NMAX,
    GP_PRIOR,
    GP_PROTO,
    GP_ROOM,
    GP_TRIM,
    GP_WMAX,
    HIGH,
    LOG_CLIP,
    LOG_TOL,
    LOG_WIN,
    MISSING,
    NUMERICAL_ERRORS,
    PEN0,
    PRESS_STEP,
    RAW,
    REFINE_TOL,
    REFINE_WIN,
    _counted,
)
from ._greedy import _depths, _grow
from ._grow import _grow_steps, _swap
from ._kernel import _gp_fit, _gp_stats, _gp_values
from ._labels import _cond_data, _cond_design, _cond_mu, _label_values, _rule_matrix
from ._linalg import _gemm_tile, _ridge_solve
from ._loss import _bias0, _f1_threshold, _penalties, _refit
from ._paths import _extend
from ._race import _cross_validate
from ._refine import _refine_path, _refined_loss
from ._rulebase import _compact, _compact_values
from ._slopes import _SlopeSelector
from ._training import _Choices, _Formulas, _Training
from ._validation import _folds, _heldout_loss, _oof_pipeline


class _RuleBooster:
    """One model. ``cfg`` is a ``_Settings``.

    ``fit`` sets these attributes:

    - ``specs_``: the conditions, as ``(column, kind, a, b, membership of a missing value)``;
    - ``rules_``: the rules, as tuples of places in ``specs_``;
    - ``bias_``, ``weights_``, ``slopes_``: b, w and v. ``slopes_`` is None without formulas;
    - ``form_``, ``zstats_``, ``rstats_``: how to compute z(x);
    - ``c_labels_``, ``c_rules_``, ``c_weights_``, ``c_bias_``: the same F with fewer rules, once
      the rules on the same columns are merged. None if this does not apply;
    - ``threshold_``: predict class 1 if F(x) is at least this value;
    - ``log_target_``: whether the exponential part is used. ``log_model_`` is F2, ``log_factor_``
      is c, ``add_weight_`` is a, and F2(x) is kept between ``log_lo_`` and ``log_hi_``;
    - ``gp_``: the Gaussian process G or None, and ``gp_w_ = (s, t)``;
    - ``n_rules_``: the number of rules of all parts together.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.task = cfg.task
        self.seed = cfg.seed
        # Rules
        self.big_reg_ = False  # regression with many rows
        self.loo_allowed = True  # leave-one-out errors in longer paths
        self.setting_ = None  # the chosen (vocabulary, depth)
        self.extended_ = False
        self.weak_ = False
        self.threshold_ = 0.0
        self.c_labels_ = None
        # Linear formulas
        self.slopes_ = None
        self.form_ = RAW
        self.centred_ = False
        self.zstats_ = None
        self.rstats_ = None
        # Exponential part. Its mode is "log" (it replaces F) or "stack" (it is added to F).
        self.log_target_ = False
        self.log_model_ = None
        self.log_mode_ = "log"
        self.add_weight_ = 0.0
        # Prototype rules
        self.gp_ = None
        self.gp_w_ = (1.0, 0.0)
        # Regression: held-out predictions, one array per fold, of F and then of R
        self.oof_ = None
        self.coof_ = None

    def fit(self, X, y, groups=None):
        """Fit all parts. ``groups``: rows of a group are never split by a fold."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        _gemm_tile.cache_clear()  # it depends on the number of threads of this fit
        folds = _folds(self.cfg, y, groups)
        self._fit_rules(X, y, folds)
        if self.oof_ is not None and not self.extended_ and np.all(np.isfinite(y)):
            self.coof_ = self.oof_
            if self.cfg.log_target and float(y.min()) > 0.0:
                self._try_exponential_part(X, y, folds)
            if self.cfg.gp_on:
                self._try_prototypes(X, y, folds)
        return self

    # ---- The rules and their weights: F

    def _fit_rules(self, X, y, folds, setting=None):
        """Fit F. ``setting`` is the (vocabulary, depth) to use. None: compare them all."""
        self.big_reg_ = self.task == "regression" and len(y) > BIG_REG_ROWS
        training = _Training(self.cfg, X, y, folds, self.big_reg_)
        # The mean of a constant target is rounded: the residuals are noise, not exact zeros.
        constant = self.task == "regression" and bool(np.all(y == y[0]))
        if constant or not training.vocabularies:
            self._store_constant(float(y[0]) if constant else _bias0(self.cfg, y))
            return
        step = self.cfg.monitor.step

        # Choices, on the held-out rows
        choices = self._choose_paths(training, setting)
        step("trying rule swaps")
        self._choose_swaps(training, choices)
        step("moving the ends of the ramps")
        self._choose_ends(training, choices)
        self._choose_threshold(training, choices)
        formulas = self._choose_formulas(training, choices)
        self._keep_held_out(training, choices, formulas)

        # The model, on all rows
        step("fitting the final rules on all rows")
        Q = self._find_rules(training, choices)
        self._fit_weights(training, choices, formulas, Q)
        self._merge_rules(X)

    def _store_constant(self, output):
        """The same output for all rows, with one rule of weight 0."""
        self.specs_ = [(0, HIGH, 0.0, 1.0, 0.5)]
        self.rules_ = [(0,)]
        self.weights_ = np.zeros(1)
        self.bias_ = output
        self.n_rules_ = 1

    # ---- Choices, on the held-out rows

    def _choose_paths(self, training, setting):
        """Choose the setting, the number of rules and their penalty (see ``_paths.py``)."""
        cfg = self.cfg
        settings = [(v, depth) for v in training.vocabularies for depth in cfg.depths]
        if setting in settings:
            settings = [setting]
        cfg.monitor.step(
            f"cross-validating rule paths: {len(training.y)} rows, "
            f"{_counted(len(training.conditions), 'candidate condition')}, "
            f"{_counted(len(settings), 'setting')}, {len(training.folds)} folds"
        )
        paths, (best, last, ratio, self.weak_) = _cross_validate(training, settings)
        self.setting_ = vocabulary, depth = settings[best]
        size = last + 1
        choices = _Choices(
            vocabulary=vocabulary,
            depth=depth,
            size=size,
            ratio=ALPHA_GRID[ratio],
            fold_rules=[rules[best][:size] for rules in paths.rules],
            late_depth=depth,
            final_size=size,
        )
        cfg.monitor.step(
            f"chosen: {_counted(size, 'rule')}, at most {_counted(depth, 'condition')} each"
        )
        _extend(training, paths, choices, best, ratio, self.loo_allowed)
        self.extended_ = choices.extended
        return choices

    def _choose_swaps(self, training, choices):
        """Swap the weakest rules of each fold for better ones (see ``_swap``). Keep the swaps if
        the held-out loss gets lower."""
        memberships = training.memberships[choices.vocabulary]
        y = training.y
        before = after = 0.0
        swapped = []
        for rules, (train, held_out) in zip(choices.fold_rules, training.folds):
            if not rules:
                swapped.append(rules)
                continue
            penalty = choices.ratio * len(train) * training.row_curvature
            context = training.context(choices.vocabulary, train)
            basis = training.ramp_basis(choices.vocabulary, context, train)
            new = _swap(self.cfg, context, y[train], rules, choices.late_depth, penalty, hb=basis)
            swapped.append(new)
            if new != rules:
                fold = (train, held_out, y, penalty)
                before += _heldout_loss(self.cfg, memberships, rules, *fold)
                after += _heldout_loss(self.cfg, memberships, new, *fold)
        if after < before:
            choices.swaps = True
            choices.fold_rules = swapped

    def _choose_ends(self, training, choices):
        """Choose how far to move the ends of the ramps.

        In each fold, an optimiser moves the ends to lower the training loss. ``refine_checks``
        lists numbers of steps, starting with 0. The one with the lowest held-out loss is chosen,
        among those that beat 0 steps by ``REFINE_TOL``, and in ``REFINE_WIN`` of the folds.
        """
        cfg, X, y = self.cfg, training.X, training.y
        checks = tuple(int(steps) for steps in cfg.refine_checks)
        choices.refine_checks = checks
        choices.fold_ends = [None] * len(training.folds)
        if len(checks) < 2 or checks[0] != 0 or max(checks) <= 0:
            return
        layouts = {}
        for fold, rules in enumerate(choices.fold_rules):
            if rules:
                layout = training.layout(choices.vocabulary, rules)
                if np.any(layout["kind"] != MISSING):  # there are ends to move
                    layouts[fold] = layout
        losses = []  # one row per fold, one column per check
        wins = np.zeros(len(checks) - 1)  # folds where each check after the first beats 0 steps
        for done, (fold, layout) in enumerate(layouts.items()):
            train, held_out = training.folds[fold]
            alpha = choices.ratio * len(train) * training.row_curvature
            penalties = _penalties(len(choices.fold_rules[fold]) + 1, alpha)
            # Skip the checks that can no longer win enough folds.
            most_wins = (wins + (len(layouts) - done)) / len(layouts)
            useful = [True, *(not share < REFINE_WIN for share in most_wins)]
            last = max(steps for steps, is_useful in zip(checks, useful) if is_useful)
            ends = _refine_path(cfg, X[train], y[train], layout, penalties, checks, upto=last)
            choices.fold_ends[fold] = (layout, ends)
            row = [
                _refined_loss(cfg, X, layout, a, b, train, held_out, y, penalties)
                if is_useful
                else np.inf
                for (a, b), is_useful in zip(ends, useful)
            ]
            losses.append(row)
            wins += np.array([loss < row[0] for loss in row[1:]])
            if np.all((wins + (len(layouts) - done - 1)) / len(layouts) < REFINE_WIN):
                return
        if not losses:
            return
        losses = np.array(losses)
        total = losses.sum(axis=0)
        best = 0
        for check in range(1, len(checks)):
            share = float(np.mean(losses[:, check] < losses[:, 0]))
            if (
                np.isfinite(total[check])
                and total[check] < total[0] * (1.0 - REFINE_TOL)
                and share >= REFINE_WIN
                and total[check] < total[best]
            ):
                best = check
        choices.refine_steps = checks[best]

    def _choose_threshold(self, training, choices):
        """Weak classifier: choose the threshold on F for the F1 score averaged over both classes,
        from the held-out outputs. Else it stays at 0, which is a probability of one half."""
        if self.task == "binary" and self.weak_:
            self.threshold_ = _f1_threshold(*self._held_out(training, choices))

    def _held_out(self, training, choices):
        """Targets and outputs of the held-out rows, fold after fold, for rules without slopes."""
        return _oof_pipeline(
            self.cfg,
            training.X,
            training.memberships[choices.vocabulary],
            choices.fold_rules,
            choices.fold_ends,
            choices.refine_steps,
            choices.refine_checks,
            training.folds,
            training.y,
            choices.ratio,
            training.row_curvature,
        )

    def _choose_formulas(self, training, choices):
        """Choose whether the rules get slopes, on which inputs, and their penalty. For a weak
        classifier that gets slopes, this also chooses the threshold again."""
        return _Formulas(
            *_SlopeSelector(self).run(
                training.memberships[choices.vocabulary],
                training.X,
                choices.ratio,
                choices.refine_checks,
                choices.extended,
                choices.fold_ends,
                choices.fold_rules,
                training.folds,
                training.row_curvature,
                len(training.y),
                choices.refine_steps,
                training.y,
            )
        )

    def _keep_held_out(self, training, choices, formulas):
        """Regression: keep the held-out predictions of F, to compare and mix it with the other
        parts."""
        if self.task != "regression" or not (self.cfg.log_target or self.cfg.gp_on):
            return
        folds = training.folds
        if formulas.ratio is None or len(formulas.used_folds) < len(folds):
            _, outputs = self._held_out(training, choices)
            cuts = np.cumsum([len(held_out) for _, held_out in folds])[:-1]
            self.oof_ = np.split(outputs, cuts)
            return
        form = formulas.form
        best = formulas.choices[form][0]
        self.oof_ = []
        for place, fold in enumerate(formulas.used_folds):
            output = formulas.outputs[form][place][best]
            rounded = place in formulas.approximate[form] or fold in formulas.dual_folds[form]
            # These predictions are not used after longer paths with leave-one-out errors.
            if rounded and not (choices.extended and self.loo_allowed):
                exact = _tsk_exact(
                    self.cfg,
                    training.X,
                    training.y,
                    folds[fold],
                    formulas.designs[fold],
                    form,
                    [best],
                    choices.ratio,
                    training.row_curvature,
                )
                output = exact[best][1]
            self.oof_.append(np.array(output))

    def _slope_curve(self, X, y, folds, fold_designs, form, losses, penalty_ratio, row_curvature):
        """How much lower the penalty ratio of the slopes could be on all rows than in the folds.

        The best ratio changes with the number of rows. ``losses`` are the held-out losses of each
        ratio of ``slope_grid``, for models fitted on the n_fold training rows of the folds. Here,
        models are fitted on random samples of n_fold * n_fold / n of these rows. The step between
        the two best ratios is then expected again from n_fold rows to n rows.

        Returns a factor for the chosen ratio, from ``EXTRAP_MIN`` to n_fold / n. The last value
        gives the same penalty as in the folds.
        """
        n = len(y)
        inputs, centred = form
        grid = self.cfg.slope_grid
        sample_losses = np.zeros(len(grid))
        for fold, (train, held_out) in enumerate(folds):
            M_train, M_held_out, zstats, rstats = fold_designs[fold]
            size = int(max(min(round(len(train) * len(train) / float(n)), len(train)), 2))
            Z_train = _slope_inputs(X[train], inputs, zstats, rstats)
            Z_held_out = _slope_inputs(X[held_out], inputs, zstats, rstats)
            for repeat in range(EXTRAP_REPS):
                rng = np.random.default_rng([self.seed, 104729, fold, repeat])
                sample = np.sort(rng.permutation(len(train))[:size])
                M, Z = M_train[sample], Z_train[sample]
                C = _centres(M, Z) if centred else None
                penalty = penalty_ratio * size * row_curvature
                products = M @ M.T / penalty
                products_held_out = M_held_out @ M.T / penalty
                slopes = _slope_gram(M, Z, M, Z, C)
                slopes_held_out = _slope_gram(M_held_out, Z_held_out, M, Z, C)
                for place, ratio in enumerate(grid):
                    slope_penalty = ratio * size * row_curvature
                    solved = _dual_solve(products + slopes / slope_penalty, y[train][sample], 0.0)
                    if solved is None:
                        sample_losses[place] = np.inf
                        continue
                    a, b = solved
                    output = (products_held_out + slopes_held_out / slope_penalty) @ a + b
                    sample_losses[place] += float(np.sum((y[held_out] - output) ** 2))
        n_fold = float(np.mean([len(train) for train, _ in folds]))
        if not (np.all(np.isfinite(sample_losses)) and np.all(np.isfinite(losses))):
            return n_fold / n
        log_grid = np.log(np.array(grid, dtype=np.float64))
        step = _lowest_point(log_grid, losses) - _lowest_point(log_grid, sample_losses)
        return float(min(max(math.exp(step), EXTRAP_MIN), n_fold / n))

    # ---- The model, on all rows

    def _find_rules(self, training, choices):
        """Search the rules again on all rows. Set ``specs_`` and ``rules_``, and return Q."""
        cfg, y = self.cfg, training.y
        vocabulary = choices.vocabulary
        memberships = training.memberships[vocabulary]
        curvature = training.curvature(len(y))
        context = training.context(vocabulary)
        basis = training.ramp_basis(vocabulary, context)
        if choices.extended:
            rules = _grow(
                cfg,
                context,
                y,
                _depths(choices.depth, cfg.max_rules, choices.late_depth, choices.final_size),
                ALPHA_GEN * curvature,
                leave_one_out=self.loo_allowed,
                many_rows=self.big_reg_,
            )
        elif basis is not None:  # classification with many rows
            sizes = (choices.depth, choices.size)
            rules = list(_grow_steps(cfg, context, y, *sizes, ALPHA_GEN * curvature, basis))
        else:
            depths = [choices.depth] * choices.size
            rules = _grow(cfg, context, y, depths, ALPHA_GEN * curvature, many_rows=self.big_reg_)
        penalty = choices.ratio * curvature
        if rules and choices.swaps:
            rules = _swap(cfg, context, y, rules, choices.late_depth, penalty, hb=basis)
        if not rules:
            # The condition that varies most with the target
            covariances = (y - y.mean()) @ (memberships - memberships.mean(axis=0))
            rules = [(int(np.argmax(np.abs(covariances))),)]
        if choices.refine_steps > 0:
            Q = self._move_ends(training, choices, rules, penalty)
            if Q is not None:
                return Q
        used = sorted({place for rule in rules for place in rule})
        numbers = training.numbers[vocabulary]
        self.specs_ = [training.conditions[int(numbers[place])] for place in used]
        self.rules_ = [tuple(used.index(place) for place in rule) for rule in rules]
        return np.column_stack([np.ones(len(y)), _rule_matrix(memberships, rules)])

    def _move_ends(self, training, choices, rules, penalty):
        """Move the ends of the ramps, for the chosen number of steps. Each condition of each rule
        moves on its own. Return Q, or None if there is nothing to move or if this fails."""
        X, y = training.X, training.y
        layout = training.layout(choices.vocabulary, rules)
        if not np.any(layout["kind"] != MISSING):
            return None
        penalties = _penalties(len(rules) + 1, penalty)
        a, b = _refine_path(self.cfg, X, y, layout, penalties, (choices.refine_steps,))[0]
        values, observed = _cond_data(X, layout["var"])
        memberships, fill = _cond_mu(values, observed, layout["kind"], a, b)
        Q, _ = _cond_design(memberships, layout["slot"])
        spread = Q.max(axis=0) - Q.min(axis=0)
        kept = [k for k in range(len(rules)) if spread[k + 1] > 1e-09]  # not constant
        if not kept or not np.all(np.isfinite(Q)):
            return None
        self.specs_ = []
        self.rules_ = []
        for k in kept:
            first = len(self.specs_)
            for c in layout["slot"][k, : len(rules[k])].tolist():
                column, kind = int(layout["var"][c]), int(layout["kind"][c])
                if kind == MISSING:
                    self.specs_.append((column, MISSING, 0.0, 1.0, 0.0))
                else:
                    self.specs_.append((column, kind, float(a[c]), float(b[c]), float(fill[c])))
            self.rules_.append(tuple(range(first, len(self.specs_))))
        return Q[:, [0] + [k + 1 for k in kept]]

    def _fit_weights(self, training, choices, formulas, Q):
        """Fit the intercept, the weights and the slopes on all rows."""
        y = training.y
        n_rows = len(y)
        if formulas.choose_again:
            n_rows = float(np.mean([len(train) for train, _ in training.folds]))
        penalty = choices.ratio * training.curvature(n_rows)
        theta = None
        if formulas.ratio is not None:
            theta = self._fit_formulas(training, formulas, Q[:, 1:], penalty)
        if theta is None:
            start = np.zeros(Q.shape[1])
            start[0] = _bias0(self.cfg, y)
            theta = _refit(self.cfg, Q, y, _penalties(Q.shape[1], penalty), start)
        self.bias_ = float(theta[0])
        self.weights_ = np.array(theta[1:], dtype=np.float64)
        self.n_rules_ = len(self.rules_)
        self.alpha_ratio_ = float(choices.ratio)
        self.slope_ratio_ = formulas.ratio if self.slopes_ is not None else None

    def _fit_formulas(self, training, formulas, M, penalty):
        """Fit the weights and the slopes together. Set the slopes, and return b and the weights.
        Return None if the result is not finite.

        This is a ridge or logistic regression on the columns 1, m_k and m_k (z_j - C_kj), for all
        rules k and inputs j.
        """
        X, y = training.X, training.y
        n, n_rules = M.shape
        inputs, centred = formulas.form
        zstats, rstats = _z_stats(X), _rank_stats(X)
        Z = _slope_inputs(X, inputs, zstats, rstats)
        C = _centres(M, Z) if centred else None
        n_inputs = Z.shape[1]
        n_unknowns = 1 + n_rules + n_rules * n_inputs
        penalty = penalty * formulas.weight_factor
        curvature = training.curvature(n)
        theta = None
        if self.task == "regression":
            factor = self._slope_factor(training, formulas, M, Z, C, penalty)
            slope_penalty = formulas.ratio * factor * curvature
            if n_unknowns > n:
                theta = _dual_ridge_coef(M, Z, C, y, penalty, slope_penalty, PEN0)
            if theta is None or not np.all(np.isfinite(theta)):
                design = _tsk_design(M, Z, C)
                penalties = _tsk_pen(n_rules, n_inputs, penalty, slope_penalty)
                theta = _ridge_solve(design.T @ design, design.T @ y, penalties)
        else:
            slope_penalty = formulas.ratio * curvature
            if _primal(n, n_unknowns):
                design = _tsk_design(M, Z, C)
                penalties = _tsk_pen(n_rules, n_inputs, penalty, slope_penalty)
                start = np.zeros(n_unknowns)
                start[0] = _bias0(self.cfg, y)
                if n >= BIG_ROWS:
                    theta = _plr(design, y, penalties, start)
                else:
                    theta = _refit(self.cfg, design, y, penalties, start)
            else:
                theta = self._fit_logistic_by_rows(M, Z, C, y, penalty, slope_penalty)
        if not np.all(np.isfinite(theta)):
            return None
        weights = np.array(theta[: 1 + n_rules], dtype=np.float64)
        self.slopes_ = np.array(theta[1 + n_rules :].reshape(n_rules, n_inputs), dtype=np.float64)
        if centred:
            # m (w + v'(z - C)) = m ((w - v'C) + v'z)
            weights[1:] -= np.sum(self.slopes_ * C, axis=1)
        self.form_, self.centred_ = int(inputs), bool(centred)
        self.zstats_, self.rstats_ = zstats, rstats
        return weights

    def _fit_logistic_by_rows(self, M, Z, C, y, penalty, slope_penalty):
        """Logistic regression with one unknown per row, for more columns than rows.

        With D the matrix of columns, P their penalties and K = D P^-1 D', the best unknowns a
        give the outputs K a and the weights P^-1 D'a.
        """
        products = 1.0 / PEN0 + M @ M.T / penalty + _slope_gram(M, Z, M, Z, C) / slope_penalty
        a = _klr_exact(products, y)
        slopes = (M * a[:, None]).T @ Z / slope_penalty
        if C is not None:
            slopes -= (M.T @ a / slope_penalty)[:, None] * C
        return np.concatenate([[float(np.sum(a)) / PEN0], M.T @ a / penalty, slopes.ravel()])

    def _slope_factor(self, training, formulas, M, Z, C, penalty):
        """What to multiply the chosen penalty ratio of the slopes by, on all rows.

        It is 1, except after longer paths. Then, factors are tried from n_fold / n (the same
        penalty as in the folds) down to the one that ``_slope_curve`` returned. The best one has
        the lowest leave-one-out error.
        """
        if not formulas.choose_again:
            return 1.0
        y, n = training.y, len(training.y)
        highest = best = float(np.mean([len(train) for train, _ in training.folds])) / n
        lowest = formulas.lowest_factor
        if not lowest < highest * (1.0 - 1e-09):
            return best
        products = M @ M.T / penalty
        slopes = _slope_gram(M, Z, M, Z, C)
        number = int(math.ceil(math.log(highest / lowest) / math.log(PRESS_STEP))) + 1
        best_error = np.inf
        for factor in np.exp(np.linspace(math.log(highest), math.log(lowest), number)).tolist():
            slope_penalty = formulas.ratio * factor * training.curvature(n)
            error = _press(products + slopes / slope_penalty, y)
            if np.isfinite(error) and error < best_error:
                best, best_error = factor, error
        return best

    def _merge_rules(self, X):
        """Without slopes, merge the rules that use the same columns. The merged model is kept if
        it has fewer rules and gives the same outputs on the training rows, up to rounding."""
        if not self.cfg.merge_rules or self.slopes_ is not None or self.n_rules_ < 2:
            return
        merged = _compact(self.specs_, self.rules_, self.weights_, self.bias_)
        if merged is None or not len(merged[1]) < self.n_rules_:
            return
        before = self.decision_function(X)
        after = _compact_values(X, *merged)
        limit = COMPACT_TOL * (1.0 + float(np.max(np.abs(before))))
        if not np.all(np.isfinite(after)) or not float(np.max(np.abs(after - before))) <= limit:
            return
        if self.task == "binary" and np.any(
            (after >= self.threshold_) != (before >= self.threshold_)
        ):
            return
        self.c_labels_, self.c_rules_, self.c_weights_, self.c_bias_ = merged
        self.n_rules_ = len(self.c_rules_)

    # ---- The other parts of a regression model

    def _try_exponential_part(self, X, y, folds):
        """Try c exp(F2(x)), where F2 is a second model like F, fitted to log(y).

        On the held-out rows, it can replace F, with the best factor c, or be added to F, with the
        best weights a and c. It is used if this lowers the squared error by ``LOG_TOL``, and in
        ``LOG_WIN`` of the folds.
        """
        self.cfg.monitor.step("trying a model of the logarithm of the target")
        log_y = np.log(y)
        second = _RuleBooster(self.cfg)
        second.loo_allowed = False
        second._fit_rules(X, log_y, folds, setting=self.setting_)
        if second.oof_ is None:
            return
        low, high = float(log_y.min()), float(log_y.max())
        margin = LOG_CLIP * max(high - low, 1e-12)
        low, high = low - margin, high + margin
        targets = [y[held_out] for _, held_out in folds]
        firsts = self.oof_
        powers = [np.exp(np.clip(output, low, high)) for output in second.oof_]
        squares = sum(float(power @ power) for power in powers)
        if not squares > 0.0:
            return
        factor = sum(float(power @ target) for power, target in zip(powers, targets)) / squares
        if not (np.isfinite(factor) and factor > 0.0):
            return
        mixes = [("log", 0.0, factor)]
        if self.n_rules_ + second.n_rules_ <= self.cfg.stack_rules:
            columns = np.column_stack([np.concatenate(firsts), np.concatenate(powers)])
            weights = np.linalg.lstsq(columns, np.concatenate(targets), rcond=None)[0]
            if np.all(np.isfinite(weights)) and weights[0] > 0.0 and weights[1] > 0.0:
                mixes.append(("stack", float(weights[0]), float(weights[1])))

        def errors(a, c):
            """The squared error in each fold."""
            parts = zip(targets, firsts, powers)
            return np.array([float(np.sum((t - a * f - c * p) ** 2)) for t, f, p in parts])

        before = errors(1.0, 0.0)
        best = None
        lowest = float(before.sum()) * (1.0 - LOG_TOL)
        for mode, a, c in mixes:
            after = errors(a, c)
            if float(after.sum()) < lowest and float(np.mean(after < before)) >= LOG_WIN:
                best, lowest = (mode, a, c), float(after.sum())
        if best is None:
            return
        self.log_mode_, self.add_weight_, self.log_factor_ = best
        self.log_target_ = True
        self.log_model_ = second
        self.log_lo_, self.log_hi_ = low, high
        a, c = self.add_weight_, self.log_factor_
        self.coof_ = [a * first + c * power for first, power in zip(firsts, powers)]
        self.n_rules_ = second.n_rules_ + (self.n_rules_ if self.log_mode_ == "stack" else 0)

    def _try_prototypes(self, X, y, folds):
        """Try a Gaussian process G, written as prototype rules (see ``_kernel.py``).

        The prediction becomes s R(x) + t G(x). The weights s and t are positive or zero, and give
        the lowest squared error on the held-out rows. t is at most ``GP_WMAX``.
        """
        most = min(GP_PROTO, self.cfg.stack_rules - self.n_rules_)
        if most < GP_ROOM:
            return
        target = np.concatenate([y[held_out] for _, held_out in folds])
        rules = np.concatenate(self.coof_)
        if not np.all(np.isfinite(rules)):
            return
        limit = GP_TRIM * float(np.sum((target - rules) ** 2))
        error, prototypes, output = self._best_prototypes(X, y, folds, most, limit)
        if prototypes is None or not error <= limit:
            return
        try:
            weights, _ = nnls(np.column_stack([rules, output]), target)
        except NUMERICAL_ERRORS as failure:
            self.cfg.monitor.failed("weight of the prototype rules", failure)
            return
        s, t = float(weights[0]), float(weights[1])
        if not (np.isfinite(s) and np.isfinite(t) and t > 0.0):
            return
        if t > GP_WMAX:
            t = GP_WMAX
            s = max(0.0, float(rules @ (target - t * output)) / max(float(rules @ rules), 1e-300))
        self.gp_ = prototypes
        self.gp_w_ = (s, t)
        self.n_rules_ = len(prototypes["U"]) + (self.n_rules_ if s > 0.0 else 0)

    def _best_prototypes(self, X, y, folds, most, limit):
        """Learn at most ``most`` prototype rules on all rows, with each prior of ``GP_PRIOR``.

        Return the lowest squared error on the held-out rows, with the prototype rules and their
        held-out outputs, or None in place of these two if nothing works.

        In a fold, the widths start from those learned on all rows. With at most ``GP_NMAX`` rows,
        they are learned again there, for a few steps, and priors with an error above ``limit``
        are given up.
        """
        cfg = self.cfg
        stats = _gp_stats(X)
        target = np.concatenate([y[held_out] for _, held_out in folds])
        learned = {}

        def learn(prior):
            number = GP_PRIOR.index(prior) + 1
            cfg.monitor.step(f"prototype rules: setting {number} of {len(GP_PRIOR)}")
            return _gp_fit(X, y, stats, most, None, GP_ITER, self.seed, prior, cfg.monitor)

        def held_out_output(prior, steps, highest):
            """The outputs of the folds, or None if the error is above ``highest``."""
            widths = learned[prior]["theta"]
            outputs = []
            error = 0.0
            for train, held_out in folds:
                options = (widths, steps, self.seed, prior, cfg.monitor)
                model = _gp_fit(X[train], y[train], stats, most, *options)
                if model is None:
                    return None
                outputs.append(_gp_values(model, X[held_out]))
                error += float(np.sum((y[held_out] - outputs[-1]) ** 2))
                if error > highest * (1.0 + 1e-09):
                    return None
            output = np.concatenate(outputs)
            return output if np.all(np.isfinite(output)) else None

        best = (math.inf, None, None)
        # Many rows: no more steps in the folds, unless this fails for all priors.
        for steps in (0, GP_FOLD_ITER) if len(y) > GP_NMAX else (GP_FOLD_ITER,):
            for prior in GP_PRIOR:
                if prior not in learned:
                    learned[prior] = learn(prior)
                if learned[prior] is None:
                    continue
                highest = min(best[0], limit) if steps > 0 else math.inf
                output = held_out_output(prior, steps, highest)
                if output is None:
                    continue
                error = float(np.sum((target - output) ** 2))
                if error < best[0]:
                    best = (error, learned[prior], output)
            if best[1] is not None:
                break
        return best

    # ---- Predictions

    def decision_function(self, X):
        """F(x) for each row."""
        X = np.asarray(X, dtype=np.float64)
        if self.c_labels_ is not None:
            return _compact_values(X, self.c_labels_, self.c_rules_, self.c_weights_, self.c_bias_)
        Z = None
        if self.slopes_ is not None:
            Z = _slope_inputs(X, self.form_, self.zstats_, self.rstats_)
        F = np.full(X.shape[0], self.bias_)
        known = {}  # memberships of the conditions already met: rules can share them
        for k, (rule, weight) in enumerate(zip(self.rules_, self.weights_)):
            membership = np.ones(X.shape[0])
            for place in rule:
                if place not in known:
                    column, kind, a, b, fill = self.specs_[place]
                    known[place] = _label_values(X[:, column], kind, a, b, fill)
                membership = membership * known[place]
            if Z is None:
                F = F + weight * membership
            else:
                F = F + membership * (weight + Z @ self.slopes_[k])
        return F

    def _predict_rules(self, X):
        """Without the prototype rules: R(x) in regression, 0 or 1 in classification."""
        if self.log_target_:
            F2 = np.clip(self.log_model_.decision_function(X), self.log_lo_, self.log_hi_)
            output = self.log_factor_ * np.exp(F2)
            if self.log_mode_ == "stack":
                output = output + self.add_weight_ * self.decision_function(X)
            return output
        F = self.decision_function(X)
        if self.task == "regression":
            return F
        return (F >= self.threshold_).astype(int)

    def predict(self, X):
        """The prediction for each row: a number, or class 0 or 1."""
        if self.gp_ is None:
            return self._predict_rules(X)
        s, t = self.gp_w_
        output = t * _gp_values(self.gp_, np.asarray(X, dtype=np.float64))
        if s > 0.0:
            output = output + s * self._predict_rules(X)
        return output
