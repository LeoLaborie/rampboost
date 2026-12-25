"""Choose the candidates, the number of rules and their penalty by cross-validation.

A setting is a vocabulary and a depth: the candidate conditions, and the largest number of them in
a rule. For each fold and each setting, one path of rules is grown on the training rows. Its first
k rules, with a penalty ratio r, make a model, and ``losses[fold, setting, k - 1, r]`` is the loss
of this model on the held-out rows.

The number of rules is the smallest one whose loss, summed over the folds, is close to the lowest
for some setting and some ratio.
"""

import math

import numpy as np

from ._config import (
    ALPHA_GEN,
    ALPHA_GRID,
    COARSE,
    EXT_DEPTH_ADD,
    EXT_TOL,
    EXT_TRIGGER,
    EXT_WIN,
    SE_MULT,
    SELECT_TOL,
)
from ._greedy import _depths, _grow
from ._loss import _f1
from ._validation import _oof_paths


def _close_to(best):
    """The highest loss that counts as close to the best one."""
    return best * (1.0 + SELECT_TOL) + 1e-12


def _lowest(losses):
    """Where the lowest loss is, its value, and its standard error.

    ``losses`` has one row per fold. The other axes say which model.
    """
    total = losses.sum(axis=0)
    place = np.unravel_index(int(np.argmin(total)), total.shape)
    # The standard error of a sum over the folds
    error = math.sqrt(len(losses)) * float(np.std(losses[(slice(None), *place)], ddof=1))
    return place, float(total[place]), error


def _smallest(total, bar, coarse):
    """The smallest model with a loss of at most ``bar``: its setting, its size - 1, its ratio.

    ``total[setting, size - 1, ratio]`` is a loss. If several models have that size, those of the
    coarse vocabulary go first (``coarse`` marks its settings), then the one with the lowest loss.
    """
    good = total <= bar
    size = int(np.flatnonzero(good.any(axis=(0, 2)))[0])
    left = np.where(good[:, size, :], total[:, size, :], np.inf)
    if np.isfinite(left[coarse]).any():
        left[~coarse] = np.inf
    setting, ratio = np.unravel_index(int(np.argmin(left)), left.shape)
    return int(setting), size, int(ratio)


class _Paths:
    """The paths of all settings in all folds, with their held-out losses.

    This class grows every path to the end. The classes of ``_race.py`` save time: they stop the
    paths that are far behind.
    """

    def __init__(self, training, settings):
        cfg = training.cfg
        folds = training.folds
        self.training = training
        self.settings = settings
        self.vocabularies = list(dict.fromkeys(vocabulary for vocabulary, _ in settings))
        self.coarse = np.array([vocabulary == COARSE for vocabulary, _ in settings], dtype=bool)
        self.rules = [[[] for _ in settings] for _ in folds]
        shape = (len(folds), len(settings), cfg.max_rules, len(ALPHA_GRID))
        self.losses = np.full(shape, np.inf)

    def run(self):
        """Grow the paths and compute the losses."""
        training, cfg = self.training, self.training.cfg
        for fold, (train, _) in enumerate(training.folds):
            cfg.monitor.step(f"rule paths: fold {fold + 1} of {len(training.folds)}")
            for vocabulary in self.vocabularies:
                context = training.context(vocabulary, train)
                for setting, (its_vocabulary, depth) in enumerate(self.settings):
                    if its_vocabulary != vocabulary:
                        continue
                    rules = _grow(
                        cfg,
                        context,
                        training.y[train],
                        [depth] * cfg.max_rules,
                        ALPHA_GEN * training.curvature(len(train)),
                        track_novelty=True,
                        many_rows=training.many_rows,
                    )
                    self.rules[fold][setting] = rules
                    self.losses[fold, setting] = training.losses(vocabulary, rules, fold)

    def grow_to(self, setting, size):
        """Continue a path that was stopped. Return whether this changed the losses."""
        return False

    def choose(self):
        """The chosen model: its setting, its size - 1, its ratio, and whether a class has a low F1
        score. If it is class 1, the model can be smaller."""
        choice = self._choose_close()
        class_1_is_weak, a_class_is_weak = self.low_f1(*choice)
        if class_1_is_weak:
            # The bar is higher: one standard error above the lowest loss.
            _, best, error = _lowest(self.losses)
            bar = best + max(SE_MULT * error, best * SELECT_TOL) + 1e-12
            choice = _smallest(self.losses.sum(axis=0), bar, self.coarse)
        return (*choice, a_class_is_weak)

    def _choose_close(self):
        cfg = self.training.cfg
        while True:
            total = self.losses.sum(axis=0)
            choice = _smallest(total, _close_to(float(total.min())), self.coarse)
            setting, last, _ = choice
            # Other settings may have stopped before this size. Compare them all up to it.
            changed = [self.grow_to(other, last + 1) for other in range(len(self.settings))]
            if not any(changed) and _is_long(cfg, last + 1):
                changed = [self.grow_to(setting, cfg.max_rules)]  # longer paths start from here
            if not any(changed):
                return choice

    def low_f1(self, setting, last, ratio):
        """Whether a classifier has a low F1 score on the held-out rows: for class 1, then for at
        least one of the two classes."""
        training, cfg = self.training, self.training.cfg
        if training.task != "binary" or not cfg.weak_f1 > 0.0:
            return False, False
        truth, output = _oof_paths(
            cfg,
            training.memberships[self.settings[setting][0]],
            self.rules,
            setting,
            last + 1,
            ALPHA_GRID[ratio],
            training.folds,
            training.y,
            training.row_curvature,
        )
        predicted = output >= 0.0
        class_1_is_weak = _f1(truth, predicted) < cfg.weak_f1
        return class_1_is_weak, class_1_is_weak or _f1(1.0 - truth, ~predicted) < cfg.weak_f1


def _is_long(cfg, size):
    """Whether a path is so close to the limit that longer paths are worth a try."""
    return cfg.ext_rules > cfg.max_rules and size >= EXT_TRIGGER * cfg.max_rules


def _extend(training, paths, choices, setting, ratio, leave_one_out):
    """Regression: try longer paths if the chosen size is close to the limit.

    The paths of the chosen setting go on, up to ``ext_rules`` rules. The added rules can have one
    more condition. The longer paths are kept if the held-out loss gets clearly lower. Then, with
    ``leave_one_out``, they are grown again from the first rule with leave-one-out errors, which
    make rules that follow the noise less attractive, and their size is chosen again.

    ``setting`` and ``ratio`` say where ``choices`` are in the tables of ``paths``.
    """
    cfg, folds = training.cfg, training.folds
    if training.task != "regression" or not _is_long(cfg, choices.size):
        return
    cfg.monitor.step(f"trying up to {cfg.ext_rules} rules")
    depth = choices.depth
    late_depth = int(min(depth + EXT_DEPTH_ADD, max(cfg.ext_depth_max, depth)))
    depths = _depths(depth, cfg.max_rules, late_depth, cfg.ext_rules)
    start = [rules[setting] for rules in paths.rules]
    before = paths.losses[:, setting]
    lowest_before = float(before.sum(axis=0).min())
    chosen_before = before[:, choices.size - 1, ratio]
    for shortcut in (True, False) if leave_one_out and not training.many_rows else (False,):
        longer, losses = _longer_paths(training, choices.vocabulary, depths, start, shortcut)
        last, ratio = _smallest_long(losses)
        after = losses[:, last, ratio]
        total = float(losses.sum(axis=0)[last, ratio])
        wins = float(np.mean(after < chosen_before))
        gain = 1.0 - total / max(lowest_before, 1e-300)
        if not shortcut or not _is_close_call(cfg, losses, last, ratio, chosen_before, wins, gain):
            break  # else, do it again without the shortcut
    if not (
        last + 1 > cfg.max_rules and total < lowest_before * (1.0 - EXT_TOL) and wins >= EXT_WIN
    ):
        return
    if leave_one_out:
        longer, losses = _longer_paths(training, choices.vocabulary, depths, leave_one_out=True)
        last, ratio = _smallest_long(losses)
    choices.extended = True
    choices.late_depth = late_depth
    choices.size = choices.final_size = last + 1
    choices.ratio = ALPHA_GRID[ratio]
    choices.fold_rules = [rules[: last + 1] for rules in longer]
    if choices.size > cfg.max_rules:
        # All rows are more than the rows of a fold, and allow more rules in proportion.
        n_fold = float(np.mean([len(train) for train, _ in folds]))
        more = choices.size * len(training.y) / max(n_fold, 1.0)
        choices.final_size = int(min(cfg.ext_rules, round(more)))


def _longer_paths(training, vocabulary, depths, start=None, shortcut=False, leave_one_out=False):
    """One path per fold, from the rules of ``start``, and ``losses[fold, size - 1, ratio]``.

    ``shortcut``: update the last solution at each step, as with many rows. Only rounding differs.
    """
    cfg, folds = training.cfg, training.folds
    paths = []
    losses = np.zeros((len(folds), len(depths), len(ALPHA_GRID)))
    for fold, (train, _) in enumerate(folds):
        cfg.monitor.step(f"longer rule paths: fold {fold + 1} of {len(folds)}")
        context = training.context(vocabulary, train)
        y = training.y[train]
        penalty = ALPHA_GEN * training.curvature(len(train))
        first = [] if start is None else start[fold]
        rules = _grow(
            cfg,
            context,
            y,
            depths,
            penalty,
            start=first,
            leave_one_out=leave_one_out,
            track_novelty=not shortcut,
            many_rows=shortcut or training.many_rows,
        )
        paths.append(rules)
        losses[fold] = training.losses(vocabulary, rules, fold, len(depths))
    return paths, losses


def _smallest_long(losses):
    """The size - 1 and the ratio that ``_smallest`` finds for one setting."""
    total = losses.sum(axis=0)
    return _smallest(total[None], _close_to(float(total.min())), np.array([True]))[1:]


def _is_close_call(cfg, losses, last, ratio, before, wins, gain):
    """Whether rounding errors in the longer paths could change what ``_extend`` decides."""
    total = losses.sum(axis=0)[last]
    others = np.where(total <= _close_to(float(losses.sum(axis=0).min())), total, np.inf)
    others[ratio] = np.inf
    one_fold = 1.0 / len(losses)
    ties = int(np.sum(np.abs(losses[:, last, ratio] - before) < 0.005 * before))
    return bool(
        abs(gain - EXT_TOL) < 0.005
        or abs(last + 1 - cfg.max_rules) <= 3
        or ties >= 2
        or EXT_WIN - one_fold - 1e-09 <= wins < EXT_WIN + one_fold - 1e-09
        or float(others.min()) < total[ratio] * (1.0 + 0.0005)
    )
