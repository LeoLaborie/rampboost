"""Faster cross-validation of the paths: settings that are far behind stop early.

``_Paths`` grows every path to the end. Here, the paths of all settings grow together, one rule at
a time, in all folds. After each rule, a setting stops if its loss is above a bar and would still
be above it at the last rule if it kept falling at the same speed. The bar is a little above the
lowest loss found so far. The losses after a stop are infinite: they cannot be chosen. A path whose
loss would have fallen faster later on is lost.

In regression, the losses that decide the stops are computed in float32. Once the race is over, the
losses of all paths are computed again in float64.

In classification, each loss needs a logistic fit. ``_FastRace`` computes it in float32, with a
bound on its error. Every decision then has three outcomes: yes, no, or too close to call. In the
last case, the losses that matter are computed again more precisely. If this does not settle it,
``_ClassificationRace`` takes over, with the same rules and float64. Both make the same choice.
"""

import math

import numpy as np

from ._config import (
    ALPHA_GEN,
    ALPHA_GRID,
    BAR_REJ,
    BEAM,
    ES_CAP,
    ES_KMIN,
    ES_MEM,
    ES_MEM_REG,
    ES_TREND,
    ES_WIN,
    HATS_MAX,
    MAX_COND,
    REFINE_ROUNDS,
    SE_MULT,
    SELECT_TOL,
)
from ._greedy import _new_rules
from ._grow import _DepthFamily, _family_steps, _grow_lean, _PathState, _replay_steps
from ._hat import _hat_design, _lean_context
from ._labels import _rule_matrix, _rule_rows
from ._paths import _lowest, _Paths
from ._trackers import (
    _copy_fold,
    _FastPaths,
    _LeanPaths,
    _LogitPaths,
    _RegPath,
    _sure_all_gt,
    _sure_argmin,
    _sure_select,
    _Unsure,
)
from ._validation import _lean_setup


def _cross_validate(training, settings):
    """The paths of all settings, and the choice that their ``choose`` makes.

    This is a race if it fits in memory, else ``_Paths``.
    """
    if training.task == "regression":
        if not training.many_rows and _regression_memory(training, settings) <= ES_MEM_REG:
            return _finish(_RegressionRace(training, settings))
        return _finish(_Paths(training, settings))
    lean = None
    if _classification_memory(training) > ES_MEM:
        lean = _lean_setup(
            training.cfg,
            training.X,
            training.memberships,
            training.conditions,
            training.numbers,
            training.vocabularies,
            training.folds,
            settings,
        )
        if lean is None:
            return _finish(_Paths(training, settings))
        fast = _LeanRace(training, settings, lean)
    else:
        fast = _FastRace(training, settings)
    try:
        return _finish(fast)
    except _Unsure:
        fast.trackers.clear()
    if lean is None:
        return _finish(_ClassificationRace(training, settings, begun=fast))
    del fast
    return _finish(_Paths(training, settings))


def _finish(paths):
    paths.run()
    return paths, paths.choose()


def _regression_memory(training, settings):
    """An estimate of the bytes that ``_RegressionRace`` needs."""
    max_rules = training.cfg.max_rules
    n_conditions = {v: training.memberships[v].shape[1] for v in training.vocabularies}
    n_train = max(len(train) for train, _ in training.folds)
    per_row = 4 * len(settings) * max_rules + (MAX_COND + 1) * sum(n_conditions.values())
    beams = BEAM * max_rules * sum((depth - 1) * n_conditions[v] for v, depth in settings)
    return 8.0 * len(training.folds) * (n_train * per_row + beams)


def _classification_memory(training):
    """Bytes for the memberships of the candidates in all folds, stored in three ways: in float64
    (8 bytes), squared (8 bytes) and in float32 (4 bytes)."""
    cfg = training.cfg
    n_conditions = sum(training.memberships[v].shape[1] for v in training.vocabularies)
    return 20.0 * len(training.y) * cfg.cv_folds * cfg.cv_repeats * n_conditions


def _fall(losses, windows):
    """The fastest average fall per rule over one of the last windows of ``ES_WIN`` rules, for
    each ratio, or 0 if the loss only went up. ``losses[size - 1, ratio]``."""
    fall = 0.0
    for window in range(windows):
        end = len(losses) - 1 - window * ES_WIN
        if end < ES_WIN:
            break
        fall = np.fmax(fall, (losses[end - ES_WIN] - losses[end]) / ES_WIN)
    return fall


def _stays_above(losses, bar, rules_left, windows=1):
    """Whether a path is above the bar, and still would be if it kept falling as fast."""
    if not np.all(losses[-ES_WIN:] > bar):
        return False
    return bool(np.all(losses[-1] - _fall(losses, windows) * rules_left > bar))


class _Race(_Paths):
    """What the races of regression and classification have in common."""

    def __init__(self, training, settings):
        super().__init__(training, settings)
        self.max_rules = training.cfg.max_rules
        self.sizes = [0] * len(settings)
        # growing[setting, fold]: False once the search finds no more rule
        self.growing = np.ones((len(settings), len(training.folds)), dtype=bool)
        self.growers = {}  # growers[fold, setting] yields the rules of a path
        self.trackers = {}  # what computes the losses

    def run(self):
        settings = range(len(self.settings))
        stopped = [False] * len(self.settings)
        for size in range(1, self.max_rules + 1):
            running = [s for s in settings if not stopped[s] and self.sizes[s] < self.max_rules]
            if not running:
                break
            self.prepare(running)
            for setting in running:
                self.advance(setting)
            for setting in running:
                stopped[setting] = self.is_behind(setting)
            if size % 10 == 0:
                self.training.cfg.monitor.step(f"rule paths: {size} rules")
        # The bar moves with the standard error of the lowest loss, so it can go up after a setting
        # has stopped. If the setting is no longer behind, it goes on.
        while True:
            again = [s for s in settings if self.can_grow(s) and not self.is_behind(s)]
            if not again:
                return
            for setting in again:
                while self.can_grow(setting):
                    self.prepare([setting])
                    self.advance(setting)
                    if self.is_behind(setting):
                        break

    def prepare(self, settings):
        """Called with the settings that are about to get one more rule."""

    def advance(self, setting):
        """One more rule for a setting, in each fold, and its losses."""
        raise NotImplementedError

    def can_grow(self, setting):
        return self.sizes[setting] < self.max_rules

    def is_behind(self, setting):
        """Whether a setting should stop."""
        size = self.sizes[setting]
        if size < ES_KMIN or size <= ES_WIN or size >= self.max_rules:
            return False
        return self.stays_behind(setting)

    def stays_behind(self, setting):
        """``is_behind`` for a path that is neither too short nor complete."""
        raise NotImplementedError

    def next_rule(self, fold, setting):
        """The next rule of a path, or None if the path has ended."""
        rule = next(self.growers[fold, setting], None) if self.growing[setting, fold] else None
        if rule is None:
            self.growing[setting, fold] = False
        else:
            self.rules[fold][setting].append(rule)
        return rule


class _RegressionRace(_Race):
    """The race for squared errors."""

    def __init__(self, training, settings):
        super().__init__(training, settings)
        cfg, y = training.cfg, training.y
        for fold, (train, held_out) in enumerate(training.folds):
            contexts = {v: training.context(v, train) for v in self.vocabularies}
            curvature = training.curvature(len(train))
            for setting, (vocabulary, depth) in enumerate(settings):
                self.growers[fold, setting] = _new_rules(
                    cfg,
                    contexts[vocabulary],
                    y[train],
                    [depth] * self.max_rules,
                    ALPHA_GEN * curvature,
                    track_novelty=True,
                )
                penalties = [ratio * curvature for ratio in ALPHA_GRID]
                self.trackers[fold, setting] = _RegPath(cfg, y[train], y[held_out], penalties)

    def run(self):
        super().run()
        self.trackers.clear()
        for setting in range(len(self.settings)):
            self.compute_losses(setting)

    def can_grow(self, setting):
        return super().can_grow(setting) and self.growing[setting].any()

    def advance(self, setting):
        last = self.sizes[setting]
        memberships = self.training.memberships[self.settings[setting][0]]
        for fold, (train, held_out) in enumerate(self.training.folds):
            tracker = self.trackers[fold, setting]
            rule = self.next_rule(fold, setting)
            if rule is not None:
                column = _rule_matrix(memberships, [rule])[:, 0]
                self.losses[fold, setting, last] = tracker.add(column[train], column[held_out])
            elif last > 0:
                self.losses[fold, setting, last] = self.losses[fold, setting, last - 1]
            else:
                self.losses[fold, setting, last] = tracker.base
        self.sizes[setting] += 1

    def stays_behind(self, setting):
        """Two tests. The first bar is one standard error above the lowest loss. With several
        settings, the second bar is lower, but it counts the fastest of several falls."""
        if not self.growing[setting].any():
            return False
        size = self.sizes[setting]
        losses = self.losses[:, setting, :size].sum(axis=0)
        rules_left = self.max_rules - size
        _, best, error = _lowest(self.losses)
        bar = best + max(error, best * SELECT_TOL)
        if _stays_above(losses, bar, rules_left):
            return True
        if len(self.settings) == 1:
            return False
        bar = best + max(min(error, ES_CAP * best), best * SELECT_TOL)
        return _stays_above(losses, bar, rules_left, windows=ES_TREND)

    def compute_losses(self, setting):
        """The losses of the paths of a setting, computed as ``_Paths`` does."""
        vocabulary = self.settings[setting][0]
        size = self.sizes[setting]
        for fold in range(len(self.training.folds)):
            losses = self.training.losses(vocabulary, self.rules[fold][setting], fold)
            if self.growing[setting, fold]:
                losses[size:] = np.inf  # not known: the path could go on
            self.losses[fold, setting] = losses

    def grow_to(self, setting, size):
        size = min(size, self.max_rules)
        if self.sizes[setting] >= size or not self.growing[setting].any():
            return False
        while self.sizes[setting] < size and self.growing[setting].any():
            for fold in range(len(self.training.folds)):
                self.next_rule(fold, setting)
            self.sizes[setting] += 1
        self.compute_losses(setting)
        return True


class _ClassificationRace(_Race):
    """The race for log losses, in float64.

    A setting has one tracker, which keeps the logistic fits of its paths in all folds.

    Two depths of a vocabulary often find the same first rules. ``families[fold, vocabulary]``
    makes them share one search for as long as they do. Depths 2 and 3 then also share the
    logistic fits: as long as ``shared[setting][fold]`` is True, the tracker of depth 3 works for
    both.

    ``begun`` is a race that could not decide. Its rules are taken again, and its paths go on:
    rules do not depend on the losses.
    """

    tracker_class = _LogitPaths

    def __init__(self, training, settings, begun=None):
        super().__init__(training, settings)
        self.tables = [self.losses]
        self.families = {}
        self.deeper = {}  # deeper[setting of depth 2] = setting of depth 3
        self.shared = {}
        self.same_rule = {}  # by setting of depth 2: folds where both take the same next rule...
        self.same_rule_at = {}  # ...and the size at which this was found
        if begun is None:
            self.start_paths()
        else:
            self.families = begun.families
            for (fold, setting), grower in begun.growers.items():
                rules = begun.rules[fold][setting]
                self.growers[fold, setting] = _replay_steps(rules, grower)
        self.start_trackers()

    def start_trackers(self):
        training = self.training
        penalties = [
            [ratio * training.curvature(len(train)) for ratio in ALPHA_GRID]
            for train, _ in training.folds
        ]
        for setting in range(len(self.settings)):
            self.trackers[setting] = self.tracker_class(
                training.folds, training.y, penalties, self.max_rules
            )

    def start_paths(self):
        training = self.training
        for fold, (train, _) in enumerate(training.folds):
            for vocabulary in self.vocabularies:
                self.families[fold, vocabulary] = self.start_family(vocabulary, train)
            for setting, (vocabulary, depth) in enumerate(self.settings):
                family = self.families[fold, vocabulary]
                self.growers[fold, setting] = _family_steps(family, depth)
        for setting, (vocabulary, depth) in enumerate(self.settings):
            if depth == 2 and (vocabulary, 3) in self.settings:
                self.deeper[setting] = self.settings.index((vocabulary, 3))
                self.shared[setting] = np.ones(len(training.folds), dtype=bool)
                self.same_rule[setting] = np.zeros(len(training.folds), dtype=bool)
                self.same_rule_at[setting] = -1

    def start_family(self, vocabulary, train):
        training = self.training
        context = training.context(vocabulary, train)
        described = training.described(vocabulary)
        basis = _hat_design(training.X[train], context[0], described)
        # A basis that is too large for all the products of the search can still help to prove
        # that no longer rule is good enough.
        basis_for_bound = None
        if basis is not None and basis[0].shape[1] > HATS_MAX * len(described):
            if basis[0].shape[1] <= BAR_REJ * len(described):
                basis_for_bound = basis
            basis = None
        state = _PathState(
            training,  # it reads the settings only
            context,
            training.y[train],
            self.max_rules,
            ALPHA_GEN * training.curvature(len(train)),
            basis,
            basis_for_bound,
        )
        return _DepthFamily(state, [depth for v, depth in self.settings if v == vocabulary])

    def prepare(self, settings):
        """Tell the families which depths go on, so that they search for these only."""
        for (fold, vocabulary), family in self.families.items():
            family.want = {
                self.settings[s][1]
                for s in settings
                if self.settings[s][0] == vocabulary and self.growing[s, fold]
            }

    def advance(self, setting):
        last = self.sizes[setting]
        in_train, in_held_out = self.next_columns(setting)
        growing = self.growing[setting]
        if setting in self.deeper:
            todo = growing & ~self.follow(setting)
        else:
            todo = growing
            for other, deeper in self.deeper.items():
                if deeper == setting:
                    self.lead(other)
        results = None
        if growing.any():
            results = self.add_columns(setting, in_train, in_held_out, todo)
        self.record(setting, last, results)
        self.sizes[setting] += 1

    def next_columns(self, setting):
        """One more rule in each fold. Return its memberships in the training rows and in the
        held-out rows: one line per fold, zeros at the end of the shorter ones."""
        tracker = self.trackers[setting]
        memberships = self.training.memberships[self.settings[setting][0]]
        n_folds = len(self.training.folds)
        in_train = np.zeros((n_folds, tracker.Q.shape[1]))
        in_held_out = np.zeros((n_folds, tracker.Qv.shape[1]))
        for fold, (train, held_out) in enumerate(self.training.folds):
            rule = self.next_rule(fold, setting)
            if rule is not None:
                column = _rule_matrix(memberships, [rule])[:, 0]
                in_train[fold, : len(train)] = column[train]
                in_held_out[fold, : len(held_out)] = column[held_out]
        return in_train, in_held_out

    def follow(self, setting):
        """Depth 2 is about to compute its losses. Return the folds where it need not, because
        depth 3 will compute the same ones."""
        deeper = self.deeper[setting]
        shared, same = self.shared[setting], self.same_rule[setting]
        for fold in range(len(shared)):
            family = self.families[fold, self.settings[setting][0]]
            state = family.of.get(2)
            same[fold] = bool(
                self.growing[setting, fold]
                and state is not None
                and family.of.get(3) is state
                and 3 in family.pend
            )
            if shared[fold] and not same[fold]:
                self.part(setting, deeper, fold)
        self.same_rule_at[setting] = self.sizes[setting]
        return shared & same

    def lead(self, setting):
        """Depth 3 is about to compute its losses. Where depth 2 (``setting``) does not take the
        same rule, it needs its own copy of the fits up to here."""
        deeper = self.deeper[setting]
        last = self.sizes[deeper]
        together = self.same_rule_at[setting] == last and self.sizes[setting] == last + 1
        for fold in range(len(self.training.folds)):
            if self.shared[setting][fold] and not (together and self.same_rule[setting][fold]):
                self.part(setting, deeper, fold)

    def part(self, setting, deeper, fold):
        _copy_fold(self.trackers[deeper], self.trackers[setting], fold)
        self.shared[setting][fold] = False

    def add_columns(self, setting, in_train, in_held_out, todo):
        """New values for each entry of ``tables``: ``values[fold, ratio]``."""
        return (self.trackers[setting].add(in_train, in_held_out, todo),)

    def record(self, setting, last, results):
        """Write the new losses. A path that has ended keeps its last loss."""
        for fold in range(len(self.training.folds)):
            if self.growing[setting, fold]:
                for table, values in zip(self.tables, results):
                    table[fold, setting, last] = values[fold]
            elif last > 0:
                for table in self.tables:
                    table[fold, setting, last] = table[fold, setting, last - 1]
            else:
                self.losses[fold, setting, last] = self.trackers[setting].base[fold]
        for follower, deeper in self.deeper.items():
            if deeper == setting:
                shared = self.shared[follower]
                for table in self.tables:
                    table[shared, follower, last] = table[shared, setting, last]

    def stays_behind(self, setting):
        size = self.sizes[setting]
        losses = self.losses[:, setting, :size].sum(axis=0)
        _, best, error = _lowest(self.losses)
        bar = best + max(error, best * SELECT_TOL)
        return _stays_above(losses, bar, self.max_rules - size)


class _FastRace(_ClassificationRace):
    """The race for log losses in float32: ``errors`` bounds the error of each loss.

    Decisions raise ``_Unsure`` when the bounds are too wide for a yes or a no. ``decide`` then
    computes the doubtful losses again, and asks again.
    """

    tracker_class = _FastPaths

    def __init__(self, training, settings):
        super().__init__(training, settings)
        self.errors = np.zeros(self.losses.shape)
        self.tables = [self.losses, self.errors]
        self.precise = np.zeros(self.losses.shape[1:], dtype=bool)  # already computed again

    def add_columns(self, setting, in_train, in_held_out, todo):
        results = self.trackers[setting].add(in_train, in_held_out, todo)
        if self.trackers[setting].bad:
            raise _Unsure
        return results

    def decide(self, question):
        """The answer of a function that may raise ``_Unsure``."""
        for _ in range(REFINE_ROUNDS):
            try:
                return question()
            except _Unsure as doubt:
                if doubt.mask is None:
                    raise
                todo = doubt.mask & ~self.precise
                if not todo.any():
                    raise
                self.compute_again(todo)
        return question()

    def compute_again(self, cells):
        """More precise losses for ``cells[setting, size - 1, ratio]``."""
        for setting, last, ratio in np.argwhere(cells).tolist():
            size = self.sizes[setting]
            for fold in range(len(self.training.folds)):
                n_rules = len(self.rules[fold][setting])
                if n_rules == 0 or last >= size:
                    continue
                tracker = self.trackers[setting]
                if setting in self.deeper and self.shared[setting][fold]:
                    tracker = self.trackers[self.deeper[setting]]
                k = min(last + 1, n_rules)
                if k > len(tracker.hist):
                    raise _Unsure
                result = tracker.refine(fold, ratio, k)
                if result is None:
                    raise _Unsure
                # The last loss of a path that has ended also counts for the larger sizes.
                end = size if k == n_rules and n_rules < size else last + 1
                self.losses[fold, setting, k - 1 : end, ratio] = result[0]
                self.errors[fold, setting, k - 1 : end, ratio] = result[1]
            self.precise[setting, last, ratio] = True

    def lowest_surely(self):
        """``_lowest``, with the errors of the loss and of its standard error."""
        place, best, spread = _lowest(self.losses)
        errors = self.errors.sum(axis=0)
        _sure_argmin(self.losses.sum(axis=0), errors, place)
        n_folds = len(self.errors)
        own = float(np.linalg.norm(self.errors[(slice(None), *place)]))
        spread_error = math.sqrt(n_folds) * own / math.sqrt(n_folds - 1)
        return place, best, spread, float(errors[place]), spread_error

    def stays_behind(self, setting):
        return self.decide(lambda: self.stays_surely_behind(setting))

    def stays_surely_behind(self, setting):
        place, best, spread, error, spread_error = self.decide(self.lowest_surely)
        bar = best + max(spread, best * SELECT_TOL)
        bar_error = error + spread_error + SELECT_TOL * error
        size = self.sizes[setting]
        losses = self.losses[:, setting, :size].sum(axis=0)
        errors = self.errors[:, setting, :size].sum(axis=0)
        last, before = size - 1, size - 1 - ES_WIN
        try:
            sizes = slice(size - ES_WIN, size)
            if not _sure_all_gt(losses[sizes], errors[sizes], bar, bar_error):
                return False
            sizes = [last, before]
            rules_left = self.max_rules - size
            fall_error = (errors[before] + errors[last]) / ES_WIN
            return _sure_all_gt(
                losses[last] - _fall(losses, 1) * rules_left,
                errors[last] + fall_error * rules_left,
                bar,
                bar_error,
            )
        except _Unsure as doubt:
            cells = np.zeros(self.precise.shape, dtype=bool)
            cells[setting, sizes] = doubt.mask
            cells[place] = True
            raise _Unsure(cells) from None

    def choose(self):
        choice, place = self.decide(self.choose_surely)
        weak = self.is_weak(*choice)
        if weak:
            choice, _ = self.decide(lambda: self.choose_surely(place))
        return (*choice, weak)

    def choose_surely(self, weak_place=None):
        """The choice of ``_Paths.choose``, and the place of the lowest loss. For the second choice
        of a weak classifier, ``weak_place`` is the place found by the first one."""
        place, best, spread, error, spread_error = self.lowest_surely()
        if weak_place is None:
            bar = best * (1.0 + SELECT_TOL) + 1e-12
            bar_error = error * (1.0 + SELECT_TOL)
        else:
            if place != weak_place:
                cells = np.zeros(self.precise.shape, dtype=bool)
                cells[place] = cells[weak_place] = True
                raise _Unsure(cells)
            bar = best + max(SE_MULT * spread, best * SELECT_TOL) + 1e-12
            bar_error = error + SE_MULT * spread_error + SELECT_TOL * error
        total, errors = self.losses.sum(axis=0), self.errors.sum(axis=0)
        try:
            return _sure_select(total, errors, bar, bar_error, self.coarse), place
        except _Unsure as doubt:
            if doubt.mask is not None:
                doubt.mask[place] = True
            raise


class _LeanRace(_FastRace):
    """``_FastRace`` with less memory: the paths share nothing, and the memberships of the rules
    are written once, by the search, in the tables of the trackers.

    ``lean[vocabulary]`` has the memberships (candidates x rows) and their basis.
    """

    tracker_class = _LeanPaths

    def __init__(self, training, settings, lean):
        self.lean = lean
        super().__init__(training, settings)

    def start_paths(self):
        """Wait for the trackers: the paths write in their tables."""

    def start_trackers(self):
        super().start_trackers()
        training = self.training
        for fold, (train, _) in enumerate(training.folds):
            contexts = {
                v: _lean_context(training.cfg, *self.lean[v], train, training.columns[v])
                for v in self.vocabularies
            }
            for setting, (vocabulary, depth) in enumerate(self.settings):
                context, basis = contexts[vocabulary]
                self.growers[fold, setting] = _grow_lean(
                    training.cfg,
                    context,
                    training.y[train],
                    depth,
                    self.max_rules,
                    ALPHA_GEN * training.curvature(len(train)),
                    basis,
                    self.trackers[setting].store(fold, len(train)),
                )

    def next_columns(self, setting):
        tracker = self.trackers[setting]
        memberships = self.lean[self.settings[setting][0]][0]
        in_held_out = np.zeros((len(self.training.folds), tracker.Qv.shape[1]))
        for fold, (_, held_out) in enumerate(self.training.folds):
            rule = self.next_rule(fold, setting)
            if rule is not None:
                in_held_out[fold, : len(held_out)] = _rule_rows(memberships, rule, held_out)
        size = self.sizes[setting] + 1
        tracker.need(size + 1)
        return tracker.Q[:, :, size], in_held_out
