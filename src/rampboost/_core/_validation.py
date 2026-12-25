"""Cross-validation: how well a model does on rows that it has not seen.

``_folds`` cuts the rows in 5 parts. Each part is held out in turn: a model is fitted on the other
rows and its loss is measured on this part. Added up over the parts, this is the held-out loss. The
set of candidate conditions, the largest number of conditions in a rule, the number of rules, the
penalty and other choices of a fit come from comparing held-out losses. (A candidate condition is
also called a label, as in ``_labels.py``. This has nothing to do with the classes of the target.)

A fold is a pair (train, held_out): the positions of the rows that fit the weights, and of the rows
held out.

The number of rules and the penalty are chosen together. In each fold, the search gives a path: its
rules, in the order in which they were found. The candidate models are the first k rules of the
path, for every k, with every penalty of ALPHA_GRID. That can be hundreds of models per path. In
regression, ``_path_losses`` gets all their losses from one matrix factorisation per penalty.

The penalty on the squares of the weights is

    alpha = ratio * number of training rows * row_curvature

where ALPHA_GRID holds the ratios, and row_curvature is the weight of a row (h in ``_gh``) in a
model without rules: 1 in regression, p (1 - p) in classification, with p the share of class 1, kept
between 0.01 and 0.99. The loss is a sum over the rows, so the penalty has to grow with their
number: a ratio chosen in the folds then means the same on all the rows.
"""

import math

import numpy as np
from scipy.linalg import solve_triangular
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold

from ._config import (
    ALPHA_GRID,
    FOLD_MIN,
    HATS_MAX,
    HOLD_ROWS,
    LEAN_MEM,
    REPEAT_ROWS,
    SMALL_RATIOS,
    SMALL_RATIOS_MAX_RULES,
)
from ._hat import _hat_design
from ._labels import _moved_designs, _rule_matrix
from ._loss import _bias0, _loss, _penalties, _refitted_scores
from ._trackers import _LogitPath

# ---- folds


def _folds(cfg, y, groups=None):
    """The folds, as a list of (train, held_out).

    The rows are shuffled, then cut in 5, twice with two different shuffles: every row is held out
    two times. From REPEAT_ROWS rows on, one cut is enough, and only the first folds are kept:
    enough to hold out about HOLD_ROWS rows, and at least FOLD_MIN folds.

    In classification, each part gets its share of each class, if both classes have at least 5 rows.
    ``groups`` gives a group to each row. A group is then never on both sides of a fold, and the
    shares of the classes are only as equal as the groups allow. In classification with groups, a
    fold is dropped if it holds out no row, or if a single class is left to train on: some rows are
    then held out less often.
    """
    n = len(y)
    repeats = cfg.cv_repeats if n < REPEAT_ROWS else 1
    folds = []
    for repeat in range(repeats):
        # scikit-learn refuses seeds from 2**32 on.
        seed = (cfg.seed * 7919 + 13 * repeat + 1) % 2147483647
        if groups is None:
            folds.extend(_row_folds(cfg, y, seed))
        else:
            folds.extend(_group_folds(cfg, y, groups, seed))
    if groups is not None and cfg.task == "binary":
        folds = [
            (train, held_out)
            for train, held_out in folds
            if y[train].min() < y[train].max() and held_out.size
        ]
        if len(folds) < 2:
            raise ValueError("groups cannot be used: each class needs rows in at least two groups.")
    if repeats == 1:
        folds = folds[: max(FOLD_MIN, math.ceil(HOLD_ROWS * cfg.cv_folds / n))]
    return folds


def _row_folds(cfg, y, seed):
    """One cut of the rows, without groups."""
    rows = np.zeros(len(y))
    if cfg.task == "binary" and np.bincount(y.astype(int), minlength=2).min() >= cfg.cv_folds:
        splitter = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=seed)
        return splitter.split(rows, y.astype(int))
    return KFold(n_splits=cfg.cv_folds, shuffle=True, random_state=seed).split(rows)


def _group_folds(cfg, y, groups, seed):
    """One cut of the rows that keeps each group in one part. With few groups, or with few rows in
    both classes, there are fewer than 5 parts. In classification, a part can be empty, or leave a
    single class to the training rows: ``_folds`` removes these folds."""
    rows = np.zeros(len(y))
    n_parts = min(cfg.cv_folds, len(np.unique(groups)))
    if cfg.task == "binary":
        # scikit-learn refuses more parts than rows in the largest class.
        n_parts = min(n_parts, int(np.bincount(y.astype(int)).max()))
        splitter = StratifiedGroupKFold(n_splits=n_parts, shuffle=True, random_state=seed)
        return splitter.split(rows, y.astype(int), groups)
    splitter = GroupKFold(n_splits=n_parts, shuffle=True, random_state=seed)
    return splitter.split(rows, y, groups)


# ---- losses of a path, for every number of rules and every penalty


def _path_losses(cfg, R_train, y_train, R_held_out, y_held_out, scale, kmax=None):
    """Held-out loss of the first k rules of a path, for k = 1 to ``kmax`` (by default the limit
    ``cfg.max_rules``) and for every penalty.

    ``R_train`` and ``R_held_out`` hold the memberships of the training and of the held-out rows in
    the rules of the path. ``scale`` turns a ratio of ALPHA_GRID into a penalty: rows *
    row_curvature. Returns a table (kmax x penalties). If the path has fewer than ``kmax`` rules,
    its last line is repeated.

    In classification, more than SMALL_RATIOS_MAX_RULES rules with one of the SMALL_RATIOS smallest
    penalties are not allowed: their loss is infinite.
    """
    if kmax is None:
        kmax = cfg.max_rules
    n_rules = R_train.shape[1]
    if n_rules == 0:
        without_rules = _loss(cfg, y_held_out, np.full(len(y_held_out), _bias0(cfg, y_train)))
        return np.full((kmax, len(ALPHA_GRID)), without_rules)
    alphas = [ratio * scale for ratio in ALPHA_GRID]
    losses = np.zeros((kmax, len(ALPHA_GRID)))
    if cfg.task == "binary":
        path = _LogitPath(y_train, y_held_out, alphas, n_rules)
        for k in range(n_rules):
            losses[k] = path.add(R_train[:, k], R_held_out[:, k])
    else:
        Q_train = np.column_stack([np.ones(len(y_train)), R_train])
        Q_held_out = np.column_stack([np.ones(len(y_held_out)), R_held_out])
        found = _ridge_path_losses(Q_train, y_train, Q_held_out, y_held_out, alphas, kmax)
        if found is None:
            found = _ridge_losses_one_by_one(Q_train, y_train, Q_held_out, y_held_out, alphas)
        losses[:n_rules] = found
    losses[n_rules:] = losses[n_rules - 1]
    if cfg.task == "binary":
        losses[SMALL_RATIOS_MAX_RULES:, :SMALL_RATIOS] = np.inf
    return losses


def _ridge_path_losses(Q_train, y_train, Q_held_out, y_held_out, alphas, kmax):
    """Squared errors of the ridge regressions on the first columns of a design: line k - 1 is for
    the intercept and k rules, with one column per penalty.

    Q'Q + D = L L' is factored once per penalty D. The top left corner of L is the factor of the
    same problem with fewer columns. With

        z = L^-1 Q'y        W = Q_held_out (L')^-1

    the prediction of the held-out rows by the first columns is therefore the sum of W_j z_j over
    these columns j: a running sum gives all the models.

    Q receives columns of 0 up to ``kmax`` rules. They change no prediction. Without them, rounding
    errors would depend on the length of the path, and the losses of the first rules would change
    in their last digits when the path grows.

    Returns None if a factorisation fails or if a loss is not finite.
    """
    n_columns = Q_train.shape[1]
    missing = kmax + 1 - n_columns
    Q_train = np.hstack([Q_train, np.zeros((len(y_train), missing))])
    Q_held_out = np.hstack([Q_held_out, np.zeros((len(y_held_out), missing))])
    gram = Q_train.T @ Q_train
    target = Q_train.T @ y_train
    losses = np.zeros((n_columns - 1, len(alphas)))
    for i, alpha in enumerate(alphas):
        try:
            L = np.linalg.cholesky(gram + np.diag(_penalties(kmax + 1, alpha)))
        except np.linalg.LinAlgError:
            return None
        z = solve_triangular(L, target, lower=True, check_finite=False)
        W = solve_triangular(L, Q_held_out.T, lower=True, check_finite=False).T
        predictions = np.cumsum(W * z[None, :], axis=1)[:, 1:n_columns]
        losses[:, i] = np.sum((y_held_out[:, None] - predictions) ** 2, axis=0)
    return losses if np.all(np.isfinite(losses)) else None


def _ridge_losses_one_by_one(Q_train, y_train, Q_held_out, y_held_out, alphas):
    """The same table as ``_ridge_path_losses``, with one linear system per model."""
    n_columns = Q_train.shape[1]
    gram = Q_train.T @ Q_train
    target = Q_train.T @ y_train
    losses = np.zeros((n_columns - 1, len(alphas)))
    for i, alpha in enumerate(alphas):
        for k in range(2, n_columns + 1):
            theta = np.linalg.solve(gram[:k, :k] + np.diag(_penalties(k, alpha)), target[:k])
            losses[k - 2, i] = float(np.sum((y_held_out - Q_held_out[:, :k] @ theta) ** 2))
    return losses


# ---- held-out scores of given rules


def _rule_designs(memberships, rules, train, held_out):
    """The design matrices [1, membership in each rule] of the training and of the held-out rows.
    ``memberships`` has all the rows, and one column per label."""
    R = _rule_matrix(memberships, rules)
    return (
        np.column_stack([np.ones(len(train)), R[train]]),
        np.column_stack([np.ones(len(held_out)), R[held_out]]),
    )


def _heldout_loss(cfg, memberships, rules, train, held_out, y, penalty):
    """Loss of a list of rules on the held-out rows, with weights fitted on the training rows."""
    Q_train, Q_held_out = _rule_designs(memberships, rules, train, held_out)
    penalties = _penalties(Q_train.shape[1], penalty)
    scores = _refitted_scores(cfg, Q_train, y[train], Q_held_out, penalties)
    return _loss(cfg, y[held_out], scores)


def _oof_paths(cfg, memberships, paths, setting, size, ratio, folds, y, row_curvature):
    """Held-out scores of the first ``size`` rules of the paths of one setting. A setting is a
    vocabulary and a largest number of conditions in a rule.

    ``paths[fold][setting]`` is a path. ``ratio`` is the penalty ratio of the weights. Returns the
    targets of the held-out rows and their scores, one fold after the other.
    """
    targets, scores = ([], [])
    for fold, (train, held_out) in enumerate(folds):
        rules = list(paths[fold][setting][:size])
        Q_train, Q_held_out = _rule_designs(memberships, rules, train, held_out)
        penalties = _penalties(Q_train.shape[1], ratio * len(train) * row_curvature)
        targets.append(y[held_out])
        scores.append(_refitted_scores(cfg, Q_train, y[train], Q_held_out, penalties))
    return (np.concatenate(targets), np.concatenate(scores))


def _oof_pipeline(
    cfg, X, memberships, fold_rules, fold_ends, refine_steps, checks, folds, y, ratio, row_curvature
):
    """Held-out scores of the rules of each fold, after the swaps and after the moves of their ends.

    ``fold_rules[fold]`` holds the rules. ``fold_ends[fold]`` is None or a pair: the conditions of
    these rules (see ``_layout``), and their ends after each number of steps in ``checks`` (see
    ``_refine_path``). ``refine_steps`` is the number of steps that was chosen, 0 for ends that did
    not move. Returns the same thing as ``_oof_paths``.
    """
    targets, scores = ([], [])
    for fold, (train, held_out) in enumerate(folds):
        if fold_rules[fold] and refine_steps > 0 and fold_ends[fold] is not None:
            layout, ends_after = fold_ends[fold]
            a, b = ends_after[checks.index(refine_steps)]
            Q_train, Q_held_out = _moved_designs(X, layout, a, b, train, held_out)
        else:
            Q_train, Q_held_out = _rule_designs(memberships, fold_rules[fold], train, held_out)
        penalties = _penalties(Q_train.shape[1], ratio * len(train) * row_curvature)
        targets.append(y[held_out])
        scores.append(_refitted_scores(cfg, Q_train, y[train], Q_held_out, penalties))
    return (np.concatenate(targets), np.concatenate(scores))


# ---- large data


def _lean_setup(cfg, X, memberships, specs, members, vocabs, folds, configs):
    """Prepare the search for classification rules when the memberships of all the folds would take
    too much memory. Returns None if this way does not suit the data.

    ``_hat.py`` writes the ramps of a column as sums of a few basis columns. The search then keeps
    one table of memberships for all the folds, and a small basis per fold. This is of use only if
    each set of labels has a small basis, at most HATS_MAX times its number of labels, and if the
    whole search stays under LEAN_MEM bytes.

    ``memberships[v]`` holds the memberships of the rows in the labels of vocabulary v, ``members``
    the positions of these labels in ``specs``, and ``configs`` the settings to try. Returns, for
    each vocabulary, the memberships with one line per label, and the basis. It also replaces the
    tables of ``memberships`` by views of the returned ones, so that nothing is stored twice.
    """
    bases = {}
    n_basis = 0
    for v in vocabs:
        labels = [specs[int(l)] for l in members[v]]
        bases[v] = _hat_design(X, memberships[v], labels)
        size = bases[v][0].shape[1]
        if size > HATS_MAX * len(labels):
            return None
        n_basis += size
    n_labels = sum(memberships[v].shape[1] for v in vocabs)
    if _lean_bytes(cfg, len(X), n_labels, n_basis, folds, len(configs)) > LEAN_MEM:
        return None
    lean = {}
    for v in vocabs:
        by_label = np.ascontiguousarray(memberships[v].T)
        memberships[v] = by_label.T
        lean[v] = (by_label, bases[v])
    return lean


def _lean_bytes(cfg, n, n_labels, n_basis, folds, n_configs):
    """Memory that the search prepared by ``_lean_setup`` can take, in bytes, with 8 bytes per
    number and 4 in single precision."""
    n_train = max(len(train) for train, _ in folds)
    n_held = max(len(held_out) for _, held_out in folds)
    n_folds, n_columns = (len(folds), cfg.max_rules + 1)
    # For each path: the design matrix and, on the training rows, orthonormal columns that span the
    # same space.
    designs = n_configs * n_folds * n_columns * (16.0 * n_train + 8.0 * n_held)
    # The basis on the training rows of each fold, in double and in single precision.
    basis = 12.0 * n_folds * n_train * n_basis
    memberships = 8.0 * n * n_labels
    # For each path and each penalty: an inverse Hessian, and vectors over the training rows.
    solvers = 8.0 * n_configs * n_folds * len(ALPHA_GRID) * (n_columns**2 + 3 * n_train)
    return designs + basis + memberships + solvers
