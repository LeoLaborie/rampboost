"""What a model minimises, and how its weights are found.

Once the rules are chosen, a model is linear. The score of row i is

    F_i = b + sum over the rules k of w_k * (membership of row i in rule k)

or F = Q theta, where Q has a column of ones and one column per rule, and theta = (b, w_1, w_2...).
Rules that end with a linear formula have more columns: see ``_conclusions.py``.

    regression        F is the prediction                 loss = sum of (y - F)^2
    classification    p = 1 / (1 + exp(-F)) is the        loss = sum of log(1 + exp(F)) - y F
                      probability of class 1              (the log loss, with y = 0 or 1)

All the weights are fitted together. They minimise the loss plus a penalty on their squares, which
keeps the weights of rules that look alike from growing large with opposite signs:

    regression        loss + sum of pen_k theta_k^2          one linear system (ridge regression)
    classification    loss + 1/2 sum of pen_k theta_k^2      Newton's method, a few linear systems

``pen`` has one value per column of Q. The one of the intercept is PEN0, which is close to 0.

``cfg.task`` is "regression" or "binary" in all the functions that take ``cfg``.
"""

import math

import numpy as np
from scipy.linalg import cho_solve, solve_triangular

from ._config import MAX_NEWTON, PATHS_SLOW, PEN0
from ._linalg import _solve1

# ---- scores and probabilities


def _sigmoid(f):
    """Probability of class 1 for the scores f: 1 / (1 + exp(-f)), written so that no intermediate
    result overflows."""
    return 0.5 * (1.0 + np.tanh(0.5 * f))


def _sig(f):
    """The same function as ``_sigmoid``, in its direct form. It keeps its precision for very
    negative scores, where ``_sigmoid`` rounds to 0. The last digits of the two can differ."""
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-f))


# ---- the loss


def _logloss_sum(y, f):
    """Log loss of the scores f, summed over the rows: minus the log of the probability given to
    the true class (y is 0 or 1)."""
    return float(np.add.reduce(np.logaddexp(0.0, f) - y * f))


def _loss(cfg, y, F):
    """Loss of the scores F, summed over the rows: squared errors, or log loss."""
    if cfg.task == "regression":
        return float(np.sum((y - F) ** 2))
    return _logloss_sum(y, F)


def _penalised_logloss(y, F, pen, theta):
    """What the weights theta minimise in classification. F holds the scores Q theta."""
    return _logloss_sum(y, F) + 0.5 * float(np.dot(pen, theta * theta))


def _objective(cfg, Q, y, pen, theta):
    """What the weights theta minimise: the loss plus the penalty. ``_refit`` finds its minimum."""
    F = Q @ theta
    if cfg.task == "regression":
        return float(np.sum((y - F) ** 2)) + float(np.dot(pen, theta * theta))
    return _penalised_logloss(y, F, pen, theta)


def _bias0(cfg, y):
    """The intercept of a model without rules: the mean of y, or the score whose probability is the
    share of class 1 (kept between 0.0001 and 0.9999)."""
    if cfg.task == "regression":
        return float(np.mean(y))
    p = float(np.clip(np.mean(y), 0.0001, 1.0 - 0.0001))
    return float(np.log(p / (1.0 - p)))


# ---- what the search for a new rule needs to know about the loss


def _gh(cfg, y, F):
    """How the loss changes when the score of a row moves by a small d. Returns (g, h), with one
    value per row:

        regression        g = y - F    h = 1              loss(F + d) = loss(F) - 2 g d + h d^2
        classification    g = y - p    h = p (1 - p)      loss(F + d) ~ loss(F) - g d + h d^2 / 2

    g is the residual: what is left to explain. h is the weight of the row in the search. In
    classification, a row whose probability is close to 0 or 1 has little weight.
    """
    if cfg.task == "regression":
        return (y - F, np.ones(len(y)))
    p = _sigmoid(F)
    return (y - p, np.maximum(p * (1.0 - p), 1e-12))


def _dispersion(cfg, g):
    """The gain that a useless rule gets by chance, on average.

    The search ranks the rules by their gain, (q'g)^2 / (q'Hq + ...), where q holds the memberships
    in a rule and H = diag(h). (``_search.py`` calls it the score of a rule. It is not the score F
    of a row.) If g is pure noise, the mean gain is about the variance of the noise in regression,
    estimated here by the mean of g^2, and about 1 in classification. The search uses this unit to
    ask more of long rules, which have more chances to look good by luck.
    """
    if cfg.task == "regression":
        return float(np.mean(g * g))
    return 1.0


# ---- the weights


def _penalties(n_columns, alpha):
    """The penalty of each column of Q: PEN0 for the intercept, alpha for each rule."""
    pen = np.full(n_columns, alpha)
    pen[0] = PEN0
    return pen


def _refit(cfg, Q, y, pen, theta0, QT=None):
    """The weights theta that minimise ``_objective`` for the design Q and the penalties ``pen``.

    In regression, the solution of (Q'Q + D) theta = Q'y, where D = diag(pen).

    In classification, Newton's method from ``theta0``. Each round replaces the log loss by a
    parabola and moves to its minimum:

        theta <- theta - (Q'HQ + D)^-1 (Q'(p - y) + D theta),    H = diag(p (1 - p))

    The step is cut in half as long as it makes the objective larger. If the matrix is singular,
    only its diagonal is used for the step. ``QT`` is Q transposed, as a C-ordered array, if the
    caller has it already.
    """
    if cfg.task == "regression":
        return np.linalg.solve(Q.T @ Q + np.diag(pen), Q.T @ y)
    if QT is None:
        QT = np.ascontiguousarray(Q.T)
    theta = np.array(theta0, dtype=np.float64)
    F = Q @ theta
    objective = _penalised_logloss(y, F, pen, theta)
    D = np.diag(pen)
    for _ in range(MAX_NEWTON):
        p = _sigmoid(F)
        gradient = Q.T @ (p - y) + pen * theta
        h = 1.0 - p
        h *= p
        hessian = Q.T @ (QT * h).T + D
        step = _solve1(hessian, gradient)
        if step is None:
            step = gradient / np.maximum(np.diag(hessian), 1e-12)
        moved = _take_step(Q, y, pen, theta, step, objective)
        if moved is None:
            break
        theta, F, lower = moved
        gain, objective = (objective - lower, lower)
        if gain <= 1e-10 * (1.0 + abs(objective)):
            break
    return theta


def _take_step(Q, y, pen, theta, step, objective):
    """Go from theta to theta - step, or to theta - step / 2, step / 4... until the penalised log
    loss is not above ``objective``, its value at theta.

    Returns the new weights, their scores and their penalised log loss. Returns None if even a step
    about 500,000 times shorter makes it larger: theta is then the minimum, up to rounding.
    """
    length = 1.0
    while length >= 1e-06:
        candidate = theta - length * step
        F = Q @ candidate
        value = _penalised_logloss(y, F, pen, candidate)
        if value <= objective:
            return (candidate, F, value)
        length *= 0.5
    return None


def _refitted_scores(cfg, Qtr, ytr, Qva, pen):
    """Scores of the held-out rows (design ``Qva``), with weights fitted on the training rows."""
    theta0 = np.zeros(Qtr.shape[1])
    theta0[0] = _bias0(cfg, ytr)
    return Qva @ _refit(cfg, Qtr, ytr, pen, theta0)


def _refit_lag(cfg, Q, y, pen, theta, Lc, hQ):
    """``_refit`` for a classifier that receives one more rule, with fewer factorisations.

    Newton's method factors a new matrix Q'HQ + D at each round. The search that found the rule has
    already factored this matrix for the model without the rule. Here, this factor receives one
    more row, for the new column of Q, and then serves for all the rounds. The steps are less
    exact, but each one costs much less. If they do not shrink fast enough, ``_refit`` takes over.

    ``theta`` holds the weights before the rule, then 0. ``Lc`` is the lower Cholesky factor of
    Q1'HQ1 + D1 and ``hQ`` is HQ1, where Q1 is Q without its last column.
    """
    factor = _bordered_factor(Q[:, -1], pen[-1], Lc, hQ)
    if factor is None:
        return _refit(cfg, Q, y, pen, theta)
    F = Q @ theta
    objective = _penalised_logloss(y, F, pen, theta)
    previous = None
    for _ in range(MAX_NEWTON):
        gradient = Q.T @ (_sigmoid(F) - y) + pen * theta
        step = cho_solve((factor, True), gradient, check_finite=False)
        decrement = float(gradient @ step)  # twice the decrease that this step promises
        if previous is not None and decrement > PATHS_SLOW * previous:
            return _refit(cfg, Q, y, pen, theta)
        moved = _take_step(Q, y, pen, theta, step, objective)
        if moved is None:
            return theta if previous is not None else _refit(cfg, Q, y, pen, theta)
        theta, F, lower = moved
        gain, objective, previous = (objective - lower, lower, decrement)
        if gain <= 1e-10 * (1.0 + abs(objective)):
            break
    return theta


def _bordered_factor(column, penalty, Lc, hQ):
    """The Cholesky factor of Q'HQ + D when Q receives one more column. See ``_refit_lag``.

        [ Lc    0        ]        l = Lc^-1 (HQ1)' column
        [ l'    sqrt(d2) ]        d2 = column'H column + penalty - l'l

    The first column of HQ1 is h itself, because the first column of Q1 is 1. Returns None if d2 is
    lost in the rounding errors: the new column is almost a combination of the others, and the
    penalty is too small to help.
    """
    k = Lc.shape[0]
    l = solve_triangular(Lc, hQ.T @ column, lower=True, check_finite=False)
    corner = float(hQ[:, 0] @ (column * column)) + float(penalty)
    d2 = corner - float(l @ l)
    if not d2 > 1e-10 * corner:
        return None
    factor = np.zeros((k + 1, k + 1))
    factor[:k, :k] = Lc
    factor[k, :k] = l
    factor[k, k] = math.sqrt(d2)
    return factor


# ---- the threshold of a classifier


def _f1(y, pred):
    """F1 score of class 1, for y of 0 and 1 and boolean predictions: 2 tp / (2 tp + fp + fn), where
    tp, fp and fn count the true positives, the false positives and the false negatives."""
    tp = float(np.sum(pred & (y > 0.5)))
    fp = float(np.sum(pred & (y <= 0.5)))
    fn = float(np.sum(~pred & (y > 0.5)))
    return 2.0 * tp / max(2.0 * tp + fp + fn, 1.0)


def _f1_threshold(y, f):
    """The score above which to predict class 1, to get the best macro F1 (mean of the F1 scores of
    the two classes). ``f`` holds held-out scores: the model that scores a row has not seen it.

    Counting the real errors at each threshold would follow the luck of a few rows. So the scores
    are first turned into probabilities p = sigmoid(a f + b), by a logistic regression of y on f
    (Platt, 2000). Then, for each cut between two rows sorted by p, the counts are replaced by what
    p announces. If the rows above the cut are predicted 1,

        tp = sum of p above the cut        fp = sum of 1 - p above the cut
        fn = sum of p below the cut        tn = sum of 1 - p below the cut

    and the macro F1 is computed from these expected counts. The cut in p with the best macro F1 is
    brought back to the scale of f. To learn probabilities first, and then to choose the predictions
    with the best expected F1, is called the decision-theoretic approach in Nan, Chai, Lee and Chieu
    (2012), Optimizing F-measure: A Tale of Two Approaches.

    Returns 0 (a probability of 0.5) if the scores do not grow with y, or with fewer than 10 rows or
    a single class.
    """
    if y.size < 10 or y.min() == y.max():
        return 0.0
    line = _calibration(y, f)
    if line is None:
        return 0.0
    a, b = line
    p = np.sort(_sigmoid(a * f + b))[::-1]
    tp = np.concatenate([[0.0], np.cumsum(p)])
    fp = np.concatenate([[0.0], np.cumsum(1.0 - p)])
    fn = tp[-1] - tp
    tn = fp[-1] - fp
    f1_of_1 = 2.0 * tp / np.maximum(2.0 * tp + fp + fn, 1e-300)
    f1_of_0 = 2.0 * tn / np.maximum(2.0 * tn + fn + fp, 1e-300)
    macro_f1 = 0.5 * (f1_of_1 + f1_of_0)
    n_above = int(np.argmax(macro_f1))
    padded = np.concatenate([[1.0], p, [0.0]])
    cut = 0.5 * (padded[n_above] + padded[n_above + 1])
    cut = min(max(cut, 1e-06), 1.0 - 1e-06)
    return float((math.log(cut / (1.0 - cut)) - b) / a)


def _calibration(y, f):
    """(a, b) such that sigmoid(a f + b) fits y best, by Newton's method with a tiny penalty. None
    if a is not positive, that is if higher scores do not go with class 1."""
    line = np.array([1.0, 0.0])
    D = np.column_stack([f, np.ones(f.size)])
    pen = np.array([1e-06, 1e-06]) * f.size
    for _ in range(100):
        p = _sigmoid(D @ line)
        gradient = D.T @ (p - y) + pen * line
        hessian = D.T @ (D * np.maximum(p * (1.0 - p), 1e-12)[:, None]) + np.diag(pen)
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            return None
        line = line - step
        if float(np.max(np.abs(step))) < 1e-10:
            break
    a, b = (float(line[0]), float(line[1]))
    if not (np.isfinite(a) and np.isfinite(b)) or a <= 1e-06:
        return None
    return (a, b)
