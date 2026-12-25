"""Moving the ends of the ramps.

The search only tries ramps between quantiles of a column. Once the rules are chosen, their ramps
can be adjusted: this file moves all the ends a and b together, to lower the training loss.

For given ends, the best weights theta come from ``_refit``. So the only unknowns are the ends:

    J(ends) = 1/n * minimum over theta of [ loss(y, Q theta) + penalty(theta) ]

where Q, the design matrix, holds the memberships in the rules and depends on the ends. To minimise
over one group of unknowns by formula and over the other by a gradient method is called variable
projection (Golub and Pereyra, 1973). The gradient of J stays short. At the best theta, a small
change of theta does not change the bracket, so theta can be held fixed. If c is a condition of
rule k,

    dJ/da_c = 1/n * sum over the rows of dloss/dF * theta_k * others * dm_c/da_c

where F = Q theta, m_c is the membership in c, and ``others`` is the product of the memberships in
the other conditions of rule k. The same holds for b_c.

The optimiser, L-BFGS-B, does not see a and b but the centre u of the ramp and the logarithm v of
its half-width, both in units of the standard deviation s of the column:

    a = s (u - exp(v))     dJ/du = s (dJ/da + dJ/db)
    b = s (u + exp(v))     dJ/dv = s exp(v) (dJ/db - dJ/da)

A ramp then keeps a < b, and steps have the same size on all columns. The centre stays between the
smallest and the largest value of the column. The half-width stays between REFINE_WMIN and
REFINE_WMAX standard deviations.

A long optimisation ends up following the noise. Its number of iterations is therefore chosen by
cross-validation, among a few values.
"""

import math

import numpy as np
from scipy.optimize import minimize

from ._config import MISSING, NUMERICAL_ERRORS, REFINE_FUN_FACTOR, REFINE_WMAX, REFINE_WMIN
from ._labels import _cond_data, _cond_design, _cond_mu
from ._loss import _bias0, _logloss_sum, _loss, _refit, _sigmoid


def _refine_path(cfg, Xtr, y, lay, pen, checks, upto=None):
    """Move the ends of all the ramps of a model, and return them after 0, 4, 12... iterations.

    ``lay`` describes the conditions (see ``_layout``) and ``pen`` holds the penalties of the
    intercept and of the rules. ``checks`` lists the numbers of iterations to report. Returns one
    pair (a, b) for each of them, with one value per condition. 0 stands for the ends of ``lay``.

    ``upto`` stops the optimiser earlier, when the later checks are of no use. The iterates before
    that are the same, and the later checks get the last one.
    """
    start = (lay["a"].copy(), lay["b"].copy())
    ramps = np.flatnonzero(lay["kind"] != MISSING)
    last_check = int(max(checks))
    if ramps.size == 0 or last_check <= 0:
        return [start for _ in checks]
    Xc, obs = _cond_data(Xtr, lay["var"])
    scale, x0, bounds = _centres_and_widths(Xc, obs, lay, ramps)
    rule_of, place_of = (lay["rule"][ramps], lay["pos"][ramps])
    n, m = (len(y), ramps.size)
    theta0 = np.zeros(lay["slot"].shape[0] + 1)
    theta0[0] = _bias0(cfg, y)
    latest = {"theta": theta0}  # where the next search for the weights starts (classification)

    def ends(x):
        """a and b of every condition, for the centres x[:m] and the log half-widths x[m:]."""
        half_width = np.exp(x[m:])
        a, b = (start[0].copy(), start[1].copy())
        a[ramps] = scale * (x[:m] - half_width)
        b[ramps] = scale * (x[:m] + half_width)
        return (a, b, half_width)

    def objective(x):
        """J and its gradient by x. A huge J sends the optimiser back if a number is not finite."""
        a, b, half_width = ends(x)
        mu, _, dA, dB = _cond_mu(Xc, obs, lay["kind"], a, b, grad=True)
        Q, M = _cond_design(mu, lay["slot"])
        theta = _refit(cfg, Q, y, pen, latest["theta"])
        if not np.all(np.isfinite(theta)):
            return (1e30, np.zeros_like(x))
        latest["theta"] = theta
        F = Q @ theta
        penalty = float(pen @ (theta * theta))
        if cfg.task == "regression":
            residual = y - F
            J = (float(residual @ residual) + penalty) / n
            dF = -2.0 * residual / n
        else:
            J = (_logloss_sum(y, F) + 0.5 * penalty) / n
            dF = (_sigmoid(F) - y) / n
        by_membership = dF[:, None] * _products_of_others(M)[:, rule_of, place_of]
        weight = theta[1 + rule_of]
        by_a = weight * np.einsum("ic,ic->c", by_membership, dA[:, ramps])
        by_b = weight * np.einsum("ic,ic->c", by_membership, dB[:, ramps])
        gradient = np.concatenate([scale * (by_a + by_b), scale * half_width * (by_b - by_a)])
        if not np.isfinite(J) or not np.all(np.isfinite(gradient)):
            return (1e30, np.zeros_like(x))
        return (J, gradient)

    iterates = []
    try:
        minimize(
            objective,
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            callback=iterates.append,
            options={
                "maxiter": last_check if upto is None else int(min(max(upto, 1), last_check)),
                "maxfun": REFINE_FUN_FACTOR * last_check + 5,
                "ftol": 1e-12,
                "gtol": 1e-10,
            },
        )
    except NUMERICAL_ERRORS as error:
        cfg.monitor.failed("ends of the ramps", error)
    path = []
    for check in checks:
        if check <= 0 or not iterates:
            path.append(start)
        else:
            path.append(ends(iterates[min(int(check), len(iterates)) - 1])[:2])
    return path


def _centres_and_widths(Xc, obs, lay, ramps):
    """The starting point of the optimiser and its limits.

    ``ramps`` lists the conditions to move. Returns the unit s of each one, the starting point (all
    the centres, then all the log half-widths) and one pair of limits for each coordinate. The
    limits are widened, if needed, to contain the starting point.
    """
    count = np.maximum(obs.sum(axis=0), 1)
    mean = Xc.sum(axis=0) / count  # Xc holds 0 where the value is missing
    deviation = np.sqrt(np.where(obs, (Xc - mean) ** 2, 0.0).sum(axis=0) / count)
    scale = np.where(deviation > 1e-12, deviation, np.maximum(np.abs(mean), 1.0))[ramps]
    # Infinite if the column has no known value in these rows. The centre then does not move.
    smallest = np.where(obs, Xc, np.inf).min(axis=0)[ramps]
    largest = np.where(obs, Xc, -np.inf).max(axis=0)[ramps]
    a, b = (lay["a"][ramps], lay["b"][ramps])
    centre = 0.5 * (a + b) / scale
    log_width = np.log(0.5 * (b - a) / scale)
    lower = np.concatenate(
        [
            np.where(np.isfinite(smallest), np.minimum(smallest / scale, centre), centre),
            np.minimum(math.log(REFINE_WMIN), log_width),
        ]
    )
    upper = np.concatenate(
        [
            np.where(np.isfinite(largest), np.maximum(largest / scale, centre), centre),
            np.maximum(math.log(REFINE_WMAX), log_width),
        ]
    )
    return (scale, np.concatenate([centre, log_width]), list(zip(lower.tolist(), upper.tolist())))


def _products_of_others(M):
    """For M[i, k, s], the membership of row i in the condition at place s of rule k, the product of
    the memberships at the other places of this rule. ``_layout`` gives at least 3 places."""
    n_places = M.shape[2]
    products = np.empty_like(M)
    for place in range(n_places):
        others = [other for other in range(n_places) if other != place]
        product = M[:, :, others[0]] * M[:, :, others[1]]
        for other in others[2:]:
            product = product * M[:, :, other]
        products[:, :, place] = product
    return products


def _refined_loss(cfg, X, lay, a, b, tr, va, y, pen):
    """Loss on the validation rows ``va`` of a model whose conditions have the ends a and b. Its
    weights, and the memberships of missing values, come from the training rows ``tr``."""
    Xc, obs = _cond_data(X[tr], lay["var"])
    mu, fill = _cond_mu(Xc, obs, lay["kind"], a, b)
    Qtr, _ = _cond_design(mu, lay["slot"])
    theta0 = np.zeros(Qtr.shape[1])
    theta0[0] = _bias0(cfg, y[tr])
    theta = _refit(cfg, Qtr, y[tr], pen, theta0)
    Xc, obs = _cond_data(X[va], lay["var"])
    mu, _ = _cond_mu(Xc, obs, lay["kind"], a, b, fill=fill)
    Qva, _ = _cond_design(mu, lay["slot"])
    return _loss(cfg, y[va], Qva @ theta)
