import math

import numpy as np
from scipy.optimize import minimize

from ._config import MISSING, NUMERICAL_ERRORS, REFINE_FUN_FACTOR, REFINE_WMAX, REFINE_WMIN
from ._labels import _cond_data, _cond_design, _cond_mu
from ._loss import _bias0, _logloss_sum, _loss, _refit, _sigmoid


def _refine_path(cfg, Xtr, y, lay, pen, checks, upto=None):
    """Tune the endpoints of every ramp condition; return (a, b) after each number
    of L-BFGS-B iterations in checks (0 = initial labels). upto: iterations run (the
    same iterates as the full run; the checks past it are not wanted)."""
    a0 = lay["a"]
    b0 = lay["b"]
    kind = lay["kind"]
    slot = lay["slot"]
    out0 = (a0.copy(), b0.copy())
    rp = np.flatnonzero(kind != MISSING)
    top = int(max(checks))
    if rp.size == 0 or top <= 0:
        return [out0 for _ in checks]
    Xc, obs = _cond_data(Xtr, lay["var"])
    n = len(y)
    cnt = obs.sum(axis=0)
    den = np.maximum(cnt, 1)
    mean = np.where(obs, Xc, 0.0).sum(axis=0) / den
    sd = np.sqrt(np.where(obs, (Xc - mean) ** 2, 0.0).sum(axis=0) / den)
    s = np.where(sd > 1e-12, sd, np.maximum(np.abs(mean), 1.0))[rp]
    xmin = np.where(obs, Xc, np.inf).min(axis=0)[rp]
    xmax = np.where(obs, Xc, -np.inf).max(axis=0)[rp]
    c0 = 0.5 * (a0[rp] + b0[rp]) / s
    v0 = np.log(0.5 * (b0[rp] - a0[rp]) / s)
    lo_c = np.where(np.isfinite(xmin), np.minimum(xmin / s, c0), c0)
    hi_c = np.where(np.isfinite(xmax), np.maximum(xmax / s, c0), c0)
    lo_v = np.minimum(math.log(REFINE_WMIN), v0)
    hi_v = np.maximum(math.log(REFINE_WMAX), v0)
    m = rp.size
    x0 = np.concatenate([c0, v0])
    bounds = list(zip(np.concatenate([lo_c, lo_v]).tolist(), np.concatenate([hi_c, hi_v]).tolist()))
    rule_c = lay["rule"][rp]
    pos_c = lay["pos"][rp]
    theta_init = np.zeros(slot.shape[0] + 1)
    theta_init[0] = _bias0(cfg, y)
    state = {"theta": theta_init}
    reg = cfg.task == "regression"

    def unpack(x):
        e = np.exp(x[m:])
        a = a0.copy()
        b = b0.copy()
        a[rp] = s * (x[:m] - e)
        b[rp] = s * (x[:m] + e)
        return (a, b, e)

    def fun(x):
        a, b, e = unpack(x)
        mu, _, dA, dB = _cond_mu(Xc, obs, kind, a, b, grad=True)
        Q, M = _cond_design(mu, slot)
        theta = _refit(cfg, Q, y, pen, state["theta"])
        if not np.all(np.isfinite(theta)):
            return (1e30, np.zeros_like(x))
        state["theta"] = theta
        F = Q @ theta
        if reg:
            r = y - F
            J = (float(r @ r) + float(pen @ (theta * theta))) / n
            gF = -2.0 * r / n
        else:
            J = (_logloss_sum(y, F) + 0.5 * float(pen @ (theta * theta))) / n
            gF = (_sigmoid(F) - y) / n
        O = np.empty_like(M)
        wd = M.shape[2]
        for p_ in range(wd):
            others = [q for q in range(wd) if q != p_]
            acc = M[:, :, others[0]] * M[:, :, others[1]]
            for q in others[2:]:
                acc = acc * M[:, :, q]
            O[:, :, p_] = acc
        T = gF[:, None] * O[:, rule_c, pos_c]
        coef = theta[1 + rule_c]
        gA = coef * np.einsum("ic,ic->c", T, dA[:, rp])
        gB = coef * np.einsum("ic,ic->c", T, dB[:, rp])
        grad = np.concatenate([s * (gA + gB), s * e * (gB - gA)])
        if not np.isfinite(J) or not np.all(np.isfinite(grad)):
            return (1e30, np.zeros_like(x))
        return (J, grad)

    iterates = []

    def callback(intermediate_result):
        try:
            xk = intermediate_result.x
        except AttributeError:
            xk = intermediate_result
        iterates.append(np.array(xk, dtype=np.float64, copy=True))

    run = top if upto is None else int(min(max(upto, 1), top))
    try:
        minimize(
            fun,
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            callback=callback,
            options={
                "maxiter": run,
                "maxfun": REFINE_FUN_FACTOR * top + 5,
                "ftol": 1e-12,
                "gtol": 1e-10,
            },
        )
    except NUMERICAL_ERRORS as error:
        cfg.monitor.failed("ends of the ramps", error)
    out = []
    for c in checks:
        if c <= 0 or not iterates:
            out.append(out0)
        else:
            a, b, _ = unpack(iterates[min(int(c), len(iterates)) - 1])
            out.append((a, b))
    return out


def _refined_loss(cfg, X, lay, a, b, tr, va, y, pen):
    """Validation loss of untied, refined conditions re-fitted on the training rows."""
    Xc, obs = _cond_data(X[tr], lay["var"])
    mu, fill = _cond_mu(Xc, obs, lay["kind"], a, b)
    Qtr, _ = _cond_design(mu, lay["slot"])
    theta0 = np.zeros(Qtr.shape[1])
    theta0[0] = _bias0(cfg, y[tr])
    theta = _refit(cfg, Qtr, y[tr], pen, theta0)
    Xv, ov = _cond_data(X[va], lay["var"])
    mv, _ = _cond_mu(Xv, ov, lay["kind"], a, b, fill=fill)
    Qva, _ = _cond_design(mv, lay["slot"])
    return _loss(cfg, y[va], Qva @ theta)
