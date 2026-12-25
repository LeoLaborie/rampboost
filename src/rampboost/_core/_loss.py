from scipy.linalg import cho_solve
from scipy.linalg import solve_triangular
import math
import numpy as np
from ._config import MAX_NEWTON, PATHS_SLOW
from ._linalg import _solve1

def _sigmoid(f):
    return 0.5 * (1.0 + np.tanh(0.5 * f))

def _sig(f):
    with np.errstate(over='ignore'):
        return 1.0 / (1.0 + np.exp(-f))

def _logloss_sum(y, f):
    return float(np.add.reduce(np.logaddexp(0.0, f) - y * f))

def _f1(y, pred):
    tp = float(np.sum(pred & (y > 0.5)))
    fp = float(np.sum(pred & (y <= 0.5)))
    fn = float(np.sum(~pred & (y > 0.5)))
    return 2.0 * tp / max(2.0 * tp + fp + fn, 1.0)

def _f1_threshold(y, f):
    """Logit threshold maximising the plug-in macro F1 (mean F1 of both classes) of
    Platt-calibrated held-out scores, soft counts (Nan et al. 2012)."""
    if y.size < 10 or y.min() == y.max():
        return 0.0
    ab = np.array([1.0, 0.0])
    D = np.column_stack([f, np.ones(f.size)])
    reg = np.array([1e-06, 1e-06]) * f.size
    for _ in range(100):
        p = _sigmoid(D @ ab)
        grad = D.T @ (p - y) + reg * ab
        H = D.T @ (D * np.maximum(p * (1.0 - p), 1e-12)[:, None]) + np.diag(reg)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            return 0.0
        ab = ab - step
        if float(np.max(np.abs(step))) < 1e-10:
            break
    a, b = (float(ab[0]), float(ab[1]))
    if not (np.isfinite(a) and np.isfinite(b)) or a <= 1e-06:
        return 0.0
    p = np.sort(_sigmoid(a * f + b))[::-1]
    tp = np.concatenate([[0.0], np.cumsum(p)])
    fp = np.concatenate([[0.0], np.cumsum(1.0 - p)])
    fn = tp[-1] - tp
    tn = fp[-1] - fp
    mac = tp / np.maximum(2.0 * tp + fp + fn, 1e-300) + tn / np.maximum(2.0 * tn + fn + fp, 1e-300)
    j = int(np.argmax(mac))
    pe = np.concatenate([[1.0], p, [0.0]])
    tau = min(max(0.5 * (pe[j] + pe[j + 1]), 1e-06), 1.0 - 1e-06)
    return float((math.log(tau / (1.0 - tau)) - b) / a)

def _bias0(cfg, y):
    if cfg.task == 'regression':
        return float(np.mean(y))
    p = float(np.clip(np.mean(y), 0.0001, 1.0 - 0.0001))
    return float(np.log(p / (1.0 - p)))

def _gh(cfg, y, F):
    if cfg.task == 'regression':
        return (y - F, np.ones(len(y)))
    p = _sigmoid(F)
    return (y - p, np.maximum(p * (1.0 - p), 1e-12))

def _dispersion(cfg, g):
    """Scale of the Newton gain under the null (chi-square units)."""
    if cfg.task == 'regression':
        return float(np.mean(g * g))
    return 1.0

def _loss(cfg, y, F):
    if cfg.task == 'regression':
        return float(np.sum((y - F) ** 2))
    return _logloss_sum(y, F)

def _objective(cfg, Q, y, pen, theta):
    """Penalised objective minimised by _refit."""
    F = Q @ theta
    if cfg.task == 'regression':
        return float(np.sum((y - F) ** 2)) + float(np.dot(pen, theta * theta))
    return _logloss_sum(y, F) + 0.5 * float(np.dot(pen, theta * theta))

def _refit(cfg, Q, y, pen, theta0, QT=None):
    """Ridge fit of all weights (intercept almost unpenalised). QT: Q' contiguous, if
        at hand (same products and solves as np.linalg, fewer copies)."""
    if cfg.task == 'regression':
        return np.linalg.solve(Q.T @ Q + np.diag(pen), Q.T @ y)
    theta = np.array(theta0, dtype=np.float64)
    F = Q @ theta
    obj = _logloss_sum(y, F) + 0.5 * float(np.dot(pen, theta * theta))
    D = np.diag(pen)
    for _ in range(MAX_NEWTON):
        p = _sigmoid(F)
        grad = Q.T @ (p - y) + pen * theta
        if QT is None:
            QT = np.ascontiguousarray(Q.T)
        w = 1.0 - p
        w *= p
        H = Q.T @ (QT * w).T + D
        step = _solve1(H, grad)
        if step is None:
            step = grad / np.maximum(np.diag(H), 1e-12)
        t = 1.0
        accepted = False
        cand, Fc, oc = (theta, F, obj)
        while t >= 1e-06:
            cand = theta - t * step
            Fc = Q @ cand
            oc = _logloss_sum(y, Fc) + 0.5 * float(np.dot(pen, cand * cand))
            if oc <= obj:
                accepted = True
                break
            t *= 0.5
        if not accepted:
            break
        dec = obj - oc
        theta, F, obj = (cand, Fc, oc)
        if dec <= 1e-10 * (1.0 + abs(obj)):
            break
    return theta

def _refit_lag(cfg, Q, y, pen, theta, Lc, hQ):
    """_refit by chord steps (Lc bordered)."""
    m = Q[:, -1]
    k = Lc.shape[0]
    l = solve_triangular(Lc, hQ.T @ m, lower=True, check_finite=False)
    c = float(hQ[:, 0] @ (m * m)) + float(pen[-1])
    d2 = c - float(l @ l)
    if not d2 > 1e-10 * c:
        return _refit(cfg, Q, y, pen, theta)
    Lf = np.zeros((k + 1, k + 1))
    Lf[:k, :k] = Lc
    Lf[k, :k] = l
    Lf[k, k] = math.sqrt(d2)
    F = Q @ theta
    obj = _logloss_sum(y, F) + 0.5 * float(np.dot(pen, theta * theta))
    last = None
    for _ in range(MAX_NEWTON):
        grad = Q.T @ (_sigmoid(F) - y) + pen * theta
        step = cho_solve((Lf, True), grad, check_finite=False)
        dec = float(grad @ step)
        if last is not None and dec > PATHS_SLOW * last:
            return _refit(cfg, Q, y, pen, theta)
        t = 1.0
        while t >= 1e-06:
            cand = theta - t * step
            Fc = Q @ cand
            oc = _logloss_sum(y, Fc) + 0.5 * float(np.dot(pen, cand * cand))
            if oc <= obj:
                break
            t *= 0.5
        else:
            return theta if last is not None else _refit(cfg, Q, y, pen, theta)
        gain = obj - oc
        theta, F, obj, last = (cand, Fc, oc, dec)
        if gain <= 1e-10 * (1.0 + abs(obj)):
            break
    return theta
