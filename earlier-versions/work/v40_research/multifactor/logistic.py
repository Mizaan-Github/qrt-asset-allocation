"""Exact small-dimensional L2 logistic regression using only NumPy.

The objective matches sklearn LogisticRegression(C=C, fit_intercept=False).
All inputs are supplied by caller; this module reads no files.
"""
import numpy as np


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    nonnegative = z >= 0
    out[nonnegative] = 1.0 / (1.0 + np.exp(-z[nonnegative]))
    e = np.exp(z[~nonnegative])
    out[~nonnegative] = e / (1.0 + e)
    return out


def fit_logistic(x, y, C=1.0, max_iter=100, tol=1e-10):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    assert x.ndim == 2 and len(x) == len(y) and len(y) > 0
    assert np.isfinite(x).all() and np.isin(y, [0, 1]).all() and C > 0
    w = np.zeros(x.shape[1], dtype=float)
    n = len(y)
    penalty = 1.0 / C

    def objective(v):
        z = x @ v
        return float(np.sum(np.logaddexp(0, z) - y * z) + .5 * penalty * (v @ v))

    for iteration in range(max_iter):
        z = x @ w
        p = sigmoid(z)
        grad = x.T @ (p - y) + penalty * w
        residual = float(np.max(np.abs(grad)) / n)
        if residual <= tol:
            return w, dict(iterations=iteration, gradient_mean_maxabs=residual,
                           objective=objective(w), converged=True)
        curvature = p * (1.0 - p)
        hessian = x.T @ (curvature[:, None] * x) + penalty * np.eye(x.shape[1])
        step = np.linalg.solve(hessian, grad)
        before = objective(w)
        expected = float(grad @ step)
        length = 1.0
        for _ in range(50):
            trial = w - length * step
            after = objective(trial)
            if after <= before - 1e-4 * length * expected + 1e-12 * max(1.0, abs(before)):
                break
            length *= .5
        else:
            raise RuntimeError('Newton backtracking failed')
        w = trial
    raise RuntimeError('Newton did not converge: mean max gradient %r' % residual)


def predict_proba(x, coefficients):
    return sigmoid(np.asarray(x) @ np.asarray(coefficients))
