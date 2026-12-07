"""Metric of the C-Lasso step (scaled C-Lasso).

The C-Lasso of ``simulation_lib.PNL_est_FF`` penalises, and ``classify`` assigns
by, the Euclidean distance ||b_g - a_k||. That distance depends on the units of
the regressors. In the peer-effect model the first regressor is the peers'
average CCP, which varies little within a group, so the group-level peer
effect is estimated with a much larger sampling SD than the covariate slope and
dominates the distance.

This module runs the same C-Lasso in the metric ||M (b_g - a_k)||. Because
X b = (X M^{-1}) (M b), that is exactly the Euclidean C-Lasso applied to the
transformed regressors X M^{-1}, with b~ = b M (row vectors, M symmetric):
the likelihood is unchanged, the penalty and the assignment use M, and the
partition it returns is used with the original regressors downstream.

Metrics:
  euclid       M = I (the paper's C-Lasso; the runner then does not call this module)
  within_diag  M = D^{1/2}, D = diag of the pooled within-group covariance of X
               (each regressor standardised by its within-group SD)
  within_full  M = S^{1/2}, S = pooled within-group covariance of X (whitening)
M is scaled to det(M) = 1, so only the shape of the metric changes, not its
overall size relative to the C-Lasso tuning lambda. If the group-level
estimates have sampling covariance proportional to S^{-1} (common weights),
nearest-centre assignment in the within_full metric is the Gaussian
likelihood (LDA) rule.
"""
from __future__ import annotations

import numpy as np

METRICS = ("euclid", "within_diag", "within_full")


def within_cov(X: np.ndarray, n_vec: np.ndarray) -> np.ndarray:
    """Pooled within-group covariance of the columns of X (groups stacked by n_vec)."""
    X = np.asarray(X, dtype=float)
    n_vec = np.asarray(n_vec, dtype=int)
    offs = np.concatenate([[0], np.cumsum(n_vec)])
    Z = np.empty_like(X)
    for g in range(len(n_vec)):
        s, e = offs[g], offs[g + 1]
        Z[s:e] = X[s:e] - X[s:e].mean(axis=0)
    return Z.T @ Z / max(X.shape[0] - len(n_vec), 1)


def metric_matrix(X: np.ndarray, n_vec: np.ndarray, metric: str) -> np.ndarray | None:
    """M (p x p, symmetric positive definite, det 1), or None for 'euclid'."""
    if metric == "euclid":
        return None
    if metric not in METRICS:
        raise ValueError(f"unknown C-Lasso metric {metric!r}; expected one of {METRICS}")
    S = within_cov(X, n_vec)
    if metric == "within_diag":
        S = np.diag(np.diag(S))
    w, V = np.linalg.eigh(S)
    if not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError(f"within-group covariance not positive definite: eigenvalues {w}")
    M = (V * np.sqrt(w)) @ V.T                   # S^{1/2}
    return M / np.prod(w) ** (1.0 / (2 * len(w)))  # det(M) = 1


def to_original(a: np.ndarray, M: np.ndarray | None) -> np.ndarray:
    """Centres (K x p, rows) from the transformed coordinates back to the original ones."""
    if M is None:
        return a
    return np.asarray(a, dtype=float) @ np.linalg.inv(M)
