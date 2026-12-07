#!/usr/bin/env python3
"""
Pooled estimator WITH group fixed effects (unified design).

An earlier "pooled" estimator fits one NPL
logit to all groups with no group dummies and no intercept, so it ignores both
the latent clusters and the fixed effects. The unified design uses instead the
pooled estimator with group fixed effects: one coefficient vector for all
groups plus a dummy per group, i.e. the post-classification estimator with
K = 1. It is exactly hat_IC's K = 1 fit (same library calls: initial logit,
NPL loop by _npl_fit_cluster with fast_fe, groups with all-0/all-1 outcomes
left out), so it differs from the C-Lasso estimators only by ignoring the
latent structure.

Standard errors are the conventional (analytic) ones of the final NPL logit
given its peer term: the inverse of the p x p Schur complement of the logit
information with the group-dummy block eliminated. They ignore the estimation
of the peer term and the incidental parameter bias; the estimator's bias
(it estimates a share-weighted compromise of the cluster coefficients) is far
larger than any SE correction, so coverage is essentially 0 either way.

Draws no random numbers.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from scipy.sparse import block_diag

import simulation_lib as sl
from simulation_lib import compute_APE


def fit(y: np.ndarray, X: np.ndarray, FF: np.ndarray, n_vec: np.ndarray) -> Dict[str, Any]:
    """K = 1 FE-NPL on all groups. Rows sorted by group; X[:, 0] = first-step
    peer average (as for hat_IC); FF = padded (obs, max n_g) friend rows.
    Returns beta (p,), se (p,), prob (n,), and NPL diagnostics."""
    obs, p = X.shape
    sizes = np.asarray(n_vec, dtype=int)
    G = len(sizes)
    offs = np.concatenate([[0], np.cumsum(sizes)])
    NF = np.sum(FF, axis=1)
    NF = np.where(NF == 0, 1, NF)
    invNF = (1 / NF).reshape((obs, 1))
    FF_matrix = sl._cluster_FF_matrix(FF, sizes)
    dummy = np.zeros((obs, G))
    for g in range(G):
        dummy[offs[g]:offs[g + 1], g] = 1
    X_fixed = np.column_stack((X[:, 1:], dummy))
    del dummy
    diag = sl._new_npl_diag()
    npl = sl._npl_fit_cluster(y, X, FF_matrix, invNF, X_fixed, sizes, p, diag,
                              init_maxiter=50, init_fallback=True, drop_separated=True,
                              all_separated='fit', fast_fe=True)
    del X_fixed
    beta = np.asarray(npl['beta'], dtype=float)
    Xk_new, params = npl['Xk_new'], np.asarray(npl['params'], dtype=float)
    lin = (Xk_new @ params) if npl['lin'] is None else np.asarray(npl['lin'], dtype=float)
    lin = np.asarray(lin).reshape(-1)

    # Analytic SE: Schur complement of the logit information (rows of groups
    # with a finite fixed effect only; a group's rows are all finite or not).
    se = np.full(p, np.nan)
    keep = np.isfinite(lin)
    keep_g = np.array([bool(keep[offs[g]]) for g in range(G)]) if G else np.zeros(0, bool)
    if keep.any():
        Z = np.asarray(Xk_new[keep, :p], dtype=float)
        L = 1.0 / (1.0 + np.exp(-lin[keep]))
        w = L * (1.0 - L)
        sizes_k = sizes[keep_g]
        starts = np.concatenate([[0], np.cumsum(sizes_k)])[:-1]
        c = np.add.reduceat(w, starts)
        MZD = np.add.reduceat(Z * w[:, None], starts, axis=0)
        MZZ = Z.T @ (Z * w[:, None])
        S = MZZ - MZD.T @ (MZD / c[:, None])
        try:
            V = np.linalg.inv(S)
            d = np.diag(V)
            se = np.where(d > 0, np.sqrt(np.abs(d)), np.nan)
        except np.linalg.LinAlgError:
            pass
    return {"beta": beta, "se": se, "prob": np.asarray(npl['prob']).reshape(-1),
            "n_npl_maxiter": int(diag['n_npl_maxiter']), "n_npl_iter": int(diag['n_npl_iter']),
            "n_fast_fe_fallback": int(diag['n_fast_fe_fallback']),
            "lin": lin}   # linear index of the final fit (+/-inf for separated groups), for the bootstrap


def columns(y, X, FF, n_vec, T: int, group0_true: np.ndarray, a0: np.ndarray, z: float,
            true_ape_by_cluster: Dict[int, Dict[str, Dict[int, float]]],
            true_weighted_ape: Dict[str, Dict[int, float]],
            weights: np.ndarray) -> Dict[str, float]:
    """Flat record columns pooled_fe_*: estimate, SE, per-cluster bias and
    coverage of the Wald interval, and per-cluster / weighted APEs and their
    bias (APE of the pooled coefficients and CCPs over each true cluster's
    groups, as the paper's pooled runner computes them; ``weights`` = the
    cluster weights of the true weighted APE)."""
    K, p = a0.shape
    res = fit(y, X, FF, n_vec)
    beta, se, prob = res["beta"], res["se"], res["prob"]
    rec: Dict[str, float] = {}
    for j in range(p):
        rec[f"pooled_fe_beta_{j}"] = float(beta[j])
        rec[f"pooled_fe_se_{j}"] = float(se[j])
    for k in range(K):
        for j in range(p):
            b = float(beta[j] - a0[k, j])
            rec[f"pooled_fe_bias_beta_{k}_{j}"] = b
            rec[f"pooled_fe_coverage_beta_{k}_{j}"] = (
                float(abs(b) <= z * se[j]) if np.isfinite(b) and np.isfinite(se[j]) else np.nan)
    sizes = np.asarray(n_vec, dtype=int)
    offs = np.concatenate([[0], np.cumsum(sizes)])
    wts = np.asarray(weights, dtype=float)
    pooled_ape: Dict[int, Dict[str, Dict[int, float]]] = {}
    for k in range(K):
        groups_k = np.where(group0_true[:, k] == 1)[0]
        if len(groups_k) == 0:
            continue
        blocks, pk = [], []
        for g in groups_k:
            ng = int(sizes[g]); o = int(offs[g])
            blocks.append(FF[o:o + ng, :ng])
            pk.append(prob[o:o + ng])
        pooled_ape[k] = compute_APE(block_diag(blocks), np.concatenate(pk), beta, T)
    for atype, short in (("APE_partial", "partial"), ("APE_total", "total")):
        for d in range(p):
            wsum = 0.0
            for k in range(K):
                est = float(pooled_ape.get(k, {}).get(atype, {}).get(d, np.nan))
                tru = float(true_ape_by_cluster.get(k, {}).get(atype, {}).get(d, np.nan))
                rec[f"pooled_fe_ape_{short}_beta_{k}_{d}"] = est
                rec[f"pooled_fe_ape_{short}_bias_beta_{k}_{d}"] = (
                    est - tru if np.isfinite(est) and np.isfinite(tru) else np.nan)
                wsum += wts[k] * est
            tw = float(true_weighted_ape.get(atype, {}).get(d, np.nan))
            rec[f"pooled_fe_ape_weighted_{short}_beta_{d}"] = float(wsum)
            rec[f"pooled_fe_ape_weighted_{short}_bias_beta_{d}"] = (
                wsum - tw if np.isfinite(wsum) and np.isfinite(tw) else np.nan)
    rec["pooled_fe_n_npl_maxiter"] = float(res["n_npl_maxiter"])
    rec["pooled_fe_n_npl_iter"] = float(res["n_npl_iter"])
    rec["pooled_fe_n_fast_fe_fallback"] = float(res["n_fast_fe_fallback"])
    return rec


# ----------------------------------------------------------------------------- bootstrap (2026-11-10)
def _interval_columns(prefix: str, suffix: str, point: float, draws: np.ndarray, truths, z: float,
                      alpha: float, rec: Dict[str, float], cov_names) -> None:
    """Bootstrap summaries of one scalar, as hat_IC computes them: SD, debiased
    estimate (point - median(draw - point)), basic interval
    [point - q_{1-a/2}, point - q_{a/2}] of (draw - point), and the Original
    (naive) interval point -/+ z SD; coverage of each truth by both intervals."""
    d = draws[np.isfinite(draws)]
    if d.size >= 5 and np.isfinite(point):
        diff = d - point
        sd = float(np.std(d))
        deb = float(point - np.median(diff))
        lo = float(point - np.percentile(diff, 100 * (1 - alpha / 2)))
        hi = float(point - np.percentile(diff, 100 * alpha / 2))
        nlo, nhi = point - z * sd, point + z * sd
    else:
        sd = deb = lo = hi = nlo = nhi = np.nan
    rec[f"{prefix}boot_sd{suffix}"] = sd
    rec[f"{prefix}debiased{suffix}"] = deb
    rec[f"{prefix}ci_lower{suffix}"] = lo
    rec[f"{prefix}ci_upper{suffix}"] = hi
    rec[f"{prefix}naive_ci_lower{suffix}"] = nlo
    rec[f"{prefix}naive_ci_upper{suffix}"] = nhi
    for tru, (cov_name, naive_name) in zip(truths, cov_names):
        ok = np.isfinite(tru) and np.isfinite(lo)
        rec[cov_name] = float(lo <= tru <= hi) if ok else np.nan
        rec[naive_name] = float(nlo <= tru <= nhi) if ok else np.nan


def bootstrap_columns(y, X, FF, n_vec, T: int, group0_true: np.ndarray, a0: np.ndarray, z: float,
                      true_ape_by_cluster, true_weighted_ape, weights: np.ndarray,
                      B: int, alpha: float) -> Dict[str, float]:
    """Parametric bootstrap of the pooled (K = 1) FE-NPL fit, the procedure hat_IC
    applies to each cluster (Algorithm 2): y* from the fitted equilibrium index
    with logistic errors (separated groups stay all-0/all-1), the same NPL refit
    (initial logit maxiter 20, no fallback, drop_separated, fast_fe), the first-step
    peer term held fixed, failed draws skipped. Per draw: coefficients, the APEs
    over each true cluster's groups (as in columns) and their weighted average.

    Columns: pooled_fe_boot_valid / _boot_failed; for each coefficient j
    pooled_fe_{boot_sd,debiased,ci_lower,ci_upper,naive_ci_lower,naive_ci_upper}_beta_j
    and, per true cluster k, coverage of beta_kj by the basic (Debiased) and the
    naive (Original) interval, plus the debiased bias; for each APE (cluster k or
    weighted, partial/total, regressor d) the same six summaries and both coverages.
    Draws random numbers: call it after every other random draw of the replication."""
    K, p = a0.shape
    obs = X.shape[0]
    sizes = np.asarray(n_vec, dtype=int)
    G = len(sizes)
    offs = np.concatenate([[0], np.cumsum(sizes)])
    res = fit(y, X, FF, n_vec)
    beta, lin_star = res["beta"], np.asarray(res["lin"], dtype=float).reshape(-1)

    NF = np.sum(FF, axis=1)
    NF = np.where(NF == 0, 1, NF)
    invNF = (1 / NF).reshape((obs, 1))
    FF_matrix = sl._cluster_FF_matrix(FF, sizes)
    dummy = np.zeros((obs, G))
    for g in range(G):
        dummy[offs[g]:offs[g + 1], g] = 1
    X_fixed = np.column_stack((X[:, 1:], dummy))
    del dummy

    # APE blocks over each true cluster's groups (as in columns)
    ape_blocks = {}
    for k in range(K):
        groups_k = np.where(group0_true[:, k] == 1)[0]
        if len(groups_k) == 0:
            continue
        rows = np.concatenate([np.arange(offs[g], offs[g + 1]) for g in groups_k])
        blocks = [FF[int(offs[g]):int(offs[g + 1]), :int(sizes[g])] for g in groups_k]
        ape_blocks[k] = (rows, block_diag(blocks))
    wts = np.asarray(weights, dtype=float)

    def apes(prob, b):
        out = {}
        for k, (rows, ffk) in ape_blocks.items():
            out[k] = compute_APE(ffk, prob[rows], b, T)
        return out

    point_ape = apes(np.asarray(res["prob"]).reshape(-1), beta)
    diag = sl._new_npl_diag()
    beta_draws, ape_draws = [], []
    n_failed = 0
    lin_col = lin_star.reshape((obs, 1))
    for _ in range(int(B)):
        eps = np.random.logistic(0, 1, obs).reshape((obs, 1))
        y_b = (lin_col - eps > 0).astype(int).reshape((obs,))
        try:
            npl_b = sl._npl_fit_cluster(y_b, X, FF_matrix, invNF, X_fixed, sizes, p, diag,
                                        init_maxiter=20, init_fallback=False, drop_separated=True,
                                        all_separated='raise', fast_fe=True)
            b_b = np.asarray(npl_b['beta'], dtype=float)
            a_b = apes(np.asarray(npl_b['prob']).reshape(-1), b_b)
        except Exception:
            n_failed += 1
            continue
        beta_draws.append(b_b)
        ape_draws.append(a_b)
    del X_fixed

    rec: Dict[str, float] = {"pooled_fe_boot_valid": float(len(beta_draws)),
                             "pooled_fe_boot_failed": float(n_failed)}
    bd = np.array(beta_draws).reshape(-1, p) if beta_draws else np.full((0, p), np.nan)
    for j in range(p):
        _interval_columns("pooled_fe_", f"_beta_{j}", float(beta[j]), bd[:, j],
                          [float(a0[k, j]) for k in range(K)], z, alpha, rec,
                          [(f"pooled_fe_boot_coverage_beta_{k}_{j}", f"pooled_fe_boot_naive_coverage_beta_{k}_{j}")
                           for k in range(K)])
        for k in range(K):
            deb = rec[f"pooled_fe_debiased_beta_{j}"]
            rec[f"pooled_fe_bias_debiased_beta_{k}_{j}"] = (
                deb - float(a0[k, j]) if np.isfinite(deb) else np.nan)
    for atype, short in (("APE_partial", "partial"), ("APE_total", "total")):
        for d in range(p):
            w_draws = np.zeros(len(ape_draws))
            w_point = 0.0
            for k in range(K):
                pt = float(point_ape.get(k, {}).get(atype, {}).get(d, np.nan))
                dr = np.array([float(a.get(k, {}).get(atype, {}).get(d, np.nan)) for a in ape_draws])
                tru = float(true_ape_by_cluster.get(k, {}).get(atype, {}).get(d, np.nan))
                pre = f"pooled_fe_ape_{short}_"
                _interval_columns(pre, f"_beta_{k}_{d}", pt, dr, [tru], z, alpha, rec,
                                  [(f"{pre}coverage_beta_{k}_{d}", f"{pre}naive_coverage_beta_{k}_{d}")])
                w_point += wts[k] * pt
                if len(dr):
                    w_draws = w_draws + wts[k] * dr
            tw = float(true_weighted_ape.get(atype, {}).get(d, np.nan))
            pre = f"pooled_fe_ape_weighted_{short}_"
            _interval_columns(pre, f"_beta_{d}", float(w_point), w_draws, [tw], z, alpha, rec,
                              [(f"{pre}coverage_beta_{d}", f"{pre}naive_coverage_beta_{d}")])
    return rec
