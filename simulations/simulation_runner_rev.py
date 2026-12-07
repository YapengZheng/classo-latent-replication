#!/usr/bin/env python3
"""
Main (post-classification) simulation runner.

Generalises simulation_runner_K2.py: the design (K0, shares, a0, cst0, gamma_x,
mu_design, maxNF, G, T, K_max, lam, ic_const, bootstrap) comes from a YAML
config (see rev_config.py).

    python3 simulation_runner_rev.py run-one --config configs/rev/<design>.yaml \
        --seed 2024 --output_dir <dir> [--skip_existing]

writes <dir>/<name>/G=<G>/T=<T>/seed_<seed>.parquet.

For the paper's K0=2 design the record reproduces simulation_runner_K2.py's
columns (same names, order and values seed-for-seed) in every replication
without an all-0/all-1 group, and appends new columns:
  boot_sd_*, naive_ci_lower_*, naive_ci_upper_*, naive_coverage_*, ci_lower_*,
  ci_upper_* (per beta_k_j), n_boot_valid, n_boot_failed, n_bfgs_fallback,
  n_npl_maxiter (+ extra counters), K_selected, design keys, runner,
  n_groups_dropped, n_obs_dropped.

Groups whose simulated y are all 0 or all 1 are dropped after data generation,
as in the oracle and pooled runners (the K2 runner kept them); this
intentionally changes the results of the replications that have such groups.

RNG order per replication (as in the K2 runner): np.random.seed(seed) once;
DGP_NL per cluster; [drop all-0/1 groups]; uniform placeholder for the
first-step regressor of the kept observations; prob_est per group (draws only
if a logit fails); hat_IC bootstrap draws at K = K0. NP_est (cvxpy/MOSEK) and
hat_IC without bootstrap draw nothing, so:
  * the K=1 NP_est call, whose result the K2 runner discards, is skipped
    (bit-identical; kept only when K0 == 1, where a_K is needed for alignment);
  * with skip_bootstrap_if_K_wrong the bootstrap is deferred until all IC
    values are known and run only if the IC selects K0; it then sees the same
    RNG state as in the default order.

Differences from the K2 runner outside the baseline path: bootstrap_B: 0 runs
no bootstrap; whenever no bootstrap ran (B = 0 or skipped), bias_beta_* is the
post-classification estimate minus the truth instead of NaN. The unused
unbalanced-group-size and gamma-scaling options of the K2 runner are dropped.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import block_diag as sparse_block_diag
from scipy.stats import norm

import rev_config as rc
from simulation_lib import (
    DGP_NL,
    prob_est,
    NP_est,
    classify,
    hat_IC,
    classify_a,
    align_confidence_intervals,
    compute_APE,
)

RUNNER = "main"


def _align_bootstrap(bootstrap_results, group_a, post_b_KK, a0, K, p):
    """Alignment block of simulation_runner_K2.run_one_replication, unchanged."""
    bootstrap_results_aligned = align_confidence_intervals(bootstrap_results, group_a)

    if 'ape_est' in bootstrap_results:
        raw_ape = bootstrap_results['ape_est']
        aligned_ape = {'APE_partial': {}, 'APE_total': {}, 'social_multiplier': {}}
        for true_k in range(K):
            est_k = int(np.argmax(group_a[:, true_k]))
            for atype in ['APE_partial', 'APE_total', 'social_multiplier']:
                aligned_ape[atype][true_k] = raw_ape.get(atype, {}).get(est_k, {d: np.nan for d in range(p)})
        bootstrap_results_aligned['ape_est'] = aligned_ape

    if 'ape_confidence_intervals' in bootstrap_results:
        raw_ape_ci = bootstrap_results['ape_confidence_intervals']
        aligned_ape_ci = {}
        for true_k in range(K):
            est_k = int(np.argmax(group_a[:, true_k]))
            for atype in ['APE_partial', 'APE_total']:
                for d in range(p):
                    old_key = f"ape_{atype}_{est_k}_{d}"
                    new_key = f"ape_{atype}_{true_k}_{d}"
                    if old_key in raw_ape_ci:
                        aligned_ape_ci[new_key] = raw_ape_ci[old_key]
        bootstrap_results_aligned['ape_confidence_intervals'] = aligned_ape_ci

    if 'ape_debiased' in bootstrap_results:
        raw_ape_debiased = bootstrap_results['ape_debiased']
        aligned_debiased = {'APE_partial': {}, 'APE_total': {}}
        for true_k in range(K):
            est_k = int(np.argmax(group_a[:, true_k]))
            for atype in ['APE_partial', 'APE_total']:
                aligned_debiased[atype][true_k] = raw_ape_debiased.get(atype, {}).get(est_k, {d: np.nan for d in range(p)})
        bootstrap_results_aligned['ape_debiased'] = aligned_debiased

    for key in ['weighted_ape_est', 'weighted_ape_debiased',
                'weighted_ape_confidence_intervals']:
        if key in bootstrap_results:
            bootstrap_results_aligned[key] = bootstrap_results[key]

    coverage_info = {}
    for k in range(K):
        for j in range(post_b_KK.shape[1]):
            ci_key = f'beta_{k}_{j}'
            if ci_key in bootstrap_results_aligned['confidence_intervals']:
                ci = bootstrap_results_aligned['confidence_intervals'][ci_key]
                coverage = ci['ci_lower'] <= a0[k, j] <= ci['ci_upper']
                coverage_info[ci_key] = {
                    'estimate': ci['estimate'],
                    'ci_lower': ci['ci_lower'],
                    'ci_upper': ci['ci_upper'],
                    'bootstrap_std': ci['bootstrap_std'],
                    'true_value': a0[k, j],
                    'coverage': coverage
                }
    return bootstrap_results_aligned, coverage_info


def run_one_replication(cfg: Dict[str, Any], seed: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    G, T, K = cfg["G"], cfg["T"], cfg["K0"]
    p = rc.P_DIM
    K_max, lam = cfg["K_max"], cfg["lam"]
    bootstrap_B, bootstrap_alpha = cfg["bootstrap_B"], cfg["bootstrap_alpha"]
    skip_if_wrong = cfg["skip_bootstrap_if_K_wrong"]
    G_number, a0 = cfg["G_number"], cfg["a0"]
    cst0 = cfg["cst0"]
    kw = rc.dgp_kwargs(cfg)
    _safe_float = rc.safe_float

    n_vec_bal = np.full(G, T)
    R = 30
    tol = 1e-3

    start_time = time.time()
    np.random.seed(int(seed))

    # ── DGP across K groups ──────────────────────────────────────
    n_vec_full = n_vec_bal.copy()
    T_max = int(np.max(n_vec_full))
    total_obs = int(np.sum(n_vec_full))

    true_p0_flat = np.zeros(total_obs)
    FF_padded = np.zeros((total_obs, T_max))
    y_flat = np.zeros(total_obs)
    X_flat = np.zeros((total_obs, p))
    ff_offset = 0
    offset_g = 0

    for i in range(K):
        ng_i = G_number[i]
        nvi = n_vec_full[offset_g:offset_g + ng_i]
        FFi, yi, Xi, p0_i, nvec_i = DGP_NL(ng_i, nvi, a0[i], cst0[i], cfg["maxNF"],
                                           return_prob=True, **kw)
        n_i = int(np.sum(nvec_i))
        true_p0_flat[ff_offset:ff_offset + n_i] = p0_i
        y_flat[ff_offset:ff_offset + n_i] = yi
        X_flat[ff_offset:ff_offset + n_i, :] = Xi
        off_cl = 0
        for gi in range(ng_i):
            ng = int(nvi[gi])
            FF_padded[ff_offset + off_cl:ff_offset + off_cl + ng, :ng] = FFi[off_cl:off_cl + ng, :ng]
            off_cl += ng
        ff_offset += n_i
        offset_g += ng_i

    # Drop groups whose y are all 0 or all 1 (no information on the slopes; their
    # fixed effect is unbounded), at the data level, after all DGP draws and
    # before the first-step placeholder draw -- exactly as the oracle and pooled
    # rev runners do. With no such group every random draw is the K2 runner's;
    # otherwise the placeholder draw is shorter and later draws shift, and the
    # main and oracle runners still see the same estimation sample for a seed.
    # (The K2 runner kept such groups and only checked whole clusters.)
    offsets_full = np.concatenate([[0], np.cumsum(n_vec_full)])
    ybar_g = np.array([np.mean(y_flat[offsets_full[g]:offsets_full[g + 1]]) for g in range(G)])
    valid_mask = (ybar_g != 0) & (ybar_g != 1)
    row_keep = np.repeat(valid_mask, n_vec_full)
    n_groups_dropped = int(G - valid_mask.sum())
    n_obs_dropped = int(total_obs - row_keep.sum())

    if n_groups_dropped:
        y = y_flat[row_keep]; X = X_flat[row_keep, :]; FF = FF_padded[row_keep, :]
        true_p0 = true_p0_flat[row_keep]
    else:
        y = y_flat; X = X_flat; FF = FF_padded; true_p0 = true_p0_flat
    G1 = int(np.sum(valid_mask))
    n_vec = n_vec_full[valid_mask].copy()
    group0_full = rc.build_group0(G, K, G_number)
    group0_true = group0_full[valid_mask, :]
    T = T_max

    lambda1 = lam * np.var(y) * np.power(T, -1/3)

    prob = np.zeros((y.shape[0], 1))
    X[:, 0] = np.random.uniform(0, 1, y.shape[0])
    off = 0
    for g in range(G1):
        ng = int(n_vec[g])
        if ng == 0:
            continue
        y_l = y[off:off + ng]
        X_l = X[off:off + ng, :]
        FF_l = FF[off:off + ng, :ng]
        prob[off:off + ng, :] = prob_est(y_l, X_l, FF_l)
        off += ng
    X[:, 0] = prob.reshape((y.shape[0],))

    # C-Lasso metric (classo_metric.py): the C-Lasso runs on X M^{-1}, i.e. with
    # penalty ||M (b_g - a_k)||; everything after the classification uses X.
    # "euclid" (default) leaves X_cl = X and draws nothing, so it is bit-identical.
    M_cl = None
    X_cl = X
    if cfg["classo_metric"] != "euclid":
        import classo_metric
        M_cl = classo_metric.metric_matrix(X, n_vec, cfg["classo_metric"])
        X_cl = X @ np.linalg.inv(M_cl)

    # rho = ic_const * log(log n) / n with the K2 runner's effective n (= T when balanced)
    n_harmonic = G1 / np.sum(1.0 / np.maximum(n_vec.astype(float), 1.0))
    n_eff = max(n_harmonic, min(n_vec[n_vec > 0].min() if np.any(n_vec > 0) else T, T))
    rho = cfg["ic_const"] * np.log(np.log(max(n_eff, 3))) / max(n_eff, 3)

    IC_vals: List[float] = []
    PPER_val = np.nan
    group_est_K0 = None
    post_b_selected = None
    group_selected = None
    bootstrap_results_selected = None
    bootstrap_results_raw = None
    coverage_info_selected = None
    group_a_selected = None
    deferred: Optional[Tuple[np.ndarray, np.ndarray]] = None
    run_boot_inline = bootstrap_B > 0 and not skip_if_wrong

    for KK in range(K_max):
        b_initial = np.zeros((G1, X.shape[1], KK + 1))
        if KK == 0:
            # The K2 runner calls NP_est for K=1 and discards the result
            # (b_K/a_K are overwritten at K=2 before use). NP_est draws no
            # random numbers, so skipping it is bit-identical. It is needed
            # only when K0 == 1 (a_K feeds classify_a below).
            if K == 1:
                b_K, a_K, c_K = NP_est(b_initial, y, X_cl, FF, n_vec, KK + 1, lambda1, R, tol,
                                       weights=None)
                if M_cl is not None:
                    a_K = classo_metric.to_original(a_K, M_cl)
            group = np.ones((G1, 1))
        else:
            b_K, a_K, c_K = NP_est(b_initial, y, X_cl, FF, n_vec, KK + 1, lambda1, R, tol,
                                   weights=None)
            hat_b, group = classify(b_K, a_K)      # in the C-Lasso metric
            if M_cl is not None:                   # centres back in original units (classify_a)
                a_K = classo_metric.to_original(a_K, M_cl)

        if K == KK + 1 and run_boot_inline:
            IC_KK, post_b_KK, bootstrap_results = hat_IC(
                y, X, FF, T, group, KK + 1, rho, bootstrap=True, B=bootstrap_B, alpha=bootstrap_alpha, n_vec=n_vec
            )
            group_a = classify_a(a_K, a0)
            bootstrap_results_selected, coverage_info_selected = _align_bootstrap(
                bootstrap_results, group_a, post_b_KK, a0, K, p)
            bootstrap_results_raw = bootstrap_results
            group_a_selected = group_a
        elif K == KK + 1:
            IC_KK, post_b_KK = hat_IC(y, X, FF, T, group, KK + 1, rho, n_vec=n_vec)
            group_a = classify_a(a_K, a0)
            group_a_selected = group_a
            if bootstrap_B > 0:
                deferred = (group, group_a)
        else:
            IC_KK, post_b_KK = hat_IC(y, X, FF, T, group, KK + 1, rho, n_vec=n_vec)

        IC_vals.append(IC_KK)
        if KK == 0:
            post_b_K1 = np.array(post_b_KK, dtype=float).copy()   # check for pooled_fe
        if K == KK + 1:
            group_est = group @ group_a
            PPER_val = 1 - (group_est != group0_true).sum() / G1 / 2
            group_est_K0 = group_est   # aligned estimated partition at K0 (misclassification columns)
            post_b_selected = (post_b_KK.T @ group_a).T
            group_selected = group

    # skip_bootstrap_if_K_wrong: bootstrap only if the IC picked K0. Nothing
    # between the K = K0 step and here draws random numbers.
    if deferred is not None and int(np.argmin(IC_vals)) == K - 1:
        group_d, group_a = deferred
        _, post_b_KK, bootstrap_results = hat_IC(
            y, X, FF, T, group_d, K, rho, bootstrap=True, B=bootstrap_B, alpha=bootstrap_alpha, n_vec=n_vec
        )
        bootstrap_results_selected, coverage_info_selected = _align_bootstrap(
            bootstrap_results, group_a, post_b_KK, a0, K, p)
        bootstrap_results_raw = bootstrap_results

    # True APE using true parameters and true CCPs
    offsets_arr = np.concatenate([[0], np.cumsum(n_vec)])
    true_ape_by_cluster = {}
    for k in range(K):
        groups_k = np.where(group0_true[:, k] == 1)[0]
        if len(groups_k) == 0:
            true_ape_by_cluster[k] = {'APE_partial': {d: np.nan for d in range(p)},
                                      'APE_total': {d: np.nan for d in range(p)},
                                      'social_multiplier': {d: np.nan for d in range(p)}}
            continue
        FF_blocks = []
        prob_vals = []
        for g in groups_k:
            ng = int(n_vec[g])
            off = int(offsets_arr[g])
            FF_blocks.append(FF[off:off + ng, :ng])
            prob_vals.append(true_p0[off:off + ng])
        FF_block_k = sparse_block_diag(FF_blocks)
        prob_k = np.concatenate(prob_vals)
        true_ape_by_cluster[k] = compute_APE(FF_block_k, prob_k, a0[k], T)

    true_weights = G_number / G_number.sum()
    true_weighted_ape = {'APE_partial': {}, 'APE_total': {}}
    for atype in ['APE_partial', 'APE_total']:
        for d in range(p):
            val = 0.0
            for k in range(K):
                val += true_weights[k] * _safe_float(true_ape_by_cluster[k].get(atype, {}).get(d, np.nan))
            true_weighted_ape[atype][d] = val

    ape_est = bootstrap_results_selected.get('ape_est', {}) if bootstrap_results_selected else {}

    elapsed = time.time() - start_time

    # ---------------- columns shared with simulation_runner_K2.py ----------------
    coverage_rate = np.nan
    coverage_rates_by_param = {}
    if coverage_info_selected is not None:
        coverage_values = [info['coverage'] for info in coverage_info_selected.values()]
        coverage_rate = np.mean(coverage_values) if coverage_values else np.nan
        for param_key, info in coverage_info_selected.items():
            coverage_rates_by_param[param_key] = float(info['coverage'])
    for k in range(K):
        for j in range(p):
            key = f'beta_{k}_{j}'
            if key not in coverage_rates_by_param:
                coverage_rates_by_param[key] = np.nan

    flat_record: Dict[str, Any] = {
        "seed": int(seed),
        "G": int(G),
        "T": int(T),
        "K": K,
    }
    for kk in range(K_max):
        flat_record[f"IC_K{kk + 1}"] = float(IC_vals[kk])
    flat_record.update({
        "PPER": float(PPER_val) if np.isfinite(PPER_val) else np.nan,
        "bootstrap_ran": bootstrap_results_selected is not None,
        "coverage_rate": float(coverage_rate) if np.isfinite(coverage_rate) else np.nan,
        "time_sec": float(elapsed),
    })

    for k in range(K):
        for j in range(p):
            param_key = f"beta_{k}_{j}"
            flat_record[f"coverage_{param_key}"] = coverage_rates_by_param.get(param_key, np.nan)

    bias_by_param: Dict[str, float] = {}
    bias_debiased_by_param: Dict[str, float] = {}
    if coverage_info_selected is not None:
        for k in range(K):
            for j in range(p):
                key = f"beta_{k}_{j}"
                info = coverage_info_selected.get(key)
                if info is not None and np.isfinite(info.get("estimate", np.nan)):
                    bias_by_param[key] = float(info["estimate"]) - float(info["true_value"])
        if bootstrap_results_selected is not None and 'debiased_estimator' in bootstrap_results_selected:
            debiased_est = bootstrap_results_selected['debiased_estimator']
            for k in range(K):
                for j in range(p):
                    key = f"beta_{k}_{j}"
                    if k < debiased_est.shape[0] and j < debiased_est.shape[1]:
                        true_val = a0[k, j] if k < a0.shape[0] and j < a0.shape[1] else np.nan
                        if np.isfinite(debiased_est[k, j]) and np.isfinite(true_val):
                            bias_debiased_by_param[key] = float(debiased_est[k, j]) - float(true_val)
    elif post_b_selected is not None:
        # No bootstrap ran (bootstrap_B: 0, or skipped because the IC missed
        # K0): bias of the post-classification estimate itself.
        for k in range(K):
            for j in range(p):
                v = post_b_selected[k, j]
                if np.isfinite(v):
                    bias_by_param[f"beta_{k}_{j}"] = float(v) - float(a0[k, j])

    for k in range(K):
        for j in range(p):
            key = f"beta_{k}_{j}"
            flat_record[f"bias_{key}"] = bias_by_param.get(key, np.nan)
    for k in range(K):
        for j in range(p):
            key = f"beta_{k}_{j}"
            flat_record[f"bias_debiased_{key}"] = bias_debiased_by_param.get(key, np.nan)

    for k in range(K):
        for j in range(p):
            val = np.nan
            if post_b_selected is not None:
                if k < post_b_selected.shape[0] and j < post_b_selected.shape[1]:
                    v = post_b_selected[k, j]
                    val = float(v) if np.isfinite(v) else np.nan
            flat_record[f"post_b_beta_{k}_{j}"] = val

    if group_selected is not None and group_selected.ndim == 2 and group_selected.shape[1] == K:
        labels = np.argmax(group_selected, axis=1).astype(int).tolist()
        flat_record["group_labels"] = labels
        flat_record["G1_units"] = int(group_selected.shape[0])

    # ── APE columns ──────────────────────────────────────────────
    for k in range(K):
        for d in range(p):
            ap = np.nan; at = np.nan; sm_ = np.nan
            if ape_est:
                ap = _safe_float(ape_est.get('APE_partial', {}).get(k, {}).get(d, np.nan))
                at = _safe_float(ape_est.get('APE_total', {}).get(k, {}).get(d, np.nan))
                sm_ = _safe_float(ape_est.get('social_multiplier', {}).get(k, {}).get(d, np.nan))
            flat_record[f"ape_partial_beta_{k}_{d}"] = ap
            flat_record[f"ape_total_beta_{k}_{d}"] = at
            flat_record[f"ape_sm_beta_{k}_{d}"] = sm_

    ape_debiased = bootstrap_results_selected.get('ape_debiased', {}) if bootstrap_results_selected else {}
    for k in range(K):
        for d in range(p):
            for atype_short in ['partial', 'total']:
                atype_full = f"APE_{atype_short}" if atype_short == 'partial' else "APE_total"
                dp = _safe_float(ape_debiased.get(atype_full, {}).get(k, {}).get(d, np.nan))
                flat_record[f"ape_{atype_short}_debiased_beta_{k}_{d}"] = dp

    for k in range(K):
        ta = true_ape_by_cluster.get(k, {})
        for d in range(p):
            flat_record[f"ape_partial_true_beta_{k}_{d}"] = _safe_float(ta.get('APE_partial', {}).get(d, np.nan))
            flat_record[f"ape_total_true_beta_{k}_{d}"] = _safe_float(ta.get('APE_total', {}).get(d, np.nan))
            flat_record[f"ape_sm_true_beta_{k}_{d}"] = _safe_float(ta.get('social_multiplier', {}).get(d, np.nan))

    for k in range(K):
        for d in range(p):
            est_p = flat_record.get(f"ape_partial_beta_{k}_{d}", np.nan)
            true_p = flat_record.get(f"ape_partial_true_beta_{k}_{d}", np.nan)
            est_t = flat_record.get(f"ape_total_beta_{k}_{d}", np.nan)
            true_t = flat_record.get(f"ape_total_true_beta_{k}_{d}", np.nan)
            flat_record[f"ape_partial_bias_beta_{k}_{d}"] = (
                est_p - true_p if np.isfinite(est_p) and np.isfinite(true_p) else np.nan)
            flat_record[f"ape_total_bias_beta_{k}_{d}"] = (
                est_t - true_t if np.isfinite(est_t) and np.isfinite(true_t) else np.nan)

    ape_cis = bootstrap_results_selected.get('ape_confidence_intervals', {}) if bootstrap_results_selected else {}
    for k in range(K):
        for d in range(p):
            for atype in ['APE_partial', 'APE_total']:
                short = atype.replace('APE_', '').lower()
                ci_key = f"ape_{atype}_{k}_{d}"
                true_val = flat_record.get(f"ape_{short}_true_beta_{k}_{d}", np.nan)
                if ci_key in ape_cis:
                    ci = ape_cis[ci_key]
                    flat_record[f"ape_{short}_ci_lower_beta_{k}_{d}"] = _safe_float(ci.get('ci_lower'))
                    flat_record[f"ape_{short}_ci_upper_beta_{k}_{d}"] = _safe_float(ci.get('ci_upper'))
                    if np.isfinite(ci.get('ci_lower', np.nan)) and np.isfinite(ci.get('ci_upper', np.nan)) and np.isfinite(true_val):
                        covered = float(ci['ci_lower'] <= true_val <= ci['ci_upper'])
                    else:
                        covered = np.nan
                    flat_record[f"ape_{short}_coverage_beta_{k}_{d}"] = covered
                else:
                    flat_record[f"ape_{short}_ci_lower_beta_{k}_{d}"] = np.nan
                    flat_record[f"ape_{short}_ci_upper_beta_{k}_{d}"] = np.nan
                    flat_record[f"ape_{short}_coverage_beta_{k}_{d}"] = np.nan

    weighted_ape_est = bootstrap_results_selected.get('weighted_ape_est', {}) if bootstrap_results_selected else {}
    weighted_ape_debiased = bootstrap_results_selected.get('weighted_ape_debiased', {}) if bootstrap_results_selected else {}
    weighted_ape_cis = bootstrap_results_selected.get('weighted_ape_confidence_intervals', {}) if bootstrap_results_selected else {}
    for atype in ['APE_partial', 'APE_total']:
        atype_short = atype.replace('APE_', '').lower()
        for d in range(p):
            est = _safe_float(weighted_ape_est.get(atype, {}).get(d, np.nan))
            deb = _safe_float(weighted_ape_debiased.get(atype, {}).get(d, np.nan))
            tru = _safe_float(true_weighted_ape.get(atype, {}).get(d, np.nan))
            flat_record[f"ape_weighted_{atype_short}_beta_{d}"] = est
            flat_record[f"ape_weighted_{atype_short}_debiased_beta_{d}"] = deb
            flat_record[f"ape_weighted_{atype_short}_true_beta_{d}"] = tru
            flat_record[f"ape_weighted_{atype_short}_bias_beta_{d}"] = (
                est - tru if np.isfinite(est) and np.isfinite(tru) else np.nan)
            ci_key = f"weighted_{atype}_{d}"
            if ci_key in weighted_ape_cis:
                ci = weighted_ape_cis[ci_key]
                flat_record[f"ape_weighted_{atype_short}_ci_lower_beta_{d}"] = _safe_float(ci.get('ci_lower'))
                flat_record[f"ape_weighted_{atype_short}_ci_upper_beta_{d}"] = _safe_float(ci.get('ci_upper'))
                if np.isfinite(ci.get('ci_lower', np.nan)) and np.isfinite(ci.get('ci_upper', np.nan)) and np.isfinite(tru):
                    flat_record[f"ape_weighted_{atype_short}_coverage_beta_{d}"] = float(ci['ci_lower'] <= tru <= ci['ci_upper'])
                else:
                    flat_record[f"ape_weighted_{atype_short}_coverage_beta_{d}"] = np.nan
            else:
                flat_record[f"ape_weighted_{atype_short}_ci_lower_beta_{d}"] = np.nan
                flat_record[f"ape_weighted_{atype_short}_ci_upper_beta_{d}"] = np.nan
                flat_record[f"ape_weighted_{atype_short}_coverage_beta_{d}"] = np.nan

    # ---------------- new columns (appended; never reorder the ones above) ----------------
    z = float(norm.ppf(1 - bootstrap_alpha / 2))
    # Raw (pre-alignment) CI entry that belongs to true cluster k, centred on the
    # aligned estimate exactly as align_confidence_intervals does.
    raw_ci = bootstrap_results_raw.get('confidence_intervals', {}) if bootstrap_results_raw else {}
    aligned_ci = bootstrap_results_selected.get('confidence_intervals', {}) if bootstrap_results_selected else {}
    entries: Dict[str, Any] = {}
    centres: Dict[str, float] = {}
    if group_a_selected is not None:
        for k in range(K):
            orig_k = int(np.argmax(group_a_selected[:, k]))
            for j in range(p):
                key = f"beta_{k}_{j}"
                if key in aligned_ci and f"beta_{orig_k}_{j}" in raw_ci:
                    entries[key] = raw_ci[f"beta_{orig_k}_{j}"]
                    centres[key] = aligned_ci[key]['estimate']
    flat_record.update(rc.ci_extra_columns(entries, a0, K, z, centres))
    for k in range(K):
        for j in range(p):
            ent = aligned_ci.get(f"beta_{k}_{j}", {})
            flat_record[f"ci_lower_beta_{k}_{j}"] = _safe_float(ent.get("ci_lower", np.nan))
            flat_record[f"ci_upper_beta_{k}_{j}"] = _safe_float(ent.get("ci_upper", np.nan))
    flat_record.update(rc.boot_diagnostics(bootstrap_results_raw, bootstrap_B))
    flat_record["K_selected"] = int(np.argmin(IC_vals)) + 1
    flat_record.update(rc.design_columns(cfg))
    flat_record["runner"] = RUNNER
    flat_record["n_groups_dropped"] = n_groups_dropped
    flat_record["n_obs_dropped"] = n_obs_dropped
    if M_cl is not None:   # the C-Lasso metric used (det 1)
        flat_record["classo_M_00"] = float(M_cl[0, 0])
        flat_record["classo_M_01"] = float(M_cl[0, 1])
        flat_record["classo_M_11"] = float(M_cl[1, 1])

    if cfg["pooled_fe"]:
        # Pooled estimator with group fixed effects (= hat_IC's K=1 fit), last:
        # it draws no random numbers and every quantity above is already fixed.
        import pooled_fe
        t_pf = time.time()
        pf = pooled_fe.columns(y, X, FF, n_vec, T, group0_true, a0, z,
                               true_ape_by_cluster, true_weighted_ape, true_weights)
        b_pf = np.array([pf[f"pooled_fe_beta_{j}"] for j in range(p)])
        pf["pooled_fe_check_maxdiff"] = float(np.max(np.abs(b_pf - post_b_K1.reshape(-1)[:p])))
        pf["time_pooled_fe_sec"] = float(time.time() - t_pf)
        flat_record.update(pf)

    # ---------------- added 2026-11-10 (appended; output only, no random numbers) ----------------
    # (a) APE bootstrap SD and the Original (naive) APE interval estimate -/+ z SD with its
    #     coverage, per true cluster and for the weighted APE (hat_IC already returns the SDs);
    # (b) misclassification by direction at K0: groups of true cluster k assigned to
    #     (aligned) estimated cluster l, and the true labels of the groups kept.
    flat_record.update(rc.ape_naive_columns(bootstrap_results_selected, flat_record, K, p, z))
    if K >= 2 and group_est_K0 is not None:
        true_lab = np.argmax(group0_true, axis=1)
        est_lab = np.argmax(group_est_K0, axis=1)
        for k in range(K):
            for l in range(K):
                if k != l:
                    flat_record[f"mis_{k}_to_{l}"] = int(np.sum((true_lab == k) & (est_lab == l)))
        flat_record["true_labels"] = true_lab.astype(int).tolist()

    # ---------------- added 2026-11-10: pooled (K=1) bootstrap, LAST (draws random numbers) ----------------
    if cfg["pooled_fe"] and cfg["pooled_fe_bootstrap"] and bootstrap_B > 0:
        import pooled_fe
        t_pb = time.time()
        flat_record.update(pooled_fe.bootstrap_columns(
            y, X, FF, n_vec, T, group0_true, a0, z, true_ape_by_cluster, true_weighted_ape, true_weights,
            bootstrap_B, bootstrap_alpha))
        flat_record["time_pooled_boot_sec"] = float(time.time() - t_pb)

    extras: Dict[str, Any] = {
        "IC_vec": np.array(IC_vals, dtype=float).reshape(-1, 1),
        "group": group_selected,
        "post_b": post_b_selected,
        "PPER_val": flat_record["PPER"],
        "time_sec": float(flat_record["time_sec"]),
        "coverage_info": coverage_info_selected,
        "bootstrap_alpha": bootstrap_alpha,
    }
    return flat_record, extras


def cmd_run_one(args: argparse.Namespace) -> int:
    cfg = rc.load_design(args.config)
    if cfg["compare"]:
        print("NOTE: compare: true has no effect in the main runner (oracle runner only)")
    out_parquet = rc.output_path(args.output_dir, cfg, args.seed)
    if rc.existing_output(out_parquet, RUNNER) and args.skip_existing:
        print(f"Skip seed {args.seed}: {out_parquet} exists")
        return 0
    flat_record, _ = run_one_replication(cfg, args.seed)
    rc.write_parquet(out_parquet, flat_record)
    print(f"Saved seed {args.seed} -> {out_parquet} ({flat_record['time_sec']:.1f}s)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Post-classification simulation runner (config-driven)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_one = sub.add_parser("run-one", help="Run one replication and write its parquet")
    p_one.add_argument("--config", type=str, required=True, help="Design YAML (configs/rev/*.yaml)")
    p_one.add_argument("--seed", type=int, required=True)
    p_one.add_argument("--output_dir", type=str, required=True,
                       help="Base dir; writes <output_dir>/<name>/G=<G>/T=<T>/seed_<seed>.parquet")
    p_one.add_argument("--skip_existing", action="store_true",
                       help="Do nothing if the seed's parquet already exists")
    p_one.set_defaults(func=cmd_run_one)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return args.func(args)
    except Exception:
        traceback.print_exc()
        print(f"FAILED: seed {getattr(args, 'seed', '?')} config {getattr(args, 'config', '?')}",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
