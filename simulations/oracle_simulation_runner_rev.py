#!/usr/bin/env python3
"""
Oracle simulation runner (true clusters known).

Generalises oracle_simulation_runner_K2.py + oracle_bootstrap_simulation_K2.py:
the design (K0, shares, a0, cst0, gamma_x, mu_design, maxNF, G, T, bootstrap)
comes from a YAML config (see rev_config.py).

    python3 oracle_simulation_runner_rev.py run-one --config configs/rev/<design>.yaml \
        --seed 2024 --output_dir <dir> [--skip_existing]

writes <dir>/<name>/G=<G>/T=<T>/seed_<seed>.parquet.

For the paper's K0=2 design the record reproduces the K2 runner's columns
(same names, same order, same values seed-for-seed: same RNG call order) and
appends new columns at the end:
  boot_sd_*, naive_ci_lower_*, naive_ci_upper_*, naive_coverage_* (per beta_k_j),
  n_boot_valid, n_boot_failed, n_bfgs_fallback, n_npl_maxiter (+ extra counters),
  design keys, runner, n_groups_dropped, n_obs_dropped (groups with y all 0 or
  all 1, removed after data generation as in the K2 runner), and
  (compare: true) the cmp_* comparison-estimator columns.

RNG order per replication: np.random.seed(seed) once; DGP_NL per cluster;
uniform placeholder for the first-step regressor; prob_est per group (draws
only if a logit fails); hat_IC bootstrap draws. The K2 runner seeds twice
(runner and generate_oracle_data) with no draw in between, which is the same
stream. The comparison estimators run after everything else and draw nothing.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from scipy.sparse import block_diag
from scipy.stats import norm

import rev_config as rc
from simulation_lib import DGP_NL, prob_est, hat_IC, compute_APE

RUNNER = "oracle"


def generate_oracle_data(cfg: Dict[str, Any]):
    """K0-cluster version of oracle_bootstrap_simulation_K2.generate_oracle_data
    (without the second np.random.seed call)."""
    G, T, K, p = cfg["G"], cfg["T"], cfg["K0"], rc.P_DIM
    G_number, a0, cst0 = cfg["G_number"], cfg["a0"], cfg["cst0"]
    kw = rc.dgp_kwargs(cfg)

    group0 = rc.build_group0(G, K, G_number)

    true_p0 = np.zeros(G * T)
    FF_parts, y_parts, X_parts = [], [], []
    offset = 0
    for i in range(K):
        FFi, yi, Xi, p0_i, _ = DGP_NL(G_number[i], T, a0[i], cst0[i], cfg["maxNF"],
                                      return_prob=True, **kw)
        n_i = int(G_number[i]) * T
        true_p0[offset:offset + n_i] = p0_i
        offset += n_i
        FF_parts.append(FFi)
        y_parts.append(yi)
        X_parts.append(Xi)
    # The K2 code drops a whole cluster i>0 whose y is all 0 or all 1 and then
    # fails in the reshape below (error record). Here every cluster is kept and
    # degenerate *groups* are dropped as before; identical in every other case.
    FF = np.vstack(FF_parts)
    y = np.hstack(y_parts)
    X = np.vstack(X_parts)

    y = y.reshape(G, T)
    X = X.reshape(G, T, p)
    FF = FF.reshape(G, T, T)
    true_p0 = true_p0.reshape(G, T)

    keep_idx = np.where((np.mean(y, axis=1) != 0) & (np.mean(y, axis=1) != 1))
    y = y[keep_idx[0], :]
    X = X[keep_idx[0], :, :]
    FF = FF[keep_idx[0], :, :]
    group0 = group0[keep_idx[0], :]
    true_p0 = true_p0[keep_idx[0], :]

    G1 = y.shape[0]
    y = y.reshape(G1 * T)
    X = X.reshape(G1 * T, p)
    FF = FF.reshape(G1 * T, T)

    prob = np.zeros((y.shape[0], 1))
    X[:, 0] = np.random.uniform(0, 1, y.shape[0])
    for g in range(G1):
        y_l = y[g * T:(g + 1) * T]
        X_l = X[g * T:(g + 1) * T, :]
        FF_l = FF[g * T:(g + 1) * T, :]
        prob[g * T:(g + 1) * T, :] = prob_est(y_l, X_l, FF_l)
    X[:, 0] = prob.reshape((y.shape[0],))

    return FF, y, X, group0, a0, cst0, G1, true_p0


def run_oracle_inference(y, X, FF, group0, T, K, a0, cfg):
    """hat_IC with the oracle grouping (+ bootstrap if bootstrap_B > 0)."""
    rho = cfg["ic_const"] * np.log(np.log(T)) / T
    B = cfg["bootstrap_B"]
    if B > 0:
        IC, post_beta_est, bootstrap_results = hat_IC(
            y, X, FF, T, group0, K, rho,
            bootstrap=True, B=B, alpha=cfg["bootstrap_alpha"]
        )
    else:
        IC, post_beta_est = hat_IC(y, X, FF, T, group0, K, rho)
        bootstrap_results = None

    coverage_info = {}
    if bootstrap_results is not None:
        for k in range(K):
            for j in range(post_beta_est.shape[1]):
                ci_key = f'beta_{k}_{j}'
                if ci_key in bootstrap_results['confidence_intervals']:
                    ci = bootstrap_results['confidence_intervals'][ci_key]
                    coverage = ci['ci_lower'] <= a0[k, j] <= ci['ci_upper']
                    coverage_info[ci_key] = {
                        'estimate': ci['estimate'],
                        'ci_lower': ci['ci_lower'],
                        'ci_upper': ci['ci_upper'],
                        'bootstrap_std': ci['bootstrap_std'],
                        'true_value': a0[k, j],
                        'coverage': coverage
                    }
    return IC, post_beta_est, bootstrap_results, coverage_info


def run_one_oracle_replication(cfg: Dict[str, Any], seed: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    G, T, K, p = cfg["G"], cfg["T"], cfg["K0"], rc.P_DIM
    B = cfg["bootstrap_B"]
    _safe_float = rc.safe_float

    start_time = time.time()
    np.random.seed(int(seed))

    FF, y, X, group0, a0, cst0, G1, true_p0_2d = generate_oracle_data(cfg)
    IC, post_beta_est, bootstrap_results, coverage_info = run_oracle_inference(
        y, X, FF, group0, T, K, a0, cfg)

    elapsed = time.time() - start_time

    # ---------------- columns shared with oracle_simulation_runner_K2.py ----------------
    coverage_rate = np.nan
    coverage_rates_by_param = {}
    if coverage_info:
        coverage_values = [info['coverage'] for info in coverage_info.values()]
        coverage_rate = np.mean(coverage_values) if coverage_values else np.nan
        for param_key, info in coverage_info.items():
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
        "G1": int(G1),
        "IC": float(IC),
        "bootstrap_ran": bootstrap_results is not None,
        "coverage_rate": float(coverage_rate) if np.isfinite(coverage_rate) else np.nan,
        "time_sec": float(elapsed),
    }
    for k in range(K):
        for j in range(p):
            param_key = f"beta_{k}_{j}"
            flat_record[f"coverage_{param_key}"] = coverage_rates_by_param.get(param_key, np.nan)

    bias_by_param: Dict[str, float] = {}
    bias_debiased_by_param: Dict[str, float] = {}
    if coverage_info:
        for k in range(K):
            for j in range(p):
                key = f"beta_{k}_{j}"
                info = coverage_info.get(key)
                if info is not None and np.isfinite(info.get("estimate", np.nan)):
                    bias_by_param[key] = float(info["estimate"]) - float(info["true_value"])
    elif bootstrap_results is None:
        # No bootstrap (bootstrap_B: 0): bias of the oracle estimate itself.
        for k in range(K):
            for j in range(p):
                v = post_beta_est[k, j]
                if np.isfinite(v):
                    bias_by_param[f"beta_{k}_{j}"] = float(v) - float(a0[k, j])
    if bootstrap_results is not None and 'debiased_estimator' in bootstrap_results:
        debiased_est = bootstrap_results['debiased_estimator']
        for k in range(K):
            for j in range(p):
                key = f"beta_{k}_{j}"
                if k < debiased_est.shape[0] and j < debiased_est.shape[1]:
                    true_val = a0[k, j] if k < a0.shape[0] and j < a0.shape[1] else np.nan
                    if np.isfinite(debiased_est[k, j]) and np.isfinite(true_val):
                        bias_debiased_by_param[key] = float(debiased_est[k, j]) - float(true_val)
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
            if post_beta_est is not None:
                if k < post_beta_est.shape[0] and j < post_beta_est.shape[1]:
                    v = post_beta_est[k, j]
                    val = float(v) if np.isfinite(v) else np.nan
            flat_record[f"post_b_beta_{k}_{j}"] = val

    labels = np.argmax(group0, axis=1).astype(int).tolist()
    flat_record["group_labels"] = labels
    flat_record["G1_units"] = int(group0.shape[0])

    # True APE with oracle groups and true CCPs
    true_ape_by_cluster: Dict[int, Dict[str, Dict[int, float]]] = {}
    FF_3d = FF.reshape(G1, T, T)
    for k in range(K):
        groups_k = np.where(group0[:, k] == 1)[0]
        if len(groups_k) > 0:
            blocks = [FF_3d[g, :, :] for g in groups_k]
            FF_block_k = block_diag(blocks)
            prob_k = true_p0_2d[groups_k, :].flatten()
            true_ape_k = compute_APE(FF_block_k, prob_k, a0[k], T)
        else:
            true_ape_k = {'APE_partial': {d: np.nan for d in range(p)},
                          'APE_total': {d: np.nan for d in range(p)},
                          'social_multiplier': {d: np.nan for d in range(p)}}
        true_ape_by_cluster[k] = true_ape_k
        for d in range(p):
            flat_record[f"ape_partial_true_beta_{k}_{d}"] = _safe_float(true_ape_k['APE_partial'].get(d, np.nan))
            flat_record[f"ape_total_true_beta_{k}_{d}"] = _safe_float(true_ape_k['APE_total'].get(d, np.nan))
            flat_record[f"ape_sm_true_beta_{k}_{d}"] = _safe_float(true_ape_k['social_multiplier'].get(d, np.nan))

    ape_est = bootstrap_results.get('ape_est', {}) if bootstrap_results else {}
    for k in range(K):
        for d in range(p):
            flat_record[f"ape_partial_beta_{k}_{d}"] = _safe_float(ape_est.get('APE_partial', {}).get(k, {}).get(d, np.nan))
            flat_record[f"ape_total_beta_{k}_{d}"] = _safe_float(ape_est.get('APE_total', {}).get(k, {}).get(d, np.nan))
            flat_record[f"ape_sm_beta_{k}_{d}"] = _safe_float(ape_est.get('social_multiplier', {}).get(k, {}).get(d, np.nan))

    for k in range(K):
        for d in range(p):
            ep = flat_record.get(f"ape_partial_beta_{k}_{d}", np.nan)
            tp = flat_record.get(f"ape_partial_true_beta_{k}_{d}", np.nan)
            et = flat_record.get(f"ape_total_beta_{k}_{d}", np.nan)
            tt = flat_record.get(f"ape_total_true_beta_{k}_{d}", np.nan)
            flat_record[f"ape_partial_bias_beta_{k}_{d}"] = (
                ep - tp if np.isfinite(ep) and np.isfinite(tp) else np.nan)
            flat_record[f"ape_total_bias_beta_{k}_{d}"] = (
                et - tt if np.isfinite(et) and np.isfinite(tt) else np.nan)

    ape_cis = bootstrap_results.get('ape_confidence_intervals', {}) if bootstrap_results else {}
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

    # ---------------- new columns (appended; never reorder the ones above) ----------------
    z = float(norm.ppf(1 - cfg["bootstrap_alpha"] / 2))
    raw_ci = bootstrap_results.get('confidence_intervals', {}) if bootstrap_results else {}
    flat_record.update(rc.ci_extra_columns(raw_ci, a0, K, z))
    for k in range(K):
        for j in range(p):
            ent = raw_ci.get(f"beta_{k}_{j}", {})
            flat_record[f"ci_lower_beta_{k}_{j}"] = _safe_float(ent.get("ci_lower", np.nan))
            flat_record[f"ci_upper_beta_{k}_{j}"] = _safe_float(ent.get("ci_upper", np.nan))
    flat_record.update(rc.boot_diagnostics(bootstrap_results, B))
    flat_record.update(rc.design_columns(cfg))
    flat_record["runner"] = RUNNER
    flat_record["n_groups_dropped"] = int(G - G1)   # groups with y all 0 or all 1
    flat_record["n_obs_dropped"] = int((G - G1) * T)

    if cfg["compare"]:
        # Comparison estimators last: they draw no random numbers, and even if a
        # future version did, every oracle quantity above is already fixed.
        import comparison_estimators as ce
        t0 = time.time()
        cmp = ce.estimate_all(y, X, FF, T, group0, K, methods=cfg["compare_methods"] or ce.METHODS)
        true_ape_total = {k: true_ape_by_cluster[k]['APE_total'] for k in range(K)}
        flat_record.update(ce.comparison_columns(cmp, a0, true_ape_total, K, post_beta_est=post_beta_est))
        flat_record["time_cmp_sec"] = float(time.time() - t0)

    # ---------------- added 2026-11-10 (appended): debiased and weighted APEs ----------------
    # As in simulation_runner_rev.py. Output only: hat_IC's bootstrap already returns these
    # quantities (ape_debiased, weighted_ape_*); nothing here draws random numbers, so every
    # column above is unchanged. True weighted APE: design shares G_number / sum, as in main.
    ape_deb = bootstrap_results.get('ape_debiased', {}) if bootstrap_results else {}
    for k in range(K):
        for d in range(p):
            for atype in ['APE_partial', 'APE_total']:
                short = atype.replace('APE_', '').lower()
                flat_record[f"ape_{short}_debiased_beta_{k}_{d}"] = _safe_float(
                    ape_deb.get(atype, {}).get(k, {}).get(d, np.nan))
    true_weights = np.asarray(cfg["G_number"], dtype=float)
    true_weights = true_weights / true_weights.sum()
    w_est = bootstrap_results.get('weighted_ape_est', {}) if bootstrap_results else {}
    w_deb = bootstrap_results.get('weighted_ape_debiased', {}) if bootstrap_results else {}
    w_cis = bootstrap_results.get('weighted_ape_confidence_intervals', {}) if bootstrap_results else {}
    for atype in ['APE_partial', 'APE_total']:
        short = atype.replace('APE_', '').lower()
        for d in range(p):
            tru = float(sum(true_weights[k] * _safe_float(true_ape_by_cluster[k].get(atype, {}).get(d, np.nan))
                            for k in range(K)))
            est = _safe_float(w_est.get(atype, {}).get(d, np.nan))
            flat_record[f"ape_weighted_{short}_beta_{d}"] = est
            flat_record[f"ape_weighted_{short}_debiased_beta_{d}"] = _safe_float(w_deb.get(atype, {}).get(d, np.nan))
            flat_record[f"ape_weighted_{short}_true_beta_{d}"] = tru
            flat_record[f"ape_weighted_{short}_bias_beta_{d}"] = (
                est - tru if np.isfinite(est) and np.isfinite(tru) else np.nan)
            ci = w_cis.get(f"weighted_{atype}_{d}", {})
            lo, hi = _safe_float(ci.get('ci_lower', np.nan)), _safe_float(ci.get('ci_upper', np.nan))
            flat_record[f"ape_weighted_{short}_ci_lower_beta_{d}"] = lo
            flat_record[f"ape_weighted_{short}_ci_upper_beta_{d}"] = hi
            flat_record[f"ape_weighted_{short}_coverage_beta_{d}"] = (
                float(lo <= tru <= hi) if np.isfinite(lo) and np.isfinite(hi) and np.isfinite(tru) else np.nan)

    # ---------------- added 2026-11-10 (appended): APE bootstrap SD and Original APE intervals ----------------
    flat_record.update(rc.ape_naive_columns(bootstrap_results, flat_record, K, p, z))

    extras = {"IC": IC, "group": group0, "post_b": post_beta_est,
              "coverage_info": coverage_info, "time_sec": float(elapsed)}
    return flat_record, extras


def cmd_run_one(args: argparse.Namespace) -> int:
    cfg = rc.load_design(args.config)
    if cfg["skip_bootstrap_if_K_wrong"]:
        print("NOTE: skip_bootstrap_if_K_wrong has no effect in the oracle runner")
    out_parquet = rc.output_path(args.output_dir, cfg, args.seed)
    if rc.existing_output(out_parquet, RUNNER) and args.skip_existing:
        print(f"Skip seed {args.seed}: {out_parquet} exists")
        return 0
    flat_record, _ = run_one_oracle_replication(cfg, args.seed)
    rc.write_parquet(out_parquet, flat_record)
    print(f"Saved oracle seed {args.seed} -> {out_parquet} ({flat_record['time_sec']:.1f}s)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Oracle simulation runner (config-driven)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_one = sub.add_parser("run-one", help="Run one oracle replication and write its parquet")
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
