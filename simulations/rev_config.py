#!/usr/bin/env python3
"""
Shared helpers for the revised simulation runners (``*_rev.py``).

A *design* is a YAML file under ``configs/rev/``. Every runner takes
``run-one --config <yaml> --seed <s> --output_dir <dir>`` and writes
``<output_dir>/<name>/G=<G>/T=<T>/seed_<s>.parquet``, so designs never
overwrite each other.

Design keys (defaults reproduce the paper's K0=2 design exactly):

    name                      str, required; used as the output sub-directory
    G, T                      int, required (T = number of students per group, "n")
    K0                        number of true clusters                    (2)
    shares                    cluster shares of G, len K0                ([0.6, 0.4])
    a0                        K0 x 2 true (beta_bar, beta)               ([[1.5,-1],[0,1]])
    cst0                      K0 true intercepts c                        ([-0.5, 0])
    gamma_x                   loading of x on mu_g                        (0.1)
    mu_design                 "normal" | "nonlinear" | "quadratic"        ("normal")
                              | "scale" | "scale_int" | "factor_lin" | "scale_fs" (2026-11-30)
    scale_delta               "scale" designs only: within-group SD of x
                              s_g = exp(scale_delta b_g - scale_delta^2)  (0.3)
    factor_dist               "scale" designs only: distribution of the group
                              factors, "normal" | "uniform" | "tnorm2"     ("normal")
    factor_sd                 "scale" designs only: sd of a_g              (1.0)
    maxNF                     friends per student ~ U{0..maxNF-1}         (5)
                              (maxNF = 6 gives the paper's {0} u [5])
    exclude_self              friends are drawn from the other members of
                              the group only (2026-12-02); false = i may
                              draw itself and that link is dropped        (false)
    K_max                     largest K considered by the IC              (4)
    lam                       C-Lasso tuning constant                     (0.1)
    ic_const                  rho = ic_const * log(log n) / n             (0.25)
    bootstrap_B               parametric bootstrap draws (0 = none)       (500)
    bootstrap_alpha           CI level 1 - alpha                          (0.05)
    skip_bootstrap_if_K_wrong main runner only: bootstrap only when the
                              IC selects K0                               (false)
    compare                   oracle runner only: also compute the
                              comparison estimators (no-FE, Mundlak CRE)  (false)
    compare_methods           oracle runner only: list of comparison
                              estimators to run (null = all of
                              comparison_estimators.METHODS)               (null)
    pooled_fe                 main runner only: also store the pooled
                              estimator WITH group fixed effects (the K=1
                              NPL fit) with its analytic SE, coverage and
                              APEs, columns pooled_fe_* (pooled_fe.py)     (false)
    pooled_fe_bootstrap       main runner, with pooled_fe: also run the
                              paper's parametric bootstrap for the pooled
                              (K=1) fit, B = bootstrap_B draws, after every
                              other random draw: Original and Debiased
                              intervals for its coefficients and APEs    (false)
    classo_metric             main runner only: metric of the C-Lasso
                              penalty and assignment, "euclid" (the
                              paper's) | "within_diag" | "within_full"
                              (classo_metric.py)                          ("euclid")
    seed_start, seed_count    informational; submit.sh --seeds sets them  (2024, 1000)

The keys compare_methods and pooled_fe (added 2026-11-06 for the unified
design), classo_metric (2026-11-08), pooled_fe_bootstrap (2026-11-10) and exclude_self (2026-12-02)
default to the previous behaviour, so
older configs give the same records as before.

Keys ``description`` and ``runner`` are free text. Any other key is rejected
so that a typo cannot silently fall back to a default.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml

P_DIM = 2  # (beta_bar, beta): peer effect + one covariate

DEFAULTS: Dict[str, Any] = {
    "K0": 2,
    "shares": [0.6, 0.4],
    "a0": [[1.5, -1.0], [0.0, 1.0]],
    "cst0": [-0.5, 0.0],
    "gamma_x": 0.1,
    "mu_design": "normal",
    "scale_delta": 0.3,
    "factor_dist": "normal",
    "factor_sd": 1.0,
    "maxNF": 5,
    "exclude_self": False,
    "K_max": 4,
    "lam": 0.1,
    "ic_const": 0.25,
    "bootstrap_B": 500,
    "bootstrap_alpha": 0.05,
    "skip_bootstrap_if_K_wrong": False,
    "compare": False,
    "compare_methods": None,
    "pooled_fe": False,
    "pooled_fe_bootstrap": False,
    "classo_metric": "euclid",
    "seed_start": 2024,
    "seed_count": 1000,
}
COMPARE_METHOD_NAMES = ("pooled_nofe", "pooled_mundlak", "pooled_fp", "re_gh", "cre_gh", "cre_peer_gh",
                        "sre_gh", "scre_gh")   # 2026-11-12: structural RE / CRE (structural_re.py)
FREE_TEXT_KEYS = {"description", "runner"}
REQUIRED_KEYS = ("name", "G", "T")

# Library defaults of DGP_NL's new keyword arguments. The runners pass these
# kwargs only when the design differs from them, so the baseline path runs on
# a library that does not have them yet.
LIB_DEFAULT_GAMMA_X = 0.1
LIB_DEFAULT_MU_DESIGN = "normal"
MU_DESIGNS = ("normal", "nonlinear", "quadratic", "scale", "scale_int", "factor_lin", "scale_fs")
SCALE_DESIGNS = ("scale", "scale_int", "factor_lin", "scale_fs")
FACTOR_DISTS = ("normal", "uniform", "tnorm2")
CLASSO_METRICS = ("euclid", "within_diag", "within_full")  # = classo_metric.METRICS

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")


def load_design(path: str | Path) -> Dict[str, Any]:
    """Read and validate a design YAML. Returns a dict with numpy a0/cst0."""
    path = Path(path)
    with open(path, "r") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping")

    unknown = set(raw) - set(DEFAULTS) - FREE_TEXT_KEYS - set(REQUIRED_KEYS)
    if unknown:
        raise ValueError(f"{path}: unknown design key(s): {sorted(unknown)}")
    missing = [k for k in REQUIRED_KEYS if k not in raw]
    if missing:
        raise ValueError(f"{path}: missing required key(s): {missing}")

    cfg: Dict[str, Any] = dict(DEFAULTS)
    cfg.update(raw)

    name = str(cfg["name"])
    if not _NAME_RE.match(name):
        raise ValueError(f"{path}: name {name!r} must match {_NAME_RE.pattern}")
    cfg["name"] = name

    # Python ints (not numpy ints): DGP_NL branches on isinstance(k, int).
    for key in ("G", "T", "K0", "maxNF", "K_max", "bootstrap_B", "seed_start", "seed_count"):
        val = cfg[key]
        if isinstance(val, bool) or int(val) != val:
            raise ValueError(f"{path}: {key} must be an integer, got {val!r}")
        cfg[key] = int(val)
    for key in ("gamma_x", "lam", "ic_const", "bootstrap_alpha", "scale_delta", "factor_sd"):
        cfg[key] = float(cfg[key])
    for key in ("skip_bootstrap_if_K_wrong", "compare", "pooled_fe", "pooled_fe_bootstrap", "exclude_self"):
        if not isinstance(cfg[key], bool):
            raise ValueError(f"{path}: {key} must be true/false, got {cfg[key]!r}")
    if cfg["pooled_fe_bootstrap"] and not cfg["pooled_fe"]:
        raise ValueError(f"{path}: pooled_fe_bootstrap needs pooled_fe: true")
    cm = cfg["compare_methods"]
    if cm is not None:
        if (not isinstance(cm, list) or not cm
                or any(m not in COMPARE_METHOD_NAMES for m in cm) or len(set(cm)) != len(cm)):
            raise ValueError(f"{path}: compare_methods must be null or a non-empty list of distinct "
                             f"names from {COMPARE_METHOD_NAMES}, got {cm!r}")
        cfg["compare_methods"] = [str(m) for m in cm]

    K0 = cfg["K0"]
    if K0 < 1:
        raise ValueError(f"{path}: K0 must be >= 1")
    if cfg["K_max"] < max(K0, 2):
        raise ValueError(f"{path}: K_max must be >= max(K0, 2)")
    if cfg["G"] < 1 or cfg["T"] < 2:
        raise ValueError(f"{path}: need G >= 1 and T >= 2")
    if cfg["maxNF"] < 1:
        raise ValueError(f"{path}: maxNF must be >= 1")
    if cfg["bootstrap_B"] < 0:
        raise ValueError(f"{path}: bootstrap_B must be >= 0")
    if not (0.0 < cfg["bootstrap_alpha"] < 1.0):
        raise ValueError(f"{path}: bootstrap_alpha must be in (0, 1)")
    if cfg["mu_design"] not in MU_DESIGNS:
        raise ValueError(f"{path}: mu_design must be one of {MU_DESIGNS}")
    if cfg["factor_dist"] not in FACTOR_DISTS:
        raise ValueError(f"{path}: factor_dist must be one of {FACTOR_DISTS}")
    if cfg["factor_sd"] != 1.0 and cfg["mu_design"] not in SCALE_DESIGNS:
        raise ValueError(f"{path}: factor_sd applies only to mu_design in {SCALE_DESIGNS}")
    if cfg["factor_dist"] != "normal" and cfg["mu_design"] not in SCALE_DESIGNS:
        raise ValueError(f"{path}: factor_dist applies only to mu_design in {SCALE_DESIGNS}")
    if cfg["classo_metric"] not in CLASSO_METRICS:
        raise ValueError(f"{path}: classo_metric must be one of {CLASSO_METRICS}")

    shares = np.asarray(cfg["shares"], dtype=float).reshape(-1)
    if shares.size != K0 or np.any(shares <= 0) or abs(shares.sum() - 1.0) > 1e-9:
        raise ValueError(f"{path}: shares must be {K0} positive numbers summing to 1")
    a0 = np.asarray(cfg["a0"], dtype=float)
    if a0.shape != (K0, P_DIM):
        raise ValueError(f"{path}: a0 must be {K0} x {P_DIM}, got shape {a0.shape}")
    cst0 = np.asarray(cfg["cst0"], dtype=float).reshape(-1)
    if cst0.size != K0:
        raise ValueError(f"{path}: cst0 must have {K0} entries")
    cfg["shares"] = shares
    cfg["a0"] = a0
    cfg["cst0"] = cst0

    G_number = cluster_sizes(cfg["G"], shares)
    if np.any(G_number < 1):
        raise ValueError(f"{path}: G={cfg['G']} leaves an empty cluster ({G_number.tolist()})")
    cfg["G_number"] = G_number
    cfg["config_path"] = str(path)
    return cfg


def cluster_sizes(G: int, shares: np.ndarray) -> np.ndarray:
    """Number of groups per cluster.

    Same truncation as the K2 runners, ``(G * shares).astype(int)``; any
    remainder from truncation goes to the last cluster (no-op for the paper's
    0.6:0.4 split with G in {20, 100, 200, 400}).
    """
    G_number = (G * np.asarray(shares, dtype=float)).astype(int)
    G_number[-1] += int(G) - int(G_number.sum())
    return G_number


def build_group0(G: int, K: int, G_number: np.ndarray) -> np.ndarray:
    """True cluster indicator matrix (G x K); clusters occupy consecutive groups."""
    group0 = np.zeros((G, K))
    start = 0
    for k in range(K):
        stop = G if k == K - 1 else start + int(G_number[k])
        group0[start:stop, k] = 1
        start = stop
    return group0


def dgp_kwargs(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Extra keyword arguments for DGP_NL; empty for the library defaults.

    Raises a clear error if the design needs gamma_x / mu_design but the
    installed simulation_lib.DGP_NL does not accept them yet.
    """
    kw: Dict[str, Any] = {}
    if cfg["gamma_x"] != LIB_DEFAULT_GAMMA_X:
        kw["gamma_x"] = float(cfg["gamma_x"])
    if cfg["mu_design"] != LIB_DEFAULT_MU_DESIGN:
        kw["mu_design"] = str(cfg["mu_design"])
    if cfg["mu_design"] in SCALE_DESIGNS:
        kw["scale_delta"] = float(cfg["scale_delta"])
        if cfg["factor_dist"] != "normal":
            kw["factor_dist"] = str(cfg["factor_dist"])
        if cfg["factor_sd"] != 1.0:
            kw["factor_sd"] = float(cfg["factor_sd"])
    if cfg["exclude_self"]:   # only then, so the library default path is unchanged
        kw["exclude_self"] = True
    if kw:
        import simulation_lib
        from simulation_lib import DGP_NL

        lib_designs = getattr(simulation_lib, "MU_DESIGNS", None)
        if "mu_design" in kw and lib_designs is not None and kw["mu_design"] not in lib_designs:
            raise RuntimeError(
                f"Design {cfg['name']!r} needs mu_design={kw['mu_design']!r}, but the installed "
                f"simulation_lib only offers {tuple(lib_designs)}. Update simulation_lib.py first.")
        params = inspect.signature(DGP_NL).parameters
        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        missing = [k for k in kw if k not in params and not has_var_kw]
        if missing:
            raise RuntimeError(
                f"Design {cfg['name']!r} needs DGP_NL keyword(s) {missing} "
                f"(gamma_x={cfg['gamma_x']}, mu_design={cfg['mu_design']!r}), but the "
                f"installed simulation_lib.DGP_NL{inspect.signature(DGP_NL)} does not accept "
                f"them. Update simulation_lib.py to the revised version first."
            )
    return kw


def output_path(output_dir: str | Path, cfg: Dict[str, Any], seed: int) -> Path:
    return (Path(output_dir) / cfg["name"] / f"G={cfg['G']}" / f"T={cfg['T']}"
            / f"seed_{int(seed)}.parquet")


def design_columns(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Traceability columns appended at the end of every record."""
    rec: Dict[str, Any] = {
        "design_name": cfg["name"],
        "K0": int(cfg["K0"]),
        "gamma_x": float(cfg["gamma_x"]),
        "mu_design": str(cfg["mu_design"]),
        "maxNF": int(cfg["maxNF"]),
        "lam": float(cfg["lam"]),
        "ic_const": float(cfg["ic_const"]),
        "bootstrap_B": int(cfg["bootstrap_B"]),
        "bootstrap_alpha": float(cfg["bootstrap_alpha"]),
    }
    if cfg["mu_design"] in SCALE_DESIGNS:   # only then, so old records are unchanged
        rec["scale_delta"] = float(cfg["scale_delta"])
        if cfg["factor_dist"] != "normal":
            rec["factor_dist"] = str(cfg["factor_dist"])
        if cfg["factor_sd"] != 1.0:
            rec["factor_sd"] = float(cfg["factor_sd"])
    if cfg.get("classo_metric", "euclid") != "euclid":   # only then, so old records are unchanged
        rec["classo_metric"] = str(cfg["classo_metric"])
    if cfg.get("exclude_self", False):   # only then, so old records are unchanged
        rec["exclude_self"] = True
    for k in range(cfg["K0"]):
        rec[f"share_{k}"] = float(cfg["shares"][k])
        rec[f"true_cst_{k}"] = float(cfg["cst0"][k])
        for j in range(P_DIM):
            rec[f"true_beta_{k}_{j}"] = float(cfg["a0"][k, j])
    return rec


def safe_float(x) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def ape_naive_columns(bootstrap_results, rec: Dict[str, Any], K: int, p: int, z: float) -> Dict[str, float]:
    """APE bootstrap SD and the Original (naive) APE interval, 2026-11-10.

    For each true cluster k (bootstrap_results already aligned to the true
    clusters) and for the weighted APE, partial and total, regressor d:
    ape_<type>_boot_sd_beta_k_d (hat_IC's 'bootstrap_std' of the APE draws),
    ape_<type>_naive_ci_{lower,upper}_beta_k_d = original APE estimate -/+ z SD,
    and ape_<type>_naive_coverage_beta_k_d (true APE inside); weighted: the same
    names with ape_weighted_<type>_ and _beta_d. Reads the estimates and true
    values from ``rec`` (ape_<type>_beta_k_d, ape_<type>_true_beta_k_d,
    ape_weighted_<type>_beta_d, ape_weighted_<type>_true_beta_d). Output only."""
    out: Dict[str, float] = {}
    cis = bootstrap_results.get('ape_confidence_intervals', {}) if bootstrap_results else {}
    wcis = bootstrap_results.get('weighted_ape_confidence_intervals', {}) if bootstrap_results else {}

    def put(prefix, suffix, ent, est, tru):
        sd = safe_float(ent.get('bootstrap_std', np.nan))
        est, tru = safe_float(est), safe_float(tru)
        lo, hi = est - z * sd, est + z * sd
        out[f"{prefix}boot_sd{suffix}"] = sd
        out[f"{prefix}naive_ci_lower{suffix}"] = lo
        out[f"{prefix}naive_ci_upper{suffix}"] = hi
        out[f"{prefix}naive_coverage{suffix}"] = (
            float(lo <= tru <= hi) if np.isfinite(lo) and np.isfinite(hi) and np.isfinite(tru) else np.nan)

    for atype in ('APE_partial', 'APE_total'):
        short = atype.replace('APE_', '').lower()
        for k in range(K):
            for d in range(p):
                put(f"ape_{short}_", f"_beta_{k}_{d}", cis.get(f"ape_{atype}_{k}_{d}", {}),
                    rec.get(f"ape_{short}_beta_{k}_{d}", np.nan), rec.get(f"ape_{short}_true_beta_{k}_{d}", np.nan))
        for d in range(p):
            put(f"ape_weighted_{short}_", f"_beta_{d}", wcis.get(f"weighted_{atype}_{d}", {}),
                rec.get(f"ape_weighted_{short}_beta_{d}", np.nan),
                rec.get(f"ape_weighted_{short}_true_beta_{d}", np.nan))
    return out


def boot_diagnostics(raw_bootstrap_results, B: int) -> Dict[str, float]:
    """n_boot_valid / n_boot_failed / n_bfgs_fallback / n_npl_maxiter.

    Uses ``bootstrap_results['diagnostics']`` when the library provides it.
    Otherwise n_valid = valid_samples and n_failed = B - valid_samples (exact
    for the current library: every failed draw is dropped), and the two
    counters the current library does not track are NaN.
    """
    out = {"n_boot_valid": np.nan, "n_boot_failed": np.nan,
           "n_bfgs_fallback": np.nan, "n_npl_maxiter": np.nan,
           # extra counters if the library reports them: bootstrap NPL loops
           # (denominator for n_npl_maxiter) and the point-estimation NPL loops
           "n_npl_loops": np.nan, "n_point_npl_loops": np.nan,
           "n_point_bfgs_fallback": np.nan, "n_point_npl_maxiter": np.nan}
    if raw_bootstrap_results is None:
        return out
    diag = raw_bootstrap_results.get("diagnostics") or {}
    point = raw_bootstrap_results.get("diagnostics_point") or {}
    valid = safe_float(raw_bootstrap_results.get("valid_samples", np.nan))
    out["n_boot_valid"] = safe_float(diag.get("n_valid", valid))
    fallback_failed = (B - valid) if np.isfinite(valid) else np.nan
    out["n_boot_failed"] = safe_float(diag.get("n_failed", fallback_failed))
    out["n_bfgs_fallback"] = safe_float(diag.get("n_bfgs_fallback", np.nan))
    out["n_npl_maxiter"] = safe_float(diag.get("n_npl_maxiter", np.nan))
    out["n_npl_loops"] = safe_float(diag.get("n_npl_loops", np.nan))
    out["n_point_npl_loops"] = safe_float(point.get("n_npl_loops", np.nan))
    out["n_point_bfgs_fallback"] = safe_float(point.get("n_bfgs_fallback", np.nan))
    out["n_point_npl_maxiter"] = safe_float(point.get("n_npl_maxiter", np.nan))
    return out


def naive_interval(entry: Dict[str, Any], z: float, aligned_estimate=None):
    """Uncorrected ("original") interval for one parameter.

    ``entry`` is a raw hat_IC confidence-interval entry. If the library
    supplies naive_ci_lower/upper they are used (shifted to
    ``aligned_estimate`` the same way align_confidence_intervals shifts the
    debiased interval); otherwise estimate +/- z * bootstrap_std.
    """
    est = safe_float(entry.get("estimate", np.nan))
    sd = safe_float(entry.get("bootstrap_std", np.nan))
    centre = est if aligned_estimate is None else safe_float(aligned_estimate)
    lo = safe_float(entry.get("naive_ci_lower", np.nan))
    hi = safe_float(entry.get("naive_ci_upper", np.nan))
    if np.isfinite(lo) and np.isfinite(hi) and np.isfinite(est):
        return centre + (lo - est), centre + (hi - est)
    return centre - z * sd, centre + z * sd


def ci_extra_columns(entries: Dict[str, Any], a0: np.ndarray, K: int, z: float,
                     centres: Dict[str, float] | None = None) -> Dict[str, float]:
    """boot_sd / naive_ci_lower / naive_ci_upper / naive_coverage per beta_k_j.

    ``entries[f'beta_{k}_{j}']`` is the raw CI entry that belongs to true
    cluster k (already re-keyed by the caller), ``centres`` the aligned point
    estimate (main runner) or None (oracle: no alignment).
    """
    rec: Dict[str, float] = {}
    for k in range(K):
        for j in range(P_DIM):
            key = f"beta_{k}_{j}"
            ent = entries.get(key)
            if ent is None:
                sd = lo = hi = cov = np.nan
            else:
                sd = safe_float(ent.get("bootstrap_std", np.nan))
                centre = None if centres is None else centres.get(key)
                lo, hi = naive_interval(ent, z, centre)
                truth = float(a0[k, j])
                cov = float(lo <= truth <= hi) if (np.isfinite(lo) and np.isfinite(hi)) else np.nan
            rec[f"boot_sd_{key}"] = sd
            rec[f"naive_ci_lower_{key}"] = lo
            rec[f"naive_ci_upper_{key}"] = hi
            rec[f"naive_coverage_{key}"] = cov
    return rec


def existing_output(out_parquet: Path, runner: str) -> bool:
    """True if ``out_parquet`` exists and was written by ``runner``.

    The layout <output_dir>/<name>/G=/T=/seed_<s>.parquet does not contain
    the runner, and the baseline configs are shared by the main, oracle and
    pooled runners, so pointing two runners at the same --output_dir would
    make them skip or overwrite each other's files. Raise instead.
    """
    if not out_parquet.exists():
        return False
    import pyarrow.parquet as pq

    try:
        # ParquetFile, not read_table: read_table infers hive partitions from
        # the G=../T=.. path, which clash with the G/T columns in the file.
        other = pq.ParquetFile(out_parquet).read(columns=["runner"]).column("runner")[0].as_py()
    except Exception:
        other = None
    if other != runner:
        raise RuntimeError(
            f"{out_parquet} exists and was written by {other or 'an unknown runner'!s}, not the "
            f"{runner} runner. Use a separate --output_dir per runner (e.g. <dir>/main, <dir>/oracle, "
            f"<dir>/pooled).")
    return True


def write_parquet(out_parquet: Path, flat_record: Dict[str, Any]) -> None:
    """Single-row parquet; written to a temp name then renamed (atomic on POSIX),
    so a killed task never leaves a truncated seed file that --skip_existing
    would mistake for a finished one."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(pd.DataFrame([flat_record]))
    tmp = out_parquet.with_name(out_parquet.name + ".tmp")
    pq.write_table(table, tmp)
    tmp.replace(out_parquet)
