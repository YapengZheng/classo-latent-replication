#!/usr/bin/env python3
"""End-to-end pipeline for the empirical application (Add Health risky behaviour).

Runs everything from the raw extract in one go and writes every table:

  1. data load (seed 0) + first-step NPL CCPs, sample filters
  2. homogeneous model (K = 1 post-classification NPL with school effects)
  3. C-Lasso for K = 2..K_max, classification, post-classification NPL, IC
     (the K = 1 IC is the homogeneous fit)
  4. APEs at the point estimates (own equilibrium CCPs, estimated school effects)
  5. parametric bootstraps (seed 2024) for the homogeneous and the
     heterogeneous model, with coefficients, school effects AND APEs
     re-estimated on every draw
  6. tables (LaTeX + CSV) and ``run_metadata.json``

Usage
-----
    python3 run_empirical.py --data <csv> --out <dir> [--B 1000] [--K_max 3] [--lam 0.1]

The restricted-use data are read in place and never copied.  Output files hold
estimates and school-level summaries only (no student-level records).

Caching: the expensive stages (C-Lasso classification, each bootstrap) are
cached under ``<out>/cache`` keyed by a SHA-256 of both code files, the data
file and every setting that affects the stage.  A cache file is used only when
its stored key payload matches exactly; every hit is printed and recorded in
``run_metadata.json``.  ``--no_cache`` disables caching.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import empirical_core as ec  # noqa: E402

CODE_FILES = [HERE / "empirical_core.py", Path(__file__).resolve()]
VAR_TEX = ec.VARIABLE_NAMES
VAR_PLAIN = ec.VARIABLE_NAMES_PLAIN
APE_TEX = {
    "Intelligence (3~4)": "Intelligence (3$\\sim$4)",
    "Intelligence (5~6)": "Intelligence (5$\\sim$6)",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonable(obj):
    """Recursively convert numpy objects for json.dump."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


class StageCache:
    """Pickle cache keyed by a SHA-256 of a JSON payload (code, data, settings)."""

    def __init__(self, directory: Path, enabled: bool):
        self.dir = Path(directory)
        self.enabled = enabled
        self.events: list[dict] = []
        if enabled:
            self.dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _payload_str(payload: dict) -> str:
        return json.dumps(jsonable(payload), sort_keys=True)

    def _path(self, stage: str, payload: dict) -> tuple[Path, str]:
        s = self._payload_str(payload)
        key = hashlib.sha256(s.encode()).hexdigest()
        return self.dir / f"{stage}_{key[:24]}.pkl", key

    def load(self, stage: str, payload: dict):
        if not self.enabled:
            return None
        path, key = self._path(stage, payload)
        if not path.exists():
            print(f"[cache] miss  {stage} (key {key[:12]})", flush=True)
            self.events.append({"stage": stage, "key": key, "event": "miss"})
            return None
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if obj.get("payload") != self._payload_str(payload):
            print(f"[cache] IGNORED {path.name}: stored payload differs from the "
                  f"current configuration", flush=True)
            self.events.append({"stage": stage, "key": key, "event": "payload_mismatch"})
            return None
        print(f"[cache] HIT   {stage}: loaded {path.name} (computed {obj.get('created')} "
              f"with identical code, data and settings)", flush=True)
        self.events.append({"stage": stage, "key": key, "event": "hit",
                            "file": str(path), "created": obj.get("created")})
        return obj["value"]

    def save(self, stage: str, payload: dict, value) -> None:
        if not self.enabled:
            return
        path, key = self._path(stage, payload)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump({"payload": self._payload_str(payload), "value": value,
                         "created": datetime.now(timezone.utc).isoformat()}, f)
        os.replace(tmp, path)
        self.events.append({"stage": stage, "key": key, "event": "saved", "file": str(path)})


def git_info(cli_commit: str | None) -> dict:
    info = {"commit": None, "dirty_code_files": None, "source": None}
    if cli_commit:
        info.update(commit=cli_commit, source="--git_commit")
        return info
    env = os.environ.get("EMPIRICAL_GIT_COMMIT")
    if env:
        info.update(commit=env, source="EMPIRICAL_GIT_COMMIT")
        return info
    try:
        commit = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=20, check=True
                                ).stdout.strip()
        status = subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "--",
                                 *[str(p) for p in CODE_FILES]],
                                capture_output=True, text=True, timeout=20).stdout.strip()
        branch = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--abbrev-ref", "HEAD"],
                                capture_output=True, text=True, timeout=20).stdout.strip()
        info.update(commit=commit, branch=branch, dirty_code_files=bool(status),
                    status=status, source="git")
    except Exception as exc:  # no git / not a repository
        info.update(source=f"unavailable ({type(exc).__name__})")
    return info


def package_versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform(),
           "hostname": socket.gethostname(),
           "thread_env": {v: os.environ.get(v) for v in
                          ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}
    for name in ("numpy", "scipy", "pandas", "statsmodels", "cvxpy", "tqdm"):
        try:
            out[name] = __import__(name).__version__
        except Exception:
            out[name] = None
    try:
        import mosek
        out["mosek"] = ".".join(str(v) for v in mosek.Env.getversion())
    except Exception:
        out["mosek"] = None
    return out


def f3(x, d: int = 3) -> str:
    if x is None or not np.isfinite(x):
        return "--"
    s = f"{x:.{d}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s


def ci_str(lo, hi, d: int = 3) -> str:
    return f"[{f3(lo, d)}, {f3(hi, d)}]"


def tex_header(meta: dict) -> str:
    return (f"% Generated by run_empirical.py on {meta['created']}\n"
            f"% code sha256 (empirical_core.py) {meta['code_sha256']['empirical_core.py'][:16]}, "
            f"B = {meta['settings']['B']}\n")


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def table1(y_list, X_list, FF_list) -> pd.DataFrame:
    """Summary statistics; sample standard deviations (ddof=1) throughout."""
    y = np.hstack(y_list)
    X = np.vstack(X_list)
    FF = np.hstack([np.sum(F, axis=1) for F in FF_list])
    obs = len(y)
    d = pd.DataFrame(X[:, 1:], columns=VAR_PLAIN[1:])
    d["Risky Behavior"] = y
    s = d.describe().drop(["25%", "50%", "75%"]).T
    s.columns = ["Obs.", "Mean", "SD", "Min", "Max"]
    s.loc["Number of Friends"] = [obs, FF.mean(), FF.std(ddof=1), FF.min(), FF.max()]
    order = ["Risky Behavior", "Number of Friends"] + VAR_PLAIN[1:]
    t = s.loc[order].copy()
    t["Obs."] = t["Obs."].astype(int)
    return t


def write_table1(t: pd.DataFrame, G: int, out: Path, meta: dict) -> None:
    t.to_csv(out / "table1_summary_statistics.csv")
    lines = [tex_header(meta), "\\begin{tabular}{lrrrrr}", "\\toprule",
             "Variable & Obs. & Mean & SD & Min & Max \\\\", "\\midrule"]
    for name, r in t.iterrows():
        tex = APE_TEX.get(name, name)
        lines.append(f"{tex} & {int(r['Obs.'])} & {f3(r['Mean'])} & {f3(r['SD'])} & "
                     f"{f3(r['Min'])} & {f3(r['Max'])} \\\\")
    lines += ["\\midrule", f"Schools & {G} & & & & \\\\", "\\bottomrule", "\\end{tabular}", ""]
    (out / "table1_summary_statistics.tex").write_text("\n".join(lines))


def write_table2(inf_h: dict, inf_c: dict, sizes: dict, K: int, out: Path, meta: dict) -> pd.DataFrame:
    """Table 2: homogeneous + K clusters, raw and debiased, with bootstrap CIs."""
    rows = []
    models = [("Homogeneous", inf_h, None)] + [(f"Cluster {k + 1}", inf_c, k) for k in range(K)]
    for j, name in enumerate(VAR_PLAIN):
        for model, inf, k in models:
            sel = (lambda a: a[j]) if k is None else (lambda a, k=k: a[k, j])
            rows.append({"variable": name, "model": model,
                         "raw": sel(inf["raw"]), "debiased": sel(inf["debiased"]),
                         "ci_lower": sel(inf["lower"]), "ci_upper": sel(inf["upper"]),
                         "median_bias": sel(inf["median_bias"]),
                         "boot_sd": sel(inf["boot_sd"]), "n_valid": int(sel(inf["n_valid"]))})
    df = pd.DataFrame(rows)
    df.to_csv(out / "table2_estimates.csv", index=False)

    def tex(variant: str) -> str:
        cols = ["Homogeneous"] + [f"Cluster {k + 1}" for k in range(K)]
        lines = [tex_header(meta),
                 f"% point estimates: {variant}; 95% basic parametric-bootstrap CIs in brackets",
                 "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
                 " & " + " & ".join(cols) + " \\\\", "\\midrule"]
        for j, name in enumerate(VAR_PLAIN):
            ests, cis = [], []
            for c in cols:
                r = df[(df.variable == name) & (df.model == c)].iloc[0]
                use = {"raw": "raw", "debiased": "debiased",
                       "paper": "raw" if c == "Homogeneous" else "debiased"}[variant]
                ests.append(f3(r[use]))
                cis.append(ci_str(r["ci_lower"], r["ci_upper"]))
            lines.append(f"{VAR_TEX[j]} & " + " & ".join(ests) + " \\\\")
            lines.append(" & " + " & ".join(cis) + " \\\\")
        lines += ["\\midrule",
                  "Schools & " + " & ".join(str(sizes["schools"][c]) for c in cols) + " \\\\",
                  "Students & " + " & ".join(str(sizes["students"][c]) for c in cols) + " \\\\",
                  "\\bottomrule", "\\end{tabular}", ""]
        return "\n".join(lines)

    (out / "table2_estimates_raw.tex").write_text(tex("raw"))
    (out / "table2_estimates_debiased.tex").write_text(tex("debiased"))
    (out / "table2_estimates_paper_convention.tex").write_text(
        tex("paper").replace("% point estimates: paper",
                             "% point estimates: raw (homogeneous), debiased (clusters) = "
                             "submitted-paper convention"))
    return df


def write_ape_table(names, inf_pool, inf_w, inf_c, K, out: Path, meta: dict) -> pd.DataFrame:
    rows = []
    cols = [("Pooled", inf_pool, None), ("Weighted", inf_w, None)] + \
           [(f"Cluster {k + 1}", inf_c, k) for k in range(K)]
    for j, name in enumerate(names):
        for col, inf, k in cols:
            sel = (lambda a: a[j]) if k is None else (lambda a, k=k: a[k, j])
            rows.append({"variable": name, "column": col, "raw": sel(inf["raw"]),
                         "debiased": sel(inf["debiased"]), "ci_lower": sel(inf["lower"]),
                         "ci_upper": sel(inf["upper"]), "median_bias": sel(inf["median_bias"]),
                         "boot_sd": sel(inf["boot_sd"]), "n_valid": int(sel(inf["n_valid"]))})
    df = pd.DataFrame(rows)
    df.to_csv(out / "table3_ape.csv", index=False)
    colnames = [c for c, _, _ in cols]
    for variant in ("debiased", "raw"):
        lines = [tex_header(meta),
                 f"% total APEs, {variant} point estimates; 95% basic parametric-bootstrap CIs",
                 "\\begin{tabular}{l" + "c" * len(colnames) + "}", "\\toprule",
                 " & " + " & ".join(colnames) + " \\\\", "\\midrule"]
        for name in names:
            sub = df[df.variable == name].set_index("column")
            lines.append(f"{APE_TEX.get(name, name)} & " +
                         " & ".join(f3(sub.loc[c, variant]) for c in colnames) + " \\\\")
            lines.append(" & " + " & ".join(ci_str(sub.loc[c, 'ci_lower'], sub.loc[c, 'ci_upper'])
                                            for c in colnames) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", ""]
        fname = "table3_ape.tex" if variant == "debiased" else "table3_ape_raw.tex"
        (out / fname).write_text("\n".join(lines))
    return df


def cluster_stats(y_list, X_list, FF_list, group, out: Path, meta: dict) -> pd.DataFrame:
    """Per-cluster Obs/Mean/SD (sample SD, ddof=1) and, for two clusters, Welch
    two-sample t-tests (unequal variances).  The Student (equal-variance)
    statistic of the submitted version is kept in the CSV as ``t_stat_student``."""
    K = group.shape[1]
    G = len(y_list)
    per = []
    for k in range(K):
        idx = [g for g in range(G) if group[g, k] == 1]
        X = np.vstack([X_list[g] for g in idx])
        per.append({
            "Risky Behavior": np.hstack([y_list[g] for g in idx]).astype(float),
            "Number of Friends": np.hstack([np.sum(FF_list[g], axis=1) for g in idx]),
            **{VAR_PLAIN[j]: X[:, j] for j in range(1, 8)},
            "School size": np.array([len(y_list[g]) for g in idx], dtype=float),
        })
    names = list(per[0].keys())
    rows = []
    for name in names:
        r = {"variable": name}
        for k in range(K):
            v = per[k][name]
            r.update({f"obs_{k + 1}": len(v), f"mean_{k + 1}": v.mean(),
                      f"sd_{k + 1}": v.std(ddof=1)})
        if K == 2:
            t = ttest_ind(per[0][name], per[1][name], alternative="two-sided", equal_var=False)
            t_s = ttest_ind(per[0][name], per[1][name], alternative="two-sided", equal_var=True)
            r.update(t_stat=float(t.statistic), p_value=float(t.pvalue),
                     stars=ec.stars(t.pvalue), t_stat_student=float(t_s.statistic),
                     p_value_student=float(t_s.pvalue))
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out / "table4_cluster_summary.csv", index=False)
    head = " & ".join(f"Obs. & Mean & SD" for _ in range(K))
    lines = [tex_header(meta),
             "% per-cluster summary statistics (sample SD); t: Welch two-sample t-statistic "
             "(*** 1%, ** 5%, * 10%); School size row: Obs. = schools",
             "\\begin{tabular}{l" + "rrr" * K + ("r" if K == 2 else "") + "}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{Cluster {k + 1}}}" for k in range(K)) +
             (" & " if K == 2 else "") + " \\\\",
             "Variable & " + head + (" & $t$" if K == 2 else "") + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        cells = []
        for k in range(K):
            cells += [str(int(r[f"obs_{k + 1}"])), f3(r[f"mean_{k + 1}"]), f3(r[f"sd_{k + 1}"])]
        if K == 2:
            cells.append(f"{f3(r['t_stat'])}{r['stars']}")
        lines.append(f"{APE_TEX.get(r['variable'], r['variable'])} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    (out / "table4_cluster_summary.tex").write_text("\n".join(lines))
    return df


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def fit_diag(fit: dict) -> dict:
    keys = ("n_schools", "n_obs", "n_iter", "status", "hit_cap", "final_gap",
            "n_logit_nonconverged", "n_newton_fallback", "n_separated_schools",
            "initial_fit_failed", "dropped_columns", "n_fits_peer_dropped",
            "last_logit_warnflag", "last_logit_iterations", "score_maxabs")
    return {k: fit[k] for k in keys if k in fit}


def boot_diag(res: dict) -> dict:
    K = res["beta"].shape[1]
    out = {"B": res["B"], "seed": res["seed"], "seconds": res["seconds"],
           "n_failed": int(res["failed"].sum()), "fail_messages": res["fail_messages"][:20],
           "clusters": []}
    ok = ~res["failed"]
    for k in range(K):
        it = res["n_iter"][ok, k]
        out["clusters"].append({
            "cluster": k + 1,
            "npl_iter_mean": float(it.mean()) if it.size else None,
            "npl_iter_median": float(np.median(it)) if it.size else None,
            "npl_iter_max": int(it.max()) if it.size else None,
            "npl_hit_cap": int(res["hit_cap"][ok, k].sum()),
            "npl_final_gap_max": float(np.nanmax(res["final_gap"][ok, k])) if it.size else None,
            "logit_fits_nonconverged": int(res["n_logit_nonconverged"][ok, k].sum()),
            "reps_with_nonconverged_logit": int((res["n_logit_nonconverged"][ok, k] > 0).sum()),
            "eq_nonconverged_reps": int(res["eq_nonconverged"][ok, k].sum()),
            "reps_with_separated_school": int((res["n_separated_schools"][ok, k] > 0).sum()),
            "separated_school_draws_total": int(res["n_separated_schools"][ok, k].sum()),
            "newton_fallbacks_total": int(res["n_newton_fallback"][ok, k].sum()),
            "reps_with_dropped_columns": int((res["n_dropped_columns"][ok, k] > 0).sum()),
            "reps_with_initial_fit_failure": int(res["initial_fit_failed"][ok, k].sum()),
            "ape_nan_reps": int(np.isnan(res["ape"][ok, k, :]).any(axis=1).sum()),
        })
    return out


def print_convergence_summary(meta: dict) -> None:
    c = meta["convergence"]
    fs = c["first_step_summary"]
    print("\n=== Convergence summary (NPL rule: max|dP| <= "
          f"{meta['settings']['npl_tol']}, cap {meta['settings']['npl_max_iter']}) ===")
    print(f"first step: {fs['n_loops']} schools, iterations mean {fs['iter_mean']:.1f} / "
          f"max {fs['iter_max']}, converged {fs.get('n_converged')}, hit cap {fs['n_hit_cap']}, "
          f"refit failed {fs.get('n_fit_failed')}, initial fit failed "
          f"{fs.get('n_initial_fit_failed')}, failed logit fits {fs.get('n_fit_fail_total', 0)}, "
          f"schools with dropped columns {fs.get('n_with_dropped_columns')}")
    for r in c.get("first_step_column_drops", []):
        print(f"  first step scid {r['scid']} (n={r['n_students']}, kept={r['kept']}): dropped "
              f"{r['dropped_columns']}, status {r['status']}, iter {r['n_iter']}")
    for r in c.get("first_step_failures", []):
        print(f"  first step scid {r['scid']} (n={r['n_students']}, kept={r['kept']}): status "
              f"{r['status']}, initial fit failed {r['initial_fit_failed']}, failed fits "
              f"{r['n_fit_fail']}, iter {r['n_iter']}")
    for K, fits in c["post_classification"].items():
        for d in fits:
            if d is None:
                continue
            print(f"post K={K} cluster {d['cluster']}: {d['n_schools']} schools, NPL iter "
                  f"{d['n_iter']}, hit cap {d['hit_cap']}, final gap {d['final_gap']:.2e}, "
                  f"non-converged logit fits {d['n_logit_nonconverged']}, "
                  f"max|score|/n {d['score_maxabs']:.1e}, dropped columns "
                  f"{d['dropped_columns']}, initial fit failed {d['initial_fit_failed']}")
    for name in ("bootstrap_homogeneous", "bootstrap_heterogeneous"):
        b = c[name]
        for d in b["clusters"]:
            print(f"{name} cluster {d['cluster']}: NPL iter mean {d['npl_iter_mean']:.1f} / "
                  f"max {d['npl_iter_max']}, hit cap {d['npl_hit_cap']}/{b['B']}, "
                  f"failed reps {b['n_failed']}, reps with non-converged logit "
                  f"{d['reps_with_nonconverged_logit']}, reps with an all-0/all-1 school "
                  f"{d['reps_with_separated_school']}, reps with dropped columns "
                  f"{d['reps_with_dropped_columns']}, eq non-converged "
                  f"{d['eq_nonconverged_reps']}")
    for name, v in c["ape_equilibrium_check"].items():
        print(f"APE check {name}: max|P_own - P_eq(theta_hat)| = {v['max_abs_Pown_minus_Peq']:.2e}")


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data", required=True, help="Add Health extract (read in place)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--B", type=int, default=1000, help="bootstrap replications")
    ap.add_argument("--K_max", type=int, default=4)
    ap.add_argument("--lam", type=float, default=0.1,
                    help="C-Lasso penalty lambda1 = lam * var(y) * n^(-1/3) (the paper's c_rho)")
    ap.add_argument("--n_rule", default=ec.N_RULE, choices=list(ec.N_RULES),
                    help="n in both tuning rules: mean = N/G (paper), max = largest school "
                         "(pre-revision code)")
    ap.add_argument("--classo_metric", default=ec.CLASSO_METRIC, choices=list(ec.CLASSO_METRICS),
                    help="within_diag = the paper's scaled C-Lasso; euclid = pre-revision code")
    ap.add_argument("--ic_const", type=float, default=ec.IC_CONST,
                    help="constant c of the IC penalty (1/n) max{c log log n, kappa/p}")
    ap.add_argument("--kappa", type=float, default=ec.KAPPA_G, help="kappa_G of eq. (10)")
    ap.add_argument("--ape_weight", default=ec.APE_WEIGHT, choices=list(ec.APE_WEIGHTS),
                    help="school = average of school means (the paper's eq. (cluster-APE)); "
                         "student = average over students (earlier code)")
    ap.add_argument("--R", type=int, default=100, help="C-Lasso outer iterations")
    ap.add_argument("--classo_tol", type=float, default=1e-3, help="C-Lasso stopping tolerance")
    ap.add_argument("--K_report", type=int, default=None,
                    help="clusters used for the heterogeneous tables (default: IC-selected K)")
    ap.add_argument("--seed_ccp", type=int, default=0)
    ap.add_argument("--seed_boot", type=int, default=2024)
    ap.add_argument("--min_group_size", type=int, default=10)
    ap.add_argument("--peer_lo", type=float, default=0.001)
    ap.add_argument("--peer_hi", type=float, default=0.999)
    ap.add_argument("--npl_tol", type=float, default=ec.NPL_TOL)
    ap.add_argument("--npl_max_iter", type=int, default=ec.NPL_MAX_ITER)
    ap.add_argument("--logit_method", default=ec.LOGIT_METHOD, choices=["newton", "bfgs"],
                    help="optimizer of the post-classification NPL refits (bfgs = pre-revision code)")
    ap.add_argument("--keep_separated", action="store_true",
                    help="do not drop schools with all-0/all-1 outcomes from NPL refits "
                         "(pre-revision behaviour; their fixed effects have no finite MLE)")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--cache_dir", default=None, help="default: <out>/cache")
    ap.add_argument("--no_cache", action="store_true")
    ap.add_argument("--progress_every", type=int, default=25)
    ap.add_argument("--git_commit", default=None, help="commit hash to record (if no git)")
    return ap.parse_args(argv)


def run(args) -> dict:
    t_all = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data_path = Path(args.data)
    cache = StageCache(Path(args.cache_dir) if args.cache_dir else out / "cache",
                       enabled=not args.no_cache)
    timings: dict = {}
    notes: list[str] = []
    ec.reset_npl_log()

    settings = {k: getattr(args, k) for k in (
        "B", "K_max", "lam", "n_rule", "classo_metric", "ic_const", "kappa", "R", "classo_tol",
        "K_report", "seed_ccp", "seed_boot", "min_group_size", "peer_lo", "peer_hi", "npl_tol",
        "npl_max_iter", "logit_method", "keep_separated", "alpha", "ape_weight")}
    ec.APE_WEIGHT = args.ape_weight
    code_sha = {p.name: sha256_file(p) for p in CODE_FILES}
    data_sha = sha256_file(data_path)
    base_payload = {"code": code_sha, "data_sha256": data_sha,
                    **{k: settings[k] for k in ("seed_ccp", "min_group_size", "peer_lo",
                                                "peer_hi", "npl_tol", "npl_max_iter",
                                                "logit_method", "keep_separated")}}
    npl = dict(tol=args.npl_tol, max_iter=args.npl_max_iter)
    fit_kw = dict(logit_method=args.logit_method, drop_separated=not args.keep_separated, **npl)

    # 1. Data + first step --------------------------------------------------
    t = time.time()
    data = ec.load_empirical_data(data_path, min_group_size=args.min_group_size,
                                  seed=args.seed_ccp, peer_bounds=(args.peer_lo, args.peer_hi),
                                  **npl)
    timings["data_and_first_step"] = time.time() - t
    y_list, X_list, FF_list = data["y_list"], data["X_list"], data["FF_list"]
    G = len(y_list)
    N = int(sum(len(y) for y in y_list))
    p = X_list[0].shape[1]
    tun = ec.tuning_parameters(y_list, args.lam, n_rule=args.n_rule, ic_const=args.ic_const,
                               kappa=args.kappa, p=p)
    rho, lambda1 = tun["rho"], tun["lambda1"]
    M_cl = ec.classo_metric_matrix(X_list, args.classo_metric)
    tun["classo_metric_diag"] = None if M_cl is None else np.diag(M_cl).tolist()
    print(f"[data] {G} schools, {N} students (dropped: {len(data['dropped_min_size'])} schools "
          f"with < {args.min_group_size} students, {len(data['dropped_first_step'])} by the "
          f"first-step filter); n ({args.n_rule}) = {tun['n_used']:.3f} (T_max={tun['T_max']}), "
          f"C-Lasso lambda1={lambda1:.6g}, IC rho={rho:.6g} (kappa binds: {tun['kappa_binds']}), "
          f"metric {args.classo_metric} diag(M)={tun['classo_metric_diag']} "
          f"({timings['data_and_first_step']:.0f}s)", flush=True)

    # 2. Homogeneous model ---------------------------------------------------
    t = time.time()
    homo = ec.hat_IC_full(y_list, X_list, FF_list, np.ones((G, 1)), 1, rho, **fit_kw)
    timings["homogeneous_fit"] = time.time() - t
    print(f"[homogeneous] IC={homo['IC']:.6f} beta={np.round(homo['post_beta_est'][0], 4)} "
          f"NPL iter {homo['clusters'][0]['n_iter']} ({timings['homogeneous_fit']:.0f}s)",
          flush=True)

    # 3. C-Lasso K = 2..K_max -------------------------------------------------
    classo_payload = {**base_payload, "lam": args.lam, "R": args.R,
                      "classo_tol": args.classo_tol, "K_max": args.K_max,
                      "n_rule": args.n_rule, "classo_metric": args.classo_metric}
    t = time.time()
    classo = cache.load("classo", classo_payload)
    if classo is None:
        group_obs, _ = ec.build_membership_matrices([len(y) for y in y_list])
        classo = {}
        for K in range(2, args.K_max + 1):
            tk = time.time()
            n_log0 = len(ec.PNL_LOG)
            cl = ec.classo_classify(np.zeros((G, p, K)), y_list, X_list, group_obs, K,
                                    lambda1, args.R, args.classo_tol, metric=args.classo_metric)
            classo[K] = {"b": cl["b"], "a": cl["a"], "group": cl["group"],
                         "seconds": time.time() - tk, "pnl_log": list(ec.PNL_LOG[n_log0:])}
            print(f"[C-Lasso] K={K}: sizes {cl['group'].sum(0).astype(int).tolist()} "
                  f"({classo[K]['seconds']:.0f}s)", flush=True)
        cache.save("classo", classo_payload, classo)
    timings["classo"] = time.time() - t

    post = {1: homo}
    t = time.time()
    for K in range(2, args.K_max + 1):
        post[K] = ec.hat_IC_full(y_list, X_list, FF_list, classo[K]["group"], K, rho, **fit_kw)
    timings["post_classification_fits"] = time.time() - t
    IC = np.array([post[K]["IC"] for K in range(1, args.K_max + 1)])
    K_sel = int(np.argmin(IC) + 1)
    print(f"[IC] {np.round(IC, 6).tolist()} -> selected K = {K_sel}", flush=True)
    K_rep = args.K_report if args.K_report else K_sel
    if K_rep == 1:
        notes.append("IC selected K=1; heterogeneous tables use K=2")
        K_rep = 2
    if K_rep != 2:
        notes.append(f"heterogeneous tables use K={K_rep} (paper: K=2)")
    group = np.asarray(classo[K_rep]["group"]).astype(float)
    het = post[K_rep]
    n_sch = group.sum(0).astype(int)
    weights = n_sch / G
    for k in range(K_rep):
        print(f"[K={K_rep}] cluster {k + 1}: {n_sch[k]} schools, "
              f"{het['clusters'][k]['n_obs'] if het['clusters'][k] else 0} students, "
              f"beta={np.round(het['post_beta_est'][k], 4)}", flush=True)

    # 4. Point APEs ------------------------------------------------------------
    t = time.time()
    ape_names = list(ec.APE_NAMES)
    eq_check = {}
    st_h = ec.build_ape_cluster(X_list, FF_list, np.arange(G))
    h0 = homo["clusters"][0]
    a, dg = ec.cluster_APE(st_h, h0["beta"], h0["school_fe"], h0["prob_npl"], check_observed=True)
    ape_pool = np.array([a[n] for n in ape_names])
    eq_check["homogeneous"] = dg
    ape_c = np.full((K_rep, len(ape_names)), np.nan)
    for k in range(K_rep):
        ck = het["clusters"][k]
        if ck is None:
            continue
        st = ec.build_ape_cluster(X_list, FF_list, ck["school_index"])
        a, dg = ec.cluster_APE(st, ck["beta"], ck["school_fe"], ck["prob_npl"], check_observed=True)
        ape_c[k] = [a[n] for n in ape_names]
        eq_check[f"K{K_rep}_cluster{k + 1}"] = dg
    ape_w = np.nansum(weights[:, None] * ape_c, axis=0)
    timings["point_ape"] = time.time() - t

    # 5. Bootstraps --------------------------------------------------------------
    boot_kw = dict(B=args.B, seed=args.seed_boot, progress=args.progress_every, **fit_kw)
    homo_payload = {**base_payload, "B": args.B, "seed_boot": args.seed_boot,
                    "ape_weight": args.ape_weight,
                    "stage": "bootstrap_homogeneous"}
    t = time.time()
    boot_h = cache.load("boot_homo", homo_payload)
    if boot_h is None:
        boot_h = ec.cluster_parametric_bootstrap(homo["prob_list"], y_list, X_list, FF_list,
                                                 np.ones((G, 1)), desc="Bootstrap homogeneous",
                                                 **boot_kw)
        cache.save("boot_homo", homo_payload, boot_h)
    timings["bootstrap_homogeneous"] = time.time() - t

    het_payload = {**classo_payload, "B": args.B, "seed_boot": args.seed_boot,
                   "ape_weight": args.ape_weight,
                   "K_report": K_rep, "group": hashlib.sha256(group.tobytes()).hexdigest(),
                   "stage": "bootstrap_heterogeneous"}
    t = time.time()
    boot_c = cache.load("boot_hetero", het_payload)
    if boot_c is None:
        boot_c = ec.cluster_parametric_bootstrap(het["prob_list"], y_list, X_list, FF_list,
                                                 group, desc=f"Bootstrap K={K_rep}", **boot_kw)
        cache.save("boot_hetero", het_payload, boot_c)
    timings["bootstrap_heterogeneous"] = time.time() - t

    # 6. Inference ---------------------------------------------------------------
    inf_beta_h = ec.bootstrap_inference(homo["post_beta_est"][0], boot_h["beta"][:, 0, :], args.alpha)
    inf_beta_c = ec.bootstrap_inference(het["post_beta_est"], boot_c["beta"], args.alpha)
    inf_ape_pool = ec.bootstrap_inference(ape_pool, boot_h["ape"][:, 0, :], args.alpha)
    inf_ape_c = ec.bootstrap_inference(ape_c, boot_c["ape"], args.alpha)
    inf_ape_w = ec.bootstrap_inference(ape_w, boot_c["ape_weighted"], args.alpha)

    # 7. Outputs -----------------------------------------------------------------
    meta = {
        "created": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "command": " ".join(sys.argv),
        "git": git_info(args.git_commit),
        "code_sha256": code_sha,
        "data": {"path": str(data_path.resolve()), "sha256": data_sha,
                 "bytes": data_path.stat().st_size},
        "settings": {**settings, "K_report_used": K_rep},
        "derived": {"G": G, "N": N, "p": p, **tun},
        "packages": package_versions(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    t = time.time()
    t1 = table1(y_list, X_list, FF_list)
    write_table1(t1, G, out, meta)
    sizes = {"schools": {"Homogeneous": G, **{f"Cluster {k + 1}": int(n_sch[k]) for k in range(K_rep)}},
             "students": {"Homogeneous": N, **{f"Cluster {k + 1}":
                                               int(het["clusters"][k]["n_obs"]) if het["clusters"][k] else 0
                                               for k in range(K_rep)}}}
    t2 = write_table2(inf_beta_h, inf_beta_c, sizes, K_rep, out, meta)
    t3 = write_ape_table(ape_names, inf_ape_pool, inf_ape_w, inf_ape_c, K_rep, out, meta)
    t4 = cluster_stats(y_list, X_list, FF_list, group, out, meta)

    ic_rows = []
    for K in range(1, args.K_max + 1):
        grp = np.ones((G, 1)) if K == 1 else classo[K]["group"]
        ic_rows.append({"K": K, "IC": post[K]["IC"], "log_likelihood_per_obs": post[K]["log_likelihood"],
                        "penalty": rho * p * (K - 1), "selected": K == K_sel,
                        "fit_gain_vs_K1_nbar_units": tun["n_bar"] * 2 * (post[1]["log_likelihood"]
                                                                       - post[K]["log_likelihood"]),
                        "penalty_vs_K1_nbar_units": tun["n_bar"] * rho * p * (K - 1),
                        "schools_per_cluster": " / ".join(str(int(v)) for v in np.asarray(grp).sum(0)),
                        "students_per_cluster": " / ".join(
                            str(c["n_obs"]) if c else "0" for c in post[K]["clusters"])})
    ic_df = pd.DataFrame(ic_rows)
    ic_df.to_csv(out / "ic_values.csv", index=False)
    lines = [tex_header(meta), "\\begin{tabular}{rrrl}", "\\toprule",
             "$K$ & IC & $2\\hat\\ell/N$ & Schools per cluster \\\\", "\\midrule"]
    for r in ic_rows:
        lines.append(f"{r['K']} & {r['IC']:.6f}{'$^*$' if r['selected'] else ''} & "
                     f"{2 * r['log_likelihood_per_obs']:.6f} & {r['schools_per_cluster']} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    (out / "ic_values.tex").write_text("\n".join(lines))

    cs = pd.DataFrame([{"K": K_rep, "cluster": k + 1, "schools": int(n_sch[k]),
                        "students": sizes["students"][f"Cluster {k + 1}"], "weight": weights[k]}
                       for k in range(K_rep)])
    cs.to_csv(out / "cluster_sizes.csv", index=False)
    assign = pd.DataFrame({"scid": data["school_ids"],
                           "n_students": [len(y) for y in y_list]})
    for K in range(2, args.K_max + 1):
        assign[f"cluster_K{K}"] = np.argmax(np.asarray(classo[K]["group"]), axis=1) + 1
    assign.to_csv(out / "cluster_assignment.csv", index=False)

    np.savez_compressed(
        out / "bootstrap_draws.npz",
        beta_homogeneous=boot_h["beta"], beta_clusters=boot_c["beta"],
        ape_homogeneous=boot_h["ape"], ape_clusters=boot_c["ape"],
        ape_weighted=boot_c["ape_weighted"], ape_names=np.array(ape_names),
        failed_homogeneous=boot_h["failed"], failed_clusters=boot_c["failed"],
        npl_iter_homogeneous=boot_h["n_iter"], npl_iter_clusters=boot_c["n_iter"],
        point_beta_homogeneous=homo["post_beta_est"], point_beta_clusters=het["post_beta_est"],
        point_ape_pooled=ape_pool, point_ape_clusters=ape_c, point_ape_weighted=ape_w,
        school_fe_homogeneous=boot_h["school_fe"][0],
        **{f"school_fe_cluster{k + 1}": boot_c["school_fe"][k] for k in range(K_rep)},
        point_school_fe_homogeneous=h0["school_fe"],
        **{f"point_school_fe_cluster{k + 1}": het["clusters"][k]["school_fe"]
           for k in range(K_rep) if het["clusters"][k]},
    )
    timings["tables"] = time.time() - t
    timings["total"] = time.time() - t_all

    post_diag = {}
    for K in range(1, args.K_max + 1):
        post_diag[K] = [None if c is None else {"cluster": k + 1, **fit_diag(c)}
                        for k, c in enumerate(post[K]["clusters"])]
    meta.update({
        "K_selected": K_sel,
        "IC": IC,
        "cluster_sizes_schools": {K: np.asarray(classo[K]["group"]).sum(0).astype(int)
                                  for K in range(2, args.K_max + 1)},
        "classo_seconds": {K: classo[K]["seconds"] for K in range(2, args.K_max + 1)},
        "classo_iterations": {K: classo[K].get("pnl_log") for K in range(2, args.K_max + 1)},
        "sample_filters": {
            "n_rows_raw": data["n_rows_raw"],
            "n_rows_dropped_female_missing (female == 8)": data["n_rows_female_missing"],
            "n_rows_scid_missing": data["n_rows_scid_missing"],
            "min_size": {"threshold": args.min_group_size,
                         "n_schools_dropped": len(data["dropped_min_size"]),
                         "n_students_dropped": int(sum(d["n_students"] for d in data["dropped_min_size"])),
                         "schools": data["dropped_min_size"]},
            "first_step_peer_term": {"rule": f"mean peer term <= {args.peer_lo} or >= {args.peer_hi}",
                                     "n_schools_dropped": len(data["dropped_first_step"]),
                                     "n_students_dropped": int(sum(d["n_students"] for d in
                                                                   data["dropped_first_step"])),
                                     "schools": data["dropped_first_step"]},
            "retained": {"schools": G, "students": N},
        },
        "convergence": {
            "first_step_summary": ec.summarize_npl_records(data["firststep"]),
            "first_step_per_school": data["firststep"],
            "first_step_column_drops": [r for r in data["firststep"] if r["dropped_columns"]],
            "first_step_failures": [r for r in data["firststep"]
                                    if r["status"] != "converged" or r["initial_fit_failed"]],
            "post_classification": post_diag,
            "bootstrap_homogeneous": boot_diag(boot_h),
            "bootstrap_heterogeneous": boot_diag(boot_c),
            "ape_equilibrium_check": eq_check,
        },
        "cache": {"enabled": cache.enabled, "dir": str(cache.dir), "events": cache.events},
        "runtimes_seconds": timings,
        "notes": notes,
        "outputs": sorted(p.name for p in out.iterdir() if p.is_file()),
    })
    meta["outputs"] = sorted(set(meta["outputs"]) | {"run_metadata.json"})
    (out / "run_metadata.json").write_text(json.dumps(jsonable(meta), indent=2))

    print_convergence_summary(jsonable(meta))
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print("\n=== Table 2 (raw / debiased, 95% CI) ===")
    for _, r in t2.iterrows():
        print(f"{r.variable:20s} {r.model:12s} raw {r.raw:8.4f}  deb {r.debiased:8.4f}  "
              f"[{r.ci_lower:8.4f}, {r.ci_upper:8.4f}]  n={r.n_valid}")
    print("\n=== APE table (debiased, 95% CI; raw in parentheses) ===")
    for _, r in t3.iterrows():
        print(f"{r.variable:20s} {r.column:12s} deb {r.debiased:8.4f} (raw {r.raw:8.4f})  "
              f"[{r.ci_lower:8.4f}, {r.ci_upper:8.4f}]  n={r.n_valid}")
    print(f"\nTotal runtime {timings['total']:.0f}s; outputs in {out}", flush=True)
    return {"meta": meta, "table1": t1, "table2": t2, "table3": t3, "table4": t4,
            "ic": ic_df, "cluster_sizes": cs}


def main(argv=None) -> dict:
    return run(parse_args(argv))


if __name__ == "__main__":
    main()
