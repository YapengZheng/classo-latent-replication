#!/usr/bin/env python3
"""
Summary tables for the revised simulations (*_rev.py runners).

Reads one or more design directories written by the rev runners
(<output_dir>/<name>/G=<G>/T=<T>/seed_*.parquet; a parent directory holding
several designs, or a glob, also works) and writes LaTeX + CSV tables:

  <tag>_beta.{tex,csv}    per design, (G, n), cluster and parameter: median bias,
                          SD, bias/SD, RMSE (original and debiased), 95% coverage
                          of the debiased CI and of the naive (original +/- z*sd)
                          CI.
  <tag>_ape.{tex,csv}     same for the total APE (partial APE in the CSV).
  <tag>_cmp.{tex,csv}     oracle runs with compare: true: estimators as rows (FE,
                          FE debiased, pooled NPL, pooled Mundlak NPL, pooled
                          logit with the FE peer term, RE, CRE(xbar), CRE(xbar,
                          pbar) by quadrature): bias, SD, RMSE of both slopes,
                          total-APE bias, mean sigma, failure rate (CSV: also
                          APE RMSE, Mundlak coefficients, runtime).
  <tag>_diag.{tex,csv}    replications, mean valid bootstrap draws, failed-draw
                          rate, BFGS fallbacks, NPL max-iteration hits, runtime,
                          dropped all-0/1 groups.
  <tag>_ksel.{tex,csv}    main runner only: % selecting K = 1..K_max and %
                          correct classification (as summary_statistic_v2.py).
  <tag>_ksel_icgrid.*     main runner, with --ic_const_grid: K selection
                          recomputed for other IC constants c (IC values are
                          stored, rho = c log(log n)/n enters additively).

Main-runner beta/APE statistics use the replications where the IC selected K0
(as summary_statistic_v2.py); --no_select_filter uses all. SD is the
population SD (ddof=0) as in summary_statistic_v2.py; bias/SD is median bias
divided by SD. Coverage is shown x100 with one decimal.

Usage:
  python3 summary_statistic_rev.py --dataset runs/s2b1_oracle_cmp_gx0_G100_T50 runs/s2b1_oracle_cmp_gx0p5_G100_T50 \
      --output reports_rev --tag s2b1
  python3 summary_statistic_rev.py --dataset "runs/s2b1_*" --output reports_rev --tag s2b1
  python3 summary_statistic_rev.py --dataset runs/s6_main_lam0p1_noboot_G100_T100 --output reports_rev \
      --tag s6 --ic_const_grid 0.125 0.25 0.5
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

P_DIM = 2
PARAM_TEX = {0: r"$\bar{\alpha}_{%d}$", 1: r"$\alpha_{%d}$"}
DESIGN_KEYS = [  # (column, LaTeX header) shown when they vary across the loaded designs
    ("gamma_x", r"$\gamma_x$"),
    ("mu_design", r"$\mu_g$"),
    ("maxNF", r"maxNF"),
    ("lam", r"$\lambda$"),
    ("ic_const", r"$c_\rho$"),
    ("true_beta_0_0", r"$\bar{\alpha}_1$"),
]
# Comparison estimators (oracle runner with compare: true): parquet key, table label.
CMP_METHODS = (
    ("pooled_nofe", "Pooled NPL"),
    ("pooled_mundlak", "Pooled NPL, Mundlak"),
    ("pooled_fp", "Pooled logit, FE peer"),
    ("re_gh", "RE (quadrature)"),
    ("cre_gh", "CRE $\\bar x$ (quadrature)"),
    ("cre_peer_gh", "CRE $\\bar x, \\bar p$ (quadrature)"),
)


# ----------------------------------------------------------------------------- loading
def find_files(paths: List[str]) -> List[Path]:
    files: List[Path] = []
    for p in paths:
        matches = glob.glob(p) or [p]
        for m in matches:
            mp = Path(m)
            if mp.is_file() and mp.suffix == ".parquet":
                files.append(mp)
            elif mp.is_dir():
                files.extend(sorted(mp.rglob("seed_*.parquet")))
            else:
                print(f"Warning: {m} not found")
    # ignore partially written files (*.parquet.tmp are not matched anyway)
    return sorted(set(files))


def load(paths: List[str]) -> pd.DataFrame:
    files = find_files(paths)
    if not files:
        raise SystemExit(f"No seed_*.parquet files under {paths}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if "design_name" not in df.columns:
        raise SystemExit("Input lacks design_name: not produced by a *_rev.py runner")
    # runner kind per row (column written by the runners; inferred for older files)
    if "runner" not in df.columns:
        df["runner"] = np.nan
    missing = df["runner"].isna()
    for name in df.loc[missing, "design_name"].unique():
        m = missing & (df["design_name"] == name)
        df.loc[m, "runner"] = runner_kind(df[m])
    key = ["runner", "design_name", "G", "T", "seed"]
    dup = df.duplicated(key).sum()
    if dup:
        print(f"Warning: dropping {dup} duplicate (runner, design, G, T, seed) rows")
        df = df.drop_duplicates(key)
    order = {n: i for i, n in enumerate(dict.fromkeys(df["design_name"]))}
    df["_order"] = df["design_name"].map(order)
    return df


def runner_kind(d: pd.DataFrame) -> str:
    if "IC" in d.columns and d["IC"].notna().any():
        return "oracle"
    if "IC_K1" in d.columns and d["IC_K1"].notna().any():
        return "main"
    return "pooled"


# ----------------------------------------------------------------------------- helpers
def col(d: pd.DataFrame, name: str) -> np.ndarray:
    return pd.to_numeric(d[name], errors="coerce").to_numpy(dtype=float) if name in d.columns \
        else np.full(len(d), np.nan)


def nanstat(f, x):
    x = x[np.isfinite(x)]
    return f(x) if x.size else np.nan


def med(x): return nanstat(np.median, x)
def sd0(x): return nanstat(lambda v: float(np.sqrt(np.mean((v - v.mean()) ** 2))), x)
def rmse(x): return nanstat(lambda v: float(np.sqrt(np.mean(v ** 2))), x)
def mean(x): return nanstat(np.mean, x)


def ratio(a, b):
    return a / b if (np.isfinite(a) and np.isfinite(b) and b != 0) else np.nan


def K_of(d: pd.DataFrame) -> int:
    return int(pd.to_numeric(d["K0"] if "K0" in d.columns else d["K"]).max())


def ic_cols(d: pd.DataFrame) -> List[str]:
    cols = [c for c in d.columns if c.startswith("IC_K") and c[4:].isdigit()]
    return sorted(cols, key=lambda c: int(c[4:]))


def selected_K(d: pd.DataFrame, ic_const_new: Optional[float] = None) -> np.ndarray:
    cols = ic_cols(d)
    IC = d[cols].to_numpy(dtype=float)
    if ic_const_new is not None:
        n = np.maximum(d["T"].to_numpy(dtype=float), 3.0)
        L = np.log(np.log(n)) / n
        c_old = col(d, "ic_const")
        c_old = np.where(np.isfinite(c_old), c_old, 0.25)
        Kvec = np.array([int(c[4:]) for c in cols], dtype=float)
        IC = IC + ((ic_const_new - c_old) * L * P_DIM)[:, None] * (Kvec[None, :] - 1)
    return np.argmin(IC, axis=1) + 1


def design_label_cols(df: pd.DataFrame) -> List[tuple]:
    out = []
    per_design = df.groupby("design_name").first()
    for c, tex in DESIGN_KEYS:
        if c in per_design.columns and per_design[c].nunique(dropna=False) > 1:
            out.append((c, tex))
    # designs that differ only in keys not listed above (nor in G, n): label rows by name
    keys = [c for c, _ in out] + ["G", "T"]
    n_distinct = len(per_design[keys].drop_duplicates())
    if len(per_design) > n_distinct:
        out.insert(0, ("design_name", "Design"))
    return out


def groups(df: pd.DataFrame):
    for (_, name, G, T), d in df.groupby(["_order", "design_name", "G", "T"], sort=True):
        yield name, int(G), int(T), d


def fmt(x, nd=3):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    return "--" if not np.isfinite(x) else f"{x:.{nd}f}"


def fmt_pct(x):  # proportion -> x100, one decimal
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "--"
    return "--" if not np.isfinite(x) else f"{x * 100:.1f}"


def fmt_label(v):
    if isinstance(v, (float, np.floating)):
        return f"{v:g}"
    return str(v).replace("_", r"\_")


def latex_table(caption: str, label: str, header: List[str], colspec: str, panels: Dict[str, List[List[str]]],
                notes: str = "") -> str:
    ncol = len(header)
    lines = [r"\begin{table}[!ht]", r"\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             r"\vspace{0.5em}", r"\begin{threeparttable}", r"\small", r"\setlength{\tabcolsep}{4pt}",
             f"\\begin{{tabular}}{{{colspec}}}", r"\hline\hline", " & ".join(header) + r" \\", r"\hline\hline"]
    for title, rows in panels.items():
        if title:
            lines += [f"\\multicolumn{{{ncol}}}{{c}}{{\\textbf{{{title}}}}} \\\\", r"\hline"]
        lines += [" & ".join(r) + r" \\" for r in rows]
        lines.append(r"\hline")
    lines += [r"\hline", r"\end{tabular}"]
    if notes:
        lines += [r"\begin{tablenotes}", r"\small", f"\\item {notes}", r"\end{tablenotes}"]
    lines += [r"\end{threeparttable}", r"\end{table}", ""]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- statistics
def filter_selected(d: pd.DataFrame, kind: str, use_filter: bool) -> pd.DataFrame:
    if kind != "main" or not use_filter:
        return d
    return d[selected_K(d) == K_of(d)]


def beta_stats(df: pd.DataFrame, kind: str, use_filter: bool) -> pd.DataFrame:
    rows = []
    for name, G, T, d_all in groups(df):
        d = filter_selected(d_all, kind, use_filter)
        K = K_of(d_all)
        for k in range(K):
            for j in range(P_DIM):
                key = f"beta_{k}_{j}"
                b = col(d, f"bias_{key}")
                bd = col(d, f"bias_debiased_{key}")
                r = {"design_name": name, "G": G, "T": T, "cluster": k + 1, "param": j,
                     "n_reps_total": len(d_all), "n_reps_used": int(np.isfinite(b).sum()),
                     "median_bias": med(b), "mean_bias": mean(b), "sd": sd0(b), "rmse": rmse(b)}
                r["bias_sd"] = ratio(r["median_bias"], r["sd"])
                r.update({"deb_median_bias": med(bd), "deb_sd": sd0(bd), "deb_rmse": rmse(bd)})
                r["deb_bias_sd"] = ratio(r["deb_median_bias"], r["deb_sd"])
                r["cr_debiased"] = mean(col(d, f"coverage_{key}"))
                r["cr_naive"] = mean(col(d, f"naive_coverage_{key}"))
                r["boot_sd_mean"] = mean(col(d, f"boot_sd_{key}"))
                r["boot_sd_over_sd"] = ratio(r["boot_sd_mean"], r["sd"])
                r["ci_len_debiased"] = mean(col(d, f"ci_upper_{key}") - col(d, f"ci_lower_{key}"))
                r["ci_len_naive"] = mean(col(d, f"naive_ci_upper_{key}") - col(d, f"naive_ci_lower_{key}"))
                for c, _ in DESIGN_KEYS:
                    if c in d_all.columns:
                        r[c] = d_all[c].iloc[0]
                rows.append(r)
    return pd.DataFrame(rows)


def ape_stats(df: pd.DataFrame, kind: str, use_filter: bool) -> pd.DataFrame:
    rows = []
    for name, G, T, d_all in groups(df):
        d = filter_selected(d_all, kind, use_filter)
        K = K_of(d_all)
        for k in range(K):
            for dd in range(P_DIM):
                r = {"design_name": name, "G": G, "T": T, "cluster": k + 1, "param": dd}
                for atype in ("total", "partial"):
                    if kind == "pooled":
                        b = col(d, f"ape_{atype}_pooled_bias_beta_{k}_{dd}")
                        bd = cov = np.full(len(d), np.nan)
                    else:
                        b = col(d, f"ape_{atype}_bias_beta_{k}_{dd}")
                        bd = col(d, f"ape_{atype}_debiased_beta_{k}_{dd}") - col(d, f"ape_{atype}_true_beta_{k}_{dd}")
                        cov = col(d, f"ape_{atype}_coverage_beta_{k}_{dd}")
                    r[f"{atype}_true_mean"] = mean(col(d, f"ape_{atype}_true_beta_{k}_{dd}"))
                    r[f"{atype}_median_bias"] = med(b)
                    r[f"{atype}_rmse"] = rmse(b)
                    r[f"{atype}_deb_median_bias"] = med(bd)
                    r[f"{atype}_deb_rmse"] = rmse(bd)
                    r[f"{atype}_cr"] = mean(cov)
                rows.append(r)
    return pd.DataFrame(rows)


def diag_stats(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    rows = []
    for name, G, T, d in groups(df):
        B = mean(col(d, "bootstrap_B"))
        drop = col(d, "n_groups_dropped")
        r = {"design_name": name, "G": G, "T": T, "n_reps": len(d), "bootstrap_B": B,
             "time_sec_mean": mean(col(d, "time_sec")),
             "groups_dropped_mean": mean(drop),
             "reps_with_dropped_rate": mean(np.where(np.isfinite(drop), (drop > 0).astype(float), np.nan))}
        if kind != "pooled":
            valid = col(d, "n_boot_valid")
            r["bootstrap_ran_pct"] = mean(col(d, "bootstrap_ran"))
            r["n_boot_valid_mean"] = mean(valid)
            r["boot_failed_rate"] = mean(col(d, "n_boot_failed") / B) if (np.isfinite(B) and B > 0) else np.nan
            r["n_bfgs_fallback_mean"] = mean(col(d, "n_bfgs_fallback"))
            r["n_npl_maxiter_mean"] = mean(col(d, "n_npl_maxiter"))
            r["no_ci_rate"] = mean(np.where(np.isfinite(valid), (valid < 5).astype(float), np.nan))
        else:
            r["npl_converged_rate"] = mean(col(d, "npl_converged"))
            r["npl_iter_mean"] = mean(col(d, "npl_iter"))
        rows.append(r)
    return pd.DataFrame(rows)


def has_comparison(df: pd.DataFrame) -> bool:
    return any(c.startswith("cmp_") and c.endswith("_bias_beta_0_0") for c in df.columns)


def cmp_stats(df: pd.DataFrame, kind: str, use_filter: bool) -> pd.DataFrame:
    """FE (original, debiased) and every comparison estimator, one row per
    (design, G, n, cluster, estimator): bias / SD / RMSE of both slopes, total
    APE bias / RMSE, sigma and Mundlak coefficients, failure / runtime."""
    rows = []
    estimators = [("fe", "FE (oracle)"), ("fe_deb", "FE, debiased")] + list(CMP_METHODS)
    for name, G, T, d_all in groups(df):
        d = filter_selected(d_all, kind, use_filter)
        K = K_of(d_all)
        for k in range(K):
            for est, label in estimators:
                if est == "fe":
                    b = {j: col(d, f"bias_beta_{k}_{j}") for j in range(P_DIM)}
                    a = {j: col(d, f"ape_total_bias_beta_{k}_{j}") for j in range(P_DIM)}
                elif est == "fe_deb":
                    b = {j: col(d, f"bias_debiased_beta_{k}_{j}") for j in range(P_DIM)}
                    a = {j: col(d, f"ape_total_debiased_beta_{k}_{j}") - col(d, f"ape_total_true_beta_{k}_{j}")
                         for j in range(P_DIM)}
                else:
                    if f"cmp_{est}_bias_beta_{k}_0" not in d.columns:
                        continue
                    b = {j: col(d, f"cmp_{est}_bias_beta_{k}_{j}") for j in range(P_DIM)}
                    a = {j: col(d, f"cmp_{est}_ape_total_bias_beta_{k}_{j}") for j in range(P_DIM)}
                r = {"design_name": name, "G": G, "T": T, "cluster": k + 1, "estimator": est, "label": label,
                     "n_reps": int(np.isfinite(b[0]).sum())}
                for j in range(P_DIM):
                    r[f"median_bias_{j}"] = med(b[j])
                    r[f"mean_bias_{j}"] = mean(b[j])
                    r[f"sd_{j}"] = sd0(b[j])
                    r[f"rmse_{j}"] = rmse(b[j])
                    r[f"ape_median_bias_{j}"] = med(a[j])
                    r[f"ape_rmse_{j}"] = rmse(a[j])
                if est not in ("fe", "fe_deb"):
                    ok = col(d, f"cmp_{est}_ok_{k}")
                    r["fail_rate"] = mean(1.0 - ok)
                    r["nonconv_rate"] = mean(1.0 - col(d, f"cmp_{est}_converged_{k}"))
                    r["sigma_mean"] = mean(col(d, f"cmp_{est}_sigma_{k}"))
                    r["pi_x_mean"] = mean(col(d, f"cmp_{est}_pi_x_{k}"))
                    r["pi_p_mean"] = mean(col(d, f"cmp_{est}_pi_p_{k}"))
                    r["time_sec_mean"] = mean(col(d, f"cmp_{est}_time_sec"))  # per replication, all clusters
                for c, _ in DESIGN_KEYS:
                    if c in d_all.columns:
                        r[c] = d_all[c].iloc[0]
                rows.append(r)
    return pd.DataFrame(rows)


def ksel_stats(df: pd.DataFrame, ic_grid: Optional[List[float]] = None) -> pd.DataFrame:
    rows = []
    for name, G, T, d in groups(df):
        Kmax = len(ic_cols(d))
        consts = [None] + list(ic_grid or [])
        for c in consts:
            sel = selected_K(d, c)
            r = {"design_name": name, "G": G, "n": T, "n_reps": len(d),
                 "ic_const_used": float(mean(col(d, "ic_const"))) if c is None else float(c),
                 "recomputed": c is not None}
            for kk in range(1, Kmax + 1):
                r[f"K{kk}"] = float(np.mean(sel == kk))
            r["pct_correct_classification"] = mean(col(d, "PPER"))
            for cc, _ in DESIGN_KEYS:
                if cc in d.columns:
                    r[cc] = d[cc].iloc[0]
            rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- tables
def label_cells(r, label_cols) -> List[str]:
    return [fmt_label(r[c]) if c in r and pd.notna(r[c]) else "--" for c, _ in label_cols]


def write_beta(bs: pd.DataFrame, df: pd.DataFrame, kind: str, out: Path, tag: str, use_filter: bool):
    bs.to_csv(out / f"{tag}_beta.csv", index=False)
    label_cols = design_label_cols(df)
    has_boot = bs["cr_debiased"].notna().any() or bs["deb_median_bias"].notna().any()
    header = [t for _, t in label_cols] + ["$G$", "$n$", "Param", "Bias", "SD", "Bias/SD", "RMSE"]
    spec = "r" * len(label_cols) + "rrl|rrrr"
    if has_boot:
        header += ["Bias$_{\\rm deb}$", "RMSE$_{\\rm deb}$", "CR", "CR$_{\\rm naive}$"]
        spec += "|rrrr"
    panels: Dict[str, List[List[str]]] = {}
    for k in sorted(bs["cluster"].unique()):
        rows = []
        for _, r in bs[bs["cluster"] == k].iterrows():
            cells = label_cells(r, label_cols) + [str(r["G"]), str(r["T"]), PARAM_TEX[int(r["param"])] % k,
                                                  fmt(r["median_bias"]), fmt(r["sd"]), fmt(r["bias_sd"], 2), fmt(r["rmse"])]
            if has_boot:
                cells += [fmt(r["deb_median_bias"]), fmt(r["deb_rmse"]), fmt_pct(r["cr_debiased"]), fmt_pct(r["cr_naive"])]
            rows.append(cells)
        panels[f"Cluster {k}"] = rows
    est = {"main": "post-classification", "oracle": "oracle-grouping", "pooled": "pooled"}[kind]
    notes = (f"Bias: median bias; SD: standard deviation of the {est} estimator; Bias/SD: their ratio; "
             "RMSE: root mean squared error. ")
    if has_boot:
        notes += ("Bias$_{\\rm deb}$, RMSE$_{\\rm deb}$: bootstrap bias-corrected (debiased) estimator; CR: coverage (\\%) "
                  "of the 95\\% debiased bootstrap CI; CR$_{\\rm naive}$: coverage of the uncorrected CI "
                  "(estimate $\\pm 1.96 \\times$ bootstrap SD). ")
    if kind == "main" and use_filter:
        notes += "Replications where the IC selects $K_0$. "
    caption = {"main": "Post-classification simulation results", "oracle": "Simulation results with oracle grouping",
               "pooled": "Pooled-estimator simulation results"}[kind]
    tex = latex_table(f"{caption}: {tag.replace('_', ' ')}", f"tab:{tag}_beta", header, spec, panels, notes)
    (out / f"{tag}_beta.tex").write_text(tex)


def write_ape(aps: pd.DataFrame, df: pd.DataFrame, kind: str, out: Path, tag: str):
    aps.to_csv(out / f"{tag}_ape.csv", index=False)
    label_cols = design_label_cols(df)
    has_boot = aps["total_cr"].notna().any()
    header = [t for _, t in label_cols] + ["$G$", "$n$", "Param", "True", "Bias", "RMSE"]
    spec = "r" * len(label_cols) + "rrl|r|rr"
    if has_boot:
        header += ["Bias$_{\\rm deb}$", "RMSE$_{\\rm deb}$", "CR"]
        spec += "|rrr"
    panels = {}
    for k in sorted(aps["cluster"].unique()):
        rows = []
        for _, r in aps[aps["cluster"] == k].iterrows():
            lab = df[df["design_name"] == r["design_name"]].iloc[0]
            cells = [fmt_label(lab[c]) for c, _ in label_cols]
            cells += [str(r["G"]), str(r["T"]), PARAM_TEX[int(r["param"])] % k, fmt(r["total_true_mean"]),
                      fmt(r["total_median_bias"]), fmt(r["total_rmse"])]
            if has_boot:
                cells += [fmt(r["total_deb_median_bias"]), fmt(r["total_deb_rmse"]), fmt_pct(r["total_cr"])]
            rows.append(cells)
        panels[f"Cluster {k}"] = rows
    notes = ("Total average partial effects (APE) of the peer effect ($\\bar{\\alpha}$ row) and of $x$ "
             "($\\alpha$ row); True: mean true APE across replications. CR: coverage (\\%) of the 95\\% bootstrap CI.")
    tex = latex_table(f"Total APE: {tag.replace('_', ' ')}", f"tab:{tag}_ape", header, spec, panels, notes)
    (out / f"{tag}_ape.tex").write_text(tex)


def write_diag(ds: pd.DataFrame, df: pd.DataFrame, kind: str, out: Path, tag: str):
    ds.to_csv(out / f"{tag}_diag.csv", index=False)
    label_cols = design_label_cols(df)
    if kind == "pooled":
        header = [t for _, t in label_cols] + ["$G$", "$n$", "Reps", "NPL conv. (\\%)", "NPL iter.", "Time (s)"]
        keys = [("n_reps", "int"), ("npl_converged_rate", "pct"), ("npl_iter_mean", 1), ("time_sec_mean", 1)]
    else:
        header = [t for _, t in label_cols] + ["$G$", "$n$", "Reps", "$B$", "Valid draws", "Failed (\\%)",
                                               "BFGS fallb.", "NPL max-iter", "No CI (\\%)", "Time (s)"]
        keys = [("n_reps", "int"), ("bootstrap_B", "int"), ("n_boot_valid_mean", 1), ("boot_failed_rate", "pct"),
                ("n_bfgs_fallback_mean", 2), ("n_npl_maxiter_mean", 2), ("no_ci_rate", "pct"), ("time_sec_mean", 1)]
    header += ["Dropped groups", "Reps w/ drop (\\%)"]
    keys += [("groups_dropped_mean", 2), ("reps_with_dropped_rate", "pct")]
    rows = []
    for _, r in ds.iterrows():
        lab = df[df["design_name"] == r["design_name"]].iloc[0]
        cells = [fmt_label(lab[c]) for c, _ in label_cols] + [str(r["G"]), str(r["T"])]
        for key, f in keys:
            v = r.get(key, np.nan)
            if f == "int":
                cells.append("--" if not np.isfinite(float(v)) else str(int(v)))
            elif f == "pct":
                cells.append(fmt_pct(v))
            else:
                cells.append(fmt(v, f))
        rows.append(cells)
    spec = "r" * (len(label_cols) + 2) + "|" + "r" * (len(header) - len(label_cols) - 2)
    notes = ("Valid draws: mean number of bootstrap draws in which every cluster's NPL estimation succeeded; "
             "Failed: mean share of failed draws; BFGS fallb.\\ / NPL max-iter: mean count per replication "
             "(blank if the library does not report them); No CI: replications with fewer than 5 valid draws; "
             "Dropped groups: mean number of groups with $y$ all 0 or all 1, removed before estimation.")
    tex = latex_table(f"Computational diagnostics: {tag.replace('_', ' ')}", f"tab:{tag}_diag",
                      header, spec, {"": rows}, notes if kind != "pooled" else "")
    (out / f"{tag}_diag.tex").write_text(tex)


def write_cmp(cs: pd.DataFrame, df: pd.DataFrame, out: Path, tag: str):
    """Estimators as rows: FE (original, debiased) vs pooled and RE/CRE logits."""
    cs.to_csv(out / f"{tag}_cmp.csv", index=False)
    label_cols = design_label_cols(df)
    header = [t for _, t in label_cols] + ["$G$", "$n$", "Estimator"]
    for j in range(P_DIM):
        header += [f"Bias {PARAM_TEX[j] % 0}".replace("_{0}", ""), "SD", "RMSE"]
    header += ["APE bias $\\bar{\\alpha}$", "APE bias $\\alpha$", "$\\hat\\sigma$", "Fail (\\%)"]
    spec = "r" * len(label_cols) + "rrl|rrr|rrr|rr|rr"
    panels: Dict[str, List[List[str]]] = {}
    for k in sorted(cs["cluster"].unique()):
        rows = []
        for _, r in cs[cs["cluster"] == k].iterrows():
            lab = df[df["design_name"] == r["design_name"]].iloc[0]
            cells = [fmt_label(lab[c]) for c, _ in label_cols] + [str(r["G"]), str(r["T"]), r["label"]]
            for j in range(P_DIM):
                cells += [fmt(r[f"median_bias_{j}"]), fmt(r[f"sd_{j}"]), fmt(r[f"rmse_{j}"])]
            cells += [fmt(r["ape_median_bias_0"]), fmt(r["ape_median_bias_1"]),
                      fmt(r.get("sigma_mean", np.nan)), fmt_pct(r.get("fail_rate", np.nan))]
            rows.append(cells)
        panels[f"Cluster {k}"] = rows
    notes = ("Bias: median bias; SD: standard deviation; RMSE: root mean squared error of the peer-effect "
             "($\\bar{\\alpha}$) and covariate ($\\alpha$) slopes; APE bias: median bias of the total APE. "
             "All estimators use the true clusters. FE: post-classification NPL with group fixed effects "
             "(oracle grouping), debiased: bootstrap bias-corrected. Pooled NPL: common intercept instead of "
             "fixed effects; Mundlak: plus the group means of $x$ and of the peer term. Pooled logit, FE peer: "
             "common intercept, peer term fixed at its FE-NPL value. RE / CRE: random-effects logits with "
             "$\\mu_g \\sim N(0,\\sigma^2)$, resp. $\\mu_g = \\pi_x \\bar x_g (+ \\pi_p \\bar p_g) + v_g$, "
             "likelihood integrated by adaptive Gauss--Hermite quadrature (20 nodes), peer term fixed at its "
             "FE-NPL value; $\\hat\\sigma$: mean estimate. Fail: share of cluster fits that failed.")
    tex = latex_table(f"Fixed versus random effects: {tag.replace('_', ' ')}", f"tab:{tag}_cmp",
                      header, spec, panels, notes)
    (out / f"{tag}_cmp.tex").write_text(tex)


def write_ksel(ks: pd.DataFrame, df: pd.DataFrame, out: Path, tag: str, suffix: str = "ksel"):
    ks.to_csv(out / f"{tag}_{suffix}.csv", index=False)
    grid = suffix != "ksel"
    # in the grid table the IC constant is its own column, not a design label
    label_cols = [lc for lc in design_label_cols(df) if not (grid and lc[0] == "ic_const")]
    kcols = sorted([c for c in ks.columns if c.startswith("K") and c[1:].isdigit()], key=lambda c: int(c[1:]))
    header = [t for _, t in label_cols] + (["$c_\\rho$"] if grid else []) + ["$G$", "$n$"] + \
        [f"$K={c[1:]}$" for c in kcols] + ["\\% Correct Classification"]
    rows = []
    order = ["_ord", "ic_const_used", "n", "G"] if grid else ["_ord", "n", "G"]
    ks = ks.assign(_ord=ks["design_name"].map({n: i for i, n in enumerate(dict.fromkeys(df["design_name"]))}))
    for _, r in ks.sort_values(order, kind="stable").iterrows():
        K0 = int(df[df["design_name"] == r["design_name"]]["K0"].iloc[0])
        lab = df[df["design_name"] == r["design_name"]].iloc[0]
        vals = [fmt_pct(r[c]) for c in kcols]
        vals[K0 - 1] = f"\\textbf{{{vals[K0 - 1]}}}"
        rows.append([fmt_label(lab[c]) for c, _ in label_cols] + ([f"{r['ic_const_used']:g}"] if grid else []) +
                    [str(r["G"]), str(r["n"])] + vals + [fmt_pct(r["pct_correct_classification"])])
    nl = len(label_cols) + (1 if grid else 0)
    spec = "r" * (nl + 2) + "|" + "r" * len(kcols) + "|r"
    note = "Values are percentages of replications. \\% Correct Classification: mean share of groups assigned to their true cluster when $K=K_0$."
    if grid:
        note += " K selection recomputed from the stored IC values for each $c_\\rho$ in $\\rho = c_\\rho \\log(\\log n)/n$."
    tex = latex_table(f"Frequency of selecting $K=1,\\dots,{len(kcols)}$: {tag.replace('_', ' ')}",
                      f"tab:{tag}_{suffix}", header, spec, {"": rows}, note)
    (out / f"{tag}_{suffix}.tex").write_text(tex)


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description="Summary tables for the revised simulations")
    ap.add_argument("--dataset", nargs="+", required=True,
                    help="Design dir(s) <output_dir>/<name>, parent dirs or globs")
    ap.add_argument("--output", required=True, help="Output directory for .tex/.csv")
    ap.add_argument("--tag", default="", help="File-name prefix (default: the design name if only one)")
    ap.add_argument("--no_select_filter", action="store_true",
                    help="Main runner: use all replications, not only those where the IC selects K0")
    ap.add_argument("--ic_const_grid", nargs="*", type=float, default=None,
                    help="Main runner: also tabulate K selection for these IC constants")
    args = ap.parse_args()

    df = load(args.dataset)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    names = list(dict.fromkeys(df["design_name"]))
    base_tag = args.tag or (names[0] if len(names) == 1 else "summary")

    kinds = list(dict.fromkeys(df["runner"]))
    for kind in kinds:
        sub = df[df["runner"] == kind]
        tag = base_tag if len(kinds) == 1 else f"{base_tag}_{kind}"
        use_filter = not args.no_select_filter
        print(f"[{kind}] {sub['design_name'].nunique()} design(s), {len(sub)} replications -> {out}/{tag}_*")
        bs = beta_stats(sub, kind, use_filter)
        write_beta(bs, sub, kind, out, tag, use_filter)
        write_ape(ape_stats(sub, kind, use_filter), sub, kind, out, tag)
        write_diag(diag_stats(sub, kind), sub, kind, out, tag)
        if has_comparison(sub):
            write_cmp(cmp_stats(sub, kind, use_filter), sub, out, tag)
        if kind == "main":
            write_ksel(ksel_stats(sub), sub, out, tag)
            if args.ic_const_grid:
                write_ksel(ksel_stats(sub, args.ic_const_grid), sub, out, tag, suffix="ksel_icgrid")
        for name, G, T, d in groups(sub):
            msg = f"  {name} G={G} n={T}: {len(d)} reps"
            if kind == "main":
                msg += f", IC selects K0 in {int((selected_K(d) == K_of(d)).sum())}"
            print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
