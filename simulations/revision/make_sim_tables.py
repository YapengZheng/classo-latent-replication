#!/usr/bin/env python3
"""Paper-style LaTeX tables for the simulation section.

Reads the rev-runner outputs (<root>/{main,oracle,pooled}/<design>/G=/T=/seed_*.parquet)
and writes tables in the layouts of the submitted paper (Section 4), plus the new
further tables, into --out:

  tab_ksel.tex        Table: % selecting K and % correct classification (tab:MC_results)
  tab_oracle.tex      Table: oracle grouping, original vs debiased (tab:oracle_simulation_results)
  tab_postclass.tex   Table: post-classification with pooled (tab:simulation_results_k3_simple)
  tab_ape.tex         Table: APE of the covariate (tab:ape_total_results)
  tab_ipbias.tex      New: high G/n designs (S2 Block 4)                       (tab:ip_bias)
  tab_cmp.tex         New: FE vs pooled / RE / CRE (S2 Blocks 1 and 5)       (tab:fe_re)
  tab_app_b1.tex      Appendix: FE-X dependence (S2 Block 1)                   (tab:app_b1)
  tab_app_b23.tex     Appendix: peer-effect strength and sparsity (Blocks 2-3)  (tab:app_b23)
  tab_app_cmp.tex     Appendix: all comparison estimators, all compare designs (tab:app_cmp)
  tab_app_tuning.tex  Appendix: tuning sensitivity (S6)                        (tab:app_tuning)
  tab_app_diag.tex    Appendix: diagnostics                                    (tab:app_diag)
and a CSV for each. Every table starts with \\REVCOLOR (define it in the document;
the section wrapper sets it to red in the marked-up version).

Statistics follow the submitted paper: median bias, RMSE, coverage as a proportion;
post-classification and APE statistics use the replications where the IC selected
K0 = 2; the pooled estimator uses all replications. "Original" coverage is the naive
Wald interval estimate +/- z * bootstrap SD.

Usage: python3 revision/make_sim_tables.py --root <root> --out <dir>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import summary_statistic_rev as S  # noqa: E402

ORDER_KSEL = [(100, 50), (200, 50), (100, 100), (200, 100), (100, 200), (200, 200)]
ORDER_GN = [(100, 50), (100, 100), (100, 200), (200, 50), (200, 100), (200, 200)]
F = S.fmt


def f3(x):
    return F(x, 3)


def load_dirs(root: Path, runner: str, pattern: str) -> pd.DataFrame:
    dirs = sorted((root / runner).glob(pattern))
    if not dirs:
        return pd.DataFrame()
    return S.load([str(d) for d in dirs])


def by_gn(df: pd.DataFrame):
    return {(int(G), int(T)): d for (G, T), d in df.groupby(["G", "T"])}


def sel_k2(d: pd.DataFrame) -> pd.DataFrame:
    return d[S.selected_K(d) == S.K_of(d)]


def table(caption, label, colspec, header_lines, panels, note="", landscape=False, size=r"\small", cont=False,
          tabcolsep="4pt"):
    """cont=True: continuation of the previous float, printed under the same table number."""
    ncol = colspec.count("r") + colspec.count("c") + colspec.count("l")
    L = []
    if landscape:
        L.append(r"\begin{landscape}")
    L += [r"\begin{table}[!htbp]", r"\REVCOLOR", r"\centering"] + ([r"\addtocounter{table}{-1}"] if cont else [])
    L += [f"\\caption{{{caption}}}", f"\\label{{{label}}}",
          r"\vspace{0.5em}", r"\begin{threeparttable}", size, r"\setlength{\tabcolsep}{" + tabcolsep + "}",
          f"\\begin{{tabular}}{{{colspec}}}", r"\hline"]
    L += header_lines + [r"\hline"]
    for title, rows in panels:
        if title:
            L += [f"\\multicolumn{{{ncol}}}{{c}}{{\\textbf{{{title}}}}}  \\\\", r"\hline"]
        L += [" & ".join(r) + r" \\" for r in rows]
        L.append(r"\hline")
    L.append(r"\end{tabular}")
    if note:
        L += [r"\begin{tablenotes}", r"\item \footnotesize{" + note + "}", r"\end{tablenotes}"]
    L += [r"\end{threeparttable}", r"\end{table}"]
    if landscape:
        L.append(r"\end{landscape}")
    return "\n".join(L) + "\n"


def stat_block(d, key, orig=True, deb=True, cr_naive=True, cr_deb=True):
    """[orig bias, orig rmse, (orig CR), deb bias, deb rmse, deb CR] for parameter key."""
    out = []
    b = S.col(d, f"bias_{key}")
    if orig:
        out += [S.med(b), S.rmse(b)]
        if cr_naive:
            out.append(S.mean(S.col(d, f"naive_coverage_{key}")))
    if deb:
        bd = S.col(d, f"bias_debiased_{key}")
        out += [S.med(bd), S.rmse(bd)]
        if cr_deb:
            out.append(S.mean(S.col(d, f"coverage_{key}")))
    return out


# ----------------------------------------------------------------------------- tables
def t_ksel(main, out):
    rows, csv = [], []
    g = by_gn(main)
    for G, T in ORDER_KSEL:
        if (G, T) not in g:
            continue
        d = g[(G, T)]
        sel = S.selected_K(d)
        p = [100 * np.mean(sel == k) for k in range(1, 5)]
        corr = 100 * S.mean(S.col(d[sel == 2], "PPER"))
        cells = [str(G), str(T)] + [f"{x:.1f}" for x in p] + [f"{corr:.1f}"]
        cells[3] = r"\textbf{" + cells[3] + "}"
        rows.append(cells)
        csv.append({"G": G, "n": T, **{f"K{k}": p[k - 1] for k in range(1, 5)}, "pct_correct": corr, "reps": len(d)})
    tex = table(r"Percentage of selecting $K=1,\cdots,4$ clusters", "tab:MC_results", "rr|rrrr|c",
                [r"$G$ & $n$ & $K=1$ & $K=2$ & $K=3$ & $K=4$ & \% Correct Classification \\"], [("", rows)])
    (out / "tab_ksel.tex").write_text(tex)
    pd.DataFrame(csv).to_csv(out / "tab_ksel.csv", index=False)


def t_oracle_like(df, order, caption, label, out, name, design_cols=()):
    """Oracle-style table: per cluster, beta_bar and beta, original (bias, RMSE, CR) and debiased."""
    panels, csv = [], []
    for k in (0, 1):
        rows = []
        for key_vals, d in order(df):
            cells = list(key_vals)
            vals = []
            for j in (0, 1):
                vals += stat_block(d, f"beta_{k}_{j}")
            rows.append(cells + [f3(v) for v in vals])
            csv.append({"cluster": k + 1, **{f"key{i}": v for i, v in enumerate(key_vals)},
                        **{n: v for n, v in zip(
                            [f"{p}_{s}" for p in ("bbar", "b") for s in ("orig_bias", "orig_rmse", "orig_cr",
                                                                        "deb_bias", "deb_rmse", "deb_cr")], vals)},
                        "reps": len(d)})
        panels.append((f"Cluster {k + 1}", rows))
    nk = len(design_cols)
    lead = "r" * nk
    colspec = lead + "|rrr|rrr|rrr|rrr"
    h1 = " & " * (nk - 1) + r" & \multicolumn{6}{c|}{$\overline{\beta}_k$} & \multicolumn{6}{c}{$\beta_k$} \\"
    c0 = nk + 1
    h_cl = f"\\cline{{{c0}-{c0 + 11}}}"
    h2 = " & " * (nk - 1) + (r" & \multicolumn{3}{c|}{Original} & \multicolumn{3}{c|}{Debiased}"
                             r" & \multicolumn{3}{c|}{Original} & \multicolumn{3}{c}{Debiased} \\")
    h3 = " & ".join(design_cols) + " & " + " & ".join(["Bias", "RMSE", r"95\%CR"] * 4) + r" \\"
    note = (r"Median bias (Bias), root mean squared error (RMSE) and empirical coverage of the nominal 95\% "
            r"confidence interval (95\%CR). Original: the NPL estimator $\widehat\theta$ with the interval "
            r"$\widehat\theta\pm 1.96\,\widehat{\mathrm{se}}$, where $\widehat{\mathrm{se}}$ is the bootstrap "
            r"standard deviation. Debiased: $\widehat\theta^*$ with the bootstrap interval of Algorithm "
            r"\ref{alg:Bootstrap}. 1{,}000 replications, $B=500$.")
    tex = table(caption, label, colspec, [h1, h_cl, h2, h3], panels, note=note, size=r"\footnotesize",
                tabcolsep="2pt")
    (out / f"{name}.tex").write_text(tex)
    pd.DataFrame(csv).to_csv(out / f"{name}.csv", index=False)


def order_gn(df):
    g = by_gn(df)
    for G, T in ORDER_GN:
        if (G, T) in g:
            yield (str(G), str(T)), g[(G, T)]


def order_design(cols):
    def f(df):
        for (_, name), d in df.groupby(["_order", "design_name"], sort=True):
            vals = []
            for c in cols:
                v = d[c].iloc[0]
                vals.append(S.fmt_label(v) if c not in ("G", "T") else str(int(v)))
            yield tuple(vals), d
    return f


def t_postclass(main, pooled, out):
    gm, gp = by_gn(main), by_gn(pooled)
    panels, csv = [], []
    for k in (0, 1):
        rows = []
        for G, T in ORDER_GN:
            if (G, T) not in gm:
                continue
            d = sel_k2(gm[(G, T)])
            dp = gp.get((G, T), pd.DataFrame())
            vals = []
            for j in (0, 1):
                key = f"beta_{k}_{j}"
                bp = S.col(dp, f"bias_{key}") if len(dp) else np.array([np.nan])
                vals += [S.med(bp), S.rmse(bp)] + stat_block(d, key)
            rows.append([str(G), str(T)] + [f3(v) for v in vals])
            csv.append({"cluster": k + 1, "G": G, "n": T, "reps_K2": len(d), "reps_pooled": len(dp),
                        **{f"v{i}": v for i, v in enumerate(vals)}})
        panels.append((f"Cluster {k + 1}", rows))
    colspec = "rr|rr|rrr|rrr|rr|rrr|rrr"
    h1 = r" & & \multicolumn{8}{c|}{$\overline{\beta}_k$} & \multicolumn{8}{c}{$\beta_k$} \\"
    h_cl1 = r"\cline{3-10}\cline{11-18}"
    h2 = (r" & & \multicolumn{2}{c|}{Pooled} & \multicolumn{3}{c|}{Original} & \multicolumn{3}{c|}{Debiased}"
          r" & \multicolumn{2}{c|}{Pooled} & \multicolumn{3}{c|}{Original} & \multicolumn{3}{c}{Debiased} \\")
    h_cl2 = r"\cline{3-4}\cline{5-7}\cline{8-10}\cline{11-12}\cline{13-15}\cline{16-18}"
    h3 = r"$G$ & $n$ & " + " & ".join((["Bias", "RMSE"] + ["Bias", "RMSE", r"95\%CR"] * 2) * 2) + r" \\"
    note = (r"Replications in which the IC selects $K_0=2$; the pooled estimator uses all replications. "
            r"Original and Debiased as in Table \ref{tab:oracle_simulation_results}.")
    tex = table("Post-Classification Simulation Results", "tab:simulation_results_k3_simple", colspec,
                [h1, h_cl1, h2, h_cl2, h3], panels, note=note, landscape=True, size=r"\footnotesize")
    (out / "tab_postclass.tex").write_text(tex)
    pd.DataFrame(csv).to_csv(out / "tab_postclass.csv", index=False)


def t_ape(main, pooled, out):
    gm, gp = by_gn(main), by_gn(pooled)
    panels, csv = [], []
    for k in (0, 1, "w"):
        rows = []
        for G, T in ORDER_GN:
            if (G, T) not in gm:
                continue
            d = sel_k2(gm[(G, T)])
            dp = gp.get((G, T), pd.DataFrame())
            if k == "w":
                pb = S.col(dp, "ape_weighted_total_pooled_bias_beta_1")
                ob = S.col(d, "ape_weighted_total_bias_beta_1")
                db = S.col(d, "ape_weighted_total_debiased_beta_1") - S.col(d, "ape_weighted_total_true_beta_1")
                cr = S.col(d, "ape_weighted_total_coverage_beta_1")
            else:
                pb = S.col(dp, f"ape_total_pooled_bias_beta_{k}_1")
                ob = S.col(d, f"ape_total_bias_beta_{k}_1")
                db = S.col(d, f"ape_total_debiased_beta_{k}_1") - S.col(d, f"ape_total_true_beta_{k}_1")
                cr = S.col(d, f"ape_total_coverage_beta_{k}_1")
            vals = [S.med(pb), S.rmse(pb), S.med(ob), S.rmse(ob), S.med(db), S.rmse(db), S.mean(cr)]
            rows.append([str(G), str(T)] + [f3(v) for v in vals])
            csv.append({"panel": k, "G": G, "n": T, **{f"v{i}": v for i, v in enumerate(vals)}})
        panels.append(("Weighted Average" if k == "w" else f"Cluster {k + 1}", rows))
    h1 = r" & & \multicolumn{2}{c|}{Pooled} & \multicolumn{2}{c|}{Original} & \multicolumn{3}{c}{Debiased} \\"
    h_cl = r"\cline{3-4}\cline{5-6}\cline{7-9}"
    h2 = r"$G$ & $n$ & Bias & RMSE & Bias & RMSE & Bias & RMSE & 95\%CR \\"
    tex = table("Post-Classification Simulation Results for Average Partial Effects", "tab:ape_total_results",
                "rr|rr|rr|rrr", [h1, h_cl, h2], panels)
    (out / "tab_ape.tex").write_text(tex)
    pd.DataFrame(csv).to_csv(out / "tab_ape.csv", index=False)


CMP_MAIN = [("fe", "FE, original"), ("fe_deb", "FE, debiased"), ("pooled_nofe", "Pooled NPL"),
            ("pooled_mundlak", "Pooled NPL, Mundlak"), ("re_gh", "RE"), ("cre_gh", "CRE")]


def t_cmp(df, out, name, label, caption, methods, note, per_table=None):
    """Bias/RMSE of the comparison estimators. per_table: designs per float; longer tables are split
    into several floats ("continued"), each fitting on a page; the note goes under the last one."""
    cs = S.cmp_stats(df, "oracle", False)
    if cs.empty:
        return
    panels, csv = [], []
    for (_, dname), d in df.groupby(["_order", "design_name"], sort=True):
        r0 = d.iloc[0]
        title = (f"$(G,n)=({int(r0['G'])},{int(r0['T'])})$, $\\gamma_x={S.fmt_label(r0['gamma_x'])}$, "
                 f"$\\mu_g$: {r0['mu_design']}")
        rows = []
        for est, lab in methods:
            vals = []
            for k in (1, 2):
                rr = cs[(cs.design_name == dname) & (cs.cluster == k) & (cs.estimator == est)]
                if rr.empty:
                    vals += [np.nan] * 4
                    continue
                rr = rr.iloc[0]
                vals += [rr["median_bias_0"], rr["rmse_0"], rr["median_bias_1"], rr["rmse_1"]]
            rows.append([lab] + [f3(v) for v in vals])
            csv.append({"design": dname, "estimator": est, **{f"v{i}": v for i, v in enumerate(vals)}})
        panels.append((title, rows))
    h1 = r" & \multicolumn{4}{c|}{Cluster 1} & \multicolumn{4}{c}{Cluster 2} \\"
    h_cl = r"\cline{2-5}\cline{6-9}"
    h2 = (r" & \multicolumn{2}{c|}{$\overline{\beta}_1$} & \multicolumn{2}{c|}{$\beta_1$}"
          r" & \multicolumn{2}{c|}{$\overline{\beta}_2$} & \multicolumn{2}{c}{$\beta_2$} \\")
    h3 = r"Estimator & Bias & RMSE & Bias & RMSE & Bias & RMSE & Bias & RMSE \\"
    n = per_table or len(panels)
    chunks = [panels[i:i + n] for i in range(0, len(panels), n)]
    tex = "".join(
        table(caption if i == 0 else caption + " (continued)", label if i == 0 else f"{label}_{i + 1}",
              "l|rr|rr|rr|rr", [h1, h_cl, h2, h3], ch, note=note if i == len(chunks) - 1 else "",
              size=r"\footnotesize", cont=i > 0)
        for i, ch in enumerate(chunks))
    (out / f"{name}.tex").write_text(tex)
    pd.DataFrame(csv).to_csv(out / f"{name}.csv", index=False)


def t_tuning(s6, out):
    rows, csv = [], []
    for (_, name), d in s6.groupby(["_order", "design_name"], sort=True):
        lam = float(d["lam"].iloc[0])
        for c in (0.125, 0.25, 0.5):
            sel = S.selected_K(d, c)
            p = [100 * np.mean(sel == k) for k in range(1, 5)]
            corr = 100 * S.mean(S.col(d[sel == 2], "PPER"))
            rows.append([f"{lam:g}", f"{c:g}"] + [f"{x:.1f}" for x in p] + [f"{corr:.1f}"])
            csv.append({"lam": lam, "ic_const": c, **{f"K{k}": p[k - 1] for k in range(1, 5)}, "pct_correct": corr})
    note = (r"$(G,n)=(100,100)$, 1{,}000 replications, no bootstrap. C-Lasso penalty "
            r"$\rho=c_\lambda\,\widehat{\mathrm{Var}}(Y)\,n^{-1/3}$; IC penalty $\lambda=c_{\mathrm{IC}}\log(\log n)/n$. "
            r"The paper's choice is $c_\lambda=0.1$, $c_{\mathrm{IC}}=1/4$.")
    tex = table("Sensitivity of Cluster Selection to the Tuning Constants", "tab:app_tuning", "rr|rrrr|c",
                [r"$c_\lambda$ & $c_{\mathrm{IC}}$ & $K=1$ & $K=2$ & $K=3$ & $K=4$ & \% Correct Classification \\"],
                [("", rows)], note=note)
    (out / "tab_app_tuning.tex").write_text(tex)
    pd.DataFrame(csv).to_csv(out / "tab_app_tuning.csv", index=False)


def t_diag(frames, out):
    rows, csv = [], []
    for runner, df in frames:
        if df.empty:
            continue
        ds = S.diag_stats(df, runner)
        for _, r in ds.iterrows():
            rows.append([runner, S.fmt_label(r["design_name"]), str(int(r["G"])), str(int(r["T"])), str(int(r["n_reps"])),
                         F(r.get("time_sec_mean"), 1), F(r.get("boot_failed_rate", np.nan), 4),
                         F(r.get("n_npl_maxiter_mean", np.nan), 3), F(r.get("groups_dropped_mean"), 2),
                         F(100 * r.get("reps_with_dropped_rate", np.nan), 1)])
            csv.append({"runner": runner, **r.to_dict()})
    tex = table("Computational Diagnostics", "tab:app_diag", "ll|rr|r|rrrrr",
                [r"Runner & Design & $G$ & $n$ & Reps & Sec./rep. & Failed draws & NPL cap hits & Groups dropped"
                 r" & \% reps \\"],
                [("", rows)], size=r"\scriptsize", tabcolsep="2.5pt",
                note=r"Sec./rep.: mean computing time per replication on one CPU core, including the bootstrap where it is used. "
                     r"Failed draws: share of bootstrap draws dropped because estimation failed. NPL cap hits: mean "
                     r"number, per replication, of the NPL loops in the bootstrap draws that stopped at 100 iterations. "
                     r"Groups dropped: mean number of groups per replication whose outcomes are all 0 or all 1; "
                     r"\% reps: percentage of replications in which at least one group is dropped.")
    (out / "tab_app_diag.tex").write_text(tex)
    pd.DataFrame(csv).to_csv(out / "tab_app_diag.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="directory with main/, oracle/, pooled/")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root, out = Path(a.root).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    main_b = load_dirs(root, "main", "baseline_K2_*")
    pooled_b = load_dirs(root, "pooled", "baseline_K2_*")
    oracle_b = load_dirs(root, "oracle", "baseline_K2_*")
    s6 = load_dirs(root, "main", "s6_*")
    b1 = load_dirs(root, "oracle", "s2b1_*")
    b23 = pd.concat([load_dirs(root, "oracle", "s2b2_*"), load_dirs(root, "oracle", "s2b3_*")], ignore_index=True)
    b4 = load_dirs(root, "oracle", "s2b4_*")
    b5 = load_dirs(root, "oracle", "s2b5_*")

    if not main_b.empty:
        t_ksel(main_b, out)
        t_postclass(main_b, pooled_b, out)
        t_ape(main_b, pooled_b, out)
    if not oracle_b.empty:
        t_oracle_like(oracle_b, order_gn, "Simulation Results with Oracle Grouping", "tab:oracle_simulation_results",
                      out, "tab_oracle", ("$G$", "$n$"))
    if not b4.empty:
        t_oracle_like(b4, order_design(["G", "T", "gamma_x"]),
                      r"Incidental Parameter Bias with Many Small Groups (Oracle Grouping)", "tab:ip_bias",
                      out, "tab_ipbias", ("$G$", "$n$", r"$\gamma_x$"))
    if not b1.empty:
        t_oracle_like(b1, order_design(["G", "T", "gamma_x"]),
                      r"Dependence between Fixed Effects and Covariates (Oracle Grouping)", "tab:app_b1",
                      out, "tab_app_b1", ("$G$", "$n$", r"$\gamma_x$"))
    if not b23.empty:
        # add the Block 1 designs with the baseline values (bbar1 = 1.5, maxNF = 5) at gamma_x = 0.5 as reference rows
        ref = b1[(b1["G"] == 200) & (b1["gamma_x"] == 0.5)] if not b1.empty else b1
        b23t = pd.concat([b23, ref], ignore_index=True)
        b23t["bbar1"] = b23t["true_beta_0_0"]
        keys = b23t.groupby("design_name")[["T", "bbar1", "maxNF"]].first().sort_values(["T", "bbar1", "maxNF"])
        b23t["_order"] = b23t["design_name"].map({n: i for i, n in enumerate(keys.index)})
        t_oracle_like(b23t, order_design(["T", "bbar1", "maxNF"]),
                      r"Peer-Effect Strength and Network Sparsity (Oracle Grouping, $G=200$, $\gamma_x=0.5$)",
                      "tab:app_b23", out, "tab_app_b23", ("$n$", r"$\overline{\beta}_{10}$", r"$N_{\max}$"))
    cmp_designs = pd.concat([d for d in (b1, b5) if not d.empty], ignore_index=True)
    if not cmp_designs.empty:
        keep = cmp_designs[(cmp_designs["G"] == 200) & (cmp_designs["T"] == 50)].copy()
        keep["_order"] = keep["design_name"].map({n: i for i, n in enumerate(dict.fromkeys(keep["design_name"]))})
        t_cmp(keep, out, "tab_cmp", "tab:fe_re", "Fixed Effects versus Pooled and Random Effects Estimators",
              CMP_MAIN, r"Oracle grouping, $(G,n)=(200,50)$, 1{,}000 replications. RE: random-effects logit with "
              r"$\mu_g\sim N(0,\sigma^2)$ independent of the regressors; CRE: $\mu_g=\pi\bar x_g+v_g$; both fitted "
              r"by adaptive Gauss--Hermite quadrature with the same first-stage peer term as FE. Pooled NPL: no fixed "
              r"effects; Mundlak: with the group means of $x$ and of the peer term.")
        allc = pd.concat([d for d in (b1, b4, b5) if not d.empty], ignore_index=True)
        allc["_order"] = allc["design_name"].map({n: i for i, n in enumerate(dict.fromkeys(allc["design_name"]))})
        t_cmp(allc, out, "tab_app_cmp", "tab:app_cmp", "Comparison Estimators in All Designs",
              [("fe", "FE, original"), ("fe_deb", "FE, debiased")] + list(S.CMP_METHODS),
              r"As in Table \ref{tab:fe_re}. CRE $\bar x,\bar p$ also projects $\mu_g$ on the group mean of the "
              r"FE peer term; it uses the FE first stage and is reported as a diagnostic.", per_table=5)
    if not s6.empty:
        t_tuning(s6, out)
    t_diag([("main", main_b), ("oracle", oracle_b), ("pooled", pooled_b), ("oracle", b1), ("oracle", b23),
            ("oracle", b4), ("oracle", b5)], out)
    print("wrote", sorted(p.name for p in out.glob("*.tex")))


if __name__ == "__main__":
    main()
