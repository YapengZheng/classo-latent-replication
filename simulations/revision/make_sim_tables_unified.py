#!/usr/bin/env python3
"""Paper tables for the unified simulation design (2026-11-10).

The paper's C-Lasso is the scaled-metric C-Lasso (classo_metric: within_diag). The IC rule
is chosen with --ic (required):
  plain  lambda = log(log n)/(4n), the July / SSP rule and the paper's rule from 2026-12-01
         (the kappa_G floor is dropped). This is the runners' own K_selected
         (ic_const = 0.25, checked).
  floor  lambda = n^{-1} max{ log(log n)/4, kappa_0.99(G1, p)/p },  G1 = G - groups dropped,
         applied offline to the stored IC_K1..IC_K4 (revision/ic_rules_summary.py); the rule of
         the tables built 2026-11-10 to 2026-11-30 (needs --km).
Every post-classification and APE statistic uses the replications in which the IC selects
K0; the K0 bootstrap ran in every replication, so no rerun is needed.

Inputs:
  --main    campaign root of the scaled-metric main runs   
            <main>/main/uni_*      19 unified designs + the S6 tuning configs uni_s6_lam*_noboot_* (K0 = 2)
            <main>/main/null_K1_*  12-cell one-cluster grid (K0 = 1)
  --oracle  campaign root with the oracle runs (RE, CRE)    
  --euclid  optional: root with the Euclidean main runs, for the metric comparison
            
  --ic      plain | floor (see above)
  --km      kappa_0.99 table, needed with --ic floor and for extra/tab_app_null:
            revision/ic_tuning/kmeans_constants_v2.csv (values of 2026-11-10).
            It equals kmeans_constants.csv (4,000 draws per G) except kappa_0.99(100, 2) = 0.965,
            the exact-enumeration value (theory session, T13), in place of 0.955 (the 1.25% level).

Tables (each starts with \\REVCOLOR; a CSV next to each):
  tab_designs      the designs (i)-(viii)                                (tab:sim_designs)
  tab_ksel         K selection over the anchor grid (K0 = 1 rate in CSV) (tab:MC_results)
  tab_oracle       oracle grouping: original vs debiased                 (tab:oracle_simulation_results)
  tab_postclass    pooled (with FE), original, debiased                  (tab:simulation_results_k3_simple)
  tab_ape          APE of the covariate, with the oracle                 (tab:ape_total_results)
  tab_dep          dependence dials at (400,50), cluster 1               (tab:dependence)
  tab_app_dialpc   post-classification in the dial designs               (tab:app_dial_postclass)
  tab_fe_re        FE vs RE and CRE over the anchor grid (main text)    (tab:fe_re)
  tab_app_tuning   C-Lasso tuning constant c_rho on the (G, n) grid      (tab:app_tuning)
Not in the paper, written to <out>/extra/:
  tab_app_null     one cluster: IC selection and the noise-split gain    (tab:app_null)
  tab_app_metric   Euclidean vs scaled C-Lasso (with --euclid)           (tab:app_metric)

Usage. The paper's tables are the v5 layout (campaign unified_v5 plus unified_v5_s6d). Design (iv) of the
earlier layouts and the (1600,25) cells are
dropped, so the designs are (i)-(vii); tab_dep (FE vs RE / CRE across designs) leaves the paper for extra/; the
tuning table gains c_rho = 0.4; extra/tab_app_ic reports K-hat for other IC constants (stored IC values):
  python3 revision/make_sim_tables_unified.py --designs v5 --ic plain --main ~/sim_runs/unified_v5 \\
      --oracle ~/sim_runs/unified_v5 --out <dir>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "ic_tuning"))
sys.path.insert(0, str(HERE.parent))
import summary_statistic_rev as S  # noqa: E402
from make_sim_tables import table  # noqa: E402
from evaluate_rules import km_q99_interp  # noqa: E402

P = 2
GRID = [(G, n) for G in (100, 200, 400) for n in (25, 50, 100, 200)]
# Designs (i)-(viii), as in the design table tab_designs (written by t_designs): (i) is the baseline,
# run on the whole (G, n) grid; (ii)-(viii) each change one feature of (i) and run at (400, 50).
# Columns of tab_designs: name, gamma_x, mu_g0, beta_bar_10, N_max, (G, n); X_ig = gamma_x a_g + e_ig.
DESIGNS = [
    ("uni_anchor_G400_T50", "(i)", "Baseline", "0.5", "$a_g$", "1.5", "5", "all 12"),
    ("uni_gx0_G400_T50", "(ii)", "No FE--covariate dependence", "0", "$a_g$", "1.5", "5", "(400, 50)"),
    ("uni_gx1_G400_T50", "(iii)", "Strong FE--covariate dependence", "1", "$a_g$", "1.5", "5", "(400, 50)"),
    ("uni_muquad_G400_T50", "(iv)", "Nonlinear FE--covariate dependence", "0.5", r"$(a_g+\tfrac{a_g^2-1}{\sqrt2}+\tfrac{z_g}{2})/1.5$", "1.5", "5", "(400, 50)"),
    ("uni_bb0p5_G400_T50", "(v)", "Weak social interactions", "0.5", "$a_g$", "0.5", "5", "(400, 50)"),
    ("uni_bb3_G400_T50", "(vi)", "Strong social interactions", "0.5", "$a_g$", "3", "5", "(400, 50)"),
    ("uni_nf2_G400_T50", "(vii)", "Sparse network", "0.5", "$a_g$", "1.5", "2", "(400, 50)"),
    ("uni_nf10_G400_T50", "(viii)", "Dense network", "0.5", "$a_g$", "1.5", "10", "(400, 50)"),
]
DIALS = [(d[0], d[1]) for d in DESIGNS[:6]]
DIALS_APP = [(d[0], d[1]) for d in DESIGNS]
DEP_ROWS = DIALS_APP   # rows of tab_dep (oracle runner)
# v4 (2026-11-30; configs/unified_v4 from revision/make_configs_v4.py --baseline u8): bounded factor
# a_g ~ U[-1, 1], x = 0.8 a_g + e; design (iv) is factor-type (mu_design scale_fs: b_g scales the within-school SD of
# x and enters mu), and designs (iv) and (vi) also have an oracle-only (1600, 25) cell, shown in tab_dep.
DESIGNS_V4 = [
    ("uni_anchor_G400_T50", "(i)", "Baseline", "0.8", "$a_g$", "1.5", "5", "all 12"),
    ("uni_gx0_G400_T50", "(ii)", "No FE--covariate dependence", "0", "$a_g$", "1.5", "5", "(400, 50)"),
    ("uni_gx1_G400_T50", "(iii)", "Strong FE--covariate dependence", "1.6", "$a_g$", "1.5", "5", "(400, 50)"),
    ("uni_fscale_G400_T50", "(iv)", "Factor-type FE--covariate dependence", "0.8", r"$(a_g+b_g)/\sqrt2$", "1.5", "5",
     "(400, 50), (1600, 25)"),
    ("uni_bb0p5_G400_T50", "(v)", "Weak social interactions", "0.8", "$a_g$", "0.5", "5", "(400, 50)"),
    ("uni_bb3_G400_T50", "(vi)", "Strong social interactions", "0.8", "$a_g$", "3", "5", "(400, 50), (1600, 25)"),
    ("uni_nf2_G400_T50", "(vii)", "Sparse network", "0.8", "$a_g$", "1.5", "2", "(400, 50)"),
    ("uni_nf10_G400_T50", "(viii)", "Dense network", "0.8", "$a_g$", "1.5", "10", "(400, 50)"),
]
# rows at (G, n) = (1600, 25), marked with an asterisk (a longer label made tab_dep 65pt too wide)
EXTRA_DEP_V4 = {"(iv)": ("uni_fscale_G1600_T25", r"(iv)$^\ast$"),
                "(vi)": ("uni_bb3_G1600_T25", r"(vi)$^\ast$")}
DEP_CAPTION = r"Fixed Effects versus Random Effects across Designs, $(G,n)=(400,50)$ (Cluster 1)"
DEP_CAPTION_V4 = (r"Fixed Effects versus Random Effects across Designs, $(G,n)=(400,50)$, or $(1600,25)$ in Rows "
                  r"Marked $\ast$ (Cluster 1)")
# v5 layout (2026-12-04): design (iv) (factor-type, only there to make CRE misspecified
# about CRE) and the oracle-only (1600, 25) cells ("unrealistic") are dropped; the remaining designs are relabelled
# (i)-(vii) and use the v5 runs (same names as v4).
DESIGNS_V5 = [(d[0], lab) + tuple(d[2:7]) + ("all 12" if d[1] == "(i)" else "(400, 50)",)
              for d, lab in zip([d for d in DESIGNS_V4 if d[1] != "(iv)"],
                                ["(i)", "(ii)", "(iii)", "(iv)", "(v)", "(vi)", "(vii)"])]
# where tab_dep goes: the paper tables (v3, v4) or extra/ (v5)
DEP_IN_PAPER = True
# tab_ape column separation: the paper's v3 copy was reduced by hand to 1.8pt (2026-11-29) so the table fits the
# text width; v4 does it here (the v3 default stays 2.5pt, so the v3 rebuild is unchanged)
APE_TABCOLSEP = "2.5pt"


def use_v4_designs() -> None:
    """Switch the design list to the v4 designs (--designs v4); the v3 tables are unchanged by default."""
    global DESIGNS, DIALS, DIALS_APP, DEP_ROWS, DEP_CAPTION, APE_TABCOLSEP
    DESIGNS = DESIGNS_V4
    DEP_CAPTION = DEP_CAPTION_V4
    APE_TABCOLSEP = "1.8pt"
    DIALS = [(d[0], d[1]) for d in DESIGNS[:6]]
    DIALS_APP = [(d[0], d[1]) for d in DESIGNS]
    DEP_ROWS = []
    for nm, lab in DIALS_APP:
        DEP_ROWS.append((nm, lab))
        if lab in EXTRA_DEP_V4:
            DEP_ROWS.append(EXTRA_DEP_V4[lab])


def use_v5_designs() -> None:
    """--designs v5: the v4 runs without design (iv) and the (1600, 25) cells; tab_dep to extra/; c_rho = 0.4 added."""
    global DESIGNS, DIALS, DIALS_APP, DEP_ROWS, APE_TABCOLSEP, S6_C, DEP_IN_PAPER
    DESIGNS = DESIGNS_V5
    APE_TABCOLSEP = "1.8pt"
    DIALS = [(d[0], d[1]) for d in DESIGNS[:5]]
    DIALS_APP = [(d[0], d[1]) for d in DESIGNS]
    DEP_ROWS = list(DIALS_APP)
    S6_C = S6_C + [("0.4", "uni_s6_lam0p4_noboot_G{G}_T{n}")]
    DEP_IN_PAPER = False
# C-Lasso tuning check on the whole grid (2026-11-12): c_rho in {0.05, 0.1, 0.2}. The c_rho = 0.1 column is
# the anchor run itself, i.e. Table 1 (same configuration apart from the bootstrap, which comes after
# classification); the other two are the no-bootstrap S6 runs uni_s6_lam{0p05,0p2}_noboot_G*_T*.
S6_C = [("0.05", "uni_s6_lam0p05_noboot_G{G}_T{n}"), ("0.1", "uni_anchor_G{G}_T{n}"),
        ("0.2", "uni_s6_lam0p2_noboot_G{G}_T{n}")]
PNAME = {0: r"$\overline{\beta}_k$", 1: r"$\beta_k$"}


def f3(x):
    return S.fmt(x, 3)


def f1(x):
    return S.fmt(x, 1)


def anchor(G, n):
    return f"uni_anchor_G{G}_T{n}"


# ----------------------------------------------------------------------------- data
def load_root(root: Path, runner: str, pattern: str) -> dict:
    dirs = sorted((root / runner).glob(pattern))
    if not dirs:
        return {}
    df = S.load([str(d) for d in dirs])
    return {name: d for name, d in df.groupby("design_name")}


def floor_K(d: pd.DataFrame, km: pd.DataFrame) -> np.ndarray:
    """K-hat under the floor IC, re-applied to the stored IC values."""
    n = np.maximum(S.col(d, "T"), 3.0)
    G1 = S.col(d, "G") - np.nan_to_num(S.col(d, "n_groups_dropped"))
    lln = np.log(np.log(n))
    Kv = np.arange(4, dtype=float)
    IC = d[["IC_K1", "IC_K2", "IC_K3", "IC_K4"]].to_numpy(float)
    F = IC - (S.col(d, "ic_const") * lln / n * P)[:, None] * Kv
    own = np.argmin(F + (S.col(d, "ic_const") * lln / n * P)[:, None] * Kv, axis=1) + 1
    if not np.array_equal(own, S.col(d, "K_selected").astype(int)):
        raise SystemExit(f"{d.design_name.iloc[0]}: re-applied IC does not reproduce K_selected")
    lam = np.maximum(lln / 4, km_q99_interp(km, G1, p=P) / P) / n
    return np.argmin(F + (lam * P)[:, None] * Kv, axis=1) + 1


def plain_K(d: pd.DataFrame) -> np.ndarray:
    """K-hat under the plain IC, lambda = log(log n)/(4n): the runner's own K_selected."""
    if not np.allclose(S.col(d, "ic_const"), 0.25):
        raise SystemExit(f"{d.design_name.iloc[0]}: ic_const != 0.25, so K_selected is not the plain IC")
    return S.col(d, "K_selected").astype(int)


def noise_gain(d: pd.DataFrame) -> np.ndarray:
    """n [F(1) - F(2)]: fit gain of the second cluster in the IC's units."""
    n = S.col(d, "T")
    return n * (S.col(d, "IC_K1") - S.col(d, "IC_K2") + S.col(d, "ic_const") * np.log(np.log(n)) / n * P)


class Main:
    """Main-runner designs with the IC selection (plain or floor) attached."""

    def __init__(self, designs: dict, km: Optional[pd.DataFrame], rule: str):
        self.d = designs
        self.K = {k: (floor_K(v, km) if rule == "floor" else plain_K(v)) for k, v in designs.items()}

    def all(self, name):
        return self.d.get(name, pd.DataFrame())

    def sel(self, name):
        d = self.all(name)
        return d[self.K[name] == S.K_of(d)] if len(d) else d


def bst(d, bias_col, cr_col=None):
    b = S.col(d, bias_col)
    out = [S.med(b), S.rmse(b)]
    if cr_col is not None:
        out.append(S.mean(S.col(d, cr_col)))
    return out


def ape_cols(k, j, deb=True):
    """(estimate-minus-truth columns, coverage column) of the total APE of regressor j."""
    if k == "w":
        est, tru = f"ape_weighted_total_{'debiased_' if deb else ''}beta_{j}", f"ape_weighted_total_true_beta_{j}"
        return est, tru, f"ape_weighted_total_coverage_beta_{j}"
    est, tru = f"ape_total_{'debiased_' if deb else ''}beta_{k}_{j}", f"ape_total_true_beta_{k}_{j}"
    return est, tru, f"ape_total_coverage_beta_{k}_{j}"


def write(out, name, tex, csv_rows):
    (out / f"{name}.tex").write_text(tex)
    pd.DataFrame(csv_rows).to_csv(out / f"{name}.csv", index=False)


# ----------------------------------------------------------------------------- main-text tables
def t_designs(out):
    """Design table (no data): one row per design, the value of each feature."""
    # every design is compared at (G, n) = (400, 50) (in the caption); design (i) also runs on the whole grid
    if DESIGNS is DESIGNS_V5:   # mu_g0 = a_g in every v5 design: no mu_g0 column (2026-12-04)
        rows = [[f"{d[1]} {d[2]}", d[3], d[5], d[6]] for d in DESIGNS]
        h, spec = r"Design & $\gamma_x$ & $\overline\beta_{10}$ & $N_{\max}$ \\", "l|ccc"
        write(out, "tab_designs", table(r"Simulation Designs", "tab:sim_designs", spec, [h], [("", rows)]),
              [dict(zip(["design", "label", "name", "gamma_x", "m", "bbar10", "Nmax", "Gn"], d)) for d in DESIGNS])
        return
    else:
        rows = [[f"{d[1]} {d[2]}"] + list(d[3:7]) for d in DESIGNS]
        h, spec = r"Design & $\gamma_x$ & $\mu_{g0}$ & $\overline\beta_{10}$ & $N_{\max}$ \\", "l|cccc"
    write(out, "tab_designs", table(r"Simulation Designs, $(G,n)=(400,50)$", "tab:sim_designs", spec, [h],
                                    [("", rows)]),
          [dict(zip(["design", "label", "name", "gamma_x", "m", "bbar10", "Nmax", "Gn"], d)) for d in DESIGNS])


def t_ksel(M: Main, out):
    rows, csv = [], []
    for G, n in GRID:
        nm, nul = anchor(G, n), f"null_K1_G{G}_T{n}"
        if nm not in M.d:
            continue
        K = M.K[nm]
        p = [100 * np.mean(K == k) for k in range(1, 5)]
        acc = 100 * S.mean(S.col(M.sel(nm), "PPER"))
        p1 = 100 * np.mean(M.K[nul] == 1) if nul in M.d else np.nan
        # The one-cluster (K0 = 1) column was removed from the table on 2026-11-12; its value stays in the CSV and in extra/tab_app_null.
        cells = [str(G), str(n)] + [f1(x) for x in p] + [f1(acc)]
        cells[3] = r"\textbf{" + cells[3] + "}"
        rows.append(cells)
        csv.append({"G": G, "n": n, **{f"K{k}": p[k - 1] for k in range(1, 5)}, "pct_correct": acc,
                    "null_pct_K1": p1, "reps": len(K), "null_reps": len(M.K.get(nul, []))})
    h = r"$G$ & $n$ & $\widehat K=1$ & $\widehat K=2$ & $\widehat K=3$ & $\widehat K=4$ & \% Correct \\"
    write(out, "tab_ksel", table(r"Percentage of selecting $K=1,\cdots,4$ clusters",
                                 "tab:MC_results", "rr|rrrr|r", [h], [("", rows)]),
          csv)


def t_oracle(O: dict, out):
    panels, csv = [], []
    for k in (0, 1):
        rows = []
        for G, n in GRID:
            d = O.get(anchor(G, n))
            if d is None:
                continue
            vals = []
            for j in (0, 1):
                key = f"beta_{k}_{j}"
                vals += bst(d, f"bias_{key}", f"naive_coverage_{key}") + bst(d, f"bias_debiased_{key}",
                                                                             f"coverage_{key}")
            rows.append([str(G), str(n)] + [f3(v) for v in vals])
            csv.append({"cluster": k + 1, "G": G, "n": n, "reps": len(d),
                        **{f"{p}_{e}_{s}": v for (p, e, s), v in zip(
                            [(p, e, s) for p in ("bbar", "b") for e in ("orig", "deb") for s in ("bias", "rmse", "cr")],
                            vals)}})
        panels.append((f"Cluster {k + 1}", rows))
    h1 = r" & & \multicolumn{6}{c|}{$\overline{\beta}_k$} & \multicolumn{6}{c}{$\beta_k$} \\"
    h2 = (r" & & \multicolumn{3}{c|}{Original} & \multicolumn{3}{c|}{Debiased} & \multicolumn{3}{c|}{Original}"
          r" & \multicolumn{3}{c}{Debiased} \\")
    h3 = r"$G$ & $n$ & " + " & ".join(["Bias", "RMSE", r"95\%CR"] * 4) + r" \\"
    write(out, "tab_oracle", table(r"Simulation Results with Oracle Grouping",
                                   "tab:oracle_simulation_results", "rr|rrr|rrr|rrr|rrr",
                                   [h1, r"\cline{3-14}", h2, r"\cline{3-5}\cline{6-8}\cline{9-11}\cline{12-14}", h3],
                                   panels, size=r"\footnotesize", tabcolsep="3pt"), csv)


def t_postclass(M: Main, out):
    panels, csv = [], []
    for k in (0, 1):
        rows = []
        for G, n in GRID:
            nm = anchor(G, n)
            if nm not in M.d:
                continue
            d, dall = M.sel(nm), M.all(nm)
            vals = []
            for j in (0, 1):
                key = f"beta_{k}_{j}"
                pcov = (f"pooled_fe_boot_naive_coverage_{key}" if f"pooled_fe_boot_naive_coverage_{key}" in dall
                        else f"pooled_fe_coverage_{key}")   # v3: bootstrap SD; older runs: analytic SE
                vals += (bst(dall, f"pooled_fe_bias_{key}", pcov)
                         + bst(d, f"bias_{key}", f"naive_coverage_{key}")
                         + bst(d, f"bias_debiased_{key}", f"coverage_{key}"))
            rows.append([str(G), str(n)] + [f3(v) for v in vals])
            csv.append({"cluster": k + 1, "G": G, "n": n, "reps_K0": len(d), "reps": len(dall),
                        **{f"{p}_{e}_{s}": v for (p, e, s), v in zip(
                            [(p, e, s) for p in ("bbar", "b") for e in ("pooled", "orig", "deb")
                             for s in ("bias", "rmse", "cr")], vals)}})
        panels.append((f"Cluster {k + 1}", rows))
    h1 = r" & & \multicolumn{9}{c|}{$\overline{\beta}_k$} & \multicolumn{9}{c}{$\beta_k$} \\"
    h2 = (r" & & \multicolumn{3}{c|}{Pooled} & \multicolumn{3}{c|}{Original} & \multicolumn{3}{c|}{Debiased}"
          r" & \multicolumn{3}{c|}{Pooled} & \multicolumn{3}{c|}{Original} & \multicolumn{3}{c}{Debiased} \\")
    h3 = r"$G$ & $n$ & " + " & ".join(["Bias", "RMSE", r"95\%CR"] * 6) + r" \\"
    write(out, "tab_postclass", table(r"Post-Classification Simulation Results", "tab:simulation_results_k3_simple",
                                      "rr|rrr|rrr|rrr|rrr|rrr|rrr",
                                      [h1, r"\cline{3-20}", h2,
                                       r"\cline{3-5}\cline{6-8}\cline{9-11}\cline{12-14}\cline{15-17}\cline{18-20}",
                                       h3], panels, landscape=True, size=r"\footnotesize",
                                      tabcolsep="2pt"), csv)


def t_ape(M: Main, O: dict, out, j, name, label, caption):
    panels, csv = [], []
    for k in (0, 1, "w"):
        rows = []
        for G, n in GRID:
            nm = anchor(G, n)
            if nm not in M.d:
                continue
            d, dall = M.sel(nm), M.all(nm)
            est_o, tru, cov = ape_cols(k, j, deb=False)
            est_d, _, _ = ape_cols(k, j, deb=True)
            pf = (f"pooled_fe_ape_weighted_total_bias_beta_{j}" if k == "w"
                  else f"pooled_fe_ape_total_bias_beta_{k}_{j}")
            # Original intervals (v3, 2026-11-10): estimate -/+ z bootstrap SD; Pooled: the same
            # for the pooled estimate from its own (K=1) bootstrap. "--" for runs without them.
            pf_cov = (f"pooled_fe_ape_weighted_total_naive_coverage_beta_{j}" if k == "w"
                      else f"pooled_fe_ape_total_naive_coverage_beta_{k}_{j}")
            or_cov = (f"ape_weighted_total_naive_coverage_beta_{j}" if k == "w"
                      else f"ape_total_naive_coverage_beta_{k}_{j}")
            bp = S.col(dall, pf)
            bo = S.col(d, est_o) - S.col(d, tru)
            bd = S.col(d, est_d) - S.col(d, tru)
            # Oracle: debiased APE and its bootstrap interval, clusters and weighted average
            # (columns added to the oracle runner 2026-11-10; "--" for older oracle runs)
            orc = O.get(nm)
            if orc is None:
                ob = [np.nan] * 3
            else:
                b_or = S.col(orc, est_d) - S.col(orc, tru)
                ob = [S.med(b_or), S.rmse(b_or), S.mean(S.col(orc, cov))]
            vals = ([S.mean(S.col(dall, tru)), S.med(bp), S.rmse(bp), S.mean(S.col(dall, pf_cov)),
                     S.med(bo), S.rmse(bo), S.mean(S.col(d, or_cov)), S.med(bd), S.rmse(bd), S.mean(S.col(d, cov))]
                    + ob)
            rows.append([str(G), str(n)] + [f3(v) for v in vals])
            csv.append({"panel": k if k == "w" else k + 1, "G": G, "n": n, "reps_K0": len(d),
                        **{c: v for c, v in zip(["true", "pooled_bias", "pooled_rmse", "pooled_cr", "orig_bias",
                                                 "orig_rmse", "orig_cr", "deb_bias", "deb_rmse", "deb_cr",
                                                 "oracle_bias", "oracle_rmse", "oracle_cr"], vals)}})
        panels.append(("Weighted average over clusters" if k == "w" else f"Cluster {k + 1}", rows))
    h1 = (r" & & & \multicolumn{3}{c|}{Pooled} & \multicolumn{3}{c|}{Original} & \multicolumn{3}{c|}{Debiased}"
          r" & \multicolumn{3}{c}{Oracle} \\")
    h2 = r"$G$ & $n$ & True & " + " & ".join(["Bias", "RMSE", r"95\%CR"] * 4) + r" \\"
    write(out, name, table(caption, label, "rr|r|rrr|rrr|rrr|rrr",
                           [h1, r"\cline{4-6}\cline{7-9}\cline{10-12}\cline{13-15}", h2], panels,
                           size=r"\footnotesize", tabcolsep=APE_TABCOLSEP), csv)


def _re_source(O: dict, Sre: Optional[dict], nm: str):
    """Data and column prefixes for the RE / CRE columns: the structural estimators (sre_gh, scre_gh) from the
    structural run when given (2026-11-12, user), else the plug-in ones (re_gh, cre_gh) from the oracle run."""
    if Sre is not None and nm in Sre:
        return Sre[nm], "cmp_sre_gh", "cmp_scre_gh"
    d = O.get(nm)
    if d is not None and "cmp_sre_gh_bias_beta_0_0" in d and "cmp_scre_gh_bias_beta_0_0" in d:
        return d, "cmp_sre_gh", "cmp_scre_gh"   # v4: the oracle run itself has the structural estimators
    return d, "cmp_re_gh", "cmp_cre_gh"


def t_dep(O: dict, out, k, name, label, caption, dials, Sre: Optional[dict] = None):
    """Dial designs at (400,50), known clusters: original and debiased FE, RE and CRE, each with Bias, RMSE and
    95% CR (2026-11-12: add the oracle coverage). Original: theta-hat +/- 1.96 bootstrap SD; Debiased: the
    bootstrap interval; RE and CRE: Wald intervals with the observed-information standard errors. With Sre, RE
    and CRE are the structural estimators (equilibrium peer term), else the plug-in ones (FE-NPL peer term).
    Portrait: the peer effect and the slope as two stacked panels."""
    panels, csv = [], []
    for j, pname in ((0, r"$\overline{\beta}_" + str(k + 1) + "$"), (1, r"$\beta_" + str(k + 1) + "$")):
        rows = []
        key = f"beta_{k}_{j}"
        for nm, lab in dials:
            d = O.get(nm)
            if d is None:
                continue
            dr, pre, pcre = _re_source(O, Sre, nm)
            vals = []
            for src, bc, cc in ((d, f"bias_{key}", f"naive_coverage_{key}"),
                                (d, f"bias_debiased_{key}", f"coverage_{key}"),
                                (dr, f"{pre}_bias_{key}", f"{pre}_coverage_{key}"),
                                (dr, f"{pcre}_bias_{key}", f"{pcre}_coverage_{key}")):
                b = S.col(src, bc)
                cr = S.mean(S.col(src, cc)) if cc in src else np.nan
                vals += [S.med(b), S.rmse(b), cr]
            rows.append([lab] + [f3(v) for v in vals])
            csv.append({"design": nm, "param": "bbar" if j == 0 else "b", **{c: v for c, v in zip(
                ["orig_bias", "orig_rmse", "orig_cr", "deb_bias", "deb_rmse", "deb_cr", "re_bias", "re_rmse",
                 "re_cr", "cre_bias", "cre_rmse", "cre_cr"], vals)}})
        panels.append((pname, rows))
    h1 = (r" & \multicolumn{3}{c|}{Original} & \multicolumn{3}{c|}{Debiased} & \multicolumn{3}{c|}{RE}"
          r" & \multicolumn{3}{c}{CRE} \\")
    h2 = r"Design & " + " & ".join(["Bias", "RMSE", r"95\%CR"] * 4) + r" \\"
    write(out, name, table(caption, label, "l|rrr|rrr|rrr|rrr", [h1, r"\cline{2-13}", h2], panels,
                           size=r"\footnotesize", tabcolsep="3pt"), csv)


# ----------------------------------------------------------------------------- appendix tables
def t_dialpc(M: Main, out):
    panels, csv = [], []
    for k in (0, 1):
        rows = []
        for nm, lab in DIALS_APP:
            if nm not in M.d:
                continue
            d = M.sel(nm)
            vals = []
            for j in (0, 1):
                key = f"beta_{k}_{j}"
                vals += bst(d, f"bias_{key}", f"naive_coverage_{key}") + bst(d, f"bias_debiased_{key}",
                                                                             f"coverage_{key}")
            sel = [] if DESIGNS is DESIGNS_V5 else [f1(100 * np.mean(M.K[nm] == 2)), f1(100 * S.mean(S.col(d, "PPER")))]
            rows.append([lab] + sel + [f3(v) for v in vals])
            csv.append({"cluster": k + 1, "design": nm, "reps_K0": len(d), "pct_K2": 100 * np.mean(M.K[nm] == 2),
                        "pct_correct": 100 * S.mean(S.col(d, "PPER")), **{f"v{i}": v for i, v in enumerate(vals)}})
        panels.append((f"Cluster {k + 1}", rows))
    if DESIGNS is DESIGNS_V5:   # 2026-12-04: % K-hat = 2 and % correct go to the text (CSV); portrait
        h1 = r" & \multicolumn{6}{c|}{$\overline{\beta}_k$} & \multicolumn{6}{c}{$\beta_k$} \\"
        h2 = (r" & \multicolumn{3}{c|}{Original} & \multicolumn{3}{c|}{Debiased} & \multicolumn{3}{c|}{Original}"
              r" & \multicolumn{3}{c}{Debiased} \\")
        h3 = r"Design & " + " & ".join(["Bias", "RMSE", r"95\%CR"] * 4) + r" \\"
        write(out, "tab_app_dialpc", table(r"Post-Classification Simulation Results across Designs",
                                           "tab:app_dial_postclass", "l|rrr|rrr|rrr|rrr",
                                           [h1, r"\cline{2-13}", h2, r"\cline{2-4}\cline{5-7}\cline{8-10}\cline{11-13}",
                                            h3], panels, size=r"\footnotesize", tabcolsep="3pt"), csv)
        return
    h1 = r" & & & \multicolumn{6}{c|}{$\overline{\beta}_k$} & \multicolumn{6}{c}{$\beta_k$} \\"
    h2 = (r" & & & \multicolumn{3}{c|}{Original} & \multicolumn{3}{c|}{Debiased} & \multicolumn{3}{c|}{Original}"
          r" & \multicolumn{3}{c}{Debiased} \\")
    h3 = r"Design & \% $\widehat K=2$ & \% Correct & " + " & ".join(["Bias", "RMSE", r"95\%CR"] * 4) + r" \\"
    write(out, "tab_app_dialpc", table(r"Post-Classification Simulation Results across Designs, $(G,n)=(400,50)$",
                                       "tab:app_dial_postclass", "l|r|r|rrr|rrr|rrr|rrr",
                                       [h1, r"\cline{4-15}", h2, r"\cline{4-6}\cline{7-9}\cline{10-12}\cline{13-15}",
                                        h3], panels, landscape=True, size=r"\footnotesize",
                                       tabcolsep="2pt"), csv)


def t_recre(O: dict, out, Sre: Optional[dict] = None):
    """FE (debiased) versus RE and CRE in the baseline design over the (G, n) grid, oracle grouping. Main-text
    Table 5 since 2026-11-12 (was the appendix table tab_app_recre). Bias, RMSE and 95% CR for every
    estimator, as in tab_dep: FE the bootstrap interval; RE/CRE Wald intervals with the observed-information
    standard errors. With Sre, RE and CRE are the structural estimators, else the plug-in ones. Landscape."""
    panels, csv = [], []
    for k in (0, 1):
        rows = []
        for G, n in GRID:
            d = O.get(anchor(G, n))
            if d is None:
                continue
            dr, pre, pcre = _re_source(O, Sre, anchor(G, n))
            ests = (("fe", d, "bias_debiased_{key}", "coverage_{key}"),
                    ("re", dr, pre + "_bias_{key}", pre + "_coverage_{key}"),
                    ("cre", dr, pcre + "_bias_{key}", pcre + "_coverage_{key}"))
            vals, rec = [], {"cluster": k + 1, "G": G, "n": n, "re_source": pre}
            for j in (0, 1):
                key = f"beta_{k}_{j}"
                for tag, src, bc, cc in ests:
                    b = S.col(src, bc.format(key=key))
                    cc = cc.format(key=key)
                    cr = S.mean(S.col(src, cc)) if cc in src else np.nan
                    vals += [S.med(b), S.rmse(b), cr]
                    p = "bbar" if j == 0 else "b"
                    rec.update({f"{tag}_{p}_bias": vals[-3], f"{tag}_{p}_rmse": vals[-2], f"{tag}_{p}_cr": cr})
            rows.append([str(G), str(n)] + [f3(v) for v in vals])
            csv.append(rec)
        panels.append((f"Cluster {k + 1}", rows))
    if DESIGNS is DESIGNS_V5:   # 2026-12-04: the FE columns repeat Table 2, so RE and CRE only (portrait)
        keep = [i for i in range(18) if (i // 3) % 3 != 0]          # drop the FE block of each parameter
        panels = [(t, [r[:2] + [r[2 + i] for i in keep] for r in rows]) for t, rows in panels]
        h1 = r" & & \multicolumn{6}{c|}{$\overline{\beta}_k$} & \multicolumn{6}{c}{$\beta_k$} \\"
        h2 = (r" & & \multicolumn{3}{c|}{RE} & \multicolumn{3}{c|}{CRE} & \multicolumn{3}{c|}{RE}"
              r" & \multicolumn{3}{c}{CRE} \\")
        h3 = r"$G$ & $n$ & " + " & ".join(["Bias", "RMSE", r"95\%CR"] * 4) + r" \\"
        cl = "".join(rf"\cline{{{a}-{a + 2}}}" for a in range(3, 15, 3))
        write(out, "tab_fe_re", table(r"Random Effects and Correlated Random Effects Estimators with Oracle Grouping",
                                      "tab:fe_re", "rr|rrr|rrr|rrr|rrr", [h1, r"\cline{3-14}", h2, cl, h3],
                                      panels, size=r"\footnotesize", tabcolsep="3pt"), csv)
        return
    h1 = r" & & \multicolumn{9}{c|}{$\overline{\beta}_k$} & \multicolumn{9}{c}{$\beta_k$} \\"
    blk = r"\multicolumn{3}{c|}{FE, debiased} & \multicolumn{3}{c|}{RE} & \multicolumn{3}{c"
    h2 = r" & & " + blk + r"|}{CRE} & " + blk + r"}{CRE} \\"
    h3 = r"$G$ & $n$ & " + " & ".join(["Bias", "RMSE", r"95\%CR"] * 6) + r" \\"
    cl = "".join(rf"\cline{{{a}-{a + 2}}}" for a in range(3, 21, 3))
    write(out, "tab_fe_re", table(r"Fixed Effects versus Random Effects with Oracle Grouping", "tab:fe_re",
                                  "rr|rrr|rrr|rrr|rrr|rrr|rrr", [h1, r"\cline{3-20}", h2, cl, h3],
                                  panels, landscape=True, size=r"\footnotesize", tabcolsep="2.5pt"), csv)


def t_null(M: Main, km: pd.DataFrame, out):
    """One homogeneous cluster (K0 = 1). Layout chosen on 2026-11-12 ("version B"):
    % K-hat >= 2 under the IC and without the floor, the noise-split gain and the two penalties.
    The IC's K-hat = 1 share is Table 1's one-cluster column; K-hat = 3, 4 (always 0 so far) stay in
    the CSV and are reported in the text."""
    panels, csv = [], []
    for Gp in sorted({G for G, _ in GRID}):
        rows = []
        for G, n in GRID:
            nm = f"null_K1_G{G}_T{n}"
            if G != Gp or nm not in M.d:
                continue
            d = M.all(nm)
            K, Kp = M.K[nm], plain_K(d)
            D = noise_gain(d)
            G1 = S.col(d, "G") - np.nan_to_num(S.col(d, "n_groups_dropped"))
            pen_floor = float(np.median(np.maximum(np.log(np.log(n)) / 2, km_q99_interp(km, G1, p=P))))
            pen_plain = np.log(np.log(n)) / 2
            p = [100 * np.mean(K == k) for k in range(1, 5)]
            ic_ge2, plain_ge2 = 100 * np.mean(K >= 2), 100 * np.mean(Kp >= 2)
            gain_mean, gain_q99 = float(np.mean(D)), float(np.quantile(D, 0.99))
            rows.append([str(G), str(n), f1(ic_ge2), f1(plain_ge2), f3(gain_mean), f3(gain_q99),
                         f3(pen_plain), f3(pen_floor)])
            csv.append({"G": G, "n": n, "reps": len(d), "K1": p[0], "K2": p[1], "K3": p[2], "K4": p[3],
                        "ic_pct_Kge2": ic_ge2, "plain_pct_Kge2": plain_ge2, "gain_mean": gain_mean,
                        "gain_q99": gain_q99, "pen_plain": pen_plain, "pen_floor": pen_floor})
        if rows:
            panels.append(("", rows))
    h1 = (r" & & \multicolumn{2}{c|}{\% $\widehat K\geq2$} & \multicolumn{2}{c|}{Gain $n[F(1)-F(2)]$}"
          r" & \multicolumn{2}{c}{Penalty $n\lambda p$} \\")
    # equal-width number columns without the array package: a fixed-width box in each header cell keeps the
    # wide group headers from pushing their extra width into the last column of the group
    h2 = r"$G$ & $n$ & " + " & ".join(rf"\makebox[1.2cm][r]{{{h}}}" for h in
                                      ["IC", "No floor", "Mean", r"99\%", "No floor", "IC"]) + r" \\"
    write(out, "tab_app_null", table(r"Simulation Results with One Cluster", "tab:app_null", "rr|rr|rr|rr",
                                     [h1, r"\cline{3-8}", h2], panels), csv)


def t_tuning(M: Main, out):
    """C-Lasso penalty rho = c_rho Var(Y) n^(-1/3). Rows: the 12 (G, n) cells, a rule between G blocks; column
    blocks: c_rho = 0.05 | 0.1 | 0.2, each with % K-hat = 2 and % correctly classified groups (among replications
    with K-hat = 2). A design not (yet) run prints "--". K-hat = 1, 3, 4 and % exact partitions stay in the CSV
    (% exact was dropped from the table on 2026-11-12: it is about 0 at n = 25)."""
    panels, csv = {}, []
    for G, n in GRID:
        row = [str(G), str(n)]
        for lab, pat in S6_C:
            nm = pat.format(G=G, n=n)
            if nm not in M.d:
                row += ["--", "--"]
                continue
            K = M.K[nm]
            pp = S.col(M.sel(nm), "PPER")
            p = [100 * np.mean(K == k) for k in range(1, 5)]
            correct, exact = 100 * S.mean(pp), 100 * np.mean(pp >= 1 - 1e-12)
            row += [f1(p[1]), f1(correct)]
            csv.append({"G": G, "n": n, "c_rho": lab, "design": nm, "reps": len(K), "K1": p[0], "K2": p[1],
                        "K3": p[2], "K4": p[3], "pct_correct": correct, "pct_exact": exact})
        panels.setdefault(G, []).append(row)
    m = len(S6_C)
    h1 = " & & " + " & ".join(r"\multicolumn{2}{c%s}{$c_\rho=%s$}" % ("|" if i < m - 1 else "", lab)
                              for i, (lab, _) in enumerate(S6_C)) + r" \\"
    h2 = r"$G$ & $n$ & " + " & ".join([r"\% $\widehat K=2$", r"\% Correct"] * m) + r" \\"
    write(out, "tab_app_tuning", table(r"Sensitivity to the C-Lasso Tuning Constant", "tab:app_tuning",
                                       "rr|" + "|".join(["rr"] * m), [h1, r"\cline{3-%d}" % (2 + 2 * m), h2],
                                       [("", rows) for rows in panels.values()]), csv)


# IC constants of extra/tab_app_ic (v5): lambda = c log(log n)/n; the paper's rule is c = 1/4
IC_CONSTS = [("1/8", 0.125), ("1/4", 0.25), ("1/2", 0.5), ("1", 1.0), ("2", 2.0)]


def const_K(d: pd.DataFrame, c: float) -> np.ndarray:
    """K-hat with lambda = c log(log n)/n, re-applied to the stored IC values (checked against K_selected)."""
    n = S.col(d, "T")
    lln = np.log(np.log(n))
    Kv = np.arange(4, dtype=float)
    IC = d[["IC_K1", "IC_K2", "IC_K3", "IC_K4"]].to_numpy(float)
    F = IC - (S.col(d, "ic_const") * lln / n * P)[:, None] * Kv
    own = np.argmin(F + (S.col(d, "ic_const") * lln / n * P)[:, None] * Kv, axis=1) + 1
    if not np.array_equal(own, S.col(d, "K_selected").astype(int)):
        raise SystemExit(f"{d.design_name.iloc[0]}: re-applied IC does not reproduce K_selected")
    return np.argmin(F + (c * lln / n * P)[:, None] * Kv, axis=1) + 1


def t_ic(M: Main, out):
    """Not in the paper (2026-12-04): % K-hat = 2 in the baseline design for other IC
    constants c in lambda = c log(log n)/n; K-hat = 1, 3, 4 in the CSV."""
    panels, csv = {}, []
    for G, n in GRID:
        nm = anchor(G, n)
        if nm not in M.d:
            continue
        d = M.all(nm)
        row = [str(G), str(n)]
        for lab, c in IC_CONSTS:
            K = const_K(d, c)
            p = [100 * np.mean(K == k) for k in range(1, 5)]
            row.append(f1(p[1]))
            csv.append({"G": G, "n": n, "c": c, "reps": len(K), "K1": p[0], "K2": p[1], "K3": p[2], "K4": p[3]})
        panels.setdefault(G, []).append(row)
    h1 = r" & & \multicolumn{" + str(len(IC_CONSTS)) + r"}{c}{\% $\widehat K=2$} \\"
    h2 = r"$G$ & $n$ & " + " & ".join(f"$c={lab}$" for lab, _ in IC_CONSTS) + r" \\"
    write(out, "tab_app_ic", table(r"Sensitivity to the IC Tuning Constant, $\lambda=c\log(\log n)/n$",
                                   "tab:app_ic", "rr|" + "r" * len(IC_CONSTS),
                                   [h1, r"\cline{3-%d}" % (2 + len(IC_CONSTS)), h2],
                                   [("", rows) for rows in panels.values()]), csv)


# coverage columns of the metric table: (label, key) with key = coverage_beta_<cluster>_<parameter>
METRIC_CR = [(r"$\overline\beta_1$", "beta_0_0"), (r"$\beta_1$", "beta_0_1"), (r"$\overline\beta_2$", "beta_1_0"),
             (r"$\beta_2$", "beta_1_1")]


def t_metric(M: Main, E: Main, O: dict, out):
    """Euclidean (submitted paper) versus scaled (revised) C-Lasso, design (i) on the grid. Layout chosen by the
    2026-11-12 ("version B"): % Correct and % K-hat = 2, then the debiased 95% CR of all four coefficients,
    each Euclidean | Scaled; a rule between G blocks. % Correct and the coverage are among replications with
    K-hat = 2. The oracle coverage (Table 2) and the misclassified-group count stay in the CSV."""
    panels, csv = {}, []
    for G, n in GRID:
        nm = anchor(G, n)
        if nm not in M.d or nm not in E.d:
            continue
        de, dm = E.sel(nm), M.sel(nm)
        rec = {"G": G, "n": n}
        cells = [str(G), str(n)]
        for tag, X in (("euclid", de), ("scaled", dm)):
            rec[f"pct_correct_{tag}"] = 100 * S.mean(S.col(X, "PPER"))
            rec[f"mis_{tag}"] = S.mean((1 - S.col(X, "PPER")) * S.col(X, "G"))
        rec["K2_euclid"], rec["K2_scaled"] = 100 * np.mean(E.K[nm] == 2), 100 * np.mean(M.K[nm] == 2)
        cells += [f1(rec["pct_correct_euclid"]), f1(rec["pct_correct_scaled"]), f1(rec["K2_euclid"]),
                  f1(rec["K2_scaled"])]
        for _, key in METRIC_CR:
            for tag, X in (("euclid", de), ("scaled", dm)):
                rec[f"cr_{key}_{tag}"] = S.mean(S.col(X, f"coverage_{key}"))
            rec[f"cr_{key}_oracle"] = S.mean(S.col(O[nm], f"coverage_{key}")) if nm in O else np.nan
            cells += [f3(rec[f"cr_{key}_euclid"]), f3(rec[f"cr_{key}_scaled"])]
        panels.setdefault(G, []).append(cells)
        csv.append(rec)
    h1 = (r" & & \multicolumn{2}{c|}{\% Correct} & \multicolumn{2}{c|}{\% $\widehat K=2$}"
          r" & \multicolumn{8}{c}{95\%CR, debiased} \\")
    h2 = (r" & & & & & & " + " & ".join(
        rf"\multicolumn{{2}}{{c{'|' if i < len(METRIC_CR) - 1 else ''}}}{{{lab}}}" for i, (lab, _) in
        enumerate(METRIC_CR)) + r" \\")
    h3 = r"$G$ & $n$ & " + " & ".join(["Euc.", "Sc."] * 6) + r" \\"
    write(out, "tab_app_metric", table(r"Euclidean versus Scaled C-Lasso", "tab:app_metric",
                                       "rr|rr|rr|rr|rr|rr|rr", [h1, r"\cline{7-14}", h2, r"\cline{3-14}", h3],
                                       [("", rows) for rows in panels.values()], size=r"\footnotesize",
                                       tabcolsep="3pt"), csv)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--main", required=True)
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--euclid", default=None)
    ap.add_argument("--ic", required=True, choices=["plain", "floor"],
                    help="IC rule for K-hat: plain = log(log n)/(4n) (paper from 2026-12-01), floor = kappa_G floor")
    ap.add_argument("--km", default=None, help="kappa_0.99 table (needed with --ic floor and for extra/tab_app_null)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sre", default=None,
                    help="root of the structural RE/CRE oracle runs (configs/unified_sre); when given, the RE and "
                         "CRE columns of tab_dep and tab_fe_re are the structural estimators")
    ap.add_argument("--designs", choices=["v3", "v4", "v5"], default="v3",
                    help="design list of tab_designs / tab_dep / tab_app_dialpc: v3 (default) or v4 (configs/unified_v4)")
    a = ap.parse_args()
    if a.designs == "v4":
        use_v4_designs()
    elif a.designs == "v5":
        use_v4_designs()
        use_v5_designs()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    if a.ic == "floor" and not a.km:
        raise SystemExit("--ic floor needs --km")
    km = pd.read_csv(Path(a.km).expanduser()) if a.km else None
    print(f"IC rule: {a.ic}")
    mroot = Path(a.main).expanduser()
    M = Main({**load_root(mroot, "main", "uni_*"), **load_root(mroot, "main", "null_K1_*")}, km, a.ic)
    O = load_root(Path(a.oracle).expanduser(), "oracle", "uni_*")
    for nm in M.d:   # the paper's C-Lasso is the scaled one: refuse Euclidean main runs by mistake
        if M.d[nm].get("classo_metric", pd.Series(["euclid"])).iloc[0] != "within_diag":
            raise SystemExit(f"{nm}: --main must hold the scaled-metric (within_diag) runs")
    t_designs(out)
    t_ksel(M, out)
    t_oracle(O, out)
    t_postclass(M, out)
    t_ape(M, O, out, 1, "tab_ape", "tab:ape_total_results", r"Post-Classification Simulation Results for Average Partial Effects")
    # all eight designs (i)-(viii) of tab_designs; cluster 1 only (the cluster-2 version was dropped
    # 2026-11-10 as a replicate; t_dep(O, out, 1, ...) reproduces it if needed)
    Sre = None
    if a.sre:   # use the structural run only once it is complete (two campaigns' finalize steps pass --sre)
        sroot = Path(a.sre).expanduser()
        if (sroot / "COMPLETE").exists():
            Sre = load_root(sroot, "oracle", "uni_*")
        else:
            print(f"NOTE: {sroot} is not COMPLETE; the RE/CRE columns use the plug-in estimators")
    if not DEP_IN_PAPER:   # v5: not in the paper (2026-12-04)
        (out / "extra").mkdir(exist_ok=True)
    t_dep(O, out if DEP_IN_PAPER else out / "extra", 0, "tab_dep", "tab:dependence", DEP_CAPTION, DEP_ROWS, Sre)
    t_dialpc(M, out)
    t_recre(O, out, Sre)
    # The peer-term APE table (t_ape with j = 0, tab_app_ape_peer) was dropped on 2026-11-12: the
    # paper defines APEs for covariates only and says it does not define one for the peer effect.
    t_tuning(M, out)
    # Not in the paper (2026-11-12): the one-cluster table and the
    # Euclidean-versus-scaled comparison go to <out>/extra/.
    extra = out / "extra"
    extra.mkdir(exist_ok=True)
    if any(nm.startswith("null_K1_") for nm in M.d):   # v4 has no one-cluster grid
        if a.ic == "floor":   # its columns compare the floor IC with the plain one
            t_null(M, km, extra)
        else:
            print("NOTE: extra/tab_app_null compares the floor with the plain IC; written only with --ic floor")
    if a.designs == "v5":
        t_ic(M, extra)
    if a.euclid:
        E = Main(load_root(Path(a.euclid).expanduser(), "main", "uni_anchor_*"), km, a.ic)
        t_metric(M, E, O, extra)
    print("wrote", sorted(p.name for p in out.glob("*.tex")), "and extra/",
          sorted(p.name for p in extra.glob("*.tex")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
