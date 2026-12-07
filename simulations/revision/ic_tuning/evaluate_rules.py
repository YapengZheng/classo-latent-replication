#!/usr/bin/env python3
"""Re-evaluate the IC's K selection under alternative penalties.

Input: the CSV written by extract_ic.py (one row per design x seed with the
stored IC_K1..IC_K4) and, for the k-means rule, the CSV of kmeans_constants.py.

The stored IC is  IC(K) = F_K + rho_old * p * (K - 1),  F_K = 2 NLL / (nG)
(simulation_lib.hat_IC; p = dim(theta) = 2), so F_K is recovered exactly and
any penalty lambda(n, G, p) can be re-applied:  IC_new(K) = F_K + lambda p (K - 1).

Rules (lambda; "n" = observations per group, "G" = number of groups):
  ssp_1/8, ssp_1/4 (paper), ssp_1/2   c log(log n)/n with c = 1/8, 1/4, 1/2
  km_asym     (2/pi) / (p n)                       asymptotic k-means bound, no margin
  km_q99      q99(B*_G/G; p) / (p n)                finite-G k-means bound, one cluster
              holding all G groups (worst case), q99 from kmeans_constants.csv
  ssp_1/4_kmfloor  max{log(log n)/4, q99(B*_G/G; p)/p} / n   the SSP rule with the finite-G
              floor (keeps n lambda -> infinity)
  het         1/n                                   fully-heterogeneous (chi^2_p) bound
  hq_n        log(log n)/n                          Hannan-Quinn in n (c = 1)
  bic_n       log(n)/n                              BIC in n
  bic_nG      log(nG)/(nG)                          BIC in the total sample size nG

For each design and rule: % selecting K = 1..4, % selecting K0, the
over-fitting rate split by whether the K0 C-Lasso partition is exact
(PPER == 1), and the under-fitting margin. A calibration/held-out split
(seeds 2024-2523 vs 2524-3023) is used for the empirically calibrated rules:
  emp_noise_q99   p n lambda = max over designs of the 99% quantile of
                  n[F_K0 - F_K0+1] over calibration replications with an exact K0
                  partition (the noise-splitting gain), c_lambda = 0.1 designs
  emp_tuned_c     the smallest c on a grid (step 1/64) such that c log(log n)/n
                  selects K0 in >= 99% of calibration replications in every
                  c_lambda = 0.1 design (post-hoc tuning, shown for comparison)
The calibrated constants are written to <out_prefix>_calibration.json; with
--calibration_json a later run (e.g. other designs) reuses them unchanged.
With --oracle, n[F_K0 - F_K0+1] is split into the misclassification cost
n[F_K0 - F_oracle] and the remainder n[F_oracle - F_K0+1].

Usage:
  python evaluate_rules.py --ic ic_values.csv --km kmeans_constants.csv --oracle ic_oracle.csv --out_prefix ic_rules
  python evaluate_rules.py --ic ic_close.csv --km kmeans_constants.csv --calibration_json ic_rules_calibration.json       --out_prefix ic_close
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

P_DIM = 2
CAL = (2024, 2523)
HOLD = (2524, 3023)


def fit_terms(d: pd.DataFrame) -> np.ndarray:
    n = d["T"].to_numpy(float)
    L = np.log(np.log(n)) / n
    c_old = d["ic_const"].to_numpy(float)
    F = np.column_stack([d[f"IC_K{k}"].to_numpy(float) - c_old * L * P_DIM * (k - 1) for k in range(1, 5)])
    return F


def km_q99_interp(km: pd.DataFrame, G: np.ndarray, p: int = P_DIM, col: str = "opt_q99") -> np.ndarray:
    k = km[km.p == p].sort_values("G")
    # interpolate linearly in 1/sqrt(G) (the fluctuation scale)
    x = 1 / np.sqrt(k.G.to_numpy(float)); y = k[col].to_numpy(float)
    o = np.argsort(x)
    return np.interp(1 / np.sqrt(G), x[o], y[o])


def lam_rules(d: pd.DataFrame, km: pd.DataFrame | None) -> dict:
    n = d["T"].to_numpy(float); G = d["G1"].to_numpy(float); p = P_DIM
    lln = np.log(np.log(n))
    R = {
        "ssp_1/8": lln / (8 * n),
        "ssp_1/4": lln / (4 * n),
        "ssp_1/2": lln / (2 * n),
        "km_asym": (2 / np.pi) / (p * n),
        "het": 1 / n,
        "hq_n": lln / n,
        "bic_n": np.log(n) / n,
        "bic_nG": np.log(n * G) / (n * G),
    }
    if km is not None:
        kq = km_q99_interp(km, G)
        R["km_q99"] = kq / (p * n)
        # SSP rule with the finite-G floor: n lambda p = max{(p/4) log log n, kappa_0.99(G, p)}
        R["ssp_1/4_kmfloor"] = np.maximum(lln / (4 * n), kq / (p * n))
    return R


def select(F: np.ndarray, lam: np.ndarray) -> np.ndarray:
    K = np.arange(1, F.shape[1] + 1)
    IC = F + (lam * P_DIM)[:, None] * (K[None, :] - 1)
    return IC.argmin(axis=1) + 1


def summarise(d: pd.DataFrame, F: np.ndarray, rules: dict) -> pd.DataFrame:
    rows = []
    n = d["T"].to_numpy(float)
    exact = (d["PPER"].to_numpy(float) >= 1 - 1e-12)
    K0 = d["K0"].to_numpy(int)
    for name, lam in rules.items():
        Khat = select(F, lam)
        for des, idx in d.groupby("design_dir").indices.items():
            kh = Khat[idx]; k0 = K0[idx][0]; ex = exact[idx]
            gap_under = n[idx] * (F[idx, k0 - 2] - F[idx, k0 - 1]) if k0 >= 2 else np.full(len(idx), np.nan)
            rows.append(dict(
                design=des, rule=name, reps=len(idx),
                pen_n=float(np.mean(n[idx] * lam[idx] * P_DIM)),
                **{f"K{k}": 100 * np.mean(kh == k) for k in range(1, 5)},
                correct=100 * np.mean(kh == k0),
                over=100 * np.mean(kh > k0), under=100 * np.mean(kh < k0),
                over_exact=100 * np.mean(kh[ex] > k0) if ex.any() else np.nan,
                over_mis=100 * np.mean(kh[~ex] > k0) if (~ex).any() else np.nan,
                share_exact=100 * np.mean(ex),
                under_margin_min=float(np.min(gap_under - n[idx] * lam[idx] * P_DIM)),
            ))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ic", required=True)
    ap.add_argument("--km", default=None)
    ap.add_argument("--out_prefix", default="ic_rules")
    ap.add_argument("--oracle", default=None, help="extract_ic.py CSV of the oracle runner (IC at the true partition)")
    ap.add_argument("--calibration_json", default=None,
                    help="use the calibrated constants of a previous run instead of calibrating on this CSV")
    args = ap.parse_args()
    d = pd.read_csv(args.ic)
    km = pd.read_csv(args.km) if args.km else None
    F = fit_terms(d)
    n = d["T"].to_numpy(float)
    d["gain_over"] = n * (F[:, 1] - F[:, 2])      # n [F_2 - F_3]  (K0 = 2 in all stored designs)
    d["gain_under"] = n * (F[:, 0] - F[:, 1])     # n [F_1 - F_2]
    d["exact"] = d["PPER"] >= 1 - 1e-12

    # ---------- empirically calibrated rules on the calibration seeds ----------
    cal = d["seed"].between(*CAL); hold = d["seed"].between(*HOLD)
    if args.calibration_json:
        with open(args.calibration_json) as fh:
            calib = json.load(fh)
        emp_noise, tuned_c = calib["emp_noise_q99"], calib["emp_tuned_c"]
        print(f"calibrated constants read from {args.calibration_json}: {calib}")
    else:
        base = d["lam"].round(6) == 0.1
        qn = (d[cal & base & d.exact].groupby("design_dir")["gain_over"].quantile(0.99))
        emp_noise = float(qn.max())
        grid = np.arange(1, 129) / 64
        tuned_c = np.nan
        for c in grid:
            lam = c * np.log(np.log(n)) / n
            kh = select(F, lam)
            rate = pd.Series((kh == d["K0"].to_numpy())[(cal & base).to_numpy()]).groupby(
                d.loc[cal & base, "design_dir"].to_numpy()).mean()
            if rate.min() >= 0.99:
                tuned_c = float(c); break
        print(f"calibration seeds {CAL}: 99% quantile of the noise-splitting gain (exact K0 partition), "
              f"by design:\n{qn.round(3).to_string()}\n -> emp_noise_q99: n p lambda = {emp_noise:.3f}")
        print(f"emp_tuned_c (smallest c with >=99% correct in every c_lambda=0.1 design, calibration seeds) = {tuned_c}")
        with open(f"{args.out_prefix}_calibration.json", "w") as fh:
            json.dump({"emp_noise_q99": emp_noise, "emp_tuned_c": tuned_c, "seeds": list(CAL)}, fh)

    # ---------- decomposition with the oracle IC (true partition), if given ----------
    if args.oracle:
        o = pd.read_csv(args.oracle)[["design_dir", "seed", "IC"]]
        x = d.merge(o, on=["design_dir", "seed"], how="left")
        L = np.log(np.log(n)) / n
        F_or = x["IC"].to_numpy(float) - x["ic_const"].to_numpy(float) * L * P_DIM * (d["K0"].to_numpy() - 1)
        d["mis_cost"] = n * (F[np.arange(len(d)), d["K0"].to_numpy() - 1] - F_or)
        d["rest"] = n * (F_or - F[np.arange(len(d)), d["K0"].to_numpy()])
        dec = d[d.mis_cost.notna()].groupby(["design_dir", "exact"])[["mis_cost", "rest"]].describe(
            percentiles=[.5, .99]).round(3)
        dec.to_csv(f"{args.out_prefix}_decomposition.csv")
        print(dec.to_string())

    rules = lam_rules(d, km)
    rules["emp_noise_q99"] = np.full(len(d), emp_noise) / (P_DIM * n)
    if np.isfinite(tuned_c):
        rules["emp_tuned_c"] = tuned_c * np.log(np.log(n)) / n

    out_all = summarise(d, F, rules)
    out_cal = summarise(d[cal].reset_index(drop=True), F[cal.to_numpy()], {k: v[cal.to_numpy()] for k, v in rules.items()})
    out_hold = summarise(d[hold].reset_index(drop=True), F[hold.to_numpy()], {k: v[hold.to_numpy()] for k, v in rules.items()})
    out_all.to_csv(f"{args.out_prefix}_all.csv", index=False)
    out_cal.to_csv(f"{args.out_prefix}_cal.csv", index=False)
    out_hold.to_csv(f"{args.out_prefix}_hold.csv", index=False)

    # gain distributions by design and classification status
    gq = d.groupby(["design_dir", "exact"])["gain_over"].describe(percentiles=[.5, .9, .99]).round(3)
    gq.to_csv(f"{args.out_prefix}_gain_quantiles.csv")
    gu = d.groupby("design_dir")["gain_under"].describe(percentiles=[.01, .5]).round(2)
    gu.to_csv(f"{args.out_prefix}_gap_under.csv")
    pd.set_option("display.width", 250)
    print(gq.to_string()); print(gu.to_string())
    cols = ["design", "rule", "pen_n", "K1", "K2", "K3", "K4", "over_exact", "over_mis", "under_margin_min"]
    print(out_all[cols].round(2).to_string())


if __name__ == "__main__":
    main()
