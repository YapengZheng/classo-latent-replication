"""How much does the bootstrap bias correction matter?  (any dataset)

For a run folder of ``generic_homtest.py`` (``observed.json`` + ``inputs.pkl``) this
script fits the post-classification NPL with group effects, runs the paper's
parametric bootstrap (Algorithm 2: y* ~ Bernoulli(P_hat), NPL with group effects
refitted, assignment held fixed) and compares, for every coefficient and APE,

  uncorrected : theta_hat,   interval theta_hat +- 1.96 sd*           (sd* = bootstrap SD)
  corrected   : theta_hat - median(theta* - theta_hat),  basic bootstrap interval

It reports the estimated bias, bias / sd*, and whether the 5% significance of a
coefficient changes.  Models: K = 1 always; K = 2 with the C-Lasso partition of
``observed.json`` when the IC selected K = 2 (or with ``--also_k2``).

Routines are imported from ``empirical_core.py``.
APEs: binary covariates by the equilibrium contrast (all 1 vs all 0), the other
covariates by the continuous formula, averaged over groups (paper, eq. (cluster-APE)).

Usage:
    python generic_bias.py --run RUN [--B 1000] [--workers 20] [--also_k2] [--no_ape]
Output: RUN/bias/bias_K{1,2}.json and bias_table.csv
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EMP = HERE  # the numerical routines are in this folder
if str(EMP) not in sys.path:
    sys.path.insert(0, str(EMP))

import empirical_core as ec  # noqa: E402
import empirical_robustness as er  # noqa: E402
import run_homogeneity_test as rht  # noqa: E402

er.set_core(ec)
SEED = 2024


def load(run: Path, seed_ccp: int = 0):
    meta = json.loads((run / "observed.json").read_text())
    with open(run / "inputs.pkl", "rb") as f:
        inp = pickle.load(f)
    y_list, cov_list, FF_list = inp["y_list"], inp["cov_list"], inp["FF_list"]
    rs = np.random.RandomState(seed_ccp)
    ph = [rs.uniform(0, 1, len(y)) for y in y_list]
    X_list, _ = rht.first_step(y_list, cov_list, FF_list, ph, ec.NPL_TOL, ec.NPL_MAX_ITER)
    return meta, y_list, X_list, FF_list


def ape_specs(X_list, names):
    """Binary covariates -> discrete contrast; the others -> continuous APE."""
    C = np.vstack([X[:, 1:] for X in X_list])
    disc, cont = [], []
    for j, nm in enumerate(names[1:]):
        if set(np.unique(C[:, j])) <= {0.0, 1.0}:
            disc.append((nm, {j: 1.0}, {j: 0.0}))
        else:
            cont.append((j, nm))
    return disc, cont


def _boot_chunk(job):
    (run, K, labels, B, seed, use_ape) = job
    meta, y_list, X_list, FF_list = load(Path(run))
    G = len(y_list)
    group = np.ones((G, 1)) if K == 1 else er.group_from_labels(np.asarray(labels), K)
    fit = ec.hat_IC_full(y_list, X_list, FF_list, group, K, 0.0)
    disc, cont = ape_specs(X_list, meta["names"])
    res = ec.cluster_parametric_bootstrap(fit["prob_list"], y_list, X_list, FF_list, group, B=B,
                                          seed=seed, compute_ape=use_ape, discrete_specs=disc,
                                          continuous_covs=cont, progress=False)
    return {k: res[k] for k in ("beta", "ape", "ape_weighted", "weights", "failed", "hit_cap",
                                "n_separated_schools", "eq_nonconverged")}


def one_model(run: Path, K: int, labels, B: int, workers: int, use_ape: bool) -> dict:
    from multiprocessing import Pool
    meta, y_list, X_list, FF_list = load(run)
    names = meta["names"]
    G = len(y_list)
    group = np.ones((G, 1)) if K == 1 else er.group_from_labels(np.asarray(labels), K)
    fit = ec.hat_IC_full(y_list, X_list, FF_list, group, K, 0.0)
    beta = np.asarray(fit["post_beta_est"], dtype=float)
    if K == 1:
        ref = np.asarray(meta["null_model"]["beta"], dtype=float)
        print(f"[K=1] max |beta - observed-stage beta| = {np.nanmax(np.abs(beta[0] - ref)):.2e}",
              flush=True)
    disc, cont = ape_specs(X_list, names)
    ape_names = [s[0] for s in disc] + [n for _, n in cont]
    ape_pt = np.full((K, len(ape_names)), np.nan)
    if use_ape:
        for k in range(K):
            cl = fit["clusters"][k]
            st = ec.build_ape_cluster(X_list, FF_list, cl["school_index"])
            a, _ = ec.cluster_APE(st, cl["beta"], cl["school_fe"], cl["prob_npl"],
                                  discrete_specs=disc, continuous_covs=cont)
            ape_pt[k] = [a[nm] for nm in ape_names]

    per = int(np.ceil(B / workers))
    jobs = [(str(run), K, labels, per, SEED + w, use_ape) for w in range(workers)]
    t0 = time.time()
    with Pool(workers) as pool:
        parts = pool.map(_boot_chunk, jobs)
    bb = np.concatenate([q["beta"] for q in parts])[:B]
    ba = np.concatenate([q["ape"] for q in parts])[:B]
    bw = np.concatenate([q["ape_weighted"] for q in parts])[:B] if use_ape else None
    wts = np.asarray(parts[0]["weights"], dtype=float)
    failed = np.concatenate([q["failed"] for q in parts])[:B]
    np.savez_compressed(run / "bias" / f"draws_K{K}.npz", beta=bb, ape=ba, failed=failed,
                        ape_weighted=bw if bw is not None else np.zeros(0), weights=wts,
                        beta_hat=beta, ape_hat=ape_pt, names=np.array(names),
                        ape_names=np.array(ape_names))
    print(f"[K={K}] bootstrap B={len(bb)} failed={int(failed.sum())} "
          f"NPL cap hits={int(sum(q['hit_cap'].sum() for q in parts))} "
          f"({time.time() - t0:.0f}s)", flush=True)

    rows = []

    def add(kind, k, nm, point, draws):
        inf = ec.bootstrap_inference(np.array(point), np.asarray(draws))
        raw, sd, bias = float(inf["raw"]), float(inf["boot_sd"]), float(inf["median_bias"])
        lo, hi = float(inf["lower"]), float(inf["upper"])
        sig_raw = bool(abs(raw) > 1.96 * sd) if np.isfinite(sd) and sd > 0 else None
        sig_deb = bool((lo > 0) or (hi < 0)) if np.isfinite(lo) and np.isfinite(hi) else None
        rows.append({"K": K, "cluster": k + 1, "kind": kind, "name": nm, "raw": raw,
                     "boot_sd": sd, "bias": bias, "bias_over_sd": bias / sd if sd else None,
                     "bias_pct_of_raw": 100 * bias / raw if raw else None,
                     "debiased": float(inf["debiased"]), "ci_lo": lo, "ci_hi": hi,
                     "raw_lo": raw - 1.96 * sd, "raw_hi": raw + 1.96 * sd,
                     "sig_raw": sig_raw, "sig_debiased": sig_deb,
                     "sig_changes": (sig_raw != sig_deb) if None not in (sig_raw, sig_deb) else None,
                     "n_valid": int(inf["n_valid"])})

    for k in range(K):
        for j, nm in enumerate(names):
            add("coef", k, nm, beta[k, j], bb[:, k, j])
        if use_ape:
            for j, nm in enumerate(ape_names):
                add("ape", k, nm, ape_pt[k, j], ba[:, k, j])
    if use_ape and K > 1:  # school-share-weighted APE over clusters (cluster index 0 in the table)
        for j, nm in enumerate(ape_names):
            add("ape_weighted", -1, nm, float(wts @ ape_pt[:, j]), bw[:, j])
    return {"K": K, "G": G, "N": int(sum(len(y) for y in y_list)), "B": int(len(bb)),
            "failed": int(failed.sum()), "sizes": group.sum(axis=0).astype(int).tolist(),
            "workers": int(workers), "weights": wts.tolist(),
            "rows": rows}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--also_k2", action="store_true")
    ap.add_argument("--no_ape", action="store_true")
    a = ap.parse_args(argv)
    run = Path(a.run)
    meta = json.loads((run / "observed.json").read_text())
    out = run / "bias"
    out.mkdir(exist_ok=True)
    models = [(1, None)]
    if meta["observed"]["K_selected"] == 2 or a.also_k2:
        models.append((2, meta["observed"]["labels2"]))
    allrows = []
    for K, labels in models:
        res = one_model(run, K, labels, a.B, a.workers, not a.no_ape)
        res.update({"n_bar": meta["n_bar"], "K_selected": meta["observed"]["K_selected"],
                    "group_sizes": meta["group_sizes"]})
        rht.write_json(out / f"bias_K{K}.json", res)
        allrows += res["rows"]
    df = pd.DataFrame(allrows)
    df.to_csv(out / "bias_table.csv", index=False)
    pd.set_option("display.width", 220)
    print(df[["K", "cluster", "kind", "name", "raw", "boot_sd", "bias", "bias_over_sd", "debiased",
              "ci_lo", "ci_hi", "sig_raw", "sig_debiased"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
