"""Joint distance statistic of the K = 2 split, from the stored draws of generic_homtest.py.

    W = d' [Sigma (1/G_1 + 1/G_2)]^{-1} d,   d = theta_1 - theta_2,

with theta_k the post-classification estimates of the two clusters, G_k the numbers of groups
and Sigma = G * Cov*(theta_hat of the homogeneous model) over the null draws.  This is the
secondary statistic of run_homogeneity_test.py, with the same p-value
rule.  Its null distribution includes the classification step, because every draw reran the
whole procedure.  Nothing is estimated here.

Usage: python joint_distance.py --run <run folder with observed.json and draws/> [--out file.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def dist(d, sizes, Sigma) -> float:
    d = np.asarray(d, dtype=float)
    if not (np.all(np.isfinite(d)) and np.all(np.isfinite(Sigma)) and min(sizes) > 0):
        return float("nan")
    V = Sigma * (1.0 / sizes[0] + 1.0 / sizes[1])
    return float(d @ np.linalg.solve(V, d))


def pval(null: np.ndarray, obs: float) -> float:
    null = null[np.isfinite(null)]
    return float((1 + np.sum(null >= obs - 1e-12)) / (1 + len(null)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run = Path(a.run)
    o = json.loads((run / "observed.json").read_text())
    G, p, obs = o["G"], o["p"], o["observed"]
    recs = [json.loads(f.read_text()) for f in sorted((run / "draws").glob("draw_*.json"))]
    ok = [r for r in recs if not r["failed"]]
    th1 = np.array([np.asarray(r["post_b"]["1"], dtype=float).reshape(-1) for r in ok])
    th1 = th1[np.all(np.isfinite(th1), axis=1)]
    assert len(th1) >= 4 * p, "too few draws for the covariance"
    Sigma = G * np.cov(th1, rowvar=False)

    def W(r):
        if not r["split"]:
            return 0.0
        return dist(np.diff(np.asarray(r["post_b2_sorted"], dtype=float), axis=0)[0], r["sizes2_sorted"], Sigma)
    null = np.array([W(r) for r in ok])
    w_obs = W(obs)
    D2 = np.array([r["D2"] for r in ok], dtype=float)
    res = {"run": str(run), "B": len(ok), "failed": len(recs) - len(ok), "p": p, "G": G,
           "sizes2_sorted": obs["sizes2_sorted"], "W_observed": w_obs,
           "W_null": {"mean": float(np.nanmean(null)), "q50": float(np.nanquantile(null, 0.5)),
                      "q95": float(np.nanquantile(null, 0.95)), "q99": float(np.nanquantile(null, 0.99)),
                      "max": float(np.nanmax(null)), "n_nan": int(np.isnan(null).sum())},
           "p_value_W": pval(null, w_obs),
           "D2_observed": obs["D2"], "p_value_D2": pval(D2, obs["D2"]),
           "null_freq_no_split": float(np.mean([not r["split"] for r in ok]))}
    out = Path(a.out) if a.out else run / "joint_distance.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
