"""The paper's empirical protocol on any multi-group network dataset.

Applies, unchanged, the procedure of Section 5 of the paper to a dataset given
in a standard format, so that every candidate dataset is judged by the SAME
pre-specified rule:

  1. first-step NPL per group (``empirical_core.prob_est_full``);
  2. scaled C-Lasso (``within_diag``) from the zero start for K = 2..K_max,
     nearest-centre classification, post-classification NPL with group effects;
  3. IC with the plain rule lambda = (1/4) log(log n) / n, n = N / G
     (eq. (10) of the paper; no kappa floor), c_rho = 0.1 in the C-Lasso penalty;
  4. parametric-bootstrap test of slope homogeneity (``run_homogeneity_test``):
     y* ~ Bernoulli(P_hat) from the homogeneous fit, the WHOLE procedure rerun in
     every draw, statistic D2 = (N/G) [F(1) - F(2)].

Nothing here is tuned to a dataset.  The numerical routines are those of
``empirical_core.py`` (imported, not copied).

Input format
------------
nodes.csv : one row per individual; columns ``group``, ``id``, ``y`` (0/1), then
            the covariates (every other column, numeric, no missing values).
edges.csv : one row per directed link; columns ``group``, ``src``, ``dst``
            (``src`` names ``dst``).  For an undirected network give both
            directions.  Links to ids not in nodes.csv are ignored (counted).

Sample rules (fixed): groups with fewer than ``--min_group_size`` members (10,
as in the paper), with a constant outcome, or whose first-step mean peer term is
outside (0.001, 0.999) (no usable links; the paper's filter) are dropped.

Subcommands
-----------
  observed   statistics on the data and the null model
  draws      bootstrap draws [start, stop) (one JSON per draw; resumable)
  run-draws  draws 0..B-1 on a local process pool
  summarize  p-values from the draws on disk -> summary.json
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
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EMP = HERE  # the numerical routines are in this folder
if str(EMP) not in sys.path:
    sys.path.insert(0, str(EMP))

import solver_choice  # noqa: E402,F401  (MOSEK unless CLASSO_SOLVER is set)
import empirical_core as ec  # noqa: E402
import empirical_robustness as er  # noqa: E402
import run_homogeneity_test as rht  # noqa: E402

er.set_core(ec)

PROTOCOL = {"n_rule": "mean", "classo_metric": "within_diag", "kappa": 0.0,
            "lam": 0.1, "rho_c": 0.25, "R": 100, "classo_tol": 1e-3,
            "npl_tol": ec.NPL_TOL, "npl_max_iter": ec.NPL_MAX_ITER,
            "peer_lo": 0.001, "peer_hi": 0.999}


def apply_protocol() -> None:
    er.N_RULE, er.CLASSO_METRIC, er.KAPPA = (PROTOCOL["n_rule"], PROTOCOL["classo_metric"],
                                             PROTOCOL["kappa"])


def step_args(K_max: int) -> SimpleNamespace:
    return SimpleNamespace(K_max=K_max, lam=PROTOCOL["lam"], rho_c=PROTOCOL["rho_c"],
                           R=PROTOCOL["R"], classo_tol=PROTOCOL["classo_tol"])


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def read_inputs(nodes_csv: Path, edges_csv: Path, min_group_size: int) -> dict:
    nodes = pd.read_csv(nodes_csv)
    edges = pd.read_csv(edges_csv)
    for c in ("group", "id", "y"):
        if c not in nodes.columns:
            raise SystemExit(f"nodes.csv lacks column {c!r}")
    for c in ("group", "src", "dst"):
        if c not in edges.columns:
            raise SystemExit(f"edges.csv lacks column {c!r}")
    cov_names = [c for c in nodes.columns if c not in ("group", "id", "y")]
    if not cov_names:
        raise SystemExit("no covariates")
    if nodes[["y"] + cov_names].isna().any().any():
        raise SystemExit("missing values in y or the covariates")
    if not set(np.unique(nodes["y"])) <= {0, 1}:
        raise SystemExit("y must be 0/1")
    if nodes.duplicated(["group", "id"]).any():
        raise SystemExit("duplicated (group, id)")
    nodes = nodes.sort_values(["group", "id"]).reset_index(drop=True)
    egrp = {g: d for g, d in edges.groupby("group")}

    y_list, cov_list, FF_list, ids, dropped = [], [], [], [], []
    n_edges_in = n_edges_out = 0
    for g, d in nodes.groupby("group", sort=True):
        T = len(d)
        y = d["y"].to_numpy().astype(np.int64)
        if T < min_group_size:
            dropped.append({"group": str(g), "n": int(T), "reason": "min_group_size"})
            continue
        if y.min() == y.max():
            dropped.append({"group": str(g), "n": int(T), "reason": "constant_outcome"})
            continue
        pos = {v: i for i, v in enumerate(d["id"].tolist())}
        F = np.zeros((T, T))
        e = egrp.get(g)
        if e is not None:
            for s, t in zip(e["src"].tolist(), e["dst"].tolist()):
                if s in pos and t in pos and s != t:
                    F[pos[s], pos[t]] = 1.0
                    n_edges_in += 1
                else:
                    n_edges_out += 1
        y_list.append(y)
        cov_list.append(d[cov_names].to_numpy(dtype=float))
        FF_list.append(F)
        ids.append(str(g))
    return {"y_list": y_list, "cov_list": cov_list, "FF_list": FF_list, "group_ids": ids,
            "cov_names": cov_names, "dropped": dropped,
            "n_edge_rows_used": int(n_edges_in), "n_edge_rows_ignored": int(n_edges_out)}


def network_stats(FF_list) -> dict:
    deg = np.concatenate([F.sum(axis=1) for F in FF_list])
    indeg = np.concatenate([F.sum(axis=0) for F in FF_list])
    return {"mean_out_degree": float(deg.mean()), "share_no_out_links": float((deg == 0).mean()),
            "max_in_degree": float(indeg.max()), "max_out_degree": float(deg.max())}


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def cmd_observed(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    apply_protocol()
    ec.reset_npl_log()
    d = read_inputs(Path(a.nodes), Path(a.edges), a.min_group_size)
    y_list, cov_list, FF_list, ids = d["y_list"], d["cov_list"], d["FF_list"], d["group_ids"]

    rs = np.random.RandomState(a.seed_ccp)
    ph = [rs.uniform(0, 1, len(y)) for y in y_list]
    X_list, fs = rht.first_step(y_list, cov_list, FF_list, ph, PROTOCOL["npl_tol"],
                                PROTOCOL["npl_max_iter"])
    keep = []
    for g, X in enumerate(X_list):
        m = float(np.mean(X[:, 0]))
        if (m <= PROTOCOL["peer_lo"]) or (m >= PROTOCOL["peer_hi"]):
            d["dropped"].append({"group": ids[g], "n": int(len(y_list[g])),
                                 "reason": "first_step_peer_filter", "mean_peer": m})
        else:
            keep.append(g)
    y_list = [y_list[g] for g in keep]
    cov_list = [cov_list[g] for g in keep]
    FF_list = [FF_list[g] for g in keep]
    X_list = [X_list[g] for g in keep]
    fs = [fs[g] for g in keep]
    ids = [ids[g] for g in keep]
    sizes = [len(y) for y in y_list]
    G, N, p = len(y_list), int(sum(sizes)), X_list[0].shape[1]
    names = ["peer"] + d["cov_names"]
    print(f"[data] G={G} N={N} p={p} n_bar={N / G:.1f} dropped={len(d['dropped'])} "
          f"({time.time() - t0:.0f}s)", flush=True)
    if G < 4:
        raise SystemExit("fewer than 4 groups left")

    t = time.time()
    obs = rht.second_step(y_list, X_list, FF_list, step_args(a.K_max), verbose=True, tag="observed")
    st = rht.statistics(obs, G, N)
    pen = obs["rho"] * p * (N / G)  # IC penalty of one extra cluster in units of 1/n_bar
    print(f"[observed] IC={ {K: round(v, 6) for K, v in obs['IC'].items()} } "
          f"K_sel={obs['K_selected']} D2={st['D2']:.4f} (penalty {pen:.4f}) "
          f"sizes2={obs['sizes'][2]} peer_gap={st['peer_gap']:.4f} ({time.time() - t:.0f}s)",
          flush=True)

    homo = ec.hat_IC_full(y_list, X_list, FF_list, np.ones((G, 1)), 1, obs["rho"],
                          tol=PROTOCOL["npl_tol"], max_iter=PROTOCOL["npl_max_iter"])
    p_null = np.asarray(homo["prob_list"][0], dtype=float).reshape(-1)
    if p_null.shape[0] != N:
        raise SystemExit("null CCP vector has the wrong length")
    c0 = homo["clusters"][0]

    with open(out / "inputs.pkl", "wb") as f:
        pickle.dump({"y_list": y_list, "cov_list": cov_list, "FF_list": FF_list,
                     "group_ids": ids, "sizes": sizes, "p_null": p_null}, f)
    yall = np.hstack(y_list)
    meta = {
        "created": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "protocol": PROTOCOL,
        "settings": {"K_max": a.K_max, "min_group_size": a.min_group_size,
                     "seed_ccp": a.seed_ccp},
        "code_sha256": rht.code_hashes(),
        "inputs": {"nodes": str(Path(a.nodes).resolve()), "edges": str(Path(a.edges).resolve()),
                   "nodes_sha256": rht.sha256_file(Path(a.nodes)),
                   "edges_sha256": rht.sha256_file(Path(a.edges))},
        "G": G, "N": N, "p": p, "names": names, "n_bar": N / G,
        "group_sizes": {"min": int(min(sizes)), "median": float(np.median(sizes)),
                        "max": int(max(sizes))},
        "outcome_mean": float(yall.mean()),
        "network": network_stats(FF_list),
        "edge_rows": {"used": d["n_edge_rows_used"], "ignored": d["n_edge_rows_ignored"]},
        "dropped_groups": d["dropped"],
        "first_step": rht.first_step_summary(fs, X_list, y_list,
                                             (PROTOCOL["peer_lo"], PROTOCOL["peer_hi"])),
        "penalty_one_cluster_units": pen,
        "observed": {**{k: obs[k] for k in ("K_values", "F", "IC", "K_selected", "sizes",
                                             "lambda1", "rho", "n_ic", "seconds")},
                     "post_b": obs["post_b"], "labels2": obs["labels"][2], **st},
        "null_model": {"beta": homo["post_beta_est"][0], "n_iter": c0["n_iter"],
                       "status": c0["status"]},
        "seconds": time.time() - t0,
    }
    rht.write_json(out / "observed.json", meta)
    print(f"[null] beta={dict(zip(names, np.round(homo['post_beta_est'][0], 4)))}", flush=True)
    print(f"[done] {out / 'observed.json'} ({time.time() - t0:.0f}s)", flush=True)


def _draw_range(out_dir: str, start: int, stop: int, seed_base: int, K_max_draws: int,
                overwrite: bool = False) -> int:
    apply_protocol()
    out = Path(out_dir)
    meta = json.loads((out / "observed.json").read_text())
    with open(out / "inputs.pkl", "rb") as f:
        inp = pickle.load(f)
    sizes = inp["sizes"]
    p_null = rht.split_by_school(inp["p_null"], sizes)
    cov_list, FF_list = inp["cov_list"], inp["FF_list"]
    G, N = meta["G"], meta["N"]
    draws_dir = out / "draws"
    draws_dir.mkdir(exist_ok=True)
    args = step_args(K_max_draws)
    done = 0
    for b in range(start, stop):
        f = draws_dir / f"draw_{b:05d}.json"
        if f.exists() and not overwrite:
            continue
        t0 = time.time()
        seed = int(seed_base) + b
        rec = {"draw": b, "seed": seed}
        try:
            ec.reset_npl_log()
            rs = np.random.RandomState(seed)
            y_star = [rs.binomial(1, pg).astype(np.int64) for pg in p_null]
            ph = [rs.uniform(0, 1, len(y)) for y in y_star]
            X_star, fs = rht.first_step(y_star, cov_list, FF_list, ph, PROTOCOL["npl_tol"],
                                        PROTOCOL["npl_max_iter"])
            res = rht.second_step(y_star, X_star, FF_list, args)
            st = rht.statistics(res, G, N)
            rec.update({"failed": False, "F": res["F"], "IC": res["IC"],
                        "K_selected": res["K_selected"], "sizes": res["sizes"],
                        "post_b": res["post_b"], "rho": res["rho"], **st,
                        "n_constant_y": int(sum(y.min() == y.max() for y in y_star))})
        except Exception as exc:  # recorded and excluded by summarize
            rec.update({"failed": True, "error": f"{type(exc).__name__}: {exc}"})
        rec["seconds"] = time.time() - t0
        rht.write_json(f, rec)
        done += 1
        msg = (f"FAILED {rec['error']}" if rec["failed"] else
               f"D2={rec['D2']:.4f} K_sel={rec['K_selected']} sizes2={rec['sizes'][2]}")
        print(f"[draw {b}] {msg} ({rec['seconds']:.0f}s)", flush=True)
    return done


def cmd_draws(a) -> None:
    _draw_range(a.out, a.start, a.stop, a.seed_base, a.K_max_draws, a.overwrite)


def _one(job):
    return _draw_range(*job)


def cmd_run_draws(a) -> None:
    from multiprocessing import Pool
    jobs = [(a.out, b, b + 1, a.seed_base, a.K_max_draws, False) for b in range(a.B)]
    t0 = time.time()
    with Pool(a.workers) as pool:
        n = sum(pool.imap_unordered(_one, jobs, chunksize=1))
    print(f"[run-draws] {n} new draws in {time.time() - t0:.0f}s", flush=True)
    cmd_summarize(a)


def cmd_summarize(a) -> None:
    out = Path(a.out)
    meta = json.loads((out / "observed.json").read_text())
    obs, p, names = meta["observed"], meta["p"], meta["names"]
    recs = [json.loads(f.read_text()) for f in sorted((out / "draws").glob("draw_*.json"))]
    ok = [r for r in recs if not r["failed"]]
    D2 = np.array([r["D2"] for r in ok], dtype=float)
    pen = meta["penalty_one_cluster_units"]

    def absgap(b2, split):
        if not split:
            return np.zeros(p)
        return np.abs(np.diff(np.asarray(b2, dtype=float), axis=0)[0])

    ng = np.array([absgap(r["post_b2_sorted"], r["split"]) for r in ok])
    og = absgap(obs["post_b2_sorted"], obs["split"])
    summ = {
        "G": meta["G"], "N": meta["N"], "p": p, "n_bar": meta["n_bar"],
        "B_ok": len(ok), "B_failed": len(recs) - len(ok),
        "K_selected": obs["K_selected"], "IC": obs["IC"], "sizes_K2": obs["sizes"]["2"],
        "D2_observed": obs["D2"], "penalty_one_cluster_units": pen,
        "D2_null": rht._quant(D2), "p_value_D2": rht._pval(D2, obs["D2"]),
        "null_freq_IC_selects_K_ge_2": float(np.mean(D2 > pen)) if len(D2) else None,
        "homogeneous_beta": dict(zip(names, meta["null_model"]["beta"])),
        "K2_post_b_sorted_by_peer": obs["post_b2_sorted"],
        "coefficient_gaps": [{"coefficient": names[j], "gap_observed": float(og[j]),
                              "gap_null_q95": float(np.quantile(ng[:, j], 0.95)) if len(ng) else None,
                              "p_gap": rht._pval(ng[:, j], float(og[j])) if len(ng) else None}
                             for j in range(p)],
    }
    rht.write_json(out / "summary.json", summ)
    print(json.dumps(rht.jsonable(summ), indent=1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("observed")
    s.add_argument("--nodes", required=True)
    s.add_argument("--edges", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--K_max", type=int, default=4)
    s.add_argument("--min_group_size", type=int, default=10)
    s.add_argument("--seed_ccp", type=int, default=0)
    for name in ("draws", "run-draws"):
        s = sub.add_parser(name)
        s.add_argument("--out", required=True)
        s.add_argument("--seed_base", type=int, default=100000)
        s.add_argument("--K_max_draws", type=int, default=2,
                       help="D2 needs K = 1, 2 only")
        if name == "draws":
            s.add_argument("--start", type=int, required=True)
            s.add_argument("--stop", type=int, required=True)
            s.add_argument("--overwrite", action="store_true")
        else:
            s.add_argument("--B", type=int, default=199)
            s.add_argument("--workers", type=int, default=16)
    s = sub.add_parser("summarize")
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    {"observed": cmd_observed, "draws": cmd_draws, "run-draws": cmd_run_draws,
     "summarize": cmd_summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
