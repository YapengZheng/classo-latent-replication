"""Pre-specified robustness checks of a ``generic_homtest.py`` run.

Every run below uses the code path of ``generic_homtest.py observed``
(``empirical_robustness.classo_path`` with the driver's protocol); only the item
named by the check changes.  Nothing in the numerical core is modified.

Checks (subcommand ``singles``; one JSON each in OUT/):
  rep           baseline rerun through this script (code check; must equal observed.json)
  lam0.05/0.2   C-Lasso tuning c_rho (the code's ``lam``; baseline 0.1)
  start_mean    C-Lasso started at the cross-village mean of the village-level NPL
  start_median  estimates / at their coordinatewise median (baseline: zero start)
  fs_half       first-step NPL started at CCP = 0.5 for everyone
  fs_seed1      first-step NPL with the placeholder column from RandomState(1)
  drop5small    without the 5 smallest groups
Subcommand ``subsamples``: random 90% subsamples of the groups (seed s:
``np.sort(RandomState(s).choice(G, size=round(0.9 G), replace=False))``).
Subcommand ``build-contextual``: nodes.csv with the friends' averages of the covariates.
Subcommand ``summarize``: OUT/robust_summary.json and the tables.

Agreement with the baseline K = 2 partition = number of groups in both runs with the
same label after matching the labels to the baseline (``align_labels``).  Cluster 1 of
the baseline = the cluster with the smaller ``--order_by`` coefficient (default ``shg``).

Usage (python -I -X utf8):
    generic_robust.py singles    --run RUN --out OUT [--workers 7] [--only a,b]
    generic_robust.py subsamples --run RUN --out OUT [--seeds 1:50] [--workers 8]
    generic_robust.py build-contextual --nodes N.csv --edges E.csv --out_dir DIR
    generic_robust.py summarize  --run RUN --out OUT [--ctx_run RUN6]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import pickle
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import generic_homtest as gh  # noqa: E402  (sets the path of the empirical routines)

ec, er, rht = gh.ec, gh.er, gh.rht
P = gh.PROTOCOL

SINGLES = ["lam0.05", "lam0.2", "start_mean", "start_median", "fs_half", "fs_seed1",
           "drop5small", "rep"]
DESCRIPTION = {
    "rep": "baseline rerun through generic_robust.py (code check)",
    "lam0.05": "C-Lasso tuning c_rho = 0.05 (baseline 0.1)",
    "lam0.2": "C-Lasso tuning c_rho = 0.2 (baseline 0.1)",
    "start_mean": "C-Lasso started at the cross-group mean of the group-level NPL estimates",
    "start_median": "C-Lasso started at the cross-group median of the group-level NPL estimates",
    "fs_half": "first-step NPL started at CCP = 0.5 for every individual",
    "fs_seed1": "first-step NPL with the U(0,1) placeholder from RandomState(1)",
    "drop5small": "without the 5 smallest groups",
}
N_DROP_SMALL = 5
SUB_FRAC = 0.9


# ---------------------------------------------------------------------------
# Baseline run and first step
# ---------------------------------------------------------------------------

def load_context(run: str, order_by: str, smoke: bool = False) -> dict:
    run = Path(run)
    meta = json.loads((run / "observed.json").read_text())
    with open(run / "inputs.pkl", "rb") as f:
        inp = pickle.load(f)
    names = meta["names"]
    j = names.index(order_by)
    lab = np.asarray(meta["observed"]["labels2"], dtype=int)
    b2 = np.asarray(meta["observed"]["post_b"]["2"], dtype=float)
    first = int(np.argmin(b2[:, j]))  # baseline cluster 1 = smaller order_by coefficient
    ctx = {"meta": meta, "names": names, "j_order": j, "order_by": order_by,
           "y_list": inp["y_list"], "cov_list": inp["cov_list"], "FF_list": inp["FF_list"],
           "group_ids": [str(g) for g in inp["group_ids"]],
           "base_labels": lab, "base_first": first, "base_b2": b2,
           "seed_ccp": int(meta["settings"]["seed_ccp"]), "K_max": int(meta["settings"]["K_max"])}
    if smoke:  # quick code test only: 12 groups, K <= 2, two C-Lasso sweeps
        m = 12
        for k in ("y_list", "cov_list", "FF_list", "group_ids"):
            ctx[k] = ctx[k][:m]
        ctx["base_labels"] = lab[:m]
        ctx["K_max"] = 2
        P["R"] = 2
    return ctx


def first_step_default(ctx: dict, seed: int):
    """The driver's first step: placeholder column from RandomState(seed), in group order."""
    rs = np.random.RandomState(seed)
    ph = [rs.uniform(0, 1, len(y)) for y in ctx["y_list"]]
    X_list, fs = rht.first_step(ctx["y_list"], ctx["cov_list"], ctx["FF_list"], ph,
                                P["npl_tol"], P["npl_max_iter"])
    return X_list, fs, ph


def prob_est_from_ccp(y_l, C, FF_l, prob0, tol, max_iter):
    """First-step NPL of one group from given starting CCPs.

    Copy of the loop of ``empirical_core.prob_est_full`` (same design [1, peer,
    covariates], same column selection, same stopping rule); only the starting CCPs
    are an argument.  Returns ``(peer_term (T, 1), info)``."""
    y_l = np.asarray(y_l)
    n = len(y_l)
    X_aug = np.column_stack((np.ones((n, 1)), np.zeros(n), np.asarray(C, dtype=float)))
    m = X_aug.shape[1]
    inv_idx = np.array([0] + list(range(2, m)))
    inv_keep, Q = ec._select_columns(X_aug[:, inv_idx])
    base_mask = np.ones(m, dtype=bool)
    base_mask[inv_idx] = inv_keep
    counters = {"peer_dropped": 0}

    def fit_ccp() -> np.ndarray:
        mask = base_mask.copy()
        mask[1] = ec._column_kept(X_aug[:, 1], Q)
        if not mask[1]:
            counters["peer_dropped"] += 1
        Xd = X_aug if mask.all() else X_aug[:, mask]
        prob_fit = ec.smd.Logit(y_l, Xd).fit(disp=0, maxiter=20)
        return prob_fit.predict(Xd).reshape((n, 1))

    prob = np.asarray(prob0, dtype=float).reshape((n, 1)).copy()
    NF = np.sum(FF_l, axis=1)
    NF = np.where(NF == 0, 1, NF)
    invNF = (1 / NF).reshape((n, 1))
    iter_count, gap, status, n_fail = 0, np.inf, None, 0
    while (gap > tol) and (iter_count < max_iter):
        iter_count += 1
        X_aug[:, 1] = (FF_l @ prob * invNF).reshape((n,))
        try:
            prob_new = fit_ccp()
        except Exception:
            n_fail += 1
            status = "fit_failed"
            break
        gap = float(np.max(np.abs(prob_new - prob)))
        prob = prob_new
    if status is None:
        status = "converged" if gap <= tol else "cap"
    info = {"stage": "first_step", "n_iter": int(iter_count), "status": status,
            "converged": status == "converged", "hit_cap": status == "cap",
            "fit_failed": status == "fit_failed", "final_gap": float(gap),
            "n_fit_fail": int(n_fail), "initial_fit_failed": False,
            "n_fits_peer_dropped": int(counters["peer_dropped"])}
    return FF_l @ prob * invNF, info


def default_start_ccp(y_l, C, u):
    """Starting CCPs of ``prob_est_full`` (logit on [1, placeholder, covariates]);
    None when that fit raises (the core then uses its fallbacks)."""
    n = len(y_l)
    X_aug = np.column_stack((np.ones((n, 1)), np.asarray(u, dtype=float),
                             np.asarray(C, dtype=float)))
    m = X_aug.shape[1]
    inv_idx = np.array([0] + list(range(2, m)))
    inv_keep, Q = ec._select_columns(X_aug[:, inv_idx])
    mask = np.ones(m, dtype=bool)
    mask[inv_idx] = inv_keep
    mask[1] = ec._column_kept(X_aug[:, 1], Q)
    Xd = X_aug if mask.all() else X_aug[:, mask]
    try:
        return ec.smd.Logit(np.asarray(y_l), Xd).fit(disp=0, maxiter=20).predict(Xd).reshape((n, 1))
    except Exception:
        return None


def first_step_half(ctx: dict):
    """First step from CCP = 0.5, plus the check that the copied loop reproduces
    ``prob_est_full`` from the default start."""
    X_def, fs_def, ph = first_step_default(ctx, ctx["seed_ccp"])
    diffs, n_checked = [], 0
    X_list, fs = [], []
    for g, (y, C, F) in enumerate(zip(ctx["y_list"], ctx["cov_list"], ctx["FF_list"])):
        T = len(y)
        p0 = default_start_ccp(y, C, ph[g])
        if p0 is not None:
            peer, _ = prob_est_from_ccp(y, C, F, p0, P["npl_tol"], P["npl_max_iter"])
            diffs.append(float(np.max(np.abs(np.asarray(peer).reshape(T) - X_def[g][:, 0]))))
            n_checked += 1
        peer, info = prob_est_from_ccp(y, C, F, np.full(T, 0.5), P["npl_tol"], P["npl_max_iter"])
        X_list.append(np.insert(np.asarray(C, dtype=float), 0, np.asarray(peer).reshape(T), axis=1))
        fs.append(info)
    extra = {"loop_copy_check": {"n_groups_checked": n_checked,
                                 "max_abs_diff_peer_term": max(diffs) if diffs else None},
             "max_abs_diff_peer_term_vs_default": float(max(
                 np.max(np.abs(a[:, 0] - b[:, 0])) for a, b in zip(X_list, X_def)))}
    return X_list, fs, extra


def apply_peer_filter(X_list):
    keep = []
    for g, X in enumerate(X_list):
        m = float(np.mean(X[:, 0]))
        if not ((m <= P["peer_lo"]) or (m >= P["peer_hi"])):
            keep.append(g)
    return np.asarray(keep, dtype=int)


# ---------------------------------------------------------------------------
# One path and its description
# ---------------------------------------------------------------------------

def run_path(y_list, X_list, FF_list, lam: float, K_max: int, b_init=None, tag: str = "") -> dict:
    """``rht.second_step`` (C-Lasso, classification, post-classification NPL, IC) with
    the driver's protocol; ``lam`` and ``b_init`` are the only free items."""
    gh.apply_protocol()
    ec.reset_npl_log()
    n0 = len(ec.PNL_LOG)
    path = er.classo_path(y_list, X_list, FF_list, K_values=tuple(range(1, K_max + 1)),
                          lam_c=lam, rho_c=P["rho_c"], R=P["R"], tol=P["classo_tol"],
                          b_init=b_init, verbose=True, tag=tag)
    path["pnl_log"] = [dict(r) for r in ec.PNL_LOG[n0:]]
    return path


def describe_labels(lab2, b2, sizes2, base_lab, base_first: int, j_order: int) -> dict:
    """Agreement with the baseline partition and the K = 2 clusters in two orders."""
    lab2 = np.asarray(lab2, dtype=int)
    base_lab = np.asarray(base_lab, dtype=int)
    b2 = np.asarray(b2, dtype=float).copy()
    sizes2 = [int(s) for s in sizes2]
    split = min(sizes2) > 0
    for k in range(2):
        if sizes2[k] == 0:
            b2[k] = np.nan
    aligned, mapping = er.align_labels(lab2, base_lab, 2)  # mapping[run label] = baseline label
    n_agree = int(np.sum(aligned == base_lab))
    r1 = int(np.where(mapping == base_first)[0][0])
    r2 = 1 - r1
    cross = [[int(np.sum((base_lab == bl) & (aligned == al))) for al in (base_first, 1 - base_first)]
             for bl in (base_first, 1 - base_first)]

    def cl(r):
        return {"n_groups": sizes2[r], "peer": float(b2[r, 0]), "order_coef": float(b2[r, j_order]),
                "beta": b2[r].tolist()}

    out = {"split": bool(split), "n_common": int(len(lab2)), "n_agree": n_agree,
           "agree_share": n_agree / len(lab2), "ARI": er.adjusted_rand_index(lab2, base_lab),
           "crosstab_baseline_rows_run_cols": cross,
           "matched": {"cluster1": cl(r1), "cluster2": cl(r2)},
           "labels2_matched_to_baseline": aligned.tolist()}
    if split:
        s1 = int(np.argmin(b2[:, j_order]))
        s2 = 1 - s1
        out["ordered_by_coef"] = {"cluster1": cl(s1), "cluster2": cl(s2)}
        out["peer_larger_in_first"] = bool(b2[s1, 0] > b2[s2, 0])
        out["ordering_equals_matching"] = bool(s1 == r1)
    return out


def describe_path(path: dict, keep, ctx: dict) -> dict:
    G, N, p = path["G"], path["n_obs"], path["p"]
    nbar = N / G
    Ks = path["K_values"]
    F = {K: path["loglik2"][K] for K in Ks}
    out = {"G": G, "N": N, "p": p, "n_bar": nbar, "lam_c": path["lam_c"],
           "lambda1": path["lambda1"], "rho": path["rho"], "n_ic": path["n_ic"],
           "K_selected": path["K_selected"], "F": F, "IC": {K: path["IC"][K] for K in Ks},
           "fit_gain_D": {K: nbar * (F[1] - F[K]) for K in Ks},
           "penalty_one_cluster_units": path["rho"] * p * nbar,
           "sizes": {K: path["sizes"][K] for K in Ks},
           "post_b": {K: np.asarray(path["post_b"][K], dtype=float) for K in Ks},
           "seconds": path["seconds"], "npl": path["npl"],
           "classo_outer": [{"K": r["K"], "iterations": r["iterations"],
                             "converged": r["converged"]} for r in path["pnl_log"]],
           "groups_kept_index": [int(g) for g in keep],
           "groups_kept_ids": [ctx["group_ids"][g] for g in keep]}
    lab2 = er.labels_from_group(path["groups"][2])
    out["labels2"] = lab2.tolist()
    out["K2"] = describe_labels(lab2, path["post_b"][2], path["sizes"][2],
                                ctx["base_labels"][np.asarray(keep, dtype=int)],
                                ctx["base_first"], ctx["j_order"])
    return out


def _header(ctx: dict, name: str, description: str) -> dict:
    return {"check": name, "description": description,
            "created": datetime.now(timezone.utc).isoformat(), "command": " ".join(sys.argv),
            "protocol": dict(P), "code_sha256": rht.code_hashes(),
            "baseline_cluster1": {"label": ctx["base_first"], "order_by": ctx["order_by"],
                                  "beta": ctx["base_b2"][ctx["base_first"]].tolist()},
            "baseline_cluster2": {"label": 1 - ctx["base_first"],
                                  "beta": ctx["base_b2"][1 - ctx["base_first"]].tolist()}}


# ---------------------------------------------------------------------------
# Single runs
# ---------------------------------------------------------------------------

def _single(job) -> str:
    run, out, name, order_by, smoke = job
    t0 = time.time()
    out = Path(out)
    ctx = load_context(run, order_by, smoke)
    G0 = len(ctx["y_list"])
    keep = np.arange(G0)
    lam, b_init, extra = P["lam"], None, {}

    if name == "fs_half":
        X_list, fs, extra = first_step_half(ctx)
    elif name == "fs_seed1":
        X_list, fs, _ = first_step_default(ctx, 1)
        X_def, _, _ = first_step_default(ctx, ctx["seed_ccp"])
        extra = {"max_abs_diff_peer_term_vs_default": float(max(
            np.max(np.abs(a[:, 0] - b[:, 0])) for a, b in zip(X_list, X_def)))}
    else:
        X_list, fs, _ = first_step_default(ctx, ctx["seed_ccp"])
    fs_summary = rht.first_step_summary(fs, X_list, ctx["y_list"], (P["peer_lo"], P["peer_hi"]))
    if name in ("fs_half", "fs_seed1"):
        keep = apply_peer_filter(X_list)
        extra["first_step_iterations"] = [int(r["n_iter"]) for r in fs]
        extra["first_step_status"] = [r["status"] for r in fs]

    if name.startswith("lam"):
        lam = float(name[3:])
    elif name in ("start_mean", "start_median"):
        est, info = er.per_school_estimates(ctx["y_list"], X_list, ctx["FF_list"])
        ok = np.all(np.isfinite(est), axis=1)
        v = (np.mean(est[ok], axis=0) if name == "start_mean" else np.median(est[ok], axis=0))
        M = ec.classo_metric_matrix(X_list, P["classo_metric"])
        v_m = M @ v  # the C-Lasso works on M b
        b_init = lambda K, G, p: np.tile(v_m.reshape(1, p, 1), (G, 1, K))  # noqa: E731
        extra = {"start_vector": dict(zip(ctx["names"], v.tolist())),
                 "start_vector_scaled": v_m.tolist(), "M_diag": np.diag(M).tolist(),
                 "n_groups_used": int(ok.sum()), "n_groups_not_used": int((~ok).sum()),
                 "n_groups_extreme_gt10": int(info["extreme"].sum()),
                 "group_estimates": est.tolist(),
                 "start_mean_all_coefs": np.mean(est[ok], axis=0).tolist(),
                 "start_median_all_coefs": np.median(est[ok], axis=0).tolist()}
    elif name == "drop5small":
        sizes = np.array([len(y) for y in ctx["y_list"]])
        n_drop = 2 if smoke else N_DROP_SMALL
        drop = np.sort(np.argsort(sizes, kind="stable")[:n_drop])
        keep = np.setdiff1d(np.arange(G0), drop)
        extra = {"dropped_index": drop.tolist(),
                 "dropped_ids": [ctx["group_ids"][g] for g in drop],
                 "dropped_sizes": sizes[drop].tolist(),
                 "dropped_baseline_labels": ctx["base_labels"][drop].tolist()}

    path = run_path([ctx["y_list"][g] for g in keep], [X_list[g] for g in keep],
                    [ctx["FF_list"][g] for g in keep], lam, ctx["K_max"], b_init, tag=name)
    res = describe_path(path, keep, ctx)
    rec = {**_header(ctx, name, DESCRIPTION[name]), "smoke": bool(smoke),
           "first_step": fs_summary, "extra": extra, "result": res}
    if name == "rep":
        obs = ctx["meta"]["observed"]
        rec["replication"] = {
            "max_abs_IC_diff": float(max(abs(res["IC"][K] - obs["IC"][str(K)]) for K in res["IC"])),
            "labels2_identical": bool(res["labels2"] == list(obs["labels2"])[:len(res["labels2"])]),
            "max_abs_post_b2_diff": float(np.max(np.abs(
                np.asarray(res["post_b"][2]) - np.asarray(obs["post_b"]["2"]))))}
    rec["seconds"] = time.time() - t0
    rht.write_json(out / f"{name}.json", rec)
    k2 = res["K2"]
    return (f"[{name}] K_sel={res['K_selected']} sizes2={res['sizes'][2]} "
            f"agree={k2['n_agree']}/{k2['n_common']} ({rec['seconds']:.0f}s)")


def cmd_singles(a) -> None:
    from multiprocessing import Pool
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = a.only.split(",") if a.only else SINGLES
    for nm in names:
        if nm not in SINGLES:
            raise SystemExit(f"unknown check {nm!r}")
    jobs = [(a.run, a.out, nm, a.order_by, a.smoke) for nm in names
            if a.overwrite or not (out / f"{nm}.json").exists()]
    if not jobs:
        print("[singles] nothing to do", flush=True)
        return
    t0 = time.time()
    with Pool(min(a.workers, len(jobs))) as pool:
        for msg in pool.imap_unordered(_single, jobs, chunksize=1):
            print(msg, flush=True)
    print(f"[singles] {len(jobs)} runs in {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------
# Subsamples of the groups
# ---------------------------------------------------------------------------

_CTX: dict = {}


def subsample_keep(G: int, seed: int) -> np.ndarray:
    n_keep = int(round(SUB_FRAC * G))
    return np.sort(np.random.RandomState(seed).choice(G, size=n_keep, replace=False))


def _subsample(job) -> str:
    run, out, seed, order_by, smoke = job
    f = Path(out) / "subsamples" / f"sub_{seed:03d}.json"
    lock = f.with_suffix(".lock")
    if f.exists():
        return f"[sub {seed}] exists"
    try:
        os.close(os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return f"[sub {seed}] claimed by another process"
    t0 = time.time()
    key = (run, order_by, smoke)
    if key not in _CTX:
        ctx = load_context(run, order_by, smoke)
        ctx["X_list"], ctx["fs"], _ = first_step_default(ctx, ctx["seed_ccp"])
        _CTX[key] = ctx
    ctx = _CTX[key]
    G0 = len(ctx["y_list"])
    keep = subsample_keep(G0, seed)
    path = run_path([ctx["y_list"][g] for g in keep], [ctx["X_list"][g] for g in keep],
                    [ctx["FF_list"][g] for g in keep], P["lam"], ctx["K_max"], None,
                    tag=f"sub {seed}")
    res = describe_path(path, keep, ctx)
    rec = {**_header(ctx, f"sub_{seed:03d}", "random 90% subsample of the groups"),
           "smoke": bool(smoke), "seed": int(seed), "n_keep": int(len(keep)),
           "dropped_index": np.setdiff1d(np.arange(G0), keep).tolist(), "result": res,
           "seconds": time.time() - t0}
    rht.write_json(f, rec)
    try:
        os.remove(lock)
    except OSError:
        pass
    k2 = res["K2"]
    return (f"[sub {seed}] K_sel={res['K_selected']} sizes2={res['sizes'][2]} "
            f"agree={k2['n_agree']}/{k2['n_common']} ({rec['seconds']:.0f}s)")


def cmd_subsamples(a) -> None:
    from multiprocessing import Pool
    out = Path(a.out)
    (out / "subsamples").mkdir(parents=True, exist_ok=True)
    s0, s1 = (int(v) for v in a.seeds.split(":"))
    jobs = [(a.run, a.out, s, a.order_by, a.smoke) for s in range(s0, s1 + 1)]
    t0 = time.time()
    with Pool(min(a.workers, len(jobs))) as pool:
        for msg in pool.imap_unordered(_subsample, jobs, chunksize=1):
            print(msg, flush=True)
    print(f"[subsamples] done in {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------
# Contextual covariates
# ---------------------------------------------------------------------------

def cmd_build_contextual(a) -> None:
    nodes = pd.read_csv(a.nodes)
    edges = pd.read_csv(a.edges)
    cov = [c for c in nodes.columns if c not in ("group", "id", "y")]
    new = [f"f_{c}" for c in cov]
    W = np.zeros((len(nodes), len(cov)))
    egrp = {g: d for g, d in edges.groupby("group")}
    n_nolink = 0
    for g, d in nodes.groupby("group", sort=True):
        idx = d.index.to_numpy()
        pos = {v: i for i, v in enumerate(d["id"].tolist())}
        T = len(d)
        F = np.zeros((T, T))
        e = egrp.get(g)
        if e is not None:  # same rule as generic_homtest.read_inputs
            for s, t in zip(e["src"].tolist(), e["dst"].tolist()):
                if s in pos and t in pos and s != t:
                    F[pos[s], pos[t]] = 1.0
        deg = F.sum(axis=1)
        n_nolink += int((deg == 0).sum())
        W[idx] = (F @ d[cov].to_numpy(dtype=float)) / np.where(deg == 0, 1, deg)[:, None]
    out = nodes.copy()
    for j, c in enumerate(new):
        out[c] = W[:, j]
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    out.to_csv(od / "nodes.csv", index=False)
    shutil.copyfile(a.edges, od / "edges.csv")
    rep = {"created": datetime.now(timezone.utc).isoformat(), "command": " ".join(sys.argv),
           "source_nodes": str(Path(a.nodes).resolve()), "source_edges": str(Path(a.edges).resolve()),
           "source_nodes_sha256": rht.sha256_file(Path(a.nodes)),
           "source_edges_sha256": rht.sha256_file(Path(a.edges)),
           "N": int(len(out)), "G": int(out["group"].nunique()), "covariates": cov + new,
           "n_individuals_without_links": n_nolink,
           "means": {c: float(out[c].mean()) for c in cov + new},
           "min_within_group_sd": {c: float(out.groupby("group")[c].std().min()) for c in cov + new}}
    rht.write_json(od / "build_report.json", rep)
    print(json.dumps(rht.jsonable(rep), indent=1), flush=True)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _row(name: str, res: dict) -> dict:
    k2 = res["K2"]
    m = k2["matched"]
    r = {"check": name, "G": res["G"], "N": res["N"], "K_selected": res["K_selected"]}
    for K in sorted(res["IC"], key=int):
        r[f"IC{K}"] = res["IC"][K]
    for K in sorted(res["F"], key=int):
        r[f"F{K}"] = res["F"][K]
    for K in sorted(res["fit_gain_D"], key=int):
        if int(K) > 1:
            r[f"D{K}"] = res["fit_gain_D"][K]
    r.update({"penalty": res["penalty_one_cluster_units"],
              "n_c1": m["cluster1"]["n_groups"], "n_c2": m["cluster2"]["n_groups"],
              "n_agree": k2["n_agree"], "n_common": k2["n_common"],
              "peer_c1": m["cluster1"]["peer"], "peer_c2": m["cluster2"]["peer"],
              "coef_c1": m["cluster1"]["order_coef"], "coef_c2": m["cluster2"]["order_coef"]})
    return r


def _ctx_summary(run6: Path, ctx: dict) -> dict:
    meta = json.loads((run6 / "observed.json").read_text())
    with open(run6 / "inputs.pkl", "rb") as f:
        ids6 = [str(g) for g in pickle.load(f)["group_ids"]]
    obs = meta["observed"]
    names = meta["names"]
    pos = {g: i for i, g in enumerate(ctx["group_ids"])}
    common6 = [i for i, g in enumerate(ids6) if g in pos]
    base = ctx["base_labels"][[pos[ids6[i]] for i in common6]]
    lab2 = np.asarray(obs["labels2"], dtype=int)[common6]
    b2 = np.asarray(obs["post_b"]["2"], dtype=float)
    j = names.index(ctx["order_by"])
    k2 = describe_labels(lab2, b2, obs["sizes"]["2"], base, ctx["base_first"], j)
    _, mapping = er.align_labels(lab2, base, 2)
    r1 = int(np.where(mapping == ctx["base_first"])[0][0])  # S6 label matched to baseline cluster 1
    nbar = meta["n_bar"]
    F = {K: obs["F"][K] for K in obs["F"]}
    out = {"run": str(run6), "G": meta["G"], "N": meta["N"], "p": meta["p"], "names": names,
           "dropped_groups": meta["dropped_groups"], "first_step": meta["first_step"],
           "K_selected": obs["K_selected"], "F": F, "IC": obs["IC"], "sizes": obs["sizes"],
           "fit_gain_D": {K: nbar * (F["1"] - F[K]) for K in F},
           "penalty_one_cluster_units": meta["penalty_one_cluster_units"],
           "K1_beta_raw": dict(zip(names, meta["null_model"]["beta"])),
           "K2": k2, "K2_beta_raw_matched": {
               "cluster1": dict(zip(names, b2[r1].tolist())),
               "cluster2": dict(zip(names, b2[1 - r1].tolist()))},
           "bias": {}}
    for K in (1, 2, 3, 4):
        f = run6 / "bias" / f"bias_K{K}.json"
        if not f.exists():
            continue
        bj = json.loads(f.read_text())
        rows = [r for r in bj["rows"] if r["kind"] == "coef"]
        tab = {}
        for r in rows:
            c = r["cluster"]  # 1-based index of the run's own label
            if K == 2:
                key = "cluster1" if (c - 1) == r1 else "cluster2"
            else:
                key = f"cluster{c}"
            tab.setdefault(key, {})[r["name"]] = {k: r[k] for k in (
                "raw", "boot_sd", "bias", "debiased", "ci_lo", "ci_hi", "sig_raw", "sig_debiased",
                "n_valid")}
        out["bias"][f"K{K}"] = {"B": bj["B"], "failed": bj["failed"], "sizes": bj["sizes"],
                                "coef": tab}
    f = run6 / "summary.json"
    if f.exists():
        s = json.loads(f.read_text())
        out["homogeneity_test"] = {k: s[k] for k in (
            "B_ok", "B_failed", "D2_observed", "D2_null", "p_value_D2",
            "null_freq_IC_selects_K_ge_2", "coefficient_gaps")}
    return out


def cmd_summarize(a) -> None:
    out = Path(a.out)
    ctx = load_context(a.run, a.order_by)
    summ = {"created": datetime.now(timezone.utc).isoformat(), "run": str(Path(a.run).resolve()),
            "order_by": ctx["order_by"],
            "baseline": {"G": ctx["meta"]["G"], "N": ctx["meta"]["N"],
                         "K_selected": ctx["meta"]["observed"]["K_selected"],
                         "IC": ctx["meta"]["observed"]["IC"], "F": ctx["meta"]["observed"]["F"],
                         "penalty_one_cluster_units": ctx["meta"]["penalty_one_cluster_units"],
                         "cluster1": {"n_groups": int(np.sum(ctx["base_labels"] == ctx["base_first"])),
                                      "beta": dict(zip(ctx["names"], ctx["base_b2"][ctx["base_first"]].tolist()))},
                         "cluster2": {"n_groups": int(np.sum(ctx["base_labels"] != ctx["base_first"])),
                                      "beta": dict(zip(ctx["names"], ctx["base_b2"][1 - ctx["base_first"]].tolist()))}},
            "singles": {}, "missing": []}
    rows = []
    for nm in SINGLES:
        f = out / f"{nm}.json"
        if not f.exists():
            summ["missing"].append(nm)
            continue
        rec = json.loads(f.read_text())
        r = _row(nm, rec["result"])
        r["seconds"] = rec["seconds"]
        rows.append(r)
        summ["singles"][nm] = {**r, "description": rec["description"],
                               "first_step": rec["first_step"],
                               "classo_outer": rec["result"]["classo_outer"],
                               "sizes": rec["result"]["sizes"],
                               "crosstab": rec["result"]["K2"]["crosstab_baseline_rows_run_cols"],
                               "extra": {k: v for k, v in rec["extra"].items()
                                         if k not in ("group_estimates", "first_step_iterations",
                                                      "first_step_status")}}
        if "replication" in rec:
            summ["singles"][nm]["replication"] = rec["replication"]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    if rows:
        print(pd.DataFrame(rows).round(6).to_string(index=False), flush=True)

    files = sorted((out / "subsamples").glob("sub_*.json")) if (out / "subsamples").exists() else []
    if files:
        recs = [json.loads(f.read_text()) for f in files]
        per = []
        for rec in recs:
            res = rec["result"]
            k2 = res["K2"]
            row = {"seed": rec["seed"], "n_keep": rec["n_keep"], "K_selected": res["K_selected"],
                   "sizes2": res["sizes"]["2"], "split": k2["split"], "n_agree": k2["n_agree"],
                   "agree_share": k2["agree_share"],
                   "D2": res["fit_gain_D"]["2"], "penalty": res["penalty_one_cluster_units"],
                   "seconds": rec["seconds"]}
            if k2["split"]:
                o = k2["ordered_by_coef"]
                row.update({"peer_first": o["cluster1"]["peer"], "peer_second": o["cluster2"]["peer"],
                            "coef_first": o["cluster1"]["order_coef"],
                            "coef_second": o["cluster2"]["order_coef"],
                            "n_first": o["cluster1"]["n_groups"], "n_second": o["cluster2"]["n_groups"],
                            "peer_larger_in_first": k2["peer_larger_in_first"],
                            "ordering_equals_matching": k2["ordering_equals_matching"],
                            "peer_matched_c1": k2["matched"]["cluster1"]["peer"],
                            "peer_matched_c2": k2["matched"]["cluster2"]["peer"],
                            "coef_matched_c1": k2["matched"]["cluster1"]["order_coef"],
                            "coef_matched_c2": k2["matched"]["cluster2"]["order_coef"]})
            per.append(row)
        df = pd.DataFrame(per).sort_values("seed")
        sp = df[df["split"]]
        ks = df["K_selected"].tolist()

        def q(v):
            v = np.asarray(v, dtype=float)
            return {"mean": float(v.mean()), "min": float(v.min()), "median": float(np.median(v)),
                    "max": float(v.max())}

        summ["subsamples"] = {
            "n": int(len(df)), "seeds": df["seed"].tolist(),
            "K_selected_counts": {int(K): int(ks.count(K)) for K in (1, 2, 3, 4)},
            "agree_share": q(df["agree_share"]), "n_agree": q(df["n_agree"]),
            "n_split": int(len(sp)),
            "n_peer_larger_in_first": int(sp["peer_larger_in_first"].sum()),
            "n_ordering_equals_matching": int(sp["ordering_equals_matching"].sum()),
            "peer_first": q(sp["peer_first"]), "peer_second": q(sp["peer_second"]),
            "coef_first": q(sp["coef_first"]), "coef_second": q(sp["coef_second"]),
            "D2": q(df["D2"]), "penalty": q(df["penalty"]),
            "per_subsample": per}
        df.to_csv(out / "subsamples.csv", index=False)
        print(df.drop(columns=["seconds"]).round(4).to_string(index=False), flush=True)
        print(json.dumps(rht.jsonable({k: v for k, v in summ["subsamples"].items()
                                       if k != "per_subsample"}), indent=1), flush=True)
    else:
        summ["missing"].append("subsamples")

    if a.ctx_run and (Path(a.ctx_run) / "observed.json").exists():
        summ["contextual"] = _ctx_summary(Path(a.ctx_run), ctx)
        print(json.dumps(rht.jsonable(summ["contextual"]), indent=1), flush=True)
    else:
        summ["missing"].append("contextual")
    rht.write_json(out / "robust_summary.json", summ)
    print(f"[summarize] {out / 'robust_summary.json'}; missing: {summ['missing']}", flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("singles", "subsamples", "summarize"):
        s = sub.add_parser(name)
        s.add_argument("--run", required=True, help="baseline run folder of generic_homtest.py")
        s.add_argument("--out", required=True)
        s.add_argument("--order_by", default="shg",
                       help="covariate whose coefficient orders the two clusters")
        if name == "singles":
            s.add_argument("--workers", type=int, default=7)
            s.add_argument("--only", default=None)
            s.add_argument("--overwrite", action="store_true")
            s.add_argument("--smoke", action="store_true", help="code test only")
        elif name == "subsamples":
            s.add_argument("--workers", type=int, default=8)
            s.add_argument("--seeds", default="1:50")
            s.add_argument("--smoke", action="store_true", help="code test only")
        else:
            s.add_argument("--ctx_run", default=None)
    s = sub.add_parser("build-contextual")
    s.add_argument("--nodes", required=True)
    s.add_argument("--edges", required=True)
    s.add_argument("--out_dir", required=True)
    a = ap.parse_args(argv)
    {"singles": cmd_singles, "subsamples": cmd_subsamples, "summarize": cmd_summarize,
     "build-contextual": cmd_build_contextual}[a.cmd](a)


if __name__ == "__main__":
    main()
