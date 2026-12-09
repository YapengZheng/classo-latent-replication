"""Savings application with one peer effect per type of relationship (Appendix D of the paper).

Model: the paper's equation (1) with M peer averages,

    Y_ig = 1{ mu_g + X_ig' beta_g + sum_m (W^{g,m} P_g)_i * beta_bar^m_g >= eps_ig },

where W^{g,m} is the row-normalised network of the links of type m (zero rows for respondents
without links of that type).

The procedure is the paper's.  The routines below follow ``empirical_core.prob_est_full``,
``_npl_fit`` / ``_npl_core``, ``hat_IC_full`` and ``cluster_parametric_bootstrap`` line by line,
with the single peer column replaced by M columns.  The C-Lasso and the classification are the
core's (``classo_classify``), which take any regressor matrix.  The core is imported, not edited.

Specs
  all     one type, the network of Section 5.  A check: it must reproduce the run of Section 5.
  kin     two types: relatives (``adj_rel``) and the other links of the network of Section 5.
  gender  two types: male friends and female friends (Add Health; the two networks are built by
          ``applications/addhealth/peer_types.py``).

Subcommands
  observed   first step, C-Lasso path for K = 1..K_max, IC, post-classification estimates
  bias       bootstrap of Algorithm 2 with the assignment held fixed (K = 1 and K = 2)
  check      compare the ``all`` spec with the run folder of Section 5

Usage:
  python multi_type_peers.py observed --s3 <run> --types <types.pkl> --spec kin --out <out>
  python multi_type_peers.py bias --out <out> [--B 1000 --workers 20]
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
import statsmodels.api as sm
import statsmodels.discrete.discrete_model as smd
from scipy.sparse import block_diag as sp_block_diag
from scipy.sparse import csr_matrix, diags

HERE = Path(__file__).resolve().parent
EMP = HERE  # the numerical routines are in this folder
for _p in (str(EMP), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import empirical_core as ec  # noqa: E402
import empirical_robustness as er  # noqa: E402
import run_homogeneity_test as rht  # noqa: E402
import generic_homtest as gh  # noqa: E402

er.set_core(ec)
SEED = 2024
TYPE_NAMES = {"all": ["peer"], "kin": ["peer_rel", "peer_other"],
              "gender": ["peer_male", "peer_female"]}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def row_normalise(A) -> csr_matrix:
    A = csr_matrix(A, dtype=float)
    d = np.asarray(A.sum(axis=1)).reshape(-1)
    d = np.where(d == 0, 1.0, d)
    return csr_matrix(diags(1.0 / d) @ A)


def load_inputs(s3: Path, types_pkl: Path, spec: str) -> dict:
    with open(s3 / "run" / "inputs.pkl", "rb") as f:
        inp = pickle.load(f)
    y_list = [np.asarray(y).astype(np.int64) for y in inp["y_list"]]
    cov_list = [np.asarray(C, dtype=float) for C in inp["cov_list"]]
    FF_list = [np.asarray(F, dtype=float) for F in inp["FF_list"]]
    if spec == "all":
        A_lists = [[csr_matrix(F)] for F in FF_list]
    elif spec == "kin":
        with open(types_pkl, "rb") as f:
            tp = pickle.load(f)
        if [str(g) for g in tp["group_ids"]] != [str(g) for g in inp["group_ids"]]:
            raise SystemExit("types.pkl and inputs.pkl list different villages")
        A_lists = []
        for g, F in enumerate(FF_list):
            rel = tp["A"]["rel"][g].toarray()
            if rel.shape != F.shape or (rel > F).any():
                raise SystemExit(f"village {inp['group_ids'][g]}: adj_rel is not inside the S3 network")
            A_lists.append([csr_matrix(rel), csr_matrix(F - rel)])
    elif spec == "gender":
        with open(types_pkl, "rb") as f:
            tp = pickle.load(f)
        if [str(g) for g in tp["group_ids"]] != [str(g) for g in inp["group_ids"]]:
            raise SystemExit("types.pkl and inputs.pkl list different groups")
        A_lists = []
        for g, F in enumerate(FF_list):
            male, female = tp["A"]["male"][g].toarray(), tp["A"]["female"][g].toarray()
            if male.shape != F.shape or not np.array_equal((male + female) > 0, F > 0):
                raise SystemExit(f"group {g}: the two networks do not add up to the network of the run")
            A_lists.append([csr_matrix(male), csr_matrix(female)])
    else:
        raise SystemExit(f"unknown spec {spec!r}")
    W_lists = [[row_normalise(A) for A in As] for As in A_lists]
    return {"y_list": y_list, "cov_list": cov_list, "FF_list": FF_list, "A_lists": A_lists,
            "W_lists": W_lists, "group_ids": [str(g) for g in inp["group_ids"]],
            "sizes": [len(y) for y in y_list], "M": len(W_lists[0]),
            "placeholders": inp.get("placeholders")}


def peers_of(W_list, prob: np.ndarray) -> np.ndarray:
    """(n, M) matrix of the peer averages of the CCPs ``prob`` (n,) or (n, 1)."""
    pr = np.asarray(prob, dtype=float).reshape(-1)
    return np.column_stack([np.asarray(W @ pr).reshape(-1) for W in W_list])


# ---------------------------------------------------------------------------
# First step (empirical_core.prob_est_full with M peer columns)
# ---------------------------------------------------------------------------

def first_step_one(y, C, W_list, u, tol, max_iter):
    n = len(y)
    base = np.column_stack([np.ones(n), C])            # intercept first, then the covariates
    keep, Q = ec._select_columns(base)
    dropped = [f"x{j}" for j in np.where(~keep)[0]]
    counters = {"peer_dropped": 0}

    def fit_ccp(P):
        pk = [j for j in range(P.shape[1]) if ec._column_kept(P[:, j], Q)]
        if len(pk) < P.shape[1]:
            counters["peer_dropped"] += 1
        Xd = np.column_stack([base[:, [0]], P[:, pk], base[:, 1:][:, keep[1:]]])
        return smd.Logit(y, Xd).fit(disp=0, maxiter=20).predict(Xd).reshape(n)

    n_fail, initial_fit_failed, initial_fallback = 0, False, None
    try:
        prob = fit_ccp(np.asarray(u, dtype=float).reshape(n, 1))   # the placeholder gives the start only
    except Exception:
        n_fail += 1
        initial_fit_failed = True
        try:
            Xd = base[:, keep]
            prob = smd.Logit(y, Xd).fit(disp=0, maxiter=20).predict(Xd).reshape(n)
            initial_fallback = "logit_without_peer"
        except Exception:
            n_fail += 1
            prob = np.full(n, float(np.mean(y)))
            initial_fallback = "mean_outcome"

    it, gap, status = 0, np.inf, None
    while (gap > tol) and (it < max_iter):
        it += 1
        try:
            prob_new = fit_ccp(peers_of(W_list, prob))
        except Exception:
            n_fail += 1
            status = "fit_failed"
            break
        gap = float(np.max(np.abs(prob_new - prob)))
        prob = prob_new
    if status is None:
        status = "converged" if gap <= tol else "cap"
    info = {"n_iter": int(it), "status": status, "final_gap": float(gap), "n_fit_fail": int(n_fail),
            "initial_fit_failed": initial_fit_failed, "initial_fallback": initial_fallback,
            "dropped_columns": dropped, "n_fits_peer_dropped": int(counters["peer_dropped"])}
    return peers_of(W_list, prob), info


def first_step(y_list, cov_list, W_lists, placeholders, tol, max_iter):
    X_list, info = [], []
    for y, C, Ws, u in zip(y_list, cov_list, W_lists, placeholders):
        P, inf = first_step_one(np.asarray(y), C, Ws, u, tol, max_iter)
        X_list.append(np.column_stack([P, C]))
        info.append(inf)
    return X_list, info


# ---------------------------------------------------------------------------
# Post-classification NPL (empirical_core._npl_fit / _npl_core with M peer columns)
# ---------------------------------------------------------------------------

def _selection(st: dict) -> dict:
    X, D, M = st["X"], st["dummies"], st["M"]
    G_k = D.shape[1]
    keep, Q = ec._select_columns(np.column_stack([D, X[:, M:]]))
    st["dum_keep"], st["cov_keep"], st["Q_inv"] = keep[:G_k], keep[G_k:], Q
    st["init_keep"] = ec._select_columns(X)[0]
    return st


def cluster_structure(X_list, W_lists, idx, M: int) -> dict:
    idx = np.asarray(idx, dtype=int)
    sizes = [X_list[g].shape[0] for g in idx]
    n = int(np.sum(sizes))
    D = np.zeros((n, len(idx)))
    i0 = 0
    for j, s in enumerate(sizes):
        D[i0:i0 + s, j] = 1
        i0 += s
    W = [csr_matrix(sp_block_diag([W_lists[g][m] for g in idx], format="csr")) for m in range(M)]
    return _selection({"this_group": idx, "sizes": sizes, "n": n, "M": M,
                       "X": np.vstack([X_list[g] for g in idx]), "W": W, "dummies": D})


def _npl_core(y, st, tol, max_iter, logit_maxiter=100) -> dict:
    X, W, M, n = st["X"], st["W"], st["M"], st["n"]
    p = X.shape[1]
    Q = st["Q_inv"]
    base_mask = np.concatenate([np.ones(M, dtype=bool), st["cov_keep"], st["dum_keep"]])
    init_keep = st["init_keep"]
    Xi = X if init_keep.all() else X[:, init_keep]
    initial_fit_failed = False
    try:
        prob = sm.Logit(y, Xi).fit(disp=0, maxiter=20).predict(Xi).reshape(-1)
    except Exception:
        initial_fit_failed = True
        try:
            Xc = X[:, M:][:, init_keep[M:]]
            prob = sm.Logit(y, Xc).fit(disp=0, maxiter=20).predict(Xc).reshape(-1)
        except Exception:
            prob = np.full(len(y), float(np.mean(y)))

    X_new = np.column_stack([peers_of(W, prob), X[:, M:], st["dummies"]])
    d_val, it, n_nonconv, n_fallback, n_peer_dropped = np.inf, 0, 0, 0, 0
    fit, mask = None, base_mask
    while (d_val > tol) and (it < max_iter):
        it += 1
        mask = base_mask.copy()
        for m in range(M):
            mask[m] = ec._column_kept(X_new[:, m], Q)
        if not mask[:M].all():
            n_peer_dropped += 1
        Xd = X_new if mask.all() else X_new[:, mask]
        model = sm.Logit(y, Xd, hasconst=True, check_rank=False)
        try:
            fit = model.fit(disp=0, maxiter=logit_maxiter, method="newton", skip_hessian=True)
            if not np.all(np.isfinite(fit.params)):
                raise FloatingPointError("non-finite Newton estimates")
        except Exception:
            n_fallback += 1
            fit = model.fit(disp=0, maxiter=logit_maxiter, method="bfgs", skip_hessian=True)
        if not fit.mle_retvals.get("converged", True):
            n_nonconv += 1
        prob_new = fit.predict(Xd).reshape(n)
        d_val = float(np.max(np.abs(prob_new - prob)))
        prob = prob_new
        X_new[:, :M] = peers_of(W, prob)

    params_red = np.asarray(fit.params, dtype=float)
    params = np.full(mask.shape[0], np.nan)
    params[mask] = params_red
    Xd = X_new if mask.all() else X_new[:, mask]
    sign_y = 2 * np.asarray(y) - 1
    neg_loglik = float(-np.sum(ec.log_logit(sign_y * (Xd @ params_red))))
    status = "converged" if d_val <= tol else "cap"
    return {"beta": params[:p].copy(), "school_fe": params[p:].copy(), "prob_npl": prob.copy(),
            "prob_out": fit.predict(Xd).reshape(len(y)), "neg_loglik": neg_loglik,
            "n_iter": int(it), "status": status, "hit_cap": status == "cap", "final_gap": float(d_val),
            "n_logit_nonconverged": int(n_nonconv), "n_newton_fallback": int(n_fallback),
            "initial_fit_failed": initial_fit_failed, "n_fits_peer_dropped": int(n_peer_dropped),
            "n_cov_dropped": int((~st["cov_keep"]).sum()), "n_dum_dropped": int((~st["dum_keep"]).sum())}


def npl_fit(y, st, tol, max_iter) -> dict:
    """Villages with all-0 or all-1 outcomes (possible in a bootstrap draw) are left out of
    the refits, as in ``empirical_core._npl_fit``."""
    sizes = np.asarray(st["sizes"], dtype=int)
    offs = np.concatenate([[0], np.cumsum(sizes)])
    y = np.asarray(y)
    y_means = np.add.reduceat(y.astype(float), offs[:-1]) / sizes
    sep = (y_means == 0) | (y_means == 1)
    if not sep.any():
        out = _npl_core(y, st, tol, max_iter)
        out["n_separated_schools"] = 0
        return out
    if sep.all():
        raise ValueError("every village of the cluster has all-0 or all-1 outcomes")
    ks = ~sep
    keep = np.repeat(ks, sizes)
    sub = _selection({"this_group": st["this_group"][ks], "sizes": [int(v) for v in sizes[ks]],
                      "n": int(keep.sum()), "M": st["M"], "X": st["X"][keep],
                      "W": [csr_matrix(W[keep][:, keep]) for W in st["W"]],
                      "dummies": st["dummies"][keep][:, ks]})
    out = _npl_core(y[keep], sub, tol, max_iter)
    fe = np.where(y_means > 0.5, np.inf, -np.inf)
    fe[ks] = out["school_fe"]
    p_npl, p_out = y.astype(float).copy(), y.astype(float).copy()
    p_npl[keep], p_out[keep] = out["prob_npl"], out["prob_out"]
    out.update(school_fe=fe, prob_npl=p_npl, prob_out=p_out, n_separated_schools=int(sep.sum()))
    return out


def post_fit(y_list, X_list, W_lists, group, M, tol, max_iter) -> dict:
    """Post-classification NPL of every cluster; F = 2 * (-loglik) / N."""
    group = np.asarray(group)
    K, p = group.shape[1], X_list[0].shape[1]
    N = int(sum(len(y) for y in y_list))
    beta = np.zeros((K, p))
    nll, probs, clusters = 0.0, [], [None] * K
    for k in range(K):
        idx = np.where(group[:, k] == 1)[0]
        if len(idx) == 0:
            continue
        st = cluster_structure(X_list, W_lists, idx, M)
        fit = npl_fit(np.hstack([y_list[g] for g in idx]), st, tol, max_iter)
        beta[k] = fit["beta"]
        nll += fit["neg_loglik"]
        probs.append(fit["prob_out"])
        fit["school_index"] = idx
        clusters[k] = fit
    return {"F": 2.0 * nll / N, "post_b": beta, "probs": probs, "clusters": clusters}


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def _first(a, d):
    """The placeholder columns give the start of the first step only.  ``inputs.pkl`` may carry
    those of the run it comes from (Add Health); otherwise they are drawn here, group by group."""
    if d.get("placeholders") is not None:
        ph = [np.asarray(u, dtype=float) for u in d["placeholders"]]
    else:
        rs = np.random.RandomState(a.seed_ccp)
        ph = [rs.uniform(0, 1, len(y)) for y in d["y_list"]]
    return first_step(d["y_list"], d["cov_list"], d["W_lists"], ph, ec.NPL_TOL, ec.NPL_MAX_ITER)


def cmd_observed(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    gh.apply_protocol()
    P = gh.PROTOCOL
    d = load_inputs(Path(a.s3), Path(a.types) if a.types else None, a.spec)
    y_list, M = d["y_list"], d["M"]
    G, N = len(y_list), int(sum(d["sizes"]))
    names = TYPE_NAMES[a.spec] + json.loads((Path(a.s3) / "run" / "observed.json").read_text())["names"][1:]
    X_list, fs = _first(a, d)
    p = X_list[0].shape[1]
    st = [r["status"] for r in fs]
    print(f"[first step] G={G} N={N} p={p} M={M} converged={st.count('converged')} cap={st.count('cap')} "
          f"fit_failed={st.count('fit_failed')} ({time.time() - t0:.0f}s)", flush=True)

    lambda1, rho, n_ic = er.tuning(y_list, P["lam"], P["rho_c"], p)
    gobs = er.group_obs_matrix(d["sizes"])
    res = {"F": {}, "IC": {}, "sizes": {}, "post_b": {}, "labels": {}, "seconds": {}, "npl": {}}
    probs1 = None
    for K in range(1, a.K_max + 1):
        t = time.time()
        if K == 1:
            grp = np.ones((G, 1))
        else:
            cl = ec.classo_classify(np.zeros((G, p, K)), y_list, X_list, gobs, K, lambda1, P["R"],
                                    P["classo_tol"], metric=P["classo_metric"])
            grp = np.asarray(cl["group"]).astype(bool)
        pf = post_fit(y_list, X_list, d["W_lists"], grp, M, ec.NPL_TOL, ec.NPL_MAX_ITER)
        if K == 1:
            probs1 = pf["probs"][0]
        res["F"][K] = pf["F"]
        res["IC"][K] = pf["F"] + rho * p * (K - 1)
        res["sizes"][K] = np.asarray(grp).sum(axis=0).astype(int).tolist()
        res["post_b"][K] = pf["post_b"]
        if K > 1:
            res["labels"][K] = er.labels_from_group(grp)
        res["npl"][K] = [None if c is None else {k: c[k] for k in ("n_iter", "status", "final_gap",
                         "n_newton_fallback", "n_fits_peer_dropped", "n_cov_dropped", "n_dum_dropped")}
                         for c in pf["clusters"]]
        res["seconds"][K] = time.time() - t
        print(f"[K={K}] F={pf['F']:.6f} IC={res['IC'][K]:.6f} sizes={res['sizes'][K]} "
              f"({res['seconds'][K]:.0f}s)", flush=True)
    Ks = sorted(res["IC"])
    res["K_selected"] = int(Ks[int(np.argmin([res["IC"][K] for K in Ks]))])

    # descriptive: links by type, and the within-village correlation of the peer averages (K = 1 CCPs)
    desc = {"types": TYPE_NAMES[a.spec]}
    deg = [np.concatenate([np.asarray(As[m].sum(axis=1)).reshape(-1) for As in d["A_lists"]]) for m in range(M)]
    desc["mean_links"] = [float(v.mean()) for v in deg]
    desc["n_no_links"] = [int((v == 0).sum()) for v in deg]
    desc["linked_pairs"] = [int(v.sum() // 2) for v in deg]
    if M > 1:
        pr = rht.split_by_school(probs1, d["sizes"])
        Z = np.vstack([peers_of(Ws, q) - peers_of(Ws, q).mean(axis=0) for Ws, q in zip(d["W_lists"], pr)])
        desc["within_village_corr_peer_averages"] = np.corrcoef(Z, rowvar=False).tolist()
        Z1 = np.vstack([X[:, :M] - X[:, :M].mean(axis=0) for X in X_list])
        desc["within_village_corr_first_step"] = np.corrcoef(Z1, rowvar=False).tolist()

    s3obs = json.loads((Path(a.s3) / "run" / "observed.json").read_text()).get("observed", {})
    if 2 in res["labels"] and s3obs.get("labels2") is not None:   # partition of the one-type run
        ref = np.asarray(s3obs["labels2"])
        lab = np.asarray(res["labels"][2])
        same = float(max(np.mean(lab == ref), np.mean(lab != ref)))
        desc["K2_agreement_with_S3"] = same
        desc["K2_n_villages_moved"] = int(round((1 - same) * G))
    meta = {"spec": a.spec, "names": names, "M": M, "G": G, "N": N, "p": p, "n_bar": N / G,
            "lambda1": lambda1, "rho": rho, "n_ic": n_ic, "protocol": P, "K_max": a.K_max,
            "seed_ccp": a.seed_ccp, "group_ids": d["group_ids"],
            "first_step": {"status": st, "n_fit_fail": [r["n_fit_fail"] for r in fs],
                           "n_fits_peer_dropped": [r["n_fits_peer_dropped"] for r in fs]},
            "observed": res, "descriptives": desc, "seconds": time.time() - t0,
            "command": " ".join(sys.argv)}
    rht.write_json(out / "observed.json", meta)
    with open(out / "state.pkl", "wb") as f:
        pickle.dump({"X_list": X_list, "s3": str(Path(a.s3).resolve()),
                     "types": str(Path(a.types).resolve()) if a.types else None, "spec": a.spec}, f)
    print(json.dumps(rht.jsonable({"K_selected": res["K_selected"], "IC": res["IC"],
                                   "post_b": res["post_b"], **desc}), indent=1), flush=True)


def _load_state(out: Path):
    meta = json.loads((out / "observed.json").read_text())
    with open(out / "state.pkl", "rb") as f:
        stt = pickle.load(f)
    d = load_inputs(Path(stt["s3"]), Path(stt["types"]) if stt["types"] else None, stt["spec"])
    return meta, d, stt["X_list"]


def _boot_chunk(job):
    out, K, labels, B, seed = job
    meta, d, X_list = _load_state(Path(out))
    G, M, p = len(d["y_list"]), d["M"], X_list[0].shape[1]
    group = np.ones((G, 1)) if K == 1 else er.group_from_labels(np.asarray(labels), K)
    fit = post_fit(d["y_list"], X_list, d["W_lists"], group, M, ec.NPL_TOL, ec.NPL_MAX_ITER)
    clusters = [np.where(group[:, k] == 1)[0] for k in range(K)]
    structs = [cluster_structure(X_list, d["W_lists"], c, M) for c in clusters]
    np.random.seed(seed)                       # the stream of cluster_parametric_bootstrap
    beta = np.zeros((B, K, p))
    failed = np.zeros(B, dtype=bool)
    hit_cap = np.zeros((B, K), dtype=bool)
    n_sep = np.zeros((B, K), dtype=int)
    for b in range(B):
        ys = [np.random.binomial(1, fit["probs"][k]) for k in range(K)]
        try:
            for k in range(K):
                r = npl_fit(np.asarray(ys[k]).reshape(-1), structs[k], ec.NPL_TOL, ec.NPL_MAX_ITER)
                beta[b, k] = r["beta"]
                hit_cap[b, k] = r["hit_cap"]
                n_sep[b, k] = r["n_separated_schools"]
        except Exception:
            failed[b] = True
            beta[b] = np.nan
    return {"beta": beta, "failed": failed, "hit_cap": hit_cap, "n_sep": n_sep,
            "beta_hat": fit["post_b"]}


def cmd_bias(a) -> None:
    from multiprocessing import Pool
    out = Path(a.out)
    meta = json.loads((out / "observed.json").read_text())
    names, obs = meta["names"], meta["observed"]
    (out / "bias").mkdir(exist_ok=True)
    models = [(1, None)]
    if "2" in obs["labels"]:
        models.append((2, obs["labels"]["2"]))
    rows = []
    for K, labels in models:
        per = int(np.ceil(a.B / a.workers))
        jobs = [(str(out), K, labels, per, SEED + w) for w in range(a.workers)]
        t0 = time.time()
        with Pool(a.workers) as pool:
            parts = pool.map(_boot_chunk, jobs)
        bb = np.concatenate([q["beta"] for q in parts])[:a.B]
        failed = np.concatenate([q["failed"] for q in parts])[:a.B]
        beta = np.asarray(parts[0]["beta_hat"], dtype=float)
        np.savez_compressed(out / "bias" / f"draws_K{K}.npz", beta=bb, failed=failed, beta_hat=beta,
                            names=np.array(names))
        print(f"[K={K}] B={len(bb)} failed={int(failed.sum())} "
              f"cap hits={int(sum(q['hit_cap'].sum() for q in parts))} "
              f"separated={int(sum(q['n_sep'].sum() for q in parts))} ({time.time() - t0:.0f}s)", flush=True)
        for k in range(K):
            for j, nm in enumerate(names):
                inf = ec.bootstrap_inference(np.array(beta[k, j]), bb[:, k, j])
                raw, sd = float(inf["raw"]), float(inf["boot_sd"])
                rows.append({"K": K, "cluster": k + 1, "kind": "coef", "name": nm, "raw": raw,
                             "boot_sd": sd, "bias": float(inf["median_bias"]),
                             "debiased": float(inf["debiased"]), "ci_lo": float(inf["lower"]),
                             "ci_hi": float(inf["upper"]), "raw_lo": raw - 1.96 * sd,
                             "raw_hi": raw + 1.96 * sd, "n_valid": int(inf["n_valid"])})
        M = meta["M"]
        if M > 1:   # sum of the peer effects of the types, and the contraction condition in the draws
            for k in range(K):
                s_hat, s_b = float(beta[k, :M].sum()), bb[:, k, :M].sum(axis=1)
                inf = ec.bootstrap_inference(np.array(s_hat), s_b)
                d_hat, d_b = float(beta[k, 0] - beta[k, 1]), bb[:, k, 0] - bb[:, k, 1]
                inf2 = ec.bootstrap_inference(np.array(d_hat), d_b)
                for nm, pt, i in (("peer_sum", s_hat, inf), ("peer_diff", d_hat, inf2)):
                    sd = float(i["boot_sd"])
                    rows.append({"K": K, "cluster": k + 1, "kind": "derived", "name": nm, "raw": pt,
                                 "boot_sd": sd, "bias": float(i["median_bias"]),
                                 "debiased": float(i["debiased"]), "ci_lo": float(i["lower"]),
                                 "ci_hi": float(i["upper"]), "raw_lo": pt - 1.96 * sd,
                                 "raw_hi": pt + 1.96 * sd, "n_valid": int(i["n_valid"])})
    df = pd.DataFrame(rows)
    df.to_csv(out / "bias" / "bias_table.csv", index=False)
    pd.set_option("display.width", 220)
    print(df[["K", "cluster", "name", "raw", "boot_sd", "bias", "debiased", "ci_lo", "ci_hi",
              "raw_lo", "raw_hi"]].round(4).to_string(index=False))


def cmd_check(a) -> None:
    """The one-type run against the S3 run folder."""
    out, s3 = Path(a.out), Path(a.s3)
    meta = json.loads((out / "observed.json").read_text())
    ref = json.loads((s3 / "run" / "observed.json").read_text())["observed"]
    with open(out / "state.pkl", "rb") as f:
        X_list = pickle.load(f)["X_list"]
    with open(s3 / "run" / "inputs.pkl", "rb") as f:
        inp = pickle.load(f)
    rs = np.random.RandomState(meta["seed_ccp"])
    ph = [rs.uniform(0, 1, len(y)) for y in inp["y_list"]]
    X_ref, _ = rht.first_step(inp["y_list"], inp["cov_list"], inp["FF_list"], ph, ec.NPL_TOL,
                              ec.NPL_MAX_ITER)
    print("first-step peer term, max abs difference:",
          max(float(np.max(np.abs(A - B))) for A, B in zip(X_list, X_ref)))
    o = meta["observed"]
    for K in sorted(ref["F"]):
        dF = abs(o["F"][K] - ref["F"][K])
        db = float(np.max(np.abs(np.asarray(o["post_b"][K], dtype=float) - np.asarray(ref["post_b"][K], dtype=float))))
        print(f"K={K}: |F - F_ref| = {dF:.2e}, max |post_b - ref| = {db:.2e}, sizes {o['sizes'][K]} "
              f"ref {ref['sizes'][K]}")
    print("labels K=2 equal:", bool((np.asarray(o["labels"]["2"]) == np.asarray(ref["labels2"])).all()))
    print("K selected:", o["K_selected"], "ref", ref["K_selected"])
    bt = out / "bias" / "bias_table.csv"
    if bt.exists():
        new = pd.read_csv(bt)
        old = pd.concat([pd.DataFrame(json.loads((s3 / "run" / "bias" / f"bias_K{K}.json").read_text())["rows"])
                         for K in (1, 2)])
        old = old[old.kind == "coef"]
        mg = new.merge(old, on=["K", "cluster", "name"], suffixes=("", "_ref"))
        for c in ("raw", "boot_sd", "debiased", "ci_lo", "ci_hi"):
            print(f"bootstrap table, max |{c} - ref| = {float(np.max(np.abs(mg[c] - mg[c + '_ref']))):.2e} "
                  f"({len(mg)} rows)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("observed")
    s.add_argument("--s3", required=True)
    s.add_argument("--types", default=None)
    s.add_argument("--spec", required=True, choices=sorted(TYPE_NAMES))
    s.add_argument("--out", required=True)
    s.add_argument("--K_max", type=int, default=4)
    s.add_argument("--seed_ccp", type=int, default=0)
    s = sub.add_parser("bias")
    s.add_argument("--out", required=True)
    s.add_argument("--B", type=int, default=1000)
    s.add_argument("--workers", type=int, default=20)
    s = sub.add_parser("check")
    s.add_argument("--out", required=True)
    s.add_argument("--s3", required=True)
    a = ap.parse_args(argv)
    {"observed": cmd_observed, "bias": cmd_bias, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
