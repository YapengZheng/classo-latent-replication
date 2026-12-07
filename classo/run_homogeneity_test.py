"""Parametric-bootstrap test of slope homogeneity.

Null hypothesis: one cluster, theta_g = theta for every school (school fixed
effects unrestricted).  The test asks whether the K = 2 C-Lasso partition of
the Add Health schools fits better than splitting homogeneous schools would.

Null DGP (Algorithm 2 of the paper): the homogeneous NPL fit with school fixed
effects; y* ~ Bernoulli(P_hat), with P_hat the CCPs that the paper's bootstrap
draws from (``hat_IC_full(...)["prob_list"][0]``).

In every draw the WHOLE procedure is rerun on y*: the first-step NPL of every
school, C-Lasso for K = 2..K_max from the zero start, the nearest-centre
classification, the post-classification NPL with school effects, and the IC.
The bootstrap therefore reproduces both the incidental-parameter bias and the
classification step, which a bootstrap with the partition held fixed does not.

Pre-specified primary statistic (fixed before any bootstrap result was seen):
    D2 = (N / G) * [F(1) - F(2)],   F(K) = 2 * NLL(K) / N,
the fit gain of the K = 2 partition in units of 1/n_bar (n_bar = N / G).  It
does not depend on the IC penalty, and for any fixed penalty the IC prefers
K = 2 over K = 1 exactly when D2 exceeds a constant, so its p-value is the
p-value of "IC(1) > IC(2)" for every penalty rule.

Secondary statistics (reported, not used to decide):
  * the IC choice of K under several penalty rules (null frequency of K >= 2);
  * the K = 2 peer-effect gap |beta_bar_1 - beta_bar_2|;
  * a fixed-label Wald statistic of the K = 2 split,
        W = d' [Sigma (1/G_1 + 1/G_2)]^{-1} d,  d = theta_1 - theta_2,
    with Sigma = G * Cov*(theta_hat_homogeneous) from the null draws.  On the
    data its null distribution includes the classification step.

Subcommands
-----------
  observed   statistics on the data and the null model (run once, ~4 min)
  draws      bootstrap draws [start, stop) (resumable; one JSON per draw)
  summarize  p-values and tables from the draws found on disk

Seeds: draw b uses ``np.random.RandomState(seed_base + b)`` for y* and then for
the U(0,1) placeholder column of every school's first step (the loader's
convention, in school order).  The global numpy seed is never used by the
draws.  The first-step sample filter (mean peer term in (0.001, 0.999)) is not
re-applied in the draws: the test conditions on the analysis sample.

The savings application calls these routines through ``generic_homtest.py``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import empirical_core as ec  # noqa: E402
import empirical_robustness as er  # noqa: E402

er.set_core(ec)

CODE_FILES = [HERE / "empirical_core.py", HERE / "empirical_robustness.py", Path(__file__).resolve()]

# IC penalty rules evaluated offline: name -> (n convention, constant c).
# rho = c * log(log n) / n; IC(K) = F(K) + rho * p * (K - 1).
IC_RULES = {
    "Tmax_c0.25 (code)": ("T_max", 0.25),
    "nbar_c0.25": ("n_bar", 0.25),
    "harmonic_c0.25": ("harmonic", 0.25),
    "Tmax_c0.5": ("T_max", 0.5),
}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hashes() -> dict:
    # Line endings are normalised so Windows and Linux copies hash alike.
    out = {}
    for p in CODE_FILES:
        out[p.name] = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return out


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return None if not np.isfinite(v) else v
    if isinstance(o, float):
        return None if not np.isfinite(o) else o
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(obj), indent=1))
    os.replace(tmp, path)


def split_by_school(v: np.ndarray, sizes) -> list:
    offs = np.concatenate([[0], np.cumsum(sizes)])
    return [np.asarray(v[offs[g]:offs[g + 1]]) for g in range(len(sizes))]


def n_conventions(sizes) -> dict:
    sizes = np.asarray(sizes, dtype=float)
    return {"T_max": float(sizes.max()), "n_bar": float(sizes.mean()),
            "harmonic": float(len(sizes) / np.sum(1.0 / sizes))}


def rho_for(rule: tuple, nconv: dict) -> float:
    conv, c = rule
    n = nconv[conv]
    return float(c * np.log(np.log(n)) / n)


def select_K(F: dict, rho: float, p: int) -> int:
    Ks = sorted(F)
    ic = [F[K] + rho * p * (K - 1) for K in Ks]
    return int(Ks[int(np.argmin(ic))])


# ---------------------------------------------------------------------------
# Pipeline pieces
# ---------------------------------------------------------------------------

def load(args) -> dict:
    data = ec.load_empirical_data(args.data, min_group_size=args.min_group_size,
                                  seed=args.seed_ccp, peer_bounds=(args.peer_lo, args.peer_hi),
                                  tol=args.npl_tol, max_iter=args.npl_max_iter)
    data["cov_list"] = [np.asarray(X[:, 1:], dtype=float) for X in data["X_list"]]
    data["sizes"] = [len(y) for y in data["y_list"]]
    return data


def loader_placeholders(data: dict, seed_ccp: int) -> list:
    """The U(0,1) placeholder columns the loader drew for the retained schools.

    ``load_empirical_data`` seeds the global generator once and draws one
    placeholder per school with at least ``min_group_size`` students, in loop
    order, including schools the first-step filter drops later; the first step
    itself draws nothing.  ``data['firststep']`` lists those schools in order.
    """
    rs = np.random.RandomState(seed_ccp)  # same stream as np.random.seed(seed_ccp)
    out = []
    for rec in data["firststep"]:
        u = rs.uniform(0, 1, rec["n_students"])
        if rec["kept"]:
            out.append(u)
    return out


def first_step(y_list, cov_list, FF_list, placeholders, tol, max_iter):
    """First-step NPL of every school, as in ``load_empirical_data``.

    Returns ``(X_list, info_list)`` with the peer term in column 0 of X."""
    X_list, info = [], []
    for y, C, F, u in zip(y_list, cov_list, FF_list, placeholders):
        T = len(y)
        X_aug = np.insert(np.asarray(C, dtype=float), 0, u, axis=1)
        peer, inf = ec.prob_est_full(np.asarray(y), X_aug, F, tol=tol, max_iter=max_iter)
        X_list.append(np.insert(np.asarray(C, dtype=float), 0, np.asarray(peer).reshape(T), axis=1))
        info.append(inf)
    return X_list, info


def first_step_summary(info, X_list, y_list, peer_bounds) -> dict:
    st = [r["status"] for r in info]
    mean_peer = np.array([float(np.mean(X[:, 0])) for X in X_list])
    ybar = np.array([float(np.mean(y)) for y in y_list])
    return {"n_converged": int(sum(s == "converged" for s in st)),
            "n_cap": int(sum(s == "cap" for s in st)),
            "n_fit_failed": int(sum(s == "fit_failed" for s in st)),
            "n_initial_fit_failed": int(sum(bool(r["initial_fit_failed"]) for r in info)),
            "n_would_be_filtered": int(np.sum((mean_peer <= peer_bounds[0]) |
                                              (mean_peer >= peer_bounds[1]))),
            "n_constant_y": int(np.sum((ybar == 0) | (ybar == 1)))}


def second_step(y_list, X_list, FF_list, args, verbose=False, tag="") -> dict:
    """C-Lasso (zero start) + classification + post-classification NPL + IC."""
    path = er.classo_path(y_list, X_list, FF_list, K_values=tuple(range(1, args.K_max + 1)),
                          lam_c=args.lam, rho_c=args.rho_c, R=args.R, tol=args.classo_tol,
                          verbose=verbose, tag=tag)
    K_values = list(range(1, args.K_max + 1))
    return {
        "K_values": K_values,
        "F": {K: path["loglik2"][K] for K in K_values},
        "IC": {K: path["IC"][K] for K in K_values},
        "K_selected": path["K_selected"],
        "sizes": {K: path["sizes"][K] for K in K_values},
        "post_b": {K: np.asarray(path["post_b"][K], dtype=float) for K in K_values},
        "labels": {K: er.labels_from_group(path["groups"][K]) for K in K_values if K > 1},
        "lambda1": path["lambda1"], "rho": path["rho"], "T_max": path["T_max"],
        "n_ic": path.get("n_ic"), "seconds": path["seconds"], "npl": path["npl"],
    }


def statistics(res: dict, G: int, N: int) -> dict:
    """Primary and secondary statistics of one fitted path (no Wald yet)."""
    F = res["F"]
    D2 = (N / G) * (F[1] - F[2])
    b2 = np.asarray(res["post_b"][2], dtype=float)
    sizes2 = list(res["sizes"][2])
    split = min(sizes2) > 0
    if split:
        order = np.argsort(b2[:, 0])  # cluster with the smaller peer effect first
        b2 = b2[order]
        sizes2 = [sizes2[i] for i in order]
        gap = float(b2[1, 0] - b2[0, 0])
    else:
        gap = 0.0
    return {"D2": float(D2), "gain2_loglik": float(0.5 * N * (F[1] - F[2])),
            "split": bool(split), "peer_gap": gap,
            "post_b2_sorted": b2, "sizes2_sorted": sizes2}


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

SETTING_KEYS = ("K_max", "lam", "rho_c", "R", "classo_tol", "seed_ccp", "seed_base",
                "min_group_size", "peer_lo", "peer_hi", "npl_tol", "npl_max_iter",
                "n_rule", "classo_metric")
# Defaults of settings added after run_v1 (2026-11-06), for older observed.json files.
LEGACY_SETTINGS = {"n_rule": "max", "classo_metric": "euclid"}


def apply_settings(args) -> None:
    """The n rule and C-Lasso metric of the protocol, for empirical_robustness."""
    er.N_RULE, er.CLASSO_METRIC = args.n_rule, args.classo_metric


def cmd_observed(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    apply_settings(args)
    ec.reset_npl_log()
    data = load(args)
    y_list, X_list, FF_list = data["y_list"], data["X_list"], data["FF_list"]
    G, N = len(y_list), int(sum(data["sizes"]))
    p = X_list[0].shape[1]
    print(f"[data] {G} schools, {N} students, p={p} ({time.time() - t0:.0f}s)", flush=True)

    # Check 1: the draws' first-step routine reproduces the loader's first step.
    ph = loader_placeholders(data, args.seed_ccp)
    X_chk, _ = first_step(y_list, data["cov_list"], FF_list, ph, args.npl_tol, args.npl_max_iter)
    fs_maxdiff = float(max(np.max(np.abs(a - b)) for a, b in zip(X_chk, X_list)))
    print(f"[check] first-step reconstruction max |diff| = {fs_maxdiff:.3g}", flush=True)
    if fs_maxdiff > 1e-12:
        raise SystemExit("first-step reconstruction does not match the loader")

    # Observed statistics (the paper's procedure on the data).
    t = time.time()
    obs = second_step(y_list, X_list, FF_list, args, verbose=True, tag="observed")
    st = statistics(obs, G, N)
    print(f"[observed] F={ {K: round(v, 6) for K, v in obs['F'].items()} } "
          f"IC={ {K: round(v, 6) for K, v in obs['IC'].items()} } K_sel={obs['K_selected']} "
          f"D2={st['D2']:.4f} gain={st['gain2_loglik']:.2f} peer_gap={st['peer_gap']:.4f} "
          f"({time.time() - t:.0f}s)", flush=True)

    # Check 2 (optional): agreement with a run_empirical.py output folder.
    ref = {}
    if args.reference_dir:
        rd = Path(args.reference_dir)
        ic_ref = pd.read_csv(rd / "ic_values.csv")
        ref["IC_maxdiff"] = float(max(abs(obs["IC"][int(r.K)] - r.IC)
                                      for r in ic_ref.itertuples() if int(r.K) <= args.K_max))
        asg = pd.read_csv(rd / "cluster_assignment.csv")
        if list(asg["scid"]) != list(data["school_ids"]):
            raise SystemExit("reference school order differs")
        for K in range(2, args.K_max + 1):
            col = f"cluster_K{K}"
            if col in asg:
                ref[f"ARI_K{K}"] = er.adjusted_rand_index(obs["labels"][K], asg[col].to_numpy() - 1)
        print(f"[check] reference {rd.name}: {ref}", flush=True)
        if ref["IC_maxdiff"] > 1e-8 or any(v < 1 - 1e-12 for k, v in ref.items() if k.startswith("ARI")):
            raise SystemExit("observed statistics do not reproduce the reference run")

    # Null model: homogeneous NPL with school effects.
    t = time.time()
    homo = ec.hat_IC_full(y_list, X_list, FF_list, np.ones((G, 1)), 1, obs["rho"],
                          tol=args.npl_tol, max_iter=args.npl_max_iter)
    p_null = np.asarray(homo["prob_list"][0], dtype=float).reshape(-1)
    if p_null.shape[0] != N:
        raise SystemExit("null CCP vector has the wrong length")
    c0 = homo["clusters"][0]
    print(f"[null] beta={np.round(homo['post_beta_est'][0], 4)} NPL iter {c0['n_iter']} "
          f"status {c0['status']} ({time.time() - t:.0f}s)", flush=True)

    np.savez_compressed(out / "null_model.npz", p_null=p_null, sizes=np.array(data["sizes"]),
                        school_ids=np.array(data["school_ids"]),
                        beta_null=homo["post_beta_est"][0], school_fe_null=c0["school_fe"])
    meta = {
        "created": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "settings": {k: getattr(args, k) for k in SETTING_KEYS},
        "code_sha256": code_hashes(),
        "data": {"path": str(Path(args.data).resolve()), "sha256": sha256_file(Path(args.data))},
        "G": G, "N": N, "p": p, "n_conventions": n_conventions(data["sizes"]),
        "first_step_reconstruction_maxdiff": fs_maxdiff,
        "reference_check": ref,
        "observed": {**{k: obs[k] for k in ("K_values", "F", "IC", "K_selected", "sizes",
                                             "lambda1", "rho", "T_max", "n_ic", "seconds")},
                     "post_b": obs["post_b"], **st},
        "null_model": {"beta": homo["post_beta_est"][0], "IC": homo["IC"],
                       "n_iter": c0["n_iter"], "status": c0["status"],
                       "n_separated_schools": c0.get("n_separated_schools")},
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "seconds": time.time() - t0,
    }
    write_json(out / "observed.json", meta)
    print(f"[done] {out / 'observed.json'} ({time.time() - t0:.0f}s)", flush=True)


def _context(args):
    out = Path(args.out)
    meta = json.loads((out / "observed.json").read_text())
    for k in SETTING_KEYS:  # the protocol is fixed by the observed stage
        setattr(args, k, meta["settings"].get(k, LEGACY_SETTINGS.get(k)))
    apply_settings(args)
    if meta["code_sha256"] != code_hashes() and not args.force:
        raise SystemExit("code differs from the observed stage (use --force to override)")
    if sha256_file(Path(args.data)) != meta["data"]["sha256"]:
        raise SystemExit("data file differs from the observed stage")
    nm = np.load(out / "null_model.npz")
    return out, meta, nm


def cmd_draws(args) -> None:
    out, meta, nm = _context(args)
    draws_dir = out / "draws"
    draws_dir.mkdir(exist_ok=True)
    data = load(args)
    if list(data["school_ids"]) != list(nm["school_ids"]):
        raise SystemExit("school order differs from the observed stage")
    sizes = [int(s) for s in nm["sizes"]]
    p_null = split_by_school(nm["p_null"], sizes)
    cov_list, FF_list = data["cov_list"], data["FF_list"]
    G, N = meta["G"], meta["N"]
    peer_bounds = (args.peer_lo, args.peer_hi)
    for b in range(args.start, args.stop):
        f = draws_dir / f"draw_{b:05d}.json"
        if f.exists() and not args.overwrite:
            continue
        t0 = time.time()
        seed = int(args.seed_base) + b
        rec = {"draw": b, "seed": seed}
        try:
            ec.reset_npl_log()
            rs = np.random.RandomState(seed)
            y_star = [rs.binomial(1, pg).astype(np.int64) for pg in p_null]
            ph = [rs.uniform(0, 1, len(y)) for y in y_star]
            X_star, fs_info = first_step(y_star, cov_list, FF_list, ph, args.npl_tol,
                                         args.npl_max_iter)
            res = second_step(y_star, X_star, FF_list, args)
            st = statistics(res, G, N)
            rec.update({"failed": False,
                        **{k: res[k] for k in ("F", "IC", "K_selected", "sizes", "post_b",
                                               "lambda1", "rho", "T_max", "n_ic", "npl")},
                        "stage_seconds": res["seconds"], **st,
                        "labels2": res["labels"][2],
                        "first_step": first_step_summary(fs_info, X_star, y_star, peer_bounds)})
        except Exception as exc:  # recorded and excluded by summarize
            rec.update({"failed": True, "error": f"{type(exc).__name__}: {exc}"})
        rec["seconds"] = time.time() - t0
        write_json(f, rec)
        msg = (f"FAILED {rec['error']}" if rec["failed"] else
               f"D2={rec['D2']:.4f} K_sel={rec['K_selected']} sizes2={rec['sizes'][2]} "
               f"gap={rec['peer_gap']:.3f}")
        print(f"[draw {b}] seed {seed}: {msg} ({rec['seconds']:.0f}s)", flush=True)


def _pval(null: np.ndarray, obs: float) -> float:
    null = null[np.isfinite(null)]
    if obs is None or not np.isfinite(obs) or len(null) == 0:
        return float("nan")
    return float((1 + np.sum(null >= obs - 1e-12)) / (1 + len(null)))


def _quant(v: np.ndarray) -> dict:
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {}
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
            **{f"q{int(q * 100):02d}": float(np.quantile(v, q)) for q in (0.05, 0.5, 0.95, 0.99)}}


def _wald(d: np.ndarray, sizes, Sigma: np.ndarray) -> float:
    d = np.asarray(d, dtype=float)
    if not (np.all(np.isfinite(d)) and np.all(np.isfinite(Sigma)) and min(sizes) > 0):
        return float("nan")
    V = Sigma * (1.0 / sizes[0] + 1.0 / sizes[1])
    return float(d @ np.linalg.solve(V, d))


def _coefficient_gaps(ok, obs, Sigma, p) -> list:
    """Coefficient-by-coefficient |theta_1j - theta_2j| of the K = 2 split.

    The absolute gap does not depend on the cluster labels.  ``t`` scales it
    by the fixed-label standard error sqrt(Sigma_jj (1/G_1 + 1/G_2)); its
    null distribution, like that of the gap, includes the classification."""
    names = (ec.VARIABLE_NAMES_PLAIN if p == len(ec.VARIABLE_NAMES_PLAIN)
             else [f"theta_{j}" for j in range(p)])

    def gap_t(b2, sizes, split):
        if not split:
            return np.zeros(p), np.zeros(p)
        g = np.abs(np.diff(np.asarray(b2, dtype=float), axis=0)[0])
        se = np.sqrt(np.diag(Sigma) * (1.0 / sizes[0] + 1.0 / sizes[1]))
        return g, g / se

    null = [gap_t(r["post_b2_sorted"], r["sizes2_sorted"], r["split"]) for r in ok]
    ng = np.array([a for a, _ in null])
    nt = np.array([b for _, b in null])
    og, ot = gap_t(obs["post_b2_sorted"], obs["sizes2_sorted"], obs["split"])
    out = []
    for j in range(p):
        out.append({"coefficient": names[j], "gap_observed": og[j],
                    "gap_null_mean": float(np.nanmean(ng[:, j])),
                    "gap_null_q95": float(np.nanquantile(ng[:, j], 0.95)),
                    "p_gap": _pval(ng[:, j], og[j]),
                    "t_observed": ot[j], "t_null_q95": float(np.nanquantile(nt[:, j], 0.95)),
                    "p_t": _pval(nt[:, j], ot[j]),
                    "p_t_normal_fixed_label": float(2 * norm.sf(ot[j]))})
    return out


def cmd_summarize(args) -> None:
    out = Path(args.out)
    meta = json.loads((out / "observed.json").read_text())
    G, N, p = meta["G"], meta["N"], meta["p"]
    nconv = meta["n_conventions"]
    obs = meta["observed"]
    recs = [json.loads(f.read_text()) for f in sorted((out / "draws").glob("draw_*.json"))]
    ok = [r for r in recs if not r["failed"]]
    failed = [r for r in recs if r["failed"]]
    if not ok:
        raise SystemExit("no successful draws")

    # Null covariance of the homogeneous estimator (K = 1 refits of the draws).
    th1 = np.array([np.asarray(r["post_b"]["1"], dtype=float).reshape(-1) for r in ok])
    th1 = th1[np.all(np.isfinite(th1), axis=1)]
    # Needs enough draws for a well-conditioned covariance; otherwise W is NaN.
    Sigma = G * np.cov(th1, rowvar=False) if len(th1) >= 4 * p else np.full((p, p), np.nan)

    rows = []
    for r in ok:
        F = {int(k): v for k, v in r["F"].items()}
        row = {"draw": r["draw"], "seed": r["seed"], "D2": r["D2"], "split": r["split"],
               "peer_gap": r["peer_gap"],
               "W": _wald(np.diff(np.asarray(r["post_b2_sorted"], float), axis=0)[0],
                          r["sizes2_sorted"], Sigma) if r["split"] else 0.0,
               "sizes2": "/".join(str(s) for s in r["sizes2_sorted"]),
               "seconds": r["seconds"]}
        for name, rule in IC_RULES.items():
            row[f"K_{name}"] = select_K(F, rho_for(rule, nconv), p)
        for k, v in r["first_step"].items():
            row[f"fs_{k}"] = v
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("draw")
    df.to_csv(out / "null_draws.csv", index=False)

    F_obs = {int(k): v for k, v in obs["F"].items()}
    W_obs = _wald(np.diff(np.asarray(obs["post_b2_sorted"], float), axis=0)[0],
                  obs["sizes2_sorted"], Sigma)
    B = len(df)
    res = {
        "B_successful": B, "B_failed": len(failed),
        "fail_messages": [r["error"] for r in failed][:20],
        "primary": {"statistic": "D2 = (N/G)[F(1)-F(2)]", "observed": obs["D2"],
                    "null": _quant(df["D2"].to_numpy()),
                    "p_value": _pval(df["D2"].to_numpy(), obs["D2"])},
        "peer_gap": {"observed": obs["peer_gap"], "null": _quant(df["peer_gap"].to_numpy()),
                     "p_value": _pval(df["peer_gap"].to_numpy(), obs["peer_gap"])},
        "wald_fixed_label": {"observed": W_obs, "null": _quant(df["W"].to_numpy()),
                             "p_value": _pval(df["W"].to_numpy(), W_obs),
                             "chi2_df": p, "note": "Sigma = G * Cov*(theta_hat, K=1 null draws)"},
        "ic_rules": {name: {"rho": rho_for(rule, nconv),
                            "observed_K": select_K(F_obs, rho_for(rule, nconv), p),
                            "null_freq_K_ge_2": float(np.mean(df[f"K_{name}"] >= 2))}
                     for name, rule in IC_RULES.items()},
        "coefficient_gaps": _coefficient_gaps(ok, obs, Sigma, p),
        "null_freq_no_split_K2": float(np.mean(~df["split"].astype(bool))),
        "first_step_totals": {c[3:]: int(df[c].sum()) for c in df.columns if c.startswith("fs_")},
        "seconds_per_draw": _quant(df["seconds"].to_numpy()),
        "n_conventions": nconv,
    }
    write_json(out / "summary.json", res)
    cg = pd.DataFrame(res["coefficient_gaps"])
    cg.to_csv(out / "coefficient_gaps.csv", index=False)

    # Small LaTeX table (booktabs).
    def fmt(v, d):
        return "--" if v is None or not np.isfinite(v) else f"{v:.{d}f}"

    def row(label, blk, d):
        nl = blk["null"]
        return (f"{label} & {fmt(blk['observed'], d)} & {fmt(nl.get('mean'), d)} & "
                f"{fmt(nl.get('q95'), d)} & {fmt(blk['p_value'], 3)} \\\\")

    pr = res["primary"]
    lines = [
        "% E10 homogeneity test, generated by run_homogeneity_test.py summarize",
        "\\begin{tabular}{lrrrr}", "\\toprule",
        "Statistic & Observed & Null mean & Null 95\\% & $p$-value \\\\", "\\midrule",
        row("Fit gain $D_2=\\bar n[F(1)-F(2)]$", pr, 3),
        row("Peer-effect gap", res["peer_gap"], 3),
        row("Fixed-label Wald", res["wald_fixed_label"], 1),
        "\\bottomrule", "\\end{tabular}", "",
        f"% B = {B} successful draws ({len(failed)} failed).",
    ]
    (out / "homogeneity_test.tex").write_text("\n".join(lines))

    print(f"B = {B} successful draws, {len(failed)} failed")
    print(f"Primary D2: observed {pr['observed']:.4f}; null mean {fmt(pr['null'].get('mean'), 4)}, "
          f"95% {fmt(pr['null'].get('q95'), 4)}; p = {pr['p_value']:.3f}")
    print(f"Peer gap:   observed {res['peer_gap']['observed']:.4f}; p = {res['peer_gap']['p_value']:.3f}")
    print(f"Wald (fixed-label): observed {fmt(W_obs, 2)}; null mean "
          f"{fmt(res['wald_fixed_label']['null'].get('mean'), 2)}; "
          f"p = {fmt(res['wald_fixed_label']['p_value'], 3)}")
    for name, v in res["ic_rules"].items():
        print(f"IC {name:20s}: observed K={v['observed_K']}, null P(K>=2) = {v['null_freq_K_ge_2']:.3f}")
    print("Coefficient gaps |theta_1 - theta_2| (K=2):")
    for r in res["coefficient_gaps"]:
        print(f"  {r['coefficient']:20s} gap {r['gap_observed']:.3f} (null mean {r['gap_null_mean']:.3f}, "
              f"95% {r['gap_null_q95']:.3f}) p={r['p_gap']:.3f} | t {r['t_observed']:.2f} "
              f"(null 95% {r['t_null_q95']:.2f}) p={r['p_t']:.3f}, fixed-label normal p="
              f"{r['p_t_normal_fixed_label']:.2g}")
    print(f"Outputs: {out / 'summary.json'}, {out / 'null_draws.csv'}, {out / 'homogeneity_test.tex'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(s, protocol: bool):
        s.add_argument("--data", required=True, help="Add Health extract (read in place)")
        s.add_argument("--out", required=True, help="run directory")
        if protocol:  # fixed by the observed stage; the draws read them from observed.json
            s.add_argument("--K_max", type=int, default=4)
            s.add_argument("--lam", type=float, default=er.LAM_C)
            s.add_argument("--rho_c", type=float, default=er.RHO_C)
            s.add_argument("--R", type=int, default=er.R_ITER)
            s.add_argument("--classo_tol", type=float, default=er.TOL)
            s.add_argument("--seed_ccp", type=int, default=0)
            s.add_argument("--seed_base", type=int, default=100000)
            s.add_argument("--min_group_size", type=int, default=10)
            s.add_argument("--peer_lo", type=float, default=0.001)
            s.add_argument("--peer_hi", type=float, default=0.999)
            s.add_argument("--npl_tol", type=float, default=ec.NPL_TOL)
            s.add_argument("--npl_max_iter", type=int, default=ec.NPL_MAX_ITER)
            s.add_argument("--n_rule", default=ec.N_RULE, choices=list(ec.N_RULES),
                           help="n of both tuning rules (mean = N/G, the paper)")
            s.add_argument("--classo_metric", default=ec.CLASSO_METRIC,
                           choices=list(ec.CLASSO_METRICS), help="C-Lasso metric")

    s = sub.add_parser("observed", help="statistics on the data and the null model")
    common(s, True)
    s.add_argument("--reference_dir", default=None,
                   help="run_empirical.py output folder to check IC values and partitions against")
    s = sub.add_parser("draws", help="bootstrap draws [start, stop)")
    common(s, False)
    s.add_argument("--start", type=int, required=True)
    s.add_argument("--stop", type=int, required=True)
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--force", action="store_true", help="allow a code hash mismatch")
    s = sub.add_parser("summarize", help="p-values and tables")
    s.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    if getattr(args, "K_max", 2) < 2:
        raise SystemExit("--K_max must be at least 2")
    {"observed": cmd_observed, "draws": cmd_draws, "summarize": cmd_summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
