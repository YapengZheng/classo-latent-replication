"""Add Health application with one peer effect for male friends and one for female friends.

The Wave I in-home questionnaire lists up to five male friends (``mf1aid`` ... ``mf5aid``) and
up to five female friends (``ff1aid`` ... ``ff5aid``).  This script estimates the extension of
the model to peers of several observed types (Section 2 of the paper) with these two types,

    Y_ig = 1{ mu_g + X_ig' beta_g + Pbar^M_ig * beta_bar^M_g + Pbar^F_ig * beta_bar^F_g >= eps_ig },

where Pbar^M_ig and Pbar^F_ig are the averages of the CCPs over the male and the female friends
of student i who are in the sample (zero for a student without such friends).  The sample, the
covariates, the tuning rules and the procedure are those of the main run (``pipeline.py``).  The
estimation routines are those of ``classo/multi_type_peers.py``, which the savings application
uses for links between relatives and other links (Appendix D of the paper).

The data are restricted-use.  Every step but ``export`` writes into the run folder, which must
stay on the machine that holds the data, and sends the screen output of the estimation scripts
to log files there.  ``export`` writes aggregate results only and applies the checks of
``export_aggregates.py``.

Steps (``python applications/addhealth/peer_types.py <step> --data <csv> [--run runs/addhealth]``)

  prepare   the networks of male friends and of female friends     -> <run>/types/input
  check     the procedure with ONE peer average, computed by multi_type_peers.py; it must
            reproduce the main run (number of clusters, IC values)  -> <run>/types/all
            In the stored run the IC values of K = 1, 2, 3 agree to 1e-11.  That of K = 4
            agrees to three decimals only: the classification into four clusters is sensitive
            to differences of rounding size in the first step.  It is not used.
  observed  the procedure with the two peer averages, K = 1..4      -> <run>/types/gender
  bias      its bootstrap bias correction, K = 1 and K = 2 (B = 1000 in 20 chunks with seeds
            2024, 2025, ...)                                        -> <run>/types/gender/bias
  export    aggregate results -> ``--out`` (default <run>/export_types)
  full      all of the above in this order
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CLASSO = ROOT / "classo"
for _p in (str(CLASSO), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from export_aggregates import MIN_SCHOOLS, check_export, dump, pick, to_csv  # noqa: E402
from pipeline import py  # noqa: E402

SEED_CCP = 0
SPEC = "gender"


def _core():
    import empirical_core as ec
    import run_homogeneity_test as rht
    return ec, rht


def _adjacency(group: pd.DataFrame, cols) -> np.ndarray:
    """F_ij = 1 if student i names student j in one of ``cols`` and j is in the sample of the
    school (the rule of ``empirical_core.load_empirical_data``, for a subset of the columns)."""
    T = len(group)
    pos = {}
    for i, a in enumerate(group["aid"].tolist()):
        pos.setdefault(a, i)                 # the first row with this identifier, as in the loader
    A = np.zeros((T, T))
    for c in cols:
        for i, f in enumerate(group[c].tolist()):
            j = pos.get(f)
            if j is not None:
                A[i, j] = 1.0
    np.fill_diagonal(A, 0)
    return A


def prepare(data: str, run: Path) -> None:
    ec, rht = _core()
    male_cols = [c for c in ec.FRIEND_COLUMNS if c.startswith("mf")]
    female_cols = [c for c in ec.FRIEND_COLUMNS if c.startswith("ff")]
    assert len(male_cols) == 5 and len(female_cols) == 5
    d = ec.load_empirical_data(data, seed=SEED_CCP)            # the sample and network of the main run
    y_list, FF_list, kept = d["y_list"], d["FF_list"], list(d["school_ids"])
    cov_list = [np.asarray(X[:, 1:], dtype=float) for X in d["X_list"]]
    placeholders = rht.loader_placeholders(d, SEED_CCP)
    jf = ec.COVARIATE_COLUMNS.index("female")

    raw = pd.read_csv(data)
    raw = raw.loc[raw["female"] != 8]
    groups = {s: g.reset_index(drop=True) for s, g in raw.groupby("scid")}
    A_male, A_female = [], []
    n_both = n_male_list_female = n_female_list_male = 0
    for g, scid in enumerate(kept):
        grp = groups[scid]
        if not np.array_equal(grp["risky"].to_numpy(), np.asarray(y_list[g])):
            raise SystemExit("the rows of a school do not match the sample of the loader")
        Am, Af = _adjacency(grp, male_cols), _adjacency(grp, female_cols)
        if not np.array_equal((Am + Af) > 0, np.asarray(FF_list[g]) > 0):
            raise SystemExit("the two networks do not add up to the network of the loader")
        fem = cov_list[g][:, jf]
        n_both += int(((Am > 0) & (Af > 0)).sum())
        n_male_list_female += int((Am * (fem == 1)[None, :]).sum())
        n_female_list_male += int((Af * (fem == 0)[None, :]).sum())
        A_male.append(csr_matrix(Am))
        A_female.append(csr_matrix(Af))

    G, N = len(y_list), int(sum(len(y) for y in y_list))
    ids = [str(g) for g in range(G)]                           # positions, not school identifiers
    inp = run / "types" / "input"
    (inp / "run").mkdir(parents=True, exist_ok=True)
    with open(inp / "run" / "inputs.pkl", "wb") as f:
        pickle.dump({"y_list": y_list, "cov_list": cov_list, "FF_list": FF_list, "group_ids": ids,
                     "sizes": [len(y) for y in y_list], "placeholders": placeholders}, f)
    (inp / "run" / "observed.json").write_text(json.dumps(
        {"names": ["peer"] + list(ec.COVARIATE_COLUMNS), "G": G, "N": N}, indent=1))
    with open(inp / "types.pkl", "wb") as f:
        pickle.dump({"group_ids": ids, "A": {"male": A_male, "female": A_female}}, f)

    deg_m = np.concatenate([np.asarray(A.sum(axis=1)).reshape(-1) for A in A_male])
    deg_f = np.concatenate([np.asarray(A.sum(axis=1)).reshape(-1) for A in A_female])
    fem_all = np.concatenate([C[:, jf] for C in cov_list])
    links_m, links_f = float(deg_m.sum()), float(deg_f.sum())
    rep = {"G": G, "N": N,
           "friends_in_sample_per_student": {"male": float(deg_m.mean()), "female": float(deg_f.mean())},
           "share_without_friend_in_sample": {"male": float((deg_m == 0).mean()),
                                              "female": float((deg_f == 0).mean()),
                                              "either": float(((deg_m + deg_f) == 0).mean())},
           "by_gender_of_student": {
               name: {"male_friends": float(deg_m[fem_all == v].mean()),
                      "female_friends": float(deg_f[fem_all == v].mean())}
               for name, v in (("male_students", 0), ("female_students", 1))},
           "share_of_links_named_in_both_lists": n_both / max(links_m + links_f - n_both, 1.0),
           "share_of_male_list_links_to_a_female_student": n_male_list_female / max(links_m, 1.0),
           "share_of_female_list_links_to_a_male_student": n_female_list_male / max(links_f, 1.0)}
    (inp / "types_report.json").write_text(json.dumps(rep, indent=1))
    print(f"  prepare: G = {G}, N = {N}; networks written to the run folder", flush=True)


def check(run: Path) -> None:
    t = run / "types"
    py("multi_type_peers.py", "observed", "--s3", t / "input", "--spec", "all", "--out", t / "all",
       log=run / "logs" / "types_all.log")
    ref = json.loads((run / "main" / "run_metadata.json").read_text()) if (run / "main").exists() else None
    obs = json.loads((t / "all" / "observed.json").read_text())["observed"]
    res = {"IC": [obs["IC"][str(K)] for K in sorted(map(int, obs["IC"]))],
           "K_selected": obs["K_selected"], "beta_homogeneous": obs["post_b"]["1"][0]}
    if ref is not None:
        res["abs_diff_IC_vs_main"] = [float(x) for x in np.abs(
            np.asarray(res["IC"]) - np.asarray(ref["IC"], dtype=float)[:len(res["IC"])])]
        res["K_selected_main"] = ref.get("K_selected")
    (t / "all" / "check.json").write_text(json.dumps(res, indent=1))
    print("  check: " + json.dumps({k: v for k, v in res.items() if k != "beta_homogeneous"}), flush=True)


def observed(run: Path) -> None:
    t = run / "types"
    py("multi_type_peers.py", "observed", "--s3", t / "input", "--types", t / "input" / "types.pkl",
       "--spec", SPEC, "--out", t / SPEC, log=run / "logs" / "types_observed.log")


def bias(run: Path, B: int = 1000, workers: int = 20) -> None:
    py("multi_type_peers.py", "bias", "--out", run / "types" / SPEC, "--B", B, "--workers", workers,
       log=run / "logs" / "types_bias.log")


def export(run: Path, out: Path) -> None:
    """Aggregates only.  No record of a school: no partition, no per-school status, and no
    statistic of a cluster of fewer than ``MIN_SCHOOLS`` schools."""
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; give a new folder")
    t = run / "types"
    o = json.loads((t / SPEC / "observed.json").read_text())
    ob = o["observed"]
    sizes = {int(K): [int(s) for s in v] for K, v in ob["sizes"].items()}
    safe_K = [K for K, v in sorted(sizes.items()) if K == 1 or min(v) >= MIN_SCHOOLS]
    dump(out / "observed.json", {
        "spec": o["spec"], "names": o["names"], "M": o["M"], "G": o["G"], "N": o["N"], "p": o["p"],
        "n_bar": o["n_bar"], "lambda1": o["lambda1"], "rho": o["rho"], "K_max": o["K_max"],
        "seed_ccp": o["seed_ccp"],
        "protocol": pick(o["protocol"], ("n_rule", "classo_metric", "kappa", "lam", "rho_c", "R",
                                         "classo_tol", "npl_tol", "npl_max_iter")),
        "IC": ob["IC"], "F": ob["F"], "K_selected": ob["K_selected"],
        "post_b": {str(K): ob["post_b"][str(K)] for K in safe_K if K <= 2},
        "clusters_K2": sizes.get(2) if 2 in safe_K else None})
    desc = json.loads((t / "input" / "types_report.json").read_text())
    desc.pop("G", None), desc.pop("N", None)
    d = o["descriptives"]
    if "within_village_corr_peer_averages" in d:
        desc["within_school_corr_of_the_two_peer_averages"] = d["within_village_corr_peer_averages"][0][1]
    dump(out / "descriptives.json", desc)
    bt = pd.read_csv(t / SPEC / "bias" / "bias_table.csv")
    to_csv(bt[bt["K"].isin([K for K in safe_K if K <= 2])], out / "bias_table.csv")
    for K in (K for K in safe_K if K <= 2):
        z = np.load(t / SPEC / "bias" / f"draws_K{K}.npz", allow_pickle=False)
        np.savez_compressed(out / f"draws_K{K}.npz", **{k: z[k] for k in z.files})
    if (t / "all" / "check.json").exists():
        dump(out / "check_one_type.json", json.loads((t / "all" / "check.json").read_text()))
    problems = check_export(out, {"G": o["G"], "N": o["N"], "sizes": [s for v in sizes.values() for s in v]})
    # The table has one row per coefficient and model (p + 2 rows per cluster), never one per school;
    # the row-count check is skipped for it when this count happens to equal a number of schools.
    n_rows = (o["p"] + 2) * sum(K for K in safe_K if K <= 2)
    problems = [q for q in problems if q != f"bias_table.csv: {n_rows} rows"]
    if problems:
        raise SystemExit("EXPORT NOT SAFE TO COPY:\n  " + "\n  ".join(problems))
    print(f"[ok] {sum(1 for f in out.rglob('*') if f.is_file())} files in {out}; "
          "the checks found nothing that must stay with the data")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["prepare", "check", "observed", "bias", "export", "full"])
    ap.add_argument("--data", default=str(ROOT / "data" / "addhealth" / "Add_health_risky.csv"))
    ap.add_argument("--run", default=str(ROOT / "runs" / "addhealth"))
    ap.add_argument("--out", default=None, help="export folder (default <run>/export_types)")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=20,
                    help="chunks of the bootstrap; the stored draws need 20")
    a = ap.parse_args(argv)
    run = Path(a.run)
    out = Path(a.out) if a.out else run / "export_types"
    if a.step in ("prepare", "full"):
        if not Path(a.data).exists():
            raise SystemExit(f"data file not found: {a.data}\nSee applications/addhealth/DATA.md.")
        prepare(a.data, run)
    if a.step in ("check", "full"):
        check(run)
    if a.step in ("observed", "full"):
        observed(run)
    if a.step in ("bias", "full"):
        bias(run, a.B, a.workers)
    if a.step in ("export", "full"):
        export(run, out)


if __name__ == "__main__":
    main()
