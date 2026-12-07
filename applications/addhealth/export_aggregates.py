"""Export the aggregate results of the Add Health runs that are safe to share.

Add Health is restricted-use data.  The run folders written by ``run_empirical.py``,
``run_homogeneity_test.py``, ``run_robustness.py`` and ``network_construction_stats.py``
contain student-level and school-level records.  They must stay on the machine that holds
the data.  This script, run on that machine, writes the only files that may leave it.

Rules.  The export copies named fields only (a whitelist), and it leaves out

  * every record of a student or a school: identifiers, the partition of the schools, school
    fixed effects, CCPs;
  * every statistic of a group of fewer than ``MIN_SCHOOLS`` schools.  The partitions with
    K = 3 and K = 4 have smaller clusters, so only their IC values are exported.  The
    robustness checks on subsamples are exported without their sample sizes and without
    estimates by cluster;
  * minima and maxima of school-level or student-level variables (school size, degree), and
    quantities computed from them;
  * counts of dropped students or schools, and the size of the extract;
  * the checksum of the data file, the commands and paths of the runs, and their diagnostics.

After writing, the script checks the output and stops with an error if a check fails.

Usage (on the machine with the run folders)::

    python export_aggregates.py --main RUN/main --homtest RUN/homtest --netstats RUN/netstats \
        [--robust RUN/robust] --out EXPORT

Output layout (that of ``results/addhealth`` in the repository)::

    main/      settings.json  ic_values.csv  estimates.csv  ape.csv  cluster_summary.csv
               bootstrap_draws.npz
    homtest/   observed.json  summary.json  null_draws.csv
    netstats/  network_stats.json
    robust/    robustness.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

MIN_SCHOOLS = 20          # no statistic of a group of fewer schools
FORBIDDEN_KEYS = {"scid", "aid", "school_ids", "school_id", "labels", "labels2", "labels_k2_aligned",
                  "school_index", "p_null", "sizes_by_school", "schools_list", "group_ids", "sha256",
                  "command", "t_max", "bytes"}
FORBIDDEN_KEY_PARTS = ("school_fe", "per_school", "assignment", "dropped")
EXTREME = re.compile(r"(^|_)(min|max|tmax)($|_)", re.I)


def pick(d: dict, keys) -> dict:
    return {k: d[k] for k in keys if k in d}


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8", newline="\n")


def to_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def export_main(main: Path, out: Path) -> dict:
    m = json.loads((main / "run_metadata.json").read_text())
    der = m["derived"]
    sizes = {int(K): [int(s) for s in v] for K, v in (m.get("cluster_sizes_schools") or {}).items()}
    safe_K = {1} | {K for K, v in sizes.items() if min(v) >= MIN_SCHOOLS}
    dump(out / "settings.json", {
        "settings": pick(m["settings"], ("B", "K_max", "lam", "n_rule", "classo_metric", "ic_const", "R",
                                         "classo_tol", "seed_ccp", "seed_boot", "min_group_size", "peer_lo",
                                         "peer_hi", "npl_tol", "npl_max_iter", "logit_method", "alpha",
                                         "ape_weight", "K_report_used")),
        "derived": pick(der, ("G", "N", "p", "n_bar", "n_rule", "n_used", "lambda1", "rho",
                              "classo_metric_diag")),
        "K_selected": m.get("K_selected"), "IC": m.get("IC"),
        "packages": pick(m.get("packages", {}), ("python", "numpy", "scipy", "pandas", "statsmodels",
                                                 "cvxpy", "mosek")),
    })

    ic = pd.read_csv(main / "ic_values.csv")
    for c in ("schools_per_cluster", "students_per_cluster"):   # only for partitions without a small cluster
        if c in ic.columns:
            ic[c] = [v if int(K) in safe_K else "" for K, v in zip(ic["K"], ic[c])]
    to_csv(ic, out / "ic_values.csv")

    K_rep = int(m["settings"].get("K_report_used") or 2)
    cs = pd.read_csv(main / "cluster_sizes.csv")
    if K_rep in safe_K and cs["schools"].min() >= MIN_SCHOOLS:   # the tables by cluster
        to_csv(pd.read_csv(main / "table2_estimates.csv"), out / "estimates.csv")
        to_csv(pd.read_csv(main / "table3_ape.csv"), out / "ape.csv")
        to_csv(pd.read_csv(main / "table4_cluster_summary.csv"), out / "cluster_summary.csv")
        keep = ["beta_homogeneous", "beta_clusters", "ape_homogeneous", "ape_clusters", "ape_weighted",
                "ape_names", "failed_homogeneous", "failed_clusters", "point_beta_homogeneous",
                "point_beta_clusters", "point_ape_pooled", "point_ape_clusters", "point_ape_weighted"]
    else:                                                        # homogeneous model only
        t2, t3 = pd.read_csv(main / "table2_estimates.csv"), pd.read_csv(main / "table3_ape.csv")
        to_csv(t2[t2["model"] == "Homogeneous"], out / "estimates.csv")
        to_csv(t3[t3["column"] == "Pooled"], out / "ape.csv")
        keep = ["beta_homogeneous", "ape_homogeneous", "ape_names", "failed_homogeneous",
                "point_beta_homogeneous", "point_ape_pooled"]
    z = np.load(main / "bootstrap_draws.npz", allow_pickle=False)
    np.savez_compressed(out / "bootstrap_draws.npz", **{k: z[k] for k in keep if k in z.files})
    return {"G": int(der["G"]), "N": int(der["N"]), "sizes": [s for v in sizes.values() for s in v]}


def export_homtest(hom: Path, out: Path) -> None:
    o = json.loads((hom / "observed.json").read_text())
    ob = o["observed"]
    two = min(ob["sizes2_sorted"]) >= MIN_SCHOOLS
    obs = {"settings": pick(o.get("settings", {}), ("K_max", "lam", "rho_c", "R", "classo_tol", "seed_ccp",
                                                    "seed_base", "n_rule", "classo_metric")),
           "G": o["G"], "N": o["N"], "p": o["p"],
           "observed": {**pick(ob, ("K_values", "F", "IC", "K_selected", "lambda1", "rho", "n_ic", "D2",
                                    "gain2_loglik", "split", "peer_gap")),
                        **(pick(ob, ("post_b2_sorted", "sizes2_sorted")) if two else {})},
           "null_model": pick(o.get("null_model", {}), ("beta", "IC"))}
    dump(out / "observed.json", obs)
    s = json.loads((hom / "summary.json").read_text())
    dump(out / "summary.json", {
        **pick(s, ("B_successful", "B_failed", "primary", "peer_gap", "wald_fixed_label", "coefficient_gaps",
                   "null_freq_no_split_K2")),
        "ic_rules": {k: v for k, v in s.get("ic_rules", {}).items() if not k.lower().startswith("tmax")}})
    d = pd.read_csv(hom / "null_draws.csv")      # one row of statistics per simulated draw
    cols = ["draw", "seed", "D2", "split", "peer_gap", "W"] + [c for c in d.columns if c.startswith("K_nbar")]
    to_csv(d[cols].rename(columns={c: "K_selected" for c in cols if c.startswith("K_nbar")}),
           out / "null_draws.csv")


def export_netstats(net: Path, out: Path) -> None:
    s = json.loads((net / "network_stats.json").read_text())
    dump(out / "network_stats.json", {
        "sample": pick(s["funnel"], ("analysis_schools", "analysis_students", "school_size_mean",
                                     "school_size_median", "school_size_harmonic_mean")),
        "nominations_per_student": pick(s["nominations_per_student"], (       # means and shares over all students
            "cells_used", "non_id_codes", "id_nominations", "in_sample_friends", "id_not_in_extract",
            "share_no_nomination", "share_no_id_nomination", "share_id_nominees_in_sample")),
        "network": {k: v for k, v in s["network"].items() if not EXTREME.search(k)}})


def export_robust(rob: Path, out: Path) -> None:
    """The selected number of clusters in every check, and the peer effect of the homogeneous model."""
    rd = lambda f: json.loads((rob / f).read_text()) if (rob / f).exists() else None  # noqa: E731
    res = {}
    t = rd("tuning.json")
    if t:
        res["tuning"] = pick(t["table"], ("lam_c", "rho_c", "IC_K1", "IC_K2", "IC_K3", "IC_K4", "K_selected"))
    s = rd("starts.json")
    if s:
        res["starts"] = {**pick(s["summary"], ("n_starts", "K_selected_counts")),
                         "ARI_K2_mean": s["summary"].get("K2", {}).get("ARI_mean")}
    s = rd("subsample.json")
    if s:
        res["subsamples"] = pick(s["summary"], ("n_reps", "K_selected_counts", "share_K2_selected", "ARI_mean",
                                                "ARI_median", "agree_mean"))
    nv = rd("netvar.json")
    if nv:
        tab, var = nv["table"], nv.get("variants", {})
        res["network_variants"] = {
            **pick(tab, ("variant", "K_sel", "IC_K1", "IC_K2", "IC_K3", "IC_K4", "ARI_K2", "peer_pooled")),
            "name": [var.get(v, {}).get("name", v) for v in tab["variant"]],
            "se_peer_pooled": [(var.get(v, {}).get("se_K1") or [None])[0] for v in tab["variant"]]}
    c = rd("contextual.json")
    if c:
        res["contextual"] = {k: {**pick(v, ("K_selected", "IC")),
                                 "coefficient": v["table"]["index"], "pooled": v["table"]["Pooled"]}
                             for k, v in c.items() if isinstance(v, dict) and "table" in v}
    dump(out / "robustness.json", res)


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------

def _walk(o, path, lengths, problems):
    if isinstance(o, dict):
        for k, v in o.items():
            kl = str(k).lower()
            if kl in FORBIDDEN_KEYS or any(part in kl for part in FORBIDDEN_KEY_PARTS):
                problems.append(f"{path}/{k}: field that is not exported")
            if EXTREME.search(kl) and kl not in ("k_max", "npl_max_iter", "min_group_size"):   # settings
                problems.append(f"{path}/{k}: minimum or maximum")
            _walk(v, f"{path}/{k}", lengths, problems)
    elif isinstance(o, list):
        if len(o) in lengths:
            problems.append(f"{path}: list with {len(o)} entries")
        for i, v in enumerate(o[:50]):
            _walk(v, f"{path}[{i}]", lengths, problems)
    elif isinstance(o, str):
        if re.search(r"\bscid\b\s*[\[\d]", o) or re.search(r"(^|\s)(~|/|[A-Za-z]:\\)\S*/", o):
            problems.append(f"{path}: identifier or path in a text field")


def check_export(out: Path, dims: dict) -> list:
    lengths = {dims["G"], dims["N"]} | {s for s in dims["sizes"] if s >= 10}
    problems = []
    for f in sorted(out.rglob("*")):
        if f.is_dir():
            continue
        rel = f.relative_to(out).as_posix()
        if f.suffix == ".json":
            _walk(json.loads(f.read_text()), rel, lengths, problems)
        elif f.suffix == ".csv":
            d = pd.read_csv(f)
            if len(d) in lengths:
                problems.append(f"{rel}: {len(d)} rows")
            for c in d.columns:
                cl = str(c).lower()
                if cl in FORBIDDEN_KEYS or EXTREME.search(cl):
                    problems.append(f"{rel}: column {c}")
            for c in ("schools", "obs_1", "obs_2"):
                if c in d.columns and pd.to_numeric(d[c], errors="coerce").min() < MIN_SCHOOLS:
                    problems.append(f"{rel}: column {c} has a group of fewer than {MIN_SCHOOLS}")
            for c in ("schools_per_cluster",):
                if c in d.columns:
                    for v in d[c].dropna().astype(str):
                        if any(int(x) < MIN_SCHOOLS for x in re.findall(r"\d+", v)):
                            problems.append(f"{rel}: cluster of fewer than {MIN_SCHOOLS} schools")
        elif f.suffix == ".npz":
            z = np.load(f, allow_pickle=False)
            for k in z.files:
                if any(n in lengths for n in z[k].shape) or any(p in k.lower() for p in FORBIDDEN_KEY_PARTS):
                    problems.append(f"{rel}: array {k} of shape {z[k].shape}")
        else:
            problems.append(f"{rel}: unexpected file type")
    return problems


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--main", required=True)
    ap.add_argument("--homtest", default=None)
    ap.add_argument("--netstats", default=None)
    ap.add_argument("--robust", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; give a new folder")
    dims = export_main(Path(a.main), out / "main")
    if a.homtest:
        export_homtest(Path(a.homtest), out / "homtest")
    if a.netstats:
        export_netstats(Path(a.netstats), out / "netstats")
    if a.robust:
        export_robust(Path(a.robust), out / "robust")
    problems = check_export(out, dims)
    if problems:
        raise SystemExit("EXPORT NOT SAFE TO COPY:\n  " + "\n  ".join(problems))
    n = sum(1 for f in out.rglob("*") if f.is_file())
    print(f"[ok] {n} files in {out}; the checks found nothing that must stay with the data")


if __name__ == "__main__":
    main()
