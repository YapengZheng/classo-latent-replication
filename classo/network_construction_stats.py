#!/usr/bin/env python3
"""Sample funnel and friendship-network statistics.

Reads the Add Health extract in place and writes aggregate statistics only
(no student-level records) to ``<out>/network_stats.json`` and
``<out>/network_stats.csv``:

* the sample funnel of ``empirical_core.load_empirical_data`` (rows, schools,
  missing gender, school-size rule, first-step filter);
* the friend nominations of the analysis sample: nomination cells used, codes
  without an Add Health ID, nominations with an ID and how many of them are
  students of the analysis sample in the same school (the links of F^g),
  self-nominations and nominations of students in other schools;
* degree statistics of F^g (out-degree = in-sample friends, in-degree,
  isolates, reciprocated ties, sparse schools) and the within-school share of
  the variance of the first-step peer averages.

Usage:  python3 network_construction_stats.py --data <csv> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import empirical_core as ec  # noqa: E402

# Codes of the friend-nomination items that are not Add Health IDs (Add Health codebook):
# 77777777 friend attends neither the sample school nor its sister school; 88888888 friend
# attends the sister school, not on the list; 99999999 friend attends the sample school, not
# on the list; 99959995 out-of-range identification number.
NON_ID_CODES = (77777777, 88888888, 99999999, 99959995)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = ec.load_empirical_data(args.data, seed=0)
    raw = pd.read_csv(args.data)
    FR = ec.FRIEND_COLUMNS
    kept_ids = set(data["school_ids"])
    d = raw.loc[(raw["female"] != 8) & raw["scid"].isin(kept_ids)].copy()
    n_students = int(len(d))
    if n_students != sum(len(y) for y in data["y_list"]):
        raise SystemExit("analysis sample does not match the loader")
    aid_school = dict(zip(raw["aid"].astype(np.int64), raw["scid"]))
    in_sample = dict(zip(d["aid"].astype(np.int64), d["scid"]))

    per = []
    for r in d.itertuples(index=False):
        cells = [getattr(r, c) for c in FR]
        vals = [int(v) for v in cells if pd.notna(v)]
        non_id = [v for v in vals if v in NON_ID_CODES or v <= 0]
        ids = [v for v in vals if v not in NON_ID_CODES and v > 0]
        me, sc = int(r.aid), r.scid
        self_n = sum(v == me for v in ids)
        linked = {v for v in ids if v != me and in_sample.get(v) == sc}
        other_school = sum(1 for v in ids if v != me and v in aid_school and aid_school[v] != sc)
        not_in_extract = sum(1 for v in ids if v not in aid_school)
        dropped_extract = sum(1 for v in ids if v != me and v in aid_school
                              and aid_school[v] == sc and v not in in_sample)
        per.append((len(vals), len(non_id), len(ids), len(linked), self_n, other_school,
                    not_in_extract, dropped_extract))
    per = np.array(per, dtype=float)
    cols = ["cells_used", "non_id_codes", "id_nominations", "in_sample_friends", "self",
            "other_school", "id_not_in_extract", "same_school_not_in_analysis_sample"]
    nom = {c: float(per[:, j].mean()) for j, c in enumerate(cols)}
    nom["share_no_nomination"] = float(np.mean(per[:, 0] == 0))
    nom["share_no_id_nomination"] = float(np.mean(per[:, 2] == 0))
    nom["share_id_nominees_in_sample"] = float(per[:, 3].sum() / max(per[:, 2].sum() - per[:, 4].sum(), 1))

    # Degree statistics of the analysis network F^g (as built by the loader).
    out_deg = np.concatenate([F.sum(1) for F in data["FF_list"]])
    in_deg = np.concatenate([F.sum(0) for F in data["FF_list"]])
    if not np.allclose(np.sort(out_deg), np.sort(per[:, 3])) or abs(out_deg.sum() - per[:, 3].sum()) > 0:
        raise SystemExit("nomination count does not reproduce the loader's network")
    ties = sum(F.sum() for F in data["FF_list"])
    recip = sum((F * F.T).sum() for F in data["FF_list"])
    school_mean_deg = np.array([F.sum() / F.shape[0] for F in data["FF_list"]])
    peer = [X[:, 0] for X in data["X_list"]]
    allp = np.concatenate(peer)
    within = np.concatenate([p - p.mean() for p in peer])
    G = len(peer)
    net = {
        "out_degree_mean": float(out_deg.mean()), "out_degree_sd": float(out_deg.std(ddof=1)),
        "out_degree_max": int(out_deg.max()),
        "in_degree_mean": float(in_deg.mean()), "in_degree_sd": float(in_deg.std(ddof=1)),
        "in_degree_max": int(in_deg.max()),
        "school_max_in_degree_median": float(np.median([F.sum(0).max() for F in data["FF_list"]])),
        "share_out_degree_0": float(np.mean(out_deg == 0)),
        "share_in_degree_0": float(np.mean(in_deg == 0)),
        "share_isolated": float(np.mean((out_deg == 0) & (in_deg == 0))),
        "n_ties": int(ties), "share_ties_reciprocated": float(recip / ties),
        "share_schools_mean_degree_below_0.5": float(np.mean(school_mean_deg < 0.5)),
        "school_mean_degree_median": float(np.median(school_mean_deg)),
        "peer_term_mean": float(allp.mean()), "peer_term_sd": float(allp.std(ddof=1)),
        "peer_term_within_school_sd": float(np.sqrt(np.sum(within ** 2) / (len(allp) - G))),
        "peer_term_within_share_of_variance": float(np.sum(within ** 2) / np.sum((allp - allp.mean()) ** 2)),
        "peer_term_within_sd_connected": float(np.sqrt(np.mean(np.concatenate(
            [(p - p.mean())[F.sum(1) > 0] for p, F in zip(peer, data["FF_list"])]) ** 2))),
    }
    sizes = np.array([len(y) for y in data["y_list"]])
    funnel = {
        "extract_rows": int(data["n_rows_raw"]), "extract_schools": int(raw["scid"].nunique()),
        "dropped_missing_gender_rows": int(data["n_rows_female_missing"]),
        "dropped_small_schools": len(data["dropped_min_size"]),
        "dropped_first_step_schools": len(data["dropped_first_step"]),
        "dropped_first_step_students": int(sum(r["n_students"] for r in data["dropped_first_step"])),
        "dropped_first_step_no_links": bool(all(abs(r["mean_peer_term"]) < 1e-12
                                                for r in data["dropped_first_step"])),
        "analysis_schools": G, "analysis_students": n_students,
        "school_size_mean": float(sizes.mean()), "school_size_median": float(np.median(sizes)),
        "school_size_min": int(sizes.min()), "school_size_max": int(sizes.max()),
        "school_size_harmonic_mean": float(G / np.sum(1.0 / sizes)),
        "n_schools_size_ge_200": int(np.sum(sizes >= 200)),
    }
    res = {"funnel": funnel, "nominations_per_student": nom, "network": net,
           "non_id_codes": list(NON_ID_CODES)}
    (out / "network_stats.json").write_text(json.dumps(res, indent=2))
    rows = [(f"{k1}.{k2}", v) for k1 in ("funnel", "nominations_per_student", "network")
            for k2, v in res[k1].items()]
    pd.DataFrame(rows, columns=["statistic", "value"]).to_csv(out / "network_stats.csv", index=False)
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
