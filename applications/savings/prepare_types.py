"""Networks by type of relationship for the savings sample (Appendix D of the paper).

For every village of a run folder of the savings application (``pipeline.estimate``:
``inputs.pkl``), this script reads the twelve individual-level relationship matrices
``adj_<type>_vilno_#.csv`` of the archive datav4.0.zip, restricts them to the respondents of the
estimation sample in the order of ``inputs.pkl`` (village, then pid), and checks that their union
equals the network of the run (``adj_allVillageRelationships``).

Only data files are read (.dta and .csv members of
the archive).  The archive is not unpacked and nothing in it is executed.

Usage (from the repository root)::

    python -I applications/savings/prepare_types.py [--zip data/savings/raw/datav4.0.zip] \
        [--data data/savings] [--run runs/savings/run] [--out data/savings]

Writes ``<out>/types.pkl`` (dict: ``types``, ``group_ids``, ``A`` = {type: [csr per village]})
and ``<out>/types_report.json`` (links per type, respondents without links of a type, overlap
between the types).  ``types.pkl`` holds the networks and stays out of the repository.
"""
from __future__ import annotations

import argparse
import io
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

TYPES = ["borrowmoney", "lendmoney", "keroricecome", "keroricego", "giveadvice", "helpdecision",
         "medic", "nonrel", "rel", "templecompany", "visitcome", "visitgo"]

# Members of the archive that are read.
IND = "datav4.0/Data/2. Demographics and Outcomes/individual_characteristics.dta"
ADJ = "datav4.0/Data/1. Network Data/Adjacency Matrices/adj_{t}_vilno_{v}.csv"
KEY = "datav4.0/Data/1. Network Data/Adjacency Matrix Keys/key_vilno_{v}.csv"


def _text(zf: zipfile.ZipFile, name: str) -> io.StringIO:
    return io.StringIO(zf.read(name).decode("ascii"))


def _adj(zf: zipfile.ZipFile, name: str) -> np.ndarray:
    A = np.loadtxt(_text(zf, name), delimiter=",", dtype=np.float32, ndmin=2)
    if A.shape[0] != A.shape[1]:
        raise SystemExit(f"{name}: not square")
    if not np.isin(A, (0.0, 1.0)).all():
        raise SystemExit(f"{name}: entries other than 0/1")
    if not (A == A.T).all():
        raise SystemExit(f"{name}: not symmetric")
    return A


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--zip", default=str(ROOT / "data" / "savings" / "raw" / "datav4.0.zip"))
    ap.add_argument("--data", default=str(ROOT / "data" / "savings"), help="folder with nodes.csv")
    ap.add_argument("--run", default=str(ROOT / "runs" / "savings" / "run"), help="folder with inputs.pkl")
    ap.add_argument("--out", default=str(ROOT / "data" / "savings"))
    a = ap.parse_args(argv)
    data, run, out = Path(a.data), Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    with open(run / "inputs.pkl", "rb") as f:
        inp = pickle.load(f)
    group_ids = [int(g) for g in inp["group_ids"]]
    nodes = pd.read_csv(data / "nodes.csv").sort_values(["group", "id"]).reset_index(drop=True)

    A_out = {t: [] for t in TYPES}
    deg = {t: [] for t in TYPES + ["all"]}
    pair_counts = np.zeros((len(TYPES), len(TYPES)))
    n_pairs_all = 0
    with zipfile.ZipFile(a.zip) as zf:
        ind = pd.read_stata(io.BytesIO(zf.read(IND)), convert_categoricals=False).drop_duplicates()
        row_of = ind.set_index("pid")["adjmatrix_key"].astype(int) - 1
        for g, v in enumerate(group_ids):
            ids = nodes.loc[nodes["group"] == v, "id"].to_numpy()
            F = np.asarray(inp["FF_list"][g], dtype=np.float32)
            if len(ids) != F.shape[0] or not (nodes.loc[nodes["group"] == v, "y"].to_numpy()
                                              == np.asarray(inp["y_list"][g])).all():
                raise SystemExit(f"village {v}: nodes.csv and inputs.pkl differ")
            key = np.loadtxt(_text(zf, KEY.format(v=v)), delimiter=",", ndmin=1).astype(np.int64)
            rows = row_of.loc[ids].to_numpy()
            if not (key[rows] == ids).all():
                raise SystemExit(f"village {v}: adjmatrix_key does not point at pid")
            union = np.zeros_like(F)
            mats = []
            for t in TYPES:
                S = _adj(zf, ADJ.format(t=t, v=v))[np.ix_(rows, rows)].copy()
                np.fill_diagonal(S, 0.0)
                union = np.maximum(union, S)
                mats.append(S)
                A_out[t].append(csr_matrix(S))
                deg[t].append(S.sum(axis=1))
            if not (union == F).all():
                raise SystemExit(f"village {v}: union of the twelve types differs from the run's network "
                                 f"({int((union != F).sum())} entries)")
            deg["all"].append(F.sum(axis=1))
            n_pairs_all += int(F.sum()) // 2
            for i in range(len(TYPES)):
                for j in range(len(TYPES)):
                    pair_counts[i, j] += float((mats[i] * mats[j]).sum()) / 2

    rep = {"G": len(group_ids), "N": int(sum(len(d) for d in deg["all"])),
           "linked_pairs_all": n_pairs_all, "types": {}}
    for t in TYPES + ["all"]:
        d = np.concatenate(deg[t])
        rep["types"][t] = {"mean_degree": float(d.mean()), "share_no_links": float((d == 0).mean()),
                           "n_no_links": int((d == 0).sum())}
    rep["pairs_by_type"] = {t: int(pair_counts[i, i]) for i, t in enumerate(TYPES)}
    rep["pair_overlap"] = {TYPES[i]: {TYPES[j]: int(pair_counts[i, j]) for j in range(len(TYPES))}
                           for i in range(len(TYPES))}
    with open(out / "types.pkl", "wb") as f:
        pickle.dump({"types": TYPES, "group_ids": group_ids, "A": A_out}, f)
    (out / "types_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "pair_overlap"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
