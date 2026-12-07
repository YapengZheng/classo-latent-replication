"""Build the analysis files of the savings application (Section 5) from the public archive.

Source: Banerjee, Chandrasekhar, Duflo and Jackson (2013), "The Diffusion of Microfinance",
Science 341, archive datav4.0.zip (Harvard Dataverse, doi:10.7910/DVN/U3BIHX).  The functions
``_adj``, ``_edges``, ``build_individual`` and ``describe`` are those of the script used for the
paper, unchanged apart from reading the files from the zip archive.

Only data files are read (.dta and .csv members of the archive).  The archive is not unpacked
and nothing in it is executed.

What the script does
--------------------
* Unit: a surveyed individual, i.e. a row of ``individual_characteristics.dta``.  One exact
  duplicate row is dropped.  Group = village (75 villages), id = ``pid``.
* Outcome ``y``: 1 if ``savings`` == 1 ("Do you have a bank or savings account?" yes), 0 if 2.
* Covariates: ``age``; ``female`` (``resp_gend`` == 2); ``educ_years`` (from ``educ``, see
  ``EDUC_YEARS``); ``shg`` (``shgparticipate`` == 1, member of a self-help group); ``work``
  (``workflag`` == 1, worked last week).
* Sample: individuals with ``savings``, ``shgparticipate`` and ``workflag`` in {1, 2}
  (52 respondents are dropped).  No village is dropped.
* Network: ``adj_allVillageRelationships_vilno_<v>.csv`` (the union of the twelve relationship
  types, symmetric 0/1) restricted to the individuals kept.  ``adjmatrix_key`` is the row of an
  individual in the matrix; this is checked against ``key_vilno_<v>.csv`` for every individual.
* The matrices also cover the villagers who were not interviewed.  The report counts the links
  of the respondents kept to all villagers (``links_all_kept``), which gives the average number
  of links to villagers who were not interviewed.  These links are not used in the estimation.

Output (in ``--out``, default ``data/savings``): ``nodes.csv`` (group, id, y, covariates),
``edges.csv`` (group, src, dst; both directions of every link) and ``build_report.json``.
The SHA256 of the two CSV files (LF line endings) is compared with ``checksums.json``.

Usage (from the repository root)::

    python -I applications/savings/prepare_data.py [--zip data/savings/raw/datav4.0.zip] [--out data/savings]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

EDUC_YEARS = {16: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10,
              11: 11, 12: 12, 13: 13, 14: 15, 15: 12}

# Members of the archive that are read.
IND = "datav4.0/Data/2. Demographics and Outcomes/individual_characteristics.dta"
ADJ = "datav4.0/Data/1. Network Data/Adjacency Matrices/adj_allVillageRelationships_vilno_{v}.csv"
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


def _edges(A: np.ndarray, rows: np.ndarray, ids: np.ndarray, group) -> pd.DataFrame:
    """Directed edge list (both directions) among the kept rows; diagonal ignored."""
    S = A[np.ix_(rows, rows)].copy()
    np.fill_diagonal(S, 0.0)
    i, j = np.nonzero(S)
    return pd.DataFrame({"group": group, "src": ids[i], "dst": ids[j]})


def build_individual(zf: zipfile.ZipFile) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    ind = pd.read_stata(io.BytesIO(zf.read(IND)), convert_categoricals=False)
    n_raw = len(ind)
    ind = ind.drop_duplicates().reset_index(drop=True)
    n_dup = n_raw - len(ind)
    if ind.duplicated("pid").any() or ind.duplicated(["village", "adjmatrix_key"]).any():
        raise SystemExit("individual file: duplicated ids after dropping exact duplicates")
    if not ind["educ"].isin(list(EDUC_YEARS)).all():
        raise SystemExit("individual file: unknown education code")
    nodes, edges, checks = [], [], []
    for v, d in ind.groupby("village", sort=True):
        v = int(v)
        d = d.sort_values("adjmatrix_key").reset_index(drop=True)
        key = np.loadtxt(_text(zf, KEY.format(v=v)), delimiter=",", ndmin=1).astype(np.int64)
        A = _adj(zf, ADJ.format(v=v))
        if A.shape[0] != len(key) or len(np.unique(key)) != len(key):
            raise SystemExit(f"village {v}: key file and matrix differ")
        r = d["adjmatrix_key"].to_numpy() - 1
        if r.min() < 0 or r.max() >= len(key) or not (key[r] == d["pid"].to_numpy()).all():
            raise SystemExit(f"village {v}: adjmatrix_key does not point at pid in the key file")
        keep = d["savings"].isin([1, 2]) & d["shgparticipate"].isin([1, 2]) & d["workflag"].isin([1, 2])
        k = d[keep]
        out = pd.DataFrame({
            "group": v, "id": k["pid"].to_numpy(),
            "y": (k["savings"].to_numpy() == 1).astype(int),
            "age": k["age"].to_numpy().astype(int),
            "female": (k["resp_gend"].to_numpy() == 2).astype(int),
            "educ_years": k["educ"].map(EDUC_YEARS).to_numpy().astype(int),
            "shg": (k["shgparticipate"].to_numpy() == 1).astype(int),
            "work": (k["workflag"].to_numpy() == 1).astype(int)})
        nodes.append(out)
        edges.append(_edges(A, k["adjmatrix_key"].to_numpy() - 1, k["pid"].to_numpy(), v))
        rk = k["adjmatrix_key"].to_numpy() - 1
        checks.append({"village": v, "n_surveyed": int(len(d)), "n_matrix": int(A.shape[0]),
                       "n_kept": int(len(k)), "n_dropped_missing": int((~keep).sum()),
                       "links_all_kept": int(A[rk].sum() - A[rk, rk].sum()),
                       "links_surveyed_kept": int(A[np.ix_(rk, r)].sum() - A[rk, rk].sum())})
    return (pd.concat(nodes, ignore_index=True), pd.concat(edges, ignore_index=True),
            {"villages": checks, "exact_duplicate_rows_dropped": int(n_dup)})


def describe(nodes: pd.DataFrame, edges: pd.DataFrame) -> dict:
    deg = edges.groupby(["group", "src"]).size()
    full = nodes.set_index(["group", "id"]).index
    deg = deg.reindex(full, fill_value=0)
    sizes = nodes.groupby("group").size()
    covs = [c for c in nodes.columns if c not in ("group", "id", "y")]
    return {"G": int(sizes.size), "N": int(len(nodes)), "n_bar": float(sizes.mean()),
            "size_min": int(sizes.min()), "size_max": int(sizes.max()),
            "outcome_mean": float(nodes["y"].mean()),
            "mean_degree": float(deg.mean()), "share_no_links": float((deg == 0).mean()),
            "edge_rows": int(len(edges)),
            "covariate_means": {c: float(nodes[c].mean()) for c in covs},
            "min_within_group_sd": {c: float(nodes.groupby("group")[c].std().min()) for c in covs}}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--zip", default=str(ROOT / "data" / "savings" / "raw" / "datav4.0.zip"))
    ap.add_argument("--out", default=str(ROOT / "data" / "savings"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    with zipfile.ZipFile(a.zip) as zf:
        nodes, edges, rep = build_individual(zf)
    if nodes.isna().any().any():
        raise SystemExit("missing values in nodes")
    out.mkdir(parents=True, exist_ok=True)
    nodes.to_csv(out / "nodes.csv", index=False, lineterminator="\n")
    edges.to_csv(out / "edges.csv", index=False, lineterminator="\n")
    rep = {**describe(nodes, edges), **rep}
    v = rep["villages"]
    links_all = sum(c["links_all_kept"] for c in v) / len(nodes)
    links_surveyed = sum(c["links_surveyed_kept"] for c in v) / len(nodes)
    rep["sample"] = {"n_surveyed": sum(c["n_surveyed"] for c in v),
                     "n_dropped_missing": sum(c["n_dropped_missing"] for c in v),
                     "n_villagers_in_matrices": sum(c["n_matrix"] for c in v),
                     "mean_links_to_all_villagers": links_all,
                     "mean_links_to_villagers_not_interviewed": links_all - links_surveyed}
    (out / "build_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "villages"}, indent=1), flush=True)
    expected = json.loads((HERE / "checksums.json").read_text())["prepared"]
    for name in ("nodes.csv", "edges.csv"):
        got = sha256_file(out / name)
        ok = got == expected[name]
        print(f"[{'ok' if ok else 'DIFFERENT'}] {name} sha256 {got}", flush=True)
        if not ok:
            raise SystemExit(f"{name}: checksum differs from checksums.json ({expected[name]})")


if __name__ == "__main__":
    main()
