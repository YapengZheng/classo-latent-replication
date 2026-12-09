"""Savings application (Section 5): the steps from the prepared data to the stored results.

The notebook ``notebooks/savings_application.ipynb`` calls the functions below.  Every
estimation step is a command line of one of the drivers in ``classo/``, printed before it
runs, so each step can also be run by hand.  The commands and their settings are those of
the run behind the paper.

Steps of the full mode (run folder ``runs/savings/run``, which is not under version control):

  estimate          first-step NPL, scaled C-Lasso for K = 2..4, classification,
                    post-classification NPL, IC                      -> observed.json, inputs.pkl
  bias              parametric bootstrap bias correction and APEs, K = 1 and K = 2  -> bias/
  test              bootstrap test of slope homogeneity, whole procedure rerun in each draw -> draws/
  joint             joint distance statistic from the same draws     -> joint_distance.json
  robust_singles    tuning constant, starting values                 -> robust/<check>.json
  robust_subsamples 50 subsamples of 90% of the villages             -> robust/subsamples/
  robust_summarize                                                   -> robust/robust_summary.json
  variance_share    within-village share of the variance of the peer average
  types_prepare     networks by type of relationship (Appendix D)    -> data/savings/types.pkl
  types_estimate    the procedure with two peer effects, relatives and other links -> types/
  types_bias        its bootstrap bias correction, K = 1 and K = 2   -> types/bias/

``export`` then copies the aggregate results of a run folder (no individual-level data) into a
results folder with the layout of ``results/savings``.

A step whose output exists is skipped unless ``force=True``.  The bootstrap draws do not depend
on the number of processes actually running, with one exception that matters for exact
replication: ``bias`` and ``types_bias`` split the B draws into ``workers`` chunks with seeds
2024, 2025, ..., so the stored draws are reproduced only with ``B=1000, workers=20`` (20
processes are started whatever the number of cores).
"""
from __future__ import annotations

import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CLASSO = ROOT / "classo"
DATA = ROOT / "data" / "savings"
RUN = ROOT / "runs" / "savings" / "run"
STORED = ROOT / "results" / "savings"

# The robustness checks that the paper reports: the C-Lasso tuning constant (0.05 and 0.2,
# baseline 0.1), other starting values of the C-Lasso (mean and median of the village-level
# estimates, baseline zero) and of the first step (CCP 0.5, another placeholder seed).
# generic_robust.py implements further checks, which the paper does not report; they are not
# run and not exported here.
SINGLES = ["lam0.05", "lam0.2", "start_mean", "start_median", "fs_half", "fs_seed1"]


def py(script: str, *args, log: Path | None = None) -> None:
    """Run ``python -I -X utf8 classo/<script> args`` with one numerical thread per process."""
    cmd = [sys.executable, "-I", "-X", "utf8", str(CLASSO / script), *[str(a) for a in args]]
    print("$ " + " ".join(["python", "-I", "-X", "utf8", f"classo/{script}", *[_rel(a) for a in args]]),
          flush=True)
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[v] = "1"
    t0 = time.time()
    if log is None:
        subprocess.run(cmd, check=True, env=env, cwd=ROOT)
    else:
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w", encoding="utf-8") as f:
            subprocess.run(cmd, check=True, env=env, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        print(f"  log: {_rel(log)}", flush=True)
    print(f"  done in {time.time() - t0:.0f}s", flush=True)


def _rel(p) -> str:
    """Paths inside the repository are printed relative to it; everything else as it is."""
    if not isinstance(p, Path) and not (isinstance(p, str) and Path(p).is_absolute()):
        return str(p)
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except (ValueError, OSError):
        return str(p)


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

def estimate(run: Path = RUN, data: Path = DATA, force: bool = False) -> None:
    if (run / "observed.json").exists() and (run / "inputs.pkl").exists() and not force:
        print(f"[estimate] {_rel(run / 'observed.json')} exists, skipped")
        return
    run.mkdir(parents=True, exist_ok=True)
    py("generic_homtest.py", "observed", "--nodes", data / "nodes.csv", "--edges", data / "edges.csv",
       "--out", run, log=run / "log_observed.txt")


def bias(run: Path = RUN, B: int = 1000, workers: int = 20, force: bool = False) -> None:
    f = run / "bias" / "bias_K2.json"
    if f.exists() and json.loads(f.read_text())["B"] == B and not force:
        print(f"[bias] {_rel(f)} exists with B = {B}, skipped")
        return
    py("generic_bias.py", "--run", run, "--B", B, "--workers", workers, "--also_k2",
       log=run / "log_bias.txt")


def test(run: Path = RUN, B: int = 1000, workers: int = 16) -> None:
    """Draws 0..B-1 (seed 100000 + b).  Draws already on disk are kept, so the step resumes."""
    py("generic_homtest.py", "run-draws", "--out", run, "--B", B, "--workers", workers,
       log=run / "log_draws.txt")


def joint(run: Path = RUN) -> None:
    py("joint_distance.py", "--run", run, log=run / "log_joint.txt")


def robust_singles(run: Path = RUN, workers: int = 8, only=None) -> None:
    args = ["singles", "--run", run, "--out", run / "robust", "--workers", workers,
            "--only", ",".join(only or SINGLES)]
    py("generic_robust.py", *args, log=run / "log_robust_singles.txt")


def robust_subsamples(run: Path = RUN, seeds: str = "1:50", workers: int = 8) -> None:
    py("generic_robust.py", "subsamples", "--run", run, "--out", run / "robust", "--seeds", seeds,
       "--workers", workers, log=run / "log_robust_subsamples.txt")


def robust_summarize(run: Path = RUN) -> None:
    py("generic_robust.py", "summarize", "--run", run, "--out", run / "robust",
       log=run / "log_robust_summarize.txt")


def variance_share(run: Path = RUN) -> dict:
    """Within-village share of the variance of the peer average W p, with p the CCPs of the
    homogeneous model (``p_null`` of ``inputs.pkl``).  No estimation."""
    with open(run / "inputs.pkl", "rb") as f:
        d = pickle.load(f)
    p, pos, pbar, grp = d["p_null"], 0, [], []
    for g, FF in enumerate(d["FF_list"]):
        n = FF.shape[0]
        deg = FF.sum(axis=1)
        pb = np.where(deg > 0, FF @ p[pos:pos + n] / np.maximum(deg, 1), 0.0)
        pbar.append(pb)
        grp.append(np.full(n, g))
        pos += n
    pbar, grp = np.concatenate(pbar), np.concatenate(grp)
    s = pd.DataFrame({"g": grp, "pbar": pbar})
    within = float(((s.pbar - s.groupby("g").pbar.transform("mean")) ** 2).sum()
                   / ((s.pbar - s.pbar.mean()) ** 2).sum())
    out = {"within_village_share_of_var_peer_average": within, "sd_peer_average": float(s.pbar.std())}
    (run / "robust").mkdir(exist_ok=True)
    (run / "robust" / "variance_share.json").write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------------------
# Appendix D: one peer effect per type of relationship (relatives, other links)
# ---------------------------------------------------------------------------

def types_prepare(run: Path = RUN, data: Path = DATA, force: bool = False) -> None:
    """Networks of the twelve relationship types among the respondents of the run, from the archive."""
    if (data / "types.pkl").exists() and (data / "types_report.json").exists() and not force:
        print(f"[types_prepare] {_rel(data / 'types.pkl')} exists, skipped")
        return
    cmd = [sys.executable, "-I", "-X", "utf8", str(HERE / "prepare_types.py"), "--data", str(data),
           "--run", str(run), "--out", str(data)]
    print("$ python -I -X utf8 applications/savings/prepare_types.py --data " + _rel(data) + " --run "
          + _rel(run) + " --out " + _rel(data), flush=True)
    t0 = time.time()
    with open(run / "log_types_prepare.txt", "w", encoding="utf-8") as f:
        subprocess.run(cmd, check=True, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    print(f"  done in {time.time() - t0:.0f}s", flush=True)


def types_estimate(run: Path = RUN, data: Path = DATA, force: bool = False) -> None:
    """The procedure of ``estimate`` with two peer averages: links between relatives, other links."""
    out = run / "types"
    if (out / "observed.json").exists() and (out / "state.pkl").exists() and not force:
        print(f"[types_estimate] {_rel(out / 'observed.json')} exists, skipped")
        return
    # multi_type_peers.py reads <s3>/run/inputs.pkl and <s3>/run/observed.json
    s3 = run / "types_input"
    (s3 / "run").mkdir(parents=True, exist_ok=True)
    for name in ("inputs.pkl", "observed.json"):
        shutil.copyfile(run / name, s3 / "run" / name)
    py("multi_type_peers.py", "observed", "--s3", s3, "--types", data / "types.pkl", "--spec", "kin",
       "--out", out, log=run / "log_types_observed.txt")


def types_bias(run: Path = RUN, B: int = 1000, workers: int = 20, force: bool = False) -> None:
    f = run / "types" / "bias" / "draws_K2.npz"
    if f.exists() and len(np.load(f)["beta"]) == B and not force:
        print(f"[types_bias] {_rel(f)} exists with B = {B}, skipped")
        return
    py("multi_type_peers.py", "bias", "--out", run / "types", "--B", B, "--workers", workers,
       log=run / "log_types_bias.txt")


# ---------------------------------------------------------------------------
# Export of the aggregate results, and the reverse step for the stored draws
# ---------------------------------------------------------------------------

_SEP = re.compile(r"[\\/]")


def _strip_token(tok: str) -> str:
    """Last component of a token that is a file path (absolute, or written with backslashes)."""
    is_path = "\\" in tok or re.match(r"^(?:[A-Za-z]:)?/(?:[^/]+/)+[^/]*$", tok) or tok.startswith("../")
    return _SEP.split(tok.rstrip("\\/"))[-1] if is_path else tok


def _no_abs_paths(o):
    """Replace file paths in strings by their last component (the stored files carry no
    machine-specific paths)."""
    if isinstance(o, dict):
        return {k: _no_abs_paths(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_no_abs_paths(v) for v in o]
    if isinstance(o, str):
        return " ".join(_strip_token(t) for t in o.split(" "))
    return o


def _copy_json(src: Path, dst: Path, drop=()) -> None:
    o = json.loads(src.read_text())
    for k in drop:
        o.pop(k, None)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(_no_abs_paths(o), indent=1), encoding="utf-8", newline="\n")


def export(run: Path, out: Path, data: Path | None = None, robust: Path | None = None) -> None:
    """Copy the aggregate results of a run folder to ``out`` (layout of ``results/savings``).

    Not copied: ``inputs.pkl`` (the individual data and the network) and the logs.  With
    ``data`` given, ``descriptives.json`` is computed from ``nodes.csv`` / ``edges.csv``.
    """
    from tables import compute_descriptives  # noqa: E402  (same folder)
    run, out = Path(run), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _copy_json(run / "observed.json", out / "observed.json")
    files = sorted((run / "draws").glob("draw_*.json")) if (run / "draws").exists() else []
    if files:
        with open(out / "draws.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for g in files:
                f.write(json.dumps(json.loads(g.read_text())) + "\n")
    for name in ("summary.json", "joint_distance.json"):
        if (run / name).exists():
            _copy_json(run / name, out / name, drop=("run",))
    if (run / "bias").exists():
        (out / "bias").mkdir(exist_ok=True)
        for g in sorted((run / "bias").glob("bias_K*.json")):
            _copy_json(g, out / "bias" / g.name)
        for g in sorted((run / "bias").glob("draws_K*.npz")):
            shutil.copyfile(g, out / "bias" / g.name)
        if (run / "bias" / "bias_table.csv").exists():
            (out / "bias" / "bias_table.csv").write_bytes(
                (run / "bias" / "bias_table.csv").read_bytes().replace(b"\r\n", b"\n"))
    rb = Path(robust) if robust is not None else run / "robust"
    if rb.exists():
        (out / "robust").mkdir(exist_ok=True)
        for name in SINGLES + ["variance_share"]:
            if (rb / f"{name}.json").exists():
                _copy_json(rb / f"{name}.json", out / "robust" / f"{name}.json", drop=("run",))
        if (rb / "robust_summary.json").exists():   # the reported checks only
            o = json.loads((rb / "robust_summary.json").read_text())
            o = {k: v for k, v in o.items() if k not in ("run", "missing", "contextual")}
            o["singles"] = {k: v for k, v in o.get("singles", {}).items() if k in SINGLES}
            (out / "robust" / "robust_summary.json").write_text(
                json.dumps(_no_abs_paths(o), indent=1), encoding="utf-8", newline="\n")
        if (rb / "subsamples.csv").exists():
            (out / "robust" / "subsamples.csv").write_bytes(
                (rb / "subsamples.csv").read_bytes().replace(b"\r\n", b"\n"))
    ty = run / "types"
    if (ty / "observed.json").exists() and (ty / "bias" / "bias_table.csv").exists():
        (out / "types" / "bias").mkdir(parents=True, exist_ok=True)
        _copy_json(ty / "observed.json", out / "types" / "observed.json")
        (out / "types" / "bias" / "bias_table.csv").write_bytes(
            (ty / "bias" / "bias_table.csv").read_bytes().replace(b"\r\n", b"\n"))
        for g in sorted((ty / "bias").glob("draws_K*.npz")):
            shutil.copyfile(g, out / "types" / "bias" / g.name)
        with open(run / "inputs.pkl", "rb") as f:        # village sizes, in the order of the run
            sizes = [int(len(y)) for y in pickle.load(f)["y_list"]]
        tdesc = {"group_sizes": sizes}
        if data is not None and (Path(data) / "types_report.json").exists():
            tdesc["types_report"] = json.loads((Path(data) / "types_report.json").read_text())
        (out / "types" / "descriptives.json").write_text(json.dumps(tdesc, indent=1), encoding="utf-8",
                                                         newline="\n")
    if data is not None:
        obs = json.loads((run / "observed.json").read_text())
        desc = compute_descriptives(Path(data) / "nodes.csv", Path(data) / "edges.csv", obs)
        rep = Path(data) / "build_report.json"
        if rep.exists():                                 # counts of the sample construction
            desc["sample"] = json.loads(rep.read_text()).get("sample", {})
        (out / "descriptives.json").write_text(json.dumps(desc, indent=1), encoding="utf-8", newline="\n")
    print(f"[export] {_rel(run)} -> {_rel(out)}")


def materialize_draws(results: Path, run: Path) -> None:
    """Rebuild ``observed.json`` and ``draws/draw_*.json`` of a run folder from a results
    folder, so that the summarizing commands of the drivers can be run on the stored draws."""
    results, run = Path(results), Path(run)
    (run / "draws").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(results / "observed.json", run / "observed.json")
    for line in (results / "draws.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            (run / "draws" / f"draw_{r['draw']:05d}.json").write_text(line)


def full(run: Path = RUN, data: Path = DATA, workers: int = 16, B_bias: int = 1000,
         B_test: int = 1000, bias_workers: int = 20, subsample_seeds: str = "1:50",
         singles=None, force: bool = False) -> None:
    """All steps in order.  ``workers`` processes for the test draws and the robustness runs."""
    estimate(run, data, force)
    bias(run, B_bias, bias_workers, force)
    test(run, B_test, workers)
    joint(run)
    robust_singles(run, min(workers, 8), singles)
    robust_subsamples(run, subsample_seeds, workers)
    robust_summarize(run)
    variance_share(run)
    types_prepare(run, data, force)
    types_estimate(run, data, force)
    types_bias(run, B_bias, bias_workers, force)


if __name__ == "__main__":
    import argparse
    sys.path.insert(0, str(HERE))
    ap = argparse.ArgumentParser(description="Savings application: run the steps, or export a run folder")
    ap.add_argument("step", choices=["estimate", "bias", "test", "joint", "robust_singles",
                                     "robust_subsamples", "robust_summarize", "variance_share",
                                     "types_prepare", "types_estimate", "types_bias", "full", "export"])
    ap.add_argument("--run", default=str(RUN))
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--out", default=None, help="export: the results folder to write")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--B", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    run, data = Path(a.run), Path(a.data)
    if a.step == "estimate":
        estimate(run, data, a.force)
    elif a.step == "bias":
        bias(run, a.B or 1000, 20, a.force)
    elif a.step == "test":
        test(run, a.B or 1000, a.workers)
    elif a.step == "joint":
        joint(run)
    elif a.step == "robust_singles":
        robust_singles(run, min(a.workers, 8))
    elif a.step == "robust_subsamples":
        robust_subsamples(run, workers=a.workers)
    elif a.step == "robust_summarize":
        robust_summarize(run)
    elif a.step == "variance_share":
        print(variance_share(run))
    elif a.step == "types_prepare":
        types_prepare(run, data, a.force)
    elif a.step == "types_estimate":
        types_estimate(run, data, a.force)
    elif a.step == "types_bias":
        types_bias(run, a.B or 1000, 20, a.force)
    elif a.step == "full":
        full(run, data, a.workers, force=a.force)
    else:
        export(run, Path(a.out or STORED), data)
