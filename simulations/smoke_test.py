#!/usr/bin/env python3
"""Smoke example of the simulations: a few replications of the baseline design on a laptop.

Runs the main runner (C-Lasso, IC, post-classification estimates, bootstrap, pooled fit) and the
oracle runner (true clusters, bootstrap, RE and CRE) for design (i) at (G, n) = (100, 25), the
smallest cell of the paper's grid, with the paper's settings (B = 500).  Each replication is the
unchanged call the cluster campaign made::

    python simulation_runner_rev.py run-one --config configs/unified_v5/uni_anchor_G100_T25.yaml \
        --seed 2024 --output_dir <out>/main

The outputs are then compared with ``smoke_reference.json``, which holds the same replications of
the full run behind the paper's tables (campaign ``unified_v5``, seeds 2024 to 2026).  The paper's
run was made on Linux nodes with AVX-512; another machine reproduces it to rounding error unless
a replication sits on a classification tie (see the README, "Limits of reproducibility").
The RE and CRE estimators of the oracle runner come from a numerical optimiser and agree to
about 1e-5.

Usage (from the repository root)::

    python simulations/smoke_test.py                 # seeds 2024 and 2025, two processes
    python simulations/smoke_test.py --seeds 3 --jobs 6

Run time: 55 to 80 seconds per main replication and 30 to 40 seconds per oracle replication on
one core (measured on the test machine).  MOSEK is needed (see the README for the solver).
The runners import their sibling modules, so they are started without ``python -I``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONFIG = "configs/unified_v5/uni_anchor_G100_T25.yaml"
DESIGN, G, T = "uni_anchor_G100_T25", 100, 25
RUNNERS = {"main": "simulation_runner_rev.py", "oracle": "oracle_simulation_runner_rev.py"}
FIRST_SEED = 2024
REFERENCE = HERE / "smoke_reference.json"
# Columns that are not results: run time, host, date.
SKIP = ("time", "seconds", "elapsed", "host", "date", "timestamp", "duration")


def parquet(out: Path, runner: str, seed: int) -> Path:
    return out / runner / DESIGN / f"G={G}" / f"T={T}" / f"seed_{seed}.parquet"


def record(path: Path) -> dict:
    """The numeric results of one replication, as {column: number or list of numbers}."""
    df = pd.read_parquet(path)
    if len(df) != 1:
        raise SystemExit(f"{path}: expected one row, found {len(df)}")
    rec = {}
    for c in df.columns:
        if any(s in c.lower() for s in SKIP):
            continue
        v = df[c].iloc[0]
        if isinstance(v, (bool, np.bool_)):
            rec[c] = int(v)
        elif isinstance(v, (int, float, np.integer, np.floating)):
            rec[c] = None if not np.isfinite(v) else float(v)
        elif isinstance(v, (list, tuple, np.ndarray)):
            try:
                a = np.asarray(v, dtype=float).reshape(-1)
            except (TypeError, ValueError):
                continue
            if a.size <= 512:
                rec[c] = [None if not np.isfinite(x) else float(x) for x in a]
    return rec


def make_reference(src: Path, seeds) -> None:
    ref = {"design": DESIGN, "config": CONFIG, "source": "campaign unified_v5 (the paper's run)",
           "records": {r: {str(s): record(parquet(src, r, s)) for s in seeds} for r in RUNNERS}}
    REFERENCE.write_text(json.dumps(ref, indent=0) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {REFERENCE}")


# The RE and CRE comparison estimators (columns cmp_*) maximise a likelihood with a quasi-Newton
# routine that stops at a tolerance, so two machines agree on them to about 1e-5 only.  All other
# columns are compared at 1e-8.
TOL, TOL_CMP = 1e-8, 1e-4


def compare(rec: dict, ref: dict) -> tuple[float, float, list]:
    """Largest absolute difference (other columns, cmp_* columns) and the columns out of tolerance."""
    worst, worst_cmp, bad = 0.0, 0.0, []
    for c, a in ref.items():
        if c not in rec:
            bad.append((c, "missing"))
            continue
        x = np.array([np.nan if t is None else t for t in np.atleast_1d(rec[c])], dtype=float)
        y = np.array([np.nan if t is None else t for t in np.atleast_1d(a)], dtype=float)
        if x.shape != y.shape or not np.array_equal(np.isnan(x), np.isnan(y)):
            bad.append((c, "shape or missing values"))
            continue
        d = float(np.nanmax(np.abs(x - y))) if np.isfinite(x).any() else 0.0
        if c.startswith("cmp_"):
            worst_cmp = max(worst_cmp, d)
        else:
            worst = max(worst, d)
        if d > (TOL_CMP if c.startswith("cmp_") else TOL):
            bad.append((c, d))
    return worst, worst_cmp, bad


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=2, help="number of seeds, from 2024 (reference: 3)")
    ap.add_argument("--jobs", type=int, default=2, help="replications run at the same time")
    ap.add_argument("--out", default=str(ROOT / "runs" / "sim_smoke"))
    ap.add_argument("--make-reference", default=None, metavar="DIR",
                    help="(author) write smoke_reference.json from the full run's files in DIR")
    a = ap.parse_args(argv)
    seeds = [FIRST_SEED + i for i in range(a.seeds)]
    if a.make_reference:
        make_reference(Path(a.make_reference), seeds)
        return
    out = Path(a.out).resolve()   # the runners are started in this folder, so the path must be absolute
    env = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1")
    todo = [(r, s) for s in seeds for r in RUNNERS]
    running, t0 = [], time.time()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    while todo or running:
        while todo and len(running) < a.jobs:
            r, s = todo.pop(0)
            log = open(out / "logs" / f"{r}_{s}.log", "w", encoding="utf-8")
            cmd = [sys.executable, RUNNERS[r], "run-one", "--config", CONFIG, "--seed", str(s),
                   "--output_dir", str(out / r), "--skip_existing"]
            running.append((r, s, time.time(),
                            subprocess.Popen(cmd, cwd=HERE, env=env, stdout=log, stderr=log), log))
        for item in list(running):
            r, s, t, p, log = item
            if p.poll() is not None:
                log.close()
                running.remove(item)
                print(f"[{r} seed {s}] exit code {p.returncode} ({time.time() - t:.0f}s)", flush=True)
                if p.returncode != 0:
                    raise SystemExit(f"failed; see {out / 'logs' / f'{r}_{s}.log'}")
        time.sleep(1.0)
    print(f"all replications done in {time.time() - t0:.0f}s\n")

    show = {"main": ["K_selected", "PPER", "post_b_beta_0_0", "post_b_beta_0_1", "post_b_beta_1_0", "post_b_beta_1_1"],
            "oracle": ["post_b_beta_0_0", "post_b_beta_0_1", "post_b_beta_1_0", "post_b_beta_1_1"]}
    ref = json.loads(REFERENCE.read_text(encoding="utf-8"))["records"] if REFERENCE.exists() else {}
    ok = True
    for r in RUNNERS:
        for s in seeds:
            rec = record(parquet(out, r, s))
            shown = {c: (round(rec[c], 4) if isinstance(rec.get(c), float) else rec.get(c))
                     for c in show[r] if c in rec}
            line = f"[{r} seed {s}] {len(rec)} result columns; {shown}"
            if str(s) in ref.get(r, {}):
                worst, worst_cmp, bad = compare(rec, ref[r][str(s)])
                line += f"; max |difference from the paper's run| = {worst:.2e}"
                if r == "oracle":
                    line += f" (RE and CRE columns: {worst_cmp:.2e})"
                if bad:
                    ok = False
                    line += f"; {len(bad)} column(s) out of tolerance, e.g. {bad[:3]}"
            print(line)
    print("\nSmoke example", "agrees with the paper's run." if ok else
          "DIFFERS from the paper's run in the columns listed above.")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
