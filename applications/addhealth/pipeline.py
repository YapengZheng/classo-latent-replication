"""Full-mode pipeline of the Add Health application.

The data are restricted-use and are not in this repository (see ``DATA.md`` in this folder).
Every step reads the licensed extract in place and writes into a run folder, which must stay on
the machine that is allowed to hold the data.  The screen output of the estimation scripts goes
to log files inside the run folder and is never shown, because some lines list schools.  Only
the last step, ``export``, produces files that may leave that machine: the aggregates that
``export_aggregates.py`` selects and checks.

Steps (``python applications/addhealth/pipeline.py <step> --data <csv> [--run runs/addhealth]``)

  main       estimates, IC path, APEs and the two bootstraps (run_empirical.py)   ~25 min, 1 core
  netstats   sample funnel and network statistics                                 ~1 min
  observed   observed statistics of the homogeneity tests and the null model      ~5 min
  draws      bootstrap draws of the tests, about 170 s each on one core;
             1,000 draws are about 47 CPU-hours (--B, --first, --workers)
  summarize  p-values of the fit-gain test and of the joint-distance test
  robust     robustness checks (several CPU-hours)
  export     aggregate results -> ``--out`` (default ``runs/addhealth/export``)
  full       all of the above in this order

Settings: K = 1..4, n = N/G in both tuning rules, the scaled C-Lasso
(``within_diag``), c_rho = 0.1, B = 1000 for the bias correction, seeds 0 (first step), 2024
(bias-correction bootstrap) and 100000 + b (test draw b).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CLASSO = ROOT / "classo"
PROTOCOL = ["--K_max", "4", "--n_rule", "mean", "--classo_metric", "within_diag"]
ROBUST = ["--kmax-ic", "4", "--kmax", "4", "--n_rule", "mean", "--classo_metric", "within_diag"]
ENV = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")


def py(script: str, *args, log: Path) -> None:
    """Run one script of ``classo/``; everything it prints goes to ``log`` (not to the screen)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(CLASSO / script), *map(str, args)]
    t0 = time.time()
    with open(log, "a", encoding="utf-8") as fh:
        fh.write("$ " + " ".join(cmd) + "\n")
        fh.flush()
        code = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=ENV).returncode
    print(f"  {script} {args[0] if args and not str(args[0]).startswith('--') else ''}".rstrip()
          + f": exit code {code} ({time.time() - t0:.0f}s), log {log.name}", flush=True)
    if code != 0:
        raise SystemExit(f"{script} failed; read {log} on the machine that holds the data")


def main_run(data, run: Path, B: int = 1000) -> None:
    py("run_empirical.py", "--data", data, "--out", run / "main", "--B", B, *PROTOCOL,
       "--ape_weight", "school", log=run / "logs" / "main.log")


def netstats(data, run: Path) -> None:
    py("network_construction_stats.py", "--data", data, "--out", run / "netstats",
       log=run / "logs" / "netstats.log")


def observed(data, run: Path) -> None:
    if (run / "homtest" / "observed.json").exists():
        print("  observed.json exists; kept")
        return
    py("run_homogeneity_test.py", "observed", "--data", data, "--out", run / "homtest", *PROTOCOL,
       log=run / "logs" / "homtest_observed.log")


def draws(data, run: Path, B: int = 1000, first: int = 0, workers: int = 1) -> None:
    """Draws first .. first+B-1; existing draws are skipped, so the step can be resumed."""
    workers = max(1, min(workers, B))
    bounds = [first + round(i * B / workers) for i in range(workers + 1)]

    def one(i):
        if bounds[i] < bounds[i + 1]:
            py("run_homogeneity_test.py", "draws", "--data", data, "--out", run / "homtest",
               "--start", bounds[i], "--stop", bounds[i + 1],
               log=run / "logs" / f"homtest_draws_{bounds[i]:05d}.log")
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, range(workers)))


def summarize(run: Path) -> None:
    py("run_homogeneity_test.py", "summarize", "--out", run / "homtest",
       log=run / "logs" / "homtest_summarize.log")


def robust(data, run: Path, boot_B: int = 200) -> None:
    out, log = run / "robust", run / "logs" / "robust.log"
    common = ["--data", data, "--out", out, *ROBUST]
    py("run_robustness.py", "network", "ic", "tuning", *common, log=log)
    py("run_robustness.py", "starts", "--start-range", "0:10", *common, log=log)
    py("run_robustness.py", "subsample", "--sub-range", "0:50", *common, log=log)
    # Variant q leaves out schools named by their identifiers, which are not in this
    # repository; it is run only if the user supplies them.
    variants = "a1,b,c,d,q,s1,s2,s3" if os.environ.get("ADDHEALTH_QUASI_SEPARATED_SCIDS") else "a1,b,c,d,s1,s2,s3"
    if "q" not in variants.split(","):
        print("  variant q (quasi-separated schools out) skipped: ADDHEALTH_QUASI_SEPARATED_SCIDS is not set")
    py("run_robustness.py", "netvar", "--variants", variants, "--boot-B", boot_B, *common, log=log)
    py("run_robustness.py", "contextual", "--ctx-first-step", "contextual", "--boot-B", boot_B,
       *common, log=log)
    py("run_robustness.py", "report", *common, log=log)


def export(run: Path, out: Path) -> None:
    """Aggregates only; the script stops if a file could reveal a school or a student."""
    cmd = [sys.executable, str(HERE / "export_aggregates.py"), "--main", str(run / "main"),
           "--out", str(out)]
    for name in ("homtest", "netstats", "robust"):
        if (run / name).exists():
            cmd += [f"--{name}", str(run / name)]
    code = subprocess.run(cmd, env=ENV).returncode
    if code != 0:
        raise SystemExit("export_aggregates.py stopped: nothing may be copied from this run")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["main", "netstats", "observed", "draws", "summarize", "robust",
                                     "export", "full"])
    ap.add_argument("--data", default=str(ROOT / "data" / "addhealth" / "Add_health_risky.csv"))
    ap.add_argument("--run", default=str(ROOT / "runs" / "addhealth"))
    ap.add_argument("--out", default=None, help="export folder (default <run>/export)")
    ap.add_argument("--B", type=int, default=1000, help="bootstrap size (main) or number of draws")
    ap.add_argument("--first", type=int, default=0, help="first draw")
    ap.add_argument("--workers", type=int, default=1, help="processes for the draws")
    ap.add_argument("--no-robust", action="store_true", help="full: skip the robustness checks")
    a = ap.parse_args(argv)
    run = Path(a.run)
    out = Path(a.out) if a.out else run / "export"
    if a.step != "export" and a.step != "summarize" and not Path(a.data).exists():
        raise SystemExit(f"data file not found: {a.data}\nSee applications/addhealth/DATA.md.")
    if a.step in ("main", "full"):
        main_run(a.data, run, a.B if a.step == "main" else 1000)
    if a.step in ("netstats", "full"):
        netstats(a.data, run)
    if a.step in ("observed", "full"):
        observed(a.data, run)
    if a.step in ("draws", "full"):
        draws(a.data, run, a.B, a.first, a.workers)
    if a.step in ("summarize", "full"):
        summarize(run)
    if a.step == "robust" or (a.step == "full" and not a.no_robust):
        robust(a.data, run)
    if a.step in ("export", "full"):
        export(run, out)


if __name__ == "__main__":
    main()
