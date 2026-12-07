#!/usr/bin/env python3
"""Run a whole simulation campaign from ONE submission.

A campaign is a set of units (runner, design config, seed), described by a
spec YAML (see campaigns/README.md). ``./campaign.sh submit <spec>`` submits
three SLURM jobs at once, chained by dependencies:

  1. prepare  (1 task)       ``campaign.py prepare``: expands the spec into
     ``units_all.tsv`` (every unit) and ``manifest.tsv`` (the units whose
     output does not exist yet, most expensive first);
  2. workers  (ONE array of W tasks, afterok:prepare) ``campaign.py worker``:
     each worker repeatedly claims the next free unit and runs it, until no
     unit is left (dynamic load balancing; no per-seed jobs);
  3. finalize (1 task, afterany:workers) ``campaign.py finalize``: checks every
     output, writes STATUS.txt and, if the campaign is complete, runs the
     spec's ``finalize_cmd`` (e.g. the table script).

Each unit runs exactly as before: one python process
``<runner>.py run-one --config C --seed S --output_dir <root>/<runner> --skip_existing``,
so outputs are identical to the per-seed array jobs. Outputs are written
atomically by the runners (temp file + rename), so a unit is done iff its
parquet exists.

Claims. A worker claims unit i by creating ``claims/<i>.<attempt>`` with
O_CREAT|O_EXCL (atomic on the shared file system) and touches it every
HEARTBEAT seconds while the unit runs. A claim not touched for STALE seconds
belongs to a dead worker (node failure, time limit) and can be taken over by
creating the next attempt's file. A unit whose run fails is retried once by
the same worker; failures are recorded in ``failed/<i>.<attempt>``. Workers
stop claiming new units ``reserve_minutes`` before their time limit and, on
SIGTERM, kill the running unit and release its claim.

If a campaign ends incomplete (STATUS.txt says so), rerun the same
``./campaign.sh submit`` command: prepare lists only the missing units.

Memory classes. Units matched by the spec's ``big`` mapping (runner -> config
globs) get class "big" and come first in the manifest. ``campaign.sh`` then
submits a second worker array (``big_workers`` x ``big_mem``) whose workers
run big units first and then help with the normal ones; the normal array
skips big units. A run killed by signal 9 (out of memory) is not retried on
the same worker; big-memory workers re-run such units (``--rescue-killed``).

Only the standard library is needed by ``worker``; ``prepare`` uses
rev_config (numpy, yaml) and ``finalize`` uses pyarrow.
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import glob
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]

RUNNER_PY = {
    "main": "simulation_runner_rev.py",
    "oracle": "oracle_simulation_runner_rev.py",
}
# Relative cost per G*T, for longest-first ordering only (rough, from the
# 2026-11-05 full run: main ~ 0.75-0.9 s per 100 G*T with B=500).
COST_FACTOR = {"main": 1.0, "oracle": 0.15, "pooled": 0.003}

MANIFEST_COLS = ["idx", "runner", "runner_py", "config", "name", "seed", "out", "est", "cls"]
HEARTBEAT = 60          # seconds between claim touches while a unit runs
STALE = 20 * 60         # a claim older than this belongs to a dead worker
MAX_ATTEMPTS = 3        # per unit and campaign submission (incl. stale takeovers)


def _now() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _log(msg: str) -> None:
    print(f"[{_now()}] {msg}", flush=True)


# --------------------------------------------------------------------------
# spec
# --------------------------------------------------------------------------
def load_spec(path: Path) -> Dict:
    import yaml

    with open(path) as f:
        spec = yaml.safe_load(f) or {}
    for key in ("name", "root", "seeds", "jobs"):
        if key not in spec:
            raise ValueError(f"{path}: missing key {key!r}")
    spec["root"] = str(Path(os.path.expanduser(str(spec["root"]))).resolve())
    start, count = str(spec["seeds"]).split(":")
    spec["seed_list"] = list(range(int(start), int(start) + int(count)))
    if not isinstance(spec["jobs"], dict) or not spec["jobs"]:
        raise ValueError(f"{path}: 'jobs' must map runner -> list of configs")
    for runner in spec["jobs"]:
        if runner not in RUNNER_PY:
            raise ValueError(f"{path}: unknown runner {runner!r} (use {sorted(RUNNER_PY)})")
    big = spec.get("big") or {}
    if not isinstance(big, dict) or any(r not in spec["jobs"] for r in big):
        raise ValueError(f"{path}: 'big' must map runners listed in 'jobs' to config globs")
    spec["big"] = {r: ([v] if isinstance(v, str) else list(v)) for r, v in big.items()}
    return spec


def _big_paths(spec: Dict) -> set:
    """(runner, resolved config path) pairs of the memory-heavy units."""
    out = set()
    for runner, patterns in spec.get("big", {}).items():
        for pat in patterns:
            hits = glob.glob(str(REPO / pat))
            if not hits:
                raise FileNotFoundError(f"big: no config matches {pat!r}")
            out |= {(runner, os.path.abspath(h)) for h in hits}
    return out


def expand_units(spec: Dict) -> List[Dict]:
    sys.path.insert(0, str(REPO))
    import rev_config as rc

    units: List[Dict] = []
    seen = set()
    big = _big_paths(spec)
    for runner, patterns in spec["jobs"].items():
        if isinstance(patterns, str):
            patterns = [patterns]
        paths: List[str] = []
        for pat in patterns:
            hits = sorted(glob.glob(str(REPO / pat)))
            if not hits:
                raise FileNotFoundError(f"no config matches {pat!r} (relative to {REPO})")
            paths += hits
        for p in paths:
            cfg = rc.load_design(p)
            allowed = [r.strip() for r in str(cfg.get("runner", "")).split(",") if r.strip()]
            if allowed and runner not in allowed:
                raise ValueError(f"{p}: config is for runner(s) {allowed}, not {runner!r}")
            key = (runner, cfg["name"])
            if key in seen:
                raise ValueError(f"design name {cfg['name']!r} appears twice for runner {runner}")
            seen.add(key)
            boot = 1.0 if cfg["bootstrap_B"] > 0 else 0.12
            cmp_ = 1.3 if (cfg.get("compare") and runner == "oracle") else 1.0
            est = cfg["G"] * cfg["T"] * COST_FACTOR[runner] * boot * cmp_
            # abspath, not resolve(): keep symlinked configs inside the repo tree
            rel = os.path.relpath(os.path.abspath(p), REPO)
            cls = "big" if (runner, os.path.abspath(p)) in big else "normal"
            out_dir = Path(spec["root"]) / runner
            for s in spec["seed_list"]:
                units.append({
                    "runner": runner, "runner_py": RUNNER_PY[runner], "config": rel,
                    "name": cfg["name"], "seed": s,
                    "out": str(rc.output_path(out_dir, cfg, s)), "est": f"{est:.1f}",
                    "cls": cls,
                })
    # Big-memory units first (the big workers take them before helping with the
    # rest), then longest first; ties by design and seed (deterministic).
    units.sort(key=lambda u: (u["cls"] != "big", -float(u["est"]), u["runner"], u["name"], u["seed"]))
    for i, u in enumerate(units):
        u["idx"] = i
    return units


def write_tsv(path: Path, rows: List[Dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in MANIFEST_COLS})
    tmp.replace(path)


def read_tsv(path: Path) -> List[Dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


# --------------------------------------------------------------------------
# prepare
# --------------------------------------------------------------------------
def cmd_prepare(args) -> int:
    spec_path = Path(args.spec).resolve()
    spec = load_spec(spec_path)
    root = Path(spec["root"])
    root.mkdir(parents=True, exist_ok=True)
    units = expand_units(spec)
    todo = [dict(u) for u in units if not Path(u["out"]).exists()]
    for i, u in enumerate(todo):
        u["idx"] = i
    # Previous submission's claims/failures refer to the previous manifest's
    # indices: archive them (campaign.sh refuses to submit while workers of
    # this campaign are still queued or running).
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    for d in ("claims", "failed"):
        p = root / d
        if p.exists() and any(p.iterdir()):
            dst = root / "previous" / stamp / d
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(dst))
        (root / d).mkdir(exist_ok=True)
    write_tsv(root / "units_all.tsv", units)
    write_tsv(root / "manifest.tsv", todo)
    for f in ("COMPLETE", "INCOMPLETE"):
        (root / f).unlink(missing_ok=True)
    by: Dict[Tuple[str, str], List] = {}
    for u in units:
        by.setdefault((u["runner"], u["name"]), [0, 0, u["cls"]])[0] += 1
    for u in todo:
        by[(u["runner"], u["name"])][1] += 1
    _log(f"campaign {spec['name']}: {len(units)} units, {len(todo)} to run "
         f"({len(units) - len(todo)} already done), "
         f"{sum(u['cls'] == 'big' for u in todo)} of them big-memory")
    for (r, n), (tot, td, cls) in sorted(by.items()):
        _log(f"  {r:6s} {n}: {td}/{tot} to run{'  [big]' if cls == 'big' else ''}")
    return 0


# --------------------------------------------------------------------------
# worker
# --------------------------------------------------------------------------
class Worker:
    def __init__(self, root: Path, python: str, time_limit: float, reserve: float,
                 classes=("normal",), rescue_killed: bool = False):
        self.root = root
        # Unit classes this worker runs ("big" units need the big-memory array),
        # and whether it re-runs units that a smaller worker's run was killed on
        # (rc -9: out of memory).
        self.classes = set(classes)
        self.rescue_killed = rescue_killed
        self.claims = root / "claims"
        self.failed = root / "failed"
        self.running = root / "logs" / "running"
        self.running.mkdir(parents=True, exist_ok=True)
        self.python = python
        self.t0 = time.time()
        self.deadline = self.t0 + time_limit - reserve
        jid = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID") or "local"
        tid = os.environ.get("SLURM_ARRAY_TASK_ID", str(os.getpid()))
        self.wid = f"{jid}_{tid}@{socket.gethostname()}"
        self.units = read_tsv(root / "manifest.tsv")
        self.proc: Optional[subprocess.Popen] = None
        self.claim_path: Optional[Path] = None
        self.stop = False
        self.n_done = self.n_fail = 0
        signal.signal(signal.SIGTERM, self._on_term)

    # -- signals -----------------------------------------------------------
    def _on_term(self, signum, frame):
        _log(f"SIGTERM: stopping (running unit claim: {self.claim_path})")
        self.stop = True
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.claim_path is not None:
            try:  # mark the claim stale at once so another worker can take it
                os.utime(self.claim_path, (0, 0))
            except OSError:
                pass
        sys.exit(143)

    # -- claims ------------------------------------------------------------
    def _try_claim(self, idx: int, attempt: int) -> Optional[Path]:
        p = self.claims / f"{idx}.{attempt}"
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return None
        with os.fdopen(fd, "w") as f:
            f.write(f"{self.wid} {_now()}\n")
        return p

    def _claim_state(self) -> Dict[int, Tuple[int, float]]:
        """idx -> (latest attempt, mtime of its claim file)."""
        state: Dict[int, Tuple[int, float]] = {}
        with os.scandir(self.claims) as it:
            for e in it:
                parts = e.name.split(".")
                if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
                    continue
                i, a = int(parts[0]), int(parts[1])
                if i not in state or a > state[i][0]:
                    try:
                        state[i] = (a, e.stat().st_mtime)
                    except FileNotFoundError:
                        continue
        return state

    # -- running a unit ----------------------------------------------------
    def _run(self, u: Dict, claim: Path, attempt: int) -> bool:
        cmd = [self.python, u["runner_py"], "run-one", "--config", u["config"],
               "--seed", u["seed"], "--output_dir", str(self.root / u["runner"]),
               "--skip_existing"]
        env = dict(os.environ)
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS"):
            env.setdefault(k, "1")
        env["PYTHONUNBUFFERED"] = "1"
        _log(f"START unit {u['idx']} attempt {attempt}: {u['runner']} {u['name']} seed {u['seed']}")
        t = time.time()
        unit_log = self.running / f"{u['idx']}.{attempt}.log"
        self.claim_path = claim
        with open(unit_log, "w") as lf:
            try:
                self.proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=lf,
                                             stderr=subprocess.STDOUT)
            except OSError as exc:  # e.g. python not found: a failed run, not a dead worker
                lf.write(f"could not start {cmd[0]}: {exc}\n")
                self.proc = None
            while self.proc is not None:  # wait, touching the claim every HEARTBEAT seconds
                try:
                    self.proc.wait(timeout=HEARTBEAT)
                    break
                except subprocess.TimeoutExpired:
                    try:
                        os.utime(claim)
                    except OSError:
                        pass
        rc = self.proc.returncode if self.proc is not None else -1
        self.proc = None
        self.claim_path = None
        ok = rc == 0 and Path(u["out"]).exists()
        # Mark the claim as ended (for `campaign.sh status`); the claim file itself
        # stays, so no other worker claims this attempt again.
        try:
            Path(str(claim) + ".end").touch()
        except OSError:
            pass
        dt = time.time() - t
        text = unit_log.read_text(errors="replace")
        print("".join("    " + ln + "\n" for ln in text.splitlines()), end="", flush=True)
        if ok:
            self.n_done += 1
            unit_log.unlink(missing_ok=True)
            _log(f"DONE  unit {u['idx']} ({dt:.0f}s)")
        else:
            self.n_fail += 1
            shutil.move(str(unit_log), str(self.failed / f"{u['idx']}.{attempt}.log"))
            with open(self.failed / f"{u['idx']}.{attempt}", "w") as f:
                f.write(f"{self.wid} {_now()} rc={rc}\n{' '.join(cmd)}\n"
                        f"output: failed/{u['idx']}.{attempt}.log\n")
            _log(f"FAIL  unit {u['idx']} attempt {attempt} rc={rc} ({dt:.0f}s)")
        return ok

    def _failed_rc(self, i: int, a: int) -> Optional[int]:
        """Return code recorded for a failed attempt, None if it did not fail."""
        p = self.failed / f"{i}.{a}"
        try:
            first = p.read_text().split("\n", 1)[0]
        except OSError:
            return None
        for tok in first.split():
            if tok.startswith("rc="):
                try:
                    return int(tok[3:])
                except ValueError:
                    return -999
        return -999

    def _work_on(self, u: Dict, claim: Path, attempt: int) -> None:
        ok = self._run(u, claim, attempt)
        if ok or self.stop or attempt + 1 >= MAX_ATTEMPTS or time.time() >= self.deadline:
            return
        # A run killed by signal 9 (out of memory) would be killed again here:
        # leave it to a big-memory worker (rescue_killed) instead.
        if self._failed_rc(int(u["idx"]), attempt) == -9 and not self.rescue_killed:
            _log(f"unit {u['idx']} was killed (rc -9, likely out of memory): left for a big-memory worker")
            return
        # Otherwise retry once, at once, under the next attempt number.
        nxt = self._try_claim(int(u["idx"]), attempt + 1)
        if nxt is not None:
            self._run(u, nxt, attempt + 1)

    def run(self) -> int:
        mine = [u for u in self.units if u.get("cls", "normal") in self.classes]
        _log(f"worker {self.wid}: {len(mine)} of {len(self.units)} units in manifest are of class(es) "
             f"{sorted(self.classes)}; claims until {_dt.datetime.fromtimestamp(self.deadline):%Y-%m-%d %H:%M}"
             f"{'; rescues killed units' if self.rescue_killed else ''}")
        # Pass 1: fresh units in manifest order (big-memory first, then longest first).
        for u in mine:
            if self.stop or time.time() >= self.deadline:
                break
            if Path(u["out"]).exists():
                continue
            claim = self._try_claim(int(u["idx"]), 0)
            if claim is not None:
                self._work_on(u, claim, 0)
        # Pass 2+: take over units whose claim went stale (dead worker) and,
        # for big-memory workers, units whose run was killed (rc -9).
        while not self.stop and time.time() < self.deadline:
            state = self._claim_state()
            taken = False
            now = time.time()
            for u in (self.units if self.rescue_killed else mine):
                if time.time() >= self.deadline:
                    break
                i = int(u["idx"])
                if Path(u["out"]).exists() or i not in state:
                    continue
                a, mt = state[i]
                if a + 1 >= MAX_ATTEMPTS:
                    continue  # out of attempts
                rc = self._failed_rc(i, a)
                if rc is None:
                    if now - mt < STALE:
                        continue  # running elsewhere
                    why = f"stale (attempt {a} idle {now - mt:.0f}s)"
                elif rc == -9 and self.rescue_killed:
                    why = f"killed in attempt {a} (rc -9)"
                else:
                    continue  # failed for good
                claim = self._try_claim(i, a + 1)
                if claim is not None:
                    _log(f"taking over unit {i}: {why}")
                    self._work_on(u, claim, a + 1)
                    taken = True
                    break
            if not taken:
                break
        _log(f"worker {self.wid} exits: {self.n_done} done, {self.n_fail} failed runs, "
             f"{(time.time() - self.t0) / 3600:.2f} h")
        return 0


def cmd_worker(args) -> int:
    w = Worker(Path(args.root).resolve(), args.python, args.time_limit, args.reserve * 60,
               classes=[c.strip() for c in args.classes.split(",") if c.strip()],
               rescue_killed=args.rescue_killed)
    return w.run()


# --------------------------------------------------------------------------
# finalize / status
# --------------------------------------------------------------------------
def _check_outputs(units: List[Dict], validate: bool) -> Tuple[List[Dict], List[Dict]]:
    done, missing = [], []
    pq = None
    if validate:
        import pyarrow.parquet as pq  # noqa: F811
    for u in units:
        p = Path(u["out"])
        if not p.exists():
            missing.append(u)
            continue
        if pq is not None:
            try:
                pq.read_metadata(p)
            except Exception:
                p.rename(p.with_name(p.name + ".corrupt"))
                missing.append(u)
                continue
        done.append(u)
    return done, missing


def summarize(root: Path, validate: bool) -> Tuple[str, int]:
    units = read_tsv(root / "units_all.tsv")
    done, missing = _check_outputs(units, validate)
    by: Dict[Tuple[str, str], List[int]] = {}
    for u in units:
        by.setdefault((u["runner"], u["name"]), [0, 0])[1] += 1
    for u in done:
        by[(u["runner"], u["name"])][0] += 1
    failed = ([p for p in (root / "failed").iterdir() if p.suffix != ".log"]
              if (root / "failed").exists() else [])
    lines = [f"campaign root: {root}", f"checked: {_now()}",
             f"units: {len(done)}/{len(units)} done, {len(missing)} missing, "
             f"{len(failed)} failed run(s) recorded in failed/", ""]
    lines += [f"{r:6s} {n:45s} {d:5d}/{t}" for (r, n), (d, t) in sorted(by.items())]
    if missing:
        lines += ["", "first missing units:"]
        lines += [f"  {u['runner']} {u['name']} seed {u['seed']}" for u in missing[:30]]
    return "\n".join(lines) + "\n", len(missing)


def cmd_finalize(args) -> int:
    root = Path(args.root).resolve()
    text, n_missing = summarize(root, validate=True)
    (root / "STATUS.txt").write_text(text)
    print(text, flush=True)
    if n_missing:
        (root / "INCOMPLETE").write_text(f"{_now()} {n_missing} unit(s) missing\n")
        _log("INCOMPLETE. Rerun the same './campaign.sh submit' command to run only the "
             "missing units.")
        return 3
    spec = load_spec(root / "campaign.yaml")
    cmd = str(spec.get("finalize_cmd") or "").strip()
    if cmd:
        cmd = cmd.replace("{root}", str(root))
        _log(f"all units done; running finalize_cmd in {REPO}:\n  {cmd}")
        with open(root / "logs" / "finalize_cmd.log", "w") as f:
            rc = subprocess.run(cmd, shell=True, cwd=REPO, stdout=f, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            _log(f"finalize_cmd failed (rc={rc}); see logs/finalize_cmd.log")
            return rc
    (root / "COMPLETE").write_text(f"{_now()}\n")
    _log("COMPLETE")
    return 0


def cmd_status(args) -> int:
    text, _ = summarize(Path(args.root).resolve(), validate=False)
    print(text)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--spec", required=True)
    p = sub.add_parser("worker")
    p.add_argument("--root", required=True)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--time-limit", type=float, required=True, help="seconds (the job's --time)")
    p.add_argument("--reserve", type=float, default=30.0,
                   help="minutes before the time limit after which no new unit is started")
    p.add_argument("--classes", default="normal",
                   help="comma-separated unit classes to run (normal; big,normal for big-memory workers)")
    p.add_argument("--rescue-killed", action="store_true",
                   help="also re-run units whose run was killed (rc -9) on another worker")
    p = sub.add_parser("finalize")
    p.add_argument("--root", required=True)
    p = sub.add_parser("status")
    p.add_argument("--root", required=True)
    args = ap.parse_args(argv)
    return {"prepare": cmd_prepare, "worker": cmd_worker,
            "finalize": cmd_finalize, "status": cmd_status}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
