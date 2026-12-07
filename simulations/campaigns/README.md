# Simulation campaigns: one submission per run

`./campaign.sh` runs a whole set of simulations (many runners × designs × seeds) from **one** command.

## How it works
`./campaign.sh submit <spec>` submits exactly **three** SLURM jobs (four when memory classes are used, see below), chained by dependencies:

| Job | What it does |
|---|---|
| `cmp_<name>_prep` (1 task) | Expands the spec into `units_all.tsv` (every unit = runner, config, seed) and `manifest.tsv` (units whose output does not exist yet), most expensive first. |
| `cmp_<name>_work` (one array of `workers` tasks, 1 CPU each) | Each worker claims the next free unit, runs it, and repeats until nothing is left. Expensive units go first, so the workers finish at about the same time. |
| `cmp_<name>_fin` (1 task, after the workers end) | Checks every output file, writes `STATUS.txt`, and, if all units are done, runs `finalize_cmd` (e.g. the table script) and writes `COMPLETE`. |

**Each unit runs exactly as before.** A unit is one call:

    python3 <runner>_rev.py run-one --config C --seed S --output_dir <root>/<runner> --skip_existing

So the outputs are identical to per-seed array jobs, in the same layout: `<root>/{main,oracle}/<design>/G=<G>/T=<T>/seed_<s>.parquet`.

**Robustness:**
- A worker that dies (node failure, time limit) leaves a claim that stops being refreshed. After 20 minutes another worker takes the unit over.
- A unit that fails is retried once, and the failure is logged in `failed/`.
- Workers start no new unit in the last `reserve_minutes` of their time limit.
- If `STATUS.txt` says INCOMPLETE, rerun the **same** `submit` command. Only the missing units run.

## Commands (login node: bash and SLURM only, no Python)

    ./campaign.sh submit campaigns/<spec>.yaml --dry-run   # show the three sbatch commands
    ./campaign.sh submit campaigns/<spec>.yaml             # submit
    ./campaign.sh status campaigns/<spec>.yaml             # done/expected per design, queue state
    ./campaign.sh cancel campaigns/<spec>.yaml

## Spec

```yaml
name: unified_pilot            # job names cmp_<name>_{prep,work,fin}
root: ~/sim_runs/unified_pilot
seeds: "2024:20"               # START:COUNT, the same for every unit
jobs:                          # runner -> config paths or globs (relative to the repo)
  main:   [configs/unified/*.yaml]
  oracle: [configs/unified/*.yaml]
python: python3
workers: 128                   # <=128 CPUs, <=32 per node, <=4 nodes per user
mem: 4G                        # per worker
time: "1-00:00:00"             # per worker
reserve_minutes: 60            # >= the longest single unit
partition: large
qos: <qos>
exclude: "<nodes>"
finalize_cmd: "python3 revision/make_sim_tables.py --root {root} --out {root}/paper_tables"
finalize_mem: 16G
finalize_time: "01:00:00"
```

**Memory classes (optional).** Units that need more memory than `mem` go to a second worker array:

```yaml
big:                           # runner -> configs whose units need big_mem
  main: [configs/unified/uni_anchor_G400_T200.yaml]
big_workers: 16                # a second array, cmp_<name>_big
big_mem: 8G
```

How the classes behave:
- Big workers run the big units first, then help with the normal ones.
- Normal workers skip big units.
- A run killed by signal 9 (out of memory) is not retried on the same worker. Big workers re-run such units at the end.
- Keep `workers × mem + big_workers × big_mem` within the limits of the cluster. `submit` prints the total.

Notes on the spec:
- A config's `runner:` field must list the runner it is used with. For example, `s2b*` configs are oracle only.
- Keep the top-level keys flat. `campaign.sh` reads the scalars with `sed`; only `jobs` is nested.

## Files in the campaign root
| File | Content |
|---|---|
| `campaign.yaml` | Copy of the spec used |
| `RUN_INFO.txt` | One block per submission: date, code SHA, modified files, resources, job IDs |
| `JOBS.txt` | The current submission's job IDs |
| `units_all.tsv`, `manifest.tsv` | All units; the units of the current submission |
| `claims/`, `failed/` | Claim files (`<unit>.<attempt>`); failure records and their logs |
| `logs/` | `prepare_*.log`, `worker_<job>_<task>.log` (each unit's output, in order), `finalize_*.log`, `finalize_cmd.log` |
| `STATUS.txt`, `COMPLETE` / `INCOMPLETE` | Written by the finalize job |
| `previous/` | Claims and failures of earlier submissions of the same campaign |

## Specs here
| Spec | Purpose |
|---|---|
| `smoke.yaml` | 9 units at (100,50). The outputs must equal the 2026-11-05 full run's files for seeds 2024–2026. |
| `full_2026-11-05.yaml` | The 2026-11-05 full run written as one campaign (a template). |
| `smoke_recheck.yaml` | Same 9 units as `smoke.yaml` in a fresh root: a regression check after code changes. |
| `unified_pilot.yaml` | Unified design (`configs/unified/`): 19 designs × 20 seeds, main and oracle runners. `finalize_cmd` runs `revision/unified_summary.py`. |
| `unified_full.yaml` | Unified design, full run: 19 designs + 3 S6 tuning configs × 1000 seeds (41,000 units, about 3,250 CPU-hours), 128 workers × 4G. |
