# Simulations of Section 4 and Appendix C

This folder holds the simulation code as it was run for the paper, a smoke example, the script
of Figure 3, and a script that checks the numbers quoted in the text. The simulations were not
rerun for this package.

## Files

| File | Role |
|---|---|
| `simulation_lib.py` | Numerical core: data generating process, first-step NPL, C-Lasso, post-classification NPL, IC, bootstrap, APEs. |
| `classo_metric.py` | The scaled C-Lasso (config key `classo_metric: within_diag`). |
| `simulation_runner_rev.py` | **Main runner.** One replication of the feasible procedure: C-Lasso for K = 1, …, 4, IC, post-classification estimates and APEs with the bootstrap, and the pooled (K = 1) fit with group effects. |
| `oracle_simulation_runner_rev.py` | **Oracle runner.** One replication with the true clusters: estimates and APEs with the bootstrap, and the random-effects and correlated-random-effects estimators. |
| `pooled_fe.py`, `comparison_estimators.py`, `structural_re.py` | Pooled estimator with group effects; RE and CRE estimators. |
| `rev_config.py` | Reads a config file and builds the design. |
| `configs/unified_v5/*.yaml` | The 57 designs, one file per design and (G, n) cell. |
| `campaign.sh`, `revision/campaign.py`, `campaigns/README.md` | Submission of a whole campaign to SLURM as one worker array. |
| `campaigns/unified_v5.yaml`, `campaigns/unified_v5_s6d.yaml` | The two campaigns behind the paper's tables. |
| `revision/make_sim_tables_unified.py` | **Table script.** With `summary_statistic_rev.py`, `revision/make_sim_tables.py`, `revision/ic_tuning/`. |
| `smoke_test.py`, `smoke_reference.json` | Smoke example (below). |
| `first_step_figure.py`, `first_step_reference.json` | Figure 3 (below). |
| `check_text_numbers.py` | Checks the simulation numbers quoted in the text of the paper against the LaTeX tables (below). |

One replication is one call, which writes one small parquet file:

```
python simulation_runner_rev.py run-one --config configs/unified_v5/<design>.yaml --seed <s> --output_dir <root>/main
python oracle_simulation_runner_rev.py run-one --config configs/unified_v5/<design>.yaml --seed <s> --output_dir <root>/oracle
```

Run these from this folder and without `python -I`, because the runners import their sibling
modules. Every design uses seeds 2024 to 3023 (1,000 replications) and B = 500 bootstrap draws.

## Designs

| Config name | Design in the paper |
|---|---|
| `uni_anchor_G{100,200,400}_T{25,50,100,200}` | (i) baseline, on the 12 cells of the (G, n) grid |
| `uni_gx0_G400_T50`, `uni_gx1_G400_T50` | (ii) no and (iii) strong dependence between group effects and the covariate |
| `uni_bb0p5_G400_T50`, `uni_bb3_G400_T50` | (iv) weak and (v) strong social interactions |
| `uni_nf2_G400_T50`, `uni_nf10_G400_T50` | (vi) sparse and (vii) dense network |
| `uni_s6_lam{0p05,0p2,0p4}_noboot_G*_T*` | baseline with C-Lasso tuning constant 0.05, 0.2 and 0.4 (0.1 in the baseline), no bootstrap |
| `uni_fscale_*`, `uni_bb3_G1600_T25`, `uni_fscale_G1600_T25` | run in the campaign but not used in the paper (a design and two cells that were dropped from the tables) |

In the code `T` is the group size n, `lam` is the C-Lasso tuning constant c_ρ, and `rho` is the
IC penalty.

## From the runs to the tables

The two campaigns were submitted on the cluster with

```
./campaign.sh submit campaigns/unified_v5.yaml          # 64,000 replications
./campaign.sh submit campaigns/unified_v5_s6d.yaml      # 12,000 replications, tuning constant 0.4
```

The second campaign links its designs into the first root. All tables then come from one command
(19 minutes and 6 GB of memory on one core):

```
python revision/make_sim_tables_unified.py --designs v5 --ic plain --main <root> --oracle <root> --out <dir>
```

`<root>` is the folder with `main/` and `oracle/`. `--ic plain` is the IC rule of the paper, λ = ¼ log(log n)/n.

| Paper | File written | Runner | Designs |
|---|---|---|---|
| Table 1, selection of the number of clusters | `tab_ksel.tex` | main | (i), 12 cells |
| Table 2, estimates with the true clusters, original and debiased | `tab_oracle.tex` | oracle | (i), 12 cells |
| Table 3, pooled, post-classification original and debiased | `tab_postclass.tex` | main | (i), 12 cells |
| Table 4, average partial effects | `tab_ape.tex` | main and oracle | (i), 12 cells |
| Table C.1, C-Lasso tuning constant | `tab_app_tuning.tex` | main | (i) and the three tuning sets, 12 cells each |
| Table C.2, fixed effects against RE and CRE | `tab_fe_re.tex` | oracle | (i), 12 cells |
| Table C.3, list of designs | `tab_designs.tex` | none | written from the design list in the table script |
| Table C.4, post-classification estimates across designs | `tab_app_dialpc.tex` | main | (i) to (vii) at (400, 50) |

The script also writes a CSV next to each table and two tables that are not in the paper
(`extra/`). The paper's copies of the eight files are in `reference_tables/simulations/`. Compare
a rebuilt folder with

```
python tools/compare_tables.py <dir> reference_tables/simulations
```

## Cost

Sum of the run times recorded in the 76,000 output files of the two campaigns (one core each):

| Block | Replications | CPU-hours |
|---|---|---|
| Main runner, design (i), 12 cells | 12,000 | 1,255 |
| Main runner, designs (ii) to (vii) at (400, 50) | 6,000 | 682 |
| Main runner, tuning constants 0.05 and 0.2, 12 cells each, no bootstrap | 24,000 | 1,375 |
| Main runner, tuning constant 0.4, 12 cells, no bootstrap | 12,000 | 441 |
| Oracle runner, design (i), 12 cells | 12,000 | 971 |
| Oracle runner, designs (ii) to (vii) at (400, 50) | 6,000 | 271 |
| Run but not used in the paper (dropped design and two (1600, 25) cells) | 4,000 | 597 |
| **Total** | **76,000** | **5,591** |

The first campaign took 41 hours on 128 workers, the second 4 hours. One replication takes from
20 seconds (tuning runs at (100, 25)) to 19 minutes (main runner at (400, 200)). Memory: 5.2 GB
at (400, 200), 2.7 GB at (400, 100), below 2 GB elsewhere.

The campaigns ran on Linux x86-64 nodes of a SLURM cluster, with Python 3.10 and the package
versions of `requirements.txt`. One node without AVX-512 was excluded, so that reruns give
identical files.

## Smoke example

```
python simulations/smoke_test.py                  # seeds 2024 and 2025, two processes, about 2 minutes
python simulations/smoke_test.py --seeds 3 --jobs 6
```

It runs the main and the oracle runner for design (i) at (G, n) = (100, 25) with the paper's
settings and compares every stored number with the same replications of the paper's run
(`smoke_reference.json`, seeds 2024 to 2026). It needs MOSEK. One main replication takes 55 to
80 seconds on the test machine, one oracle replication 30 to 40 seconds.

Expected result: the main runner and the fixed-effects columns of the oracle runner agree with
the paper's run to about 1e-15. The RE and CRE columns agree to about 2e-5, because their
optimiser stops at a tolerance. The test fails if a difference exceeds 1e-8 (1e-4 for the RE and
CRE columns).

## Figure 3

```
python simulations/first_step_figure.py              # about one minute, text set by LaTeX
python simulations/first_step_figure.py --no-tex     # without a LaTeX installation
```

Figure 3 shows the first-step estimates of the peer effect, each of which uses one group. It
is the histogram of the estimate minus the true value over the 400 groups of design (i) with
G = 400, for n = 25, 50, 100 and 200, in the replication with seed 2024. The main runner keeps
only the choice probabilities of the first step, so the script repeats the runner up to the
first step with the same random draws. It writes `fig_first_step.pdf` and
`first_step_estimates.csv` to `output/simulations`. It needs no convex solver.

The script then compares the heights of the bars, the mean and the standard deviation of each
panel with the values of the paper's figure (`first_step_reference.json`). It also checks the two
standard deviations quoted in Section 4 (1.91 at n = 50 and 0.86 at n = 200). It stops with an
error if anything differs. Expected result: equal bars, and means and standard deviations that
agree to about 1e-15 (the tolerance is 1e-6).

The paper's figure is set in the fonts of the paper by LaTeX (packages newtxtext and
newtxmath). `--no-tex` uses the STIX fonts of matplotlib instead and changes nothing else.

## Numbers quoted in the text

```
python -I simulations/check_text_numbers.py                     # the paper's tables in reference_tables/simulations
python -I simulations/check_text_numbers.py --tables <dir>      # a rebuilt table folder
```

Section 4 and Appendix C quote numbers from the tables, for example
the range of a coverage rate over the grid. The script reads the LaTeX files of the eight tables
and checks each quoted statement. It needs no simulation output.

The classification rates of designs (ii) to (vii) quoted in Appendix C are not printed in a
table. The table script writes them to `tab_app_dialpc.csv` in its output folder (one row of
Monte Carlo averages per design and cluster), and the check script reads that file. The paper's
copy is in `reference_tables/simulations`. The per-replication outputs of the campaigns (76,000
small parquet files) are not part of this repository.
