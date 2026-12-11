# Replication package: "Social Interactions Models with Latent Structures"

Code for the working paper by Zhongjian Lin, Zhentao Shi and Yapeng Zheng,
[arXiv:2602.06435](https://arxiv.org/abs/2602.06435). Section and table numbers below refer to
the current version of the paper, which may be newer than the version on arXiv.

The repository reproduces

- the empirical application of Section 5 and Appendix D (savings accounts in 75 Indian villages),
- the Monte Carlo simulations of Section 4 and Appendix C.

It also holds the code and aggregate results of an application to the Add Health data, which is
not in the current version of the paper (see "Add Health application" below).

No data file is in the repository. The village data are public and are downloaded by the user.
The Add Health data are restricted and cannot be shared.

## Quick start

Python 3.13 is assumed. From the repository root:

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt      # Linux, macOS: .venv/bin/python
.venv/Scripts/python -m nbconvert --to notebook --execute --output-dir runs/executed notebooks/savings_application.ipynb
```

The notebook runs in under a minute in its default **quick mode**. It reads the stored aggregate
results in `results/savings`, rebuilds every table and the figure, compares them with the files
used in the paper (`reference_tables/savings`), checks the numbers quoted in the text, and stops
with an error if anything differs. Quick mode needs no data file and no solver licence. Setting
`MODE = "full"` in the first code cell recomputes everything from the data.

## Contents

| Path | Content |
|---|---|
| `notebooks/savings_application.ipynb` | Section 5 and Appendix D, stored with the outputs of a quick-mode run. |
| `classo/` | Estimation code: first-step NPL, scaled C-Lasso, classification, post-classification NPL, information criterion, bootstrap bias correction, APEs, tests of slope homogeneity. `classo/README.md` maps the paper to the functions. |
| `applications/savings/` | Data download with checksums, data preparation, the pipeline (one command per step), the table script. |
| `applications/addhealth/`, `notebooks/addhealth_application.ipynb`, `results/addhealth/` | The Add Health application: pipeline, export of aggregates, notebook, stored aggregates. |
| `results/savings/` | Stored aggregate results: estimates, IC values, bootstrap draws of the estimators, test draws. |
| `simulations/` | Runners, design files, campaign scripts, the table script and the script of Figure 3, with `GUIDE.md`. |
| `reference_tables/` | The LaTeX tables and the figure file as used in the paper. |
| `tools/compare_tables.py` | Compares generated tables with the reference tables. |

Generated files go to `output/` and `runs/`, which git ignores.

## Paper items

| Item | Where | Run time |
|---|---|---|
| Tables 5 to 8, Figure 4, the homogeneity tests and the robustness checks of Section 5, Table D.1 | `notebooks/savings_application.ipynb`, quick mode | 20 seconds |
| The same from the raw data | same notebook, `MODE = "full"` | about 20 CPU-hours |
| Tables 1 to 4 and C.1 to C.4 | `simulations/GUIDE.md` | about 5,600 CPU-hours on a cluster |
| Figure 3, first-step estimates of the peer effect in one replication, checked against the paper's figure | `python simulations/first_step_figure.py` | 1 minute |
| Simulation numbers quoted in the text of Section 4 and Appendix C | `python -I simulations/check_text_numbers.py` | 1 second |
| Two replications of the baseline design, checked against the paper's run | `python simulations/smoke_test.py` | 2 minutes |

## Savings application

**Data.** Banerjee, Chandrasekhar, Duflo and Jackson (2013), Harvard Dataverse,
<https://doi.org/10.7910/DVN/U3BIHX>, file `datav4.0.zip`, licence CC0 1.0. `data/README.md`
gives the commands that verify the archive and build the analysis files.

**Full mode.** The steps and their cost with the settings of the paper, on one core unless stated:

| Step | Cost |
|---|---|
| Estimation and IC, K = 1, …, 4 | 2 minutes |
| Bias correction and APEs, 1,000 bootstrap draws for K = 1 and K = 2 | 1.7 CPU-hours |
| Homogeneity tests, 1,000 draws, whole procedure rerun in each draw | 13 CPU-hours |
| Robustness checks (tuning constant, starting values, 50 subsamples) | 5 CPU-hours |
| Appendix D | 6 minutes with 20 processes |

`WORKERS` in the notebook sets the number of processes. The times stated in Section 4 of the
paper are longer, because that run shared the machine with other jobs.
`applications/savings/pipeline.py` prints the command line of every step, so each step can also
be run by hand. A reduced run for a first check: `B_BIAS = 100`, `B_TEST = 49`,
`SUBSAMPLES = "1:5"`. The estimates, the IC and the classification are then exact.

## Add Health application

The procedure is applied to the friendship networks of 119 schools (9,262 students) in the Add
Health data, with risky behavior as the outcome. The information criterion selects one cluster,
and the two bootstrap tests do not reject slope homogeneity (p-values 0.358 and 0.285). With
one peer effect for male friends and one for female friends, the criterion again selects one
cluster (Section 7 of the notebook).
`notebooks/addhealth_application.ipynb` shows the results from the stored aggregates in a few
seconds, without any data.

The data are restricted-use and are not in this repository. `applications/addhealth/DATA.md`
explains how to apply for them, which variables the code needs, and which results are exported.
The stored results cover the whole sample and the partition with two clusters. Statistics of
groups of fewer than 20 schools, minima and maxima, and counts of dropped students or schools
are left out. A licensed user reruns everything with `MODE = "full"` (about 50 CPU-hours).

## Simulations

`simulations/GUIDE.md` lists, for every table, the designs, the runner, the campaign and the
command of the table script. The full set is 76,000 replications, run once on a SLURM cluster.
The outputs of single replications are not stored here.

Figure 3 uses one replication only. `simulations/first_step_figure.py` computes it again, draws
the figure, and compares it with the paper's figure in about one minute. It needs no solver.

## Solver

The C-Lasso step solves a convex problem with [cvxpy](https://www.cvxpy.org) and
[MOSEK](https://www.mosek.com), which has a free academic licence. No licence file is in this
repository, and the quick mode does not need one. No other step uses a convex solver.

Setting `CLASSO_SOLVER=CLARABEL` uses the open-source solver Clarabel instead
(`classo/solver_choice.py`). On the savings data it gives the same selected number of clusters,
the same classification, and the same Tables 6 to 8. For K = 3 and K = 4, which the IC does not
select, it stops at a different partition, and IC(3) changes in the fourth decimal.

## Seeds

| Object | Seed |
|---|---|
| Bias-correction bootstrap | `2024 + j` for chunk j = 0, …, 19 of 50 draws each. The stored draws are reproduced only with 1,000 draws in 20 chunks. |
| Test draw b | `100000 + b` |
| Subsample s of the villages | `RandomState(s)`, s = 1, …, 50 |
| Simulations | replication seeds 2024 to 3023 in every design, 500 bootstrap draws |
| Figure 3 | replication seed 2024 of design (i) with G = 400 |

## Limits of reproducibility

- Across machines the results agree to rounding error (about 1e-15), not bit for bit. All tables
  are reproduced to every printed digit.
- In the simulations, a difference of 1e-16 changed the C-Lasso partition in about 0.2% of the
  replications on a CPU without AVX-512. The Monte Carlo tables can therefore move in the last
  printed digit on other hardware.
- The random-effects columns of Table C.2 come from an optimiser that stops at a tolerance. Two
  machines agree on them to about 1e-5.
- Software: Python 3.13, with the package versions pinned in `requirements.txt`.
