# `classo/`: the estimation code

## Where each object of the paper is computed

| Object in the paper | Function |
|---|---|
| First-step NPL estimate of each group | `empirical_core.prob_est_full` |
| Scaled C-Lasso objective and its solution | `empirical_core.PNL_est`, with the metric of `classo_metric_matrix` (`within_diag`) |
| C-Lasso from K = 2 to K_max and classification to the nearest centre | `empirical_core.classo_classify`, `classify`; the path over K is `empirical_robustness.classo_path` |
| Post-classification NPL with group effects | `empirical_core.hat_IC_full` (it calls `_npl_fit`) |
| Tuning: C-Lasso penalty `c_rho s_Y^2 n^(-1/3)` and IC penalty `(1/4) log(log n)/n`, `n = N/G` | `empirical_core.tuning_parameters`, `ic_lambda`, `tuning_n` |
| Information criterion and the selected number of clusters | `run_homogeneity_test.select_K`; `IC(K) = F(K) + lambda p K` with `F(K) = 2 NLL(K)/N` |
| Parametric bootstrap (Algorithm 2) | `empirical_core.cluster_parametric_bootstrap` |
| Debiased estimate and interval | `empirical_core.bootstrap_inference`: debiased = estimate − median(draw − estimate), basic bootstrap interval |
| Average partial effects | `empirical_core.build_ape_cluster`, `cluster_APE`, `solve_equilibrium_W`, `ape_average` |
| Bootstrap test of slope homogeneity, fit-gain statistic `D2 = (N/G)[F(1) − F(2)]` | `run_homogeneity_test.statistics`; one draw reruns the whole procedure (`second_step`) |
| Joint-distance statistic `d'[Σ(1/G1 + 1/G2)]⁻¹d` | `joint_distance.py` |

## Drivers

The drivers take any dataset in the `nodes.csv` / `edges.csv` format.

| Script | What it does |
|---|---|
| `generic_homtest.py observed` | sample rules, first step, C-Lasso for K = 2..4, IC, homogeneous null model |
| `generic_homtest.py run-draws` / `draws` / `summarize` | draws of the homogeneity test, p-value |
| `generic_bias.py` | bootstrap bias correction and APEs for K = 1 and K = 2 |
| `joint_distance.py` | joint-distance statistic from the stored draws |
| `generic_robust.py singles` / `subsamples` / `summarize` | robustness checks |
| `multi_type_peers.py observed` / `bias` | the model of Appendix D with one peer average per type of link |

The Add Health application has its own drivers, which read the licensed extract:
`run_empirical.py` (estimates, IC, APEs, bootstraps), `run_homogeneity_test.py` (tests),
`run_robustness.py` and `network_construction_stats.py`.

`applications/*/pipeline.py` hold the exact command lines, and the notebooks call them. Run
the scripts with `python -I -X utf8`. They add their own folder to the import path and set one
numerical thread per process.

## Remarks

- Only `empirical_core.PNL_est` uses a convex solver (cvxpy with MOSEK). `solver_choice.py` sends
  those calls to another cvxpy solver when the environment variable `CLASSO_SOLVER` is set.
- The code's names differ from the paper's. In the code `lambda1` (or `lam` for its constant) is
  the C-Lasso penalty, which the paper calls ρ with constant c_ρ, and `rho` is the IC penalty,
  which the paper calls λ. `T` is the group size n.
- `empirical_core.KAPPA_G` is a lower bound on the IC penalty from an earlier version of the
  rule. The savings protocol sets it to zero, so the IC penalty is `(1/4) log(log n)/n`.
- The core modules were first written for school data, so some names and comments refer to
  schools and students. `generic_robust.py` implements more checks than the paper reports.
