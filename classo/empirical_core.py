"""Consolidated, importable numerical core for the empirical application.

This module re-organizes the numerical functions of the empirical application
into a single importable module with *no* module-level execution and *no*
hardcoded paths.  The drivers are ``generic_homtest.py`` and ``generic_bias.py``.

Reproducibility conventions:
  * ``np.random.seed(0)`` is set inside ``load_empirical_lists`` /
    ``load_empirical_data`` (the first-step CCP estimation consumes randomness:
    one ``np.random.uniform(0, 1, T)`` placeholder per school).
  * ``np.random.seed(2024)`` is set inside every parametric bootstrap; each
    replication draws ``np.random.binomial(1, P_k)`` cluster by cluster.
  * ``warnings.filterwarnings("ignore")`` is active at import time.

revision changes (see the docstrings for details)
-----------------------------------------------------
* NPL stopping rule = the paper's Algorithm 1: stop when
  ``max_i |P_i^(t) - P_i^(t-1)| <= 1e-5`` (cap 100 iterations), in both the
  first step (``prob_est``) and the post-classification fit (``hat_IC``).
  Iteration counts / cap hits are returned by the ``*_full`` functions and
  appended to ``NPL_LOG``.
* Singular per-school / per-cluster designs: constant or collinear columns
  are dropped deterministically before every fit (``_select_columns``); no
  random CCPs are used anywhere; a failed first-step refit ends that loop as
  ``fit_failed`` (not converged).
* Post-classification refits use Newton (exact pseudo-MLE; ``LOGIT_METHOD``)
  and leave out schools with all-0 / all-1 outcomes (bootstrap draws).
* ``hat_IC_full`` returns the estimated school fixed effects and each
  student's own equilibrium CCP from the final NPL iteration.
* APEs are evaluated at each student's own equilibrium CCP with the estimated
  school fixed effects; discrete APEs compare the equilibria with the covariate
  set to 1 vs 0 for everyone (``DISCRETE_APE_SPECS``).
* ``cluster_parametric_bootstrap`` re-estimates the model *and* the APEs on
  every bootstrap draw of y (same random draws as before).
* C-Lasso in the paper's scaled metric (``classo_classify``, ``CLASSO_METRIC``)
  and the paper's IC penalty, eq. (10) (``tuning_parameters``), with the n of
  ``N_RULE`` in both tuning rules.  ``CLASSO_METRIC="euclid"`` with
  ``N_RULE="max"`` is the pre-revision rule (bit-identical).
"""

from __future__ import annotations

import time
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import cvxpy as cp
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.discrete.discrete_model as smd
from scipy.sparse import block_diag, csc_matrix, csr_matrix, diags, identity
from scipy.sparse.linalg import splu, spsolve
from scipy.stats import ttest_ind
from tqdm import tqdm

warnings.filterwarnings("ignore")

# Variable order used throughout the empirical application.
# Column 0 is the (estimated) peer-effect term; columns 1..7 are covariates.
VARIABLE_NAMES: List[str] = [
    "Peer Effects",
    "Intelligence (3$\\sim$4)",
    "Intelligence (5$\\sim$6)",
    "White",
    "Female",
    "(Log) Income",
    "Age",
    "GPA",
]
# Same order, plain-text labels (CSV files, console output).
VARIABLE_NAMES_PLAIN: List[str] = [
    "Peer Effects", "Intelligence (3~4)", "Intelligence (5~6)", "White",
    "Female", "(Log) Income", "Age", "GPA",
]

# Raw CSV columns of the 7 covariates, in the order of X_list[g][:, 1:].
COVARIATE_COLUMNS: List[str] = [
    "intelligence_3_4", "intelligence_5_6", "white", "female",
    "logincome", "age", "gpa",
]
FRIEND_COLUMNS: List[str] = [
    "mf1aid", "mf2aid", "mf3aid", "mf4aid", "mf5aid",
    "ff1aid", "ff2aid", "ff3aid", "ff4aid", "ff5aid",
]

# Covariate definitions (column index in the *covariate-only* matrix, i.e.
# WITHOUT the peer term: column j here is column j+1 of X_list[g]).
DISCRETE_COVS = [
    (0, "Intelligence (3~4)"),
    (1, "Intelligence (5~6)"),
    (2, "White"),
    (3, "Female"),
]
CONTINUOUS_COVS = [
    (4, "(Log) Income"),
    (5, "Age"),
    (6, "GPA"),
]

# Discrete APE counterfactuals: (name, treated assignment, control assignment),
# assignments map covariate-only column -> value imposed on EVERY student.
# The intelligence dummies are mutually exclusive (reference category 1-2):
# the APE of one category sets that dummy to 1 and the other to 0, versus both 0.
DISCRETE_APE_SPECS = [
    ("Intelligence (3~4)", {0: 1.0, 1: 0.0}, {0: 0.0, 1: 0.0}),
    ("Intelligence (5~6)", {0: 0.0, 1: 1.0}, {0: 0.0, 1: 0.0}),
    ("White", {2: 1.0}, {2: 0.0}),
    ("Female", {3: 1.0}, {3: 0.0}),
]
APE_NAMES: List[str] = [s[0] for s in DISCRETE_APE_SPECS] + [n for _, n in CONTINUOUS_COVS]

# NPL stopping rule of the paper's Algorithm 1.
NPL_TOL: float = 1e-5
NPL_MAX_ITER: int = 100
# Optimizer of the post-classification NPL refits (see _npl_fit).
# Default: "newton" (exact pseudo-MLE at every NPL step, as simulation_lib).
# The pre-revision code used statsmodels BFGS truncated at 100 iterations from
# zero, which does not reach the MLE on the Add Health data (127 parameters);
# pass logit_method="bfgs" to reproduce it.
LOGIT_METHOD: str = "newton"
# Relative tolerance for dropping constant / collinear design columns
# (_select_columns): a column is dropped if its residual on the columns kept
# before it has norm <= COL_TOL * its norm.
COL_TOL: float = 1e-8
# Column names of the first-step design [1, peer, covariates].
FIRST_STEP_COLUMNS: List[str] = ["const", "peer"] + COVARIATE_COLUMNS
# C-Lasso metric and tuning (2026-11-29): the paper's scaled
# C-Lasso (eq. (classo-metric); "euclid" = pre-revision code) and the n used in
# the C-Lasso penalty c_rho s_Y^2 n^(-1/3) and in the IC penalty of eq. (10)
# when school sizes differ ("mean" = N/G, the paper; "max" = the largest
# school, the pre-revision code).
CLASSO_METRICS = ("euclid", "within_diag")
CLASSO_METRIC: str = "within_diag"
N_RULES = ("mean", "max")
N_RULE: str = "mean"
IC_CONST: float = 0.25
# kappa_G of eq. (10): 0.99 quantile of max_S B_G(S)/G for G = 119 independent
# N(0, I_8) vectors (heuristic optimiser).  kappa/p =
# 0.15 < 0.25 log(log n) for every n >= 7, so this term never binds here.
KAPPA_G: float = 1.18
# Counterfactual-equilibrium solver (APE).
EQ_TOL: float = 1e-10
EQ_MAX_ITER: int = 5000
# APE averaging (2026-11-30): "school" averages the students of
# each school first and then the schools, as in the paper's eq. (cluster-APE)
# (delta_k = G_k^{-1} sum_g delta_g, delta_g = n_g^{-1} sum_i); "student"
# averages all students of the cluster (the earlier code; differs when school
# sizes differ).
APE_WEIGHTS = ("school", "student")
APE_WEIGHT: str = "school"
# Outer iterations of every C-Lasso call (PNL_est): one record per call.
PNL_LOG: List[dict] = []

# Every NPL loop (first step and post-classification, including bootstrap
# refits) appends a small record here, so callers of the backward-compatible
# wrappers can still inspect convergence.  Clear with ``reset_npl_log()``.
NPL_LOG: List[dict] = []


def reset_npl_log() -> None:
    NPL_LOG.clear()


def summarize_npl_records(records: Sequence[dict]) -> dict:
    """Summary of a list of NPL records (each with n_iter / hit_cap / final_gap)."""
    if len(records) == 0:
        return {"n_loops": 0}
    it = np.array([r["n_iter"] for r in records], dtype=float)
    cap = np.array([bool(r["hit_cap"]) for r in records])
    gap = np.array([r["final_gap"] for r in records], dtype=float)
    out = {
        "n_loops": int(len(records)),
        "n_hit_cap": int(cap.sum()),
        "iter_mean": float(it.mean()),
        "iter_median": float(np.median(it)),
        "iter_max": int(it.max()),
        "iter_min": int(it.min()),
        "final_gap_max": float(np.nanmax(gap)),
    }
    for key in ("n_logit_nonconverged", "n_fit_fail", "n_fits_peer_dropped"):
        if key in records[0]:
            out[key + "_total"] = int(sum(int(r.get(key, 0)) for r in records))
    if "status" in records[0]:
        st = [r.get("status") for r in records]
        out["n_converged"] = int(sum(v == "converged" for v in st))
        out["n_fit_failed"] = int(sum(v == "fit_failed" for v in st))
    if "dropped_columns" in records[0]:
        out["n_with_dropped_columns"] = int(sum(bool(r.get("dropped_columns")) for r in records))
    if "initial_fit_failed" in records[0]:
        out["n_initial_fit_failed"] = int(sum(bool(r.get("initial_fit_failed")) for r in records))
    return out


# ---------------------------------------------------------------------------
# Logistic utilities
# ---------------------------------------------------------------------------

def logit(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def log_logit(x: np.ndarray) -> np.ndarray:
    return np.log(logit(x))


# ---------------------------------------------------------------------------
# Stopping rule for the alternating minimisation routine
# ---------------------------------------------------------------------------

def criterion(a_old: np.ndarray, a_new: np.ndarray,
              b_old: np.ndarray, b_new: np.ndarray,
              tol: float) -> int:
    a_nominator = np.sum(np.abs(a_old - a_new))
    a_denominator = np.sum(np.abs(a_old)) + 0.001
    b_nominator = np.mean(np.abs(b_old - b_new))
    b_denominator = np.mean(np.abs(b_old)) + 0.001

    if ((a_nominator / a_denominator) < tol) and ((b_nominator / b_denominator) < tol):
        return 1
    return 0


# ---------------------------------------------------------------------------
# Penalised Nonlinear Logit (C-Lasso) estimation
# ---------------------------------------------------------------------------

def PNL_est(b_initial: np.ndarray,
            y_list: list[np.ndarray],
            X_list: list[np.ndarray],
            group_membership: np.ndarray,
            K: int,
            lam: float,
            R: int,
            tol: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate the penalised nonlinear logit model (C-Lasso).

    Parameters follow the notation in the original empirical code.  When
    ``K == 1`` the homogeneous (pooled) model is estimated directly; otherwise
    the alternating group-Lasso algorithm runs for up to ``R`` outer iterations.
    """

    G = len(y_list)
    p = X_list[0].shape[1]
    X = np.vstack(X_list)
    y = np.hstack(y_list)
    obs = y.shape[0]
    sign_y = (2 * y - 1).reshape(-1, 1)

    b_out = b_initial.copy()
    a_out = np.zeros((K, p))
    c_out = np.zeros((G, 1))
    b_old = np.ones((G, p))
    a_old = np.zeros((1, p))

    if K == 1:
        b = cp.Variable((1, p))
        c = cp.Variable((G, 1))

        indx = cp.multiply(X @ b.T + group_membership @ c, sign_y)
        Q = -cp.sum(indx - cp.logistic(indx)) / obs
        prob = cp.Problem(cp.Minimize(Q))
        prob.solve(solver=cp.MOSEK)

        a_out = b.value
        b_out = b.value
        c_out = c.value
        return b_out, a_out, c_out

    pen = np.ones((G, K))
    log_rec = {"K": int(K), "R": int(R), "tol": float(tol), "iterations": int(R),
               "converged": False}
    PNL_LOG.append(log_rec)

    for it in range(R):
        for k in range(K):
            for kk in set(np.arange(K)) - {k}:
                pen[:, kk] = np.linalg.norm(b_out[:, :, kk] - a_out[kk, :], axis=1)
            pen[:, k] = np.ones(G)
            penalty_out = np.prod(pen, axis=1)

            b = cp.Variable((G, p))
            a = cp.Variable((1, p))
            c = cp.Variable((G, 1))

            indx = cp.multiply(
                cp.sum(cp.multiply(X, group_membership @ b), axis=1, keepdims=True)
                + group_membership @ c,
                sign_y,
            )

            Q = -cp.sum(indx - cp.logistic(indx)) / obs
            pen_k = cp.norm(b - a, axis=1)
            penalty = penalty_out @ pen_k
            objective = cp.Minimize(Q + lam / G * penalty)
            prob = cp.Problem(objective)

            try:
                prob.solve(solver=cp.MOSEK)
                if (a.value is None) or (b.value is None) or (c.value is None):
                    continue
                b_out[:, :, k] = b.value
                a_out[k, :] = a.value
                c_out = c.value
            except Exception:  # pragma: no cover - solver guard
                continue

        if a.value is None:
            a_new = np.zeros((1, p))
            b_new = np.zeros((G, p))
        else:
            a_new = np.nan_to_num(a.value, nan=0.0)
            b_new = np.nan_to_num(b.value, nan=0.0)

        if criterion(a_old, a_new, b_old, b_new, tol) == 1:
            log_rec.update(iterations=it + 1, converged=True)
            break

        a_old = a_new
        b_old = b_new

    return b_out, a_out, c_out


# ---------------------------------------------------------------------------
# Classification into K groups
# ---------------------------------------------------------------------------

def classify(b: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Classify the group-specific coefficients into K clusters.

    Returns the post-classification coefficient matrix ``hat_b`` and the
    ``(G, K)`` boolean membership matrix ``group``.
    """
    G = b.shape[0]
    K = b.shape[2]
    group = np.zeros((G, K), dtype=bool)
    for g in range(G):
        d = np.zeros((K, K))
        dlk = np.zeros(K)
        for k in range(K):
            for l in range(K):
                d[l, k] = np.linalg.norm(b[g, :, l] - a[k, :])
            l_k = np.argmin(d[:, k])
            dlk[k] = d[l_k, k]
        group[g, np.argmin(dlk)] = 1
    hat_b = group @ a
    return hat_b, group


# ---------------------------------------------------------------------------
# First-step CCP estimation
# ---------------------------------------------------------------------------

def _select_columns(M: np.ndarray, tol: float = None) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic column selection in the given column ORDER.

    Column j is kept iff it is not (numerically) in the span of the columns
    kept before it: modified Gram-Schmidt with one re-orthogonalisation, keep
    iff the residual norm exceeds ``tol * ||column||``.  Zero columns are
    dropped.  Returns ``(keep, Q)`` with ``Q`` an orthonormal basis of the kept
    columns.  Earlier columns have priority, so put the intercept(s) first.
    """
    tol = COL_TOL if tol is None else tol
    M = np.asarray(M, dtype=float)
    n, m = M.shape
    keep = np.zeros(m, dtype=bool)
    Q = np.empty((n, min(n, m)))
    r = 0
    for j in range(m):
        c = M[:, j]
        nc = float(np.linalg.norm(c))
        if nc == 0.0 or r >= n:
            continue
        Qr = Q[:, :r]
        v = c - Qr @ (Qr.T @ c)
        v = v - Qr @ (Qr.T @ v)
        nv = float(np.linalg.norm(v))
        if nv > tol * nc:
            keep[j] = True
            Q[:, r] = v / nv
            r += 1
    return keep, Q[:, :r].copy()


def _column_kept(c: np.ndarray, Q: np.ndarray, tol: float = None) -> bool:
    """True iff ``c`` is non-zero and not in the span of the orthonormal ``Q``
    (same rule as :func:`_select_columns`)."""
    tol = COL_TOL if tol is None else tol
    c = np.asarray(c, dtype=float).reshape(-1)
    nc = float(np.linalg.norm(c))
    if nc == 0.0:
        return False
    v = c - Q @ (Q.T @ c)
    v = v - Q @ (Q.T @ v)
    return bool(float(np.linalg.norm(v)) > tol * nc)


def prob_est_full(y_l: np.ndarray, X_l: np.ndarray, FF_l: np.ndarray,
                  tol: float = NPL_TOL, max_iter: int = NPL_MAX_ITER
                  ) -> tuple[np.ndarray, dict]:
    """First-step NPL for one school; returns ``(peer_term, info)``.

    Design ``[1, X_l]`` with the peer average in column 1 (the caller's
    uniform placeholder there only provides the starting CCPs) and the
    covariates in columns 2.. .  The peer average is updated before each refit.
    Stopping rule (paper, Algorithm 1): stop when
    ``max_i |P_i^(t) - P_i^(t-1)| <= tol`` or after ``max_iter`` iterations.

    Singular designs: before every fit, covariates that are
    constant within the school or exactly collinear with the intercept and the
    covariates before them are dropped (fixed order, :func:`_select_columns`);
    the intercept always stays; the peer column stays unless it is itself
    zero / constant / collinear with the retained columns (then it is dropped
    for that fit and counted).  No random CCPs are ever used: if the initial
    fit still raises, the starting CCPs are the school's mean outcome; if a
    refit raises, the loop stops with status ``"fit_failed"`` and the last
    successful CCPs are kept (it is NOT reported as converged).  If the initial
    fit raises, the start comes from the same logit without the placeholder
    column, else from the school's mean outcome (``initial_fallback``).

    ``peer_term`` is the friends' average of the final CCPs, shape (T, 1).
    ``info``: ``n_iter``, ``status`` (converged / cap / fit_failed),
    ``converged``, ``hit_cap``, ``fit_failed``, ``final_gap`` (of the last
    successful update), ``n_fit_fail``, ``initial_fit_failed``,
    ``dropped_columns`` (names; ``"peer"`` if dropped in any fit) and
    ``n_fits_peer_dropped``.
    """
    n = len(y_l)
    X_aug = np.column_stack((np.ones((n, 1)), X_l))
    m = X_aug.shape[1]
    names = (FIRST_STEP_COLUMNS if m == len(FIRST_STEP_COLUMNS)
             else ["const", "peer"] + [f"x{j}" for j in range(1, m - 1)])
    inv_idx = np.array([0] + list(range(2, m)))
    inv_keep, Q = _select_columns(X_aug[:, inv_idx])
    base_mask = np.ones(m, dtype=bool)
    base_mask[inv_idx] = inv_keep
    dropped = [names[i] for i in inv_idx[~inv_keep]]
    counters = {"peer_dropped": 0}

    def fit_ccp() -> np.ndarray:
        mask = base_mask.copy()
        mask[1] = _column_kept(X_aug[:, 1], Q)
        if not mask[1]:
            counters["peer_dropped"] += 1
        Xd = X_aug if mask.all() else X_aug[:, mask]
        prob_fit = smd.Logit(y_l, Xd).fit(disp=0, maxiter=20)
        return prob_fit.predict(Xd).reshape((n, 1))

    n_fail = 0
    initial_fit_failed = False
    initial_fallback = None
    try:
        prob = fit_ccp()
    except Exception:
        n_fail += 1
        initial_fit_failed = True
        # Deterministic fallbacks: the same logit without the placeholder
        # column, then the school's mean outcome.
        try:
            Xd = X_aug[:, np.r_[[True, False], base_mask[2:]]]
            prob = smd.Logit(y_l, Xd).fit(disp=0, maxiter=20).predict(Xd).reshape((n, 1))
            initial_fallback = "logit_without_peer"
        except Exception:
            n_fail += 1
            prob = np.full((n, 1), float(np.mean(y_l)))
            initial_fallback = "mean_outcome"

    NF = np.sum(FF_l, axis=1)
    NF = np.where(NF == 0, 1, NF)
    invNF = (1 / NF).reshape((n, 1))

    iter_count = 0
    gap = np.inf
    status = None
    while (gap > tol) and (iter_count < max_iter):
        iter_count += 1
        X_aug[:, 1] = (FF_l @ prob * invNF).reshape((n,))
        try:
            prob_new = fit_ccp()
        except Exception:
            n_fail += 1
            status = "fit_failed"
            break
        gap = float(np.max(np.abs(prob_new - prob)))
        prob = prob_new
    if status is None:
        status = "converged" if gap <= tol else "cap"
    if counters["peer_dropped"] > 0:
        dropped = dropped + ["peer"]

    info = {"stage": "first_step", "n_iter": int(iter_count), "status": status,
            "converged": status == "converged", "hit_cap": status == "cap",
            "fit_failed": status == "fit_failed", "final_gap": float(gap),
            "n_fit_fail": int(n_fail), "initial_fit_failed": initial_fit_failed,
            "initial_fallback": initial_fallback,
            "dropped_columns": dropped, "n_fits_peer_dropped": int(counters["peer_dropped"])}
    NPL_LOG.append(info)
    return FF_l @ prob * invNF, info


def prob_est(y_l: np.ndarray, X_l: np.ndarray, FF_l: np.ndarray) -> np.ndarray:
    """Backward-compatible wrapper of :func:`prob_est_full` (peer term only)."""
    return prob_est_full(y_l, X_l, FF_l)[0]


# ---------------------------------------------------------------------------
# Post-classification NPL (shared by hat_IC and the bootstraps)
# ---------------------------------------------------------------------------

def _add_column_selection(struct: dict) -> dict:
    """Column selection of the post-classification design (invariant parts).

    Order of priority: school dummies (the intercepts), then the covariates in
    their order; the peer column is checked against the retained ones before
    every refit (:func:`_npl_core`).  Also the selection for the initial
    no-dummy fit on ``X`` = [first-step peer term, covariates]."""
    X, D = struct["X"], struct["dummies"]
    G_k = D.shape[1]
    keep, Q = _select_columns(np.column_stack([D, X[:, 1:]]))
    struct["dum_keep"] = keep[:G_k]
    struct["cov_keep"] = keep[G_k:]
    struct["Q_inv"] = Q
    struct["init_keep"] = _select_columns(X)[0]
    return struct


def _cluster_structure(X_list: list[np.ndarray], FF_list: list[np.ndarray],
                       this_group: np.ndarray) -> dict:
    """Data blocks of one cluster that do not depend on y (built exactly as in
    the original ``hat_IC``: stacked X, chained block-diagonal friendship
    matrix, friend counts, school dummies) plus the column selection."""
    this_group = np.asarray(this_group, dtype=int)
    group_number = [X_list[g].shape[0] for g in this_group]
    n_this_group = int(np.sum(group_number))

    group_transformation = np.zeros((n_this_group, len(this_group)))
    idx = 0
    for g in range(len(this_group)):
        n_g = group_number[g]
        group_transformation[idx:(idx + n_g), g] = 1
        idx += n_g

    X = np.vstack([X_list[g] for g in this_group])
    FF_matrix = FF_list[this_group[0]]
    for g in this_group[1:]:
        FF_matrix = block_diag((FF_matrix, FF_list[g]))

    NF = np.sum(FF_matrix, axis=1)
    NF = np.where(NF == 0, 1, NF)
    invNF = (1 / NF).reshape((n_this_group, 1))
    return _add_column_selection(
        {"this_group": this_group, "sizes": group_number, "n": n_this_group,
         "X": X, "FF_matrix": FF_matrix, "invNF": invNF,
         "dummies": group_transformation})


def _npl_fit(y: np.ndarray, struct: dict, tol: float = NPL_TOL,
             max_iter: int = NPL_MAX_ITER, logit_method: Optional[str] = None,
             logit_maxiter: int = 100, stage: str = "post",
             drop_separated: bool = True) -> dict:
    """Post-classification NPL for one cluster with school fixed effects.

    Design of each refit: ``[W P, X_covariates, school dummies]`` (no constant;
    the dummies are the school effects mu_g).  Stopping rule: paper's
    Algorithm 1 (``max_i |P_i^(t) - P_i^(t-1)| <= tol``, cap ``max_iter``).
    ``logit_method`` (default ``LOGIT_METHOD``): ``"newton"`` (exact MLE at each
    NPL step, BFGS fallback if Newton raises; as ``simulation_lib.hat_IC``) or
    ``"bfgs"`` (statsmodels BFGS truncated at ``logit_maxiter`` iterations, the
    pre-revision empirical code).

    Singular designs: covariates that are constant within the cluster's
    schools or collinear with the school dummies and earlier covariates are
    dropped (e.g. a covariate constant within a one-school "cluster"), and the
    peer column is dropped from a refit if it is zero or collinear with the
    retained columns.  The coefficient of a dropped column is reported as NaN
    (not identified); ``dropped_columns`` lists the names.

    Separated schools: a school whose y are all 0 (all 1), which can happen in
    a bootstrap draw, has no finite fixed-effect MLE (mu_g -> -inf (+inf)) and
    contributes nothing to the profile likelihood of the other parameters.
    With ``drop_separated`` (default) such schools are left out of the refits,
    their school effect is reported as -inf (+inf) and their CCPs as 0 (1), the
    limit of the MLE.  Data with no separated school are unaffected.

    Returns a dict with
      beta       (p,)  slope coefficients [beta_bar, covariates] (NaN if dropped)
      school_fe  (G_k,) school effects, aligned with ``struct['this_group']``
      prob_npl   (n,)  each student's own CCP from the final NPL iteration
                       (the equilibrium CCP used for APEs)
      prob_out   (n,)  CCPs predicted at the final updated design (the vector
                       ``hat_IC`` has always returned and the bootstraps draw from)
      neg_loglik       -sum log Lambda((2y-1) x'theta) at the final design
      n_iter, status, hit_cap, final_gap, n_logit_nonconverged,
      n_newton_fallback, n_separated_schools, initial_fit_failed,
      dropped_columns, n_fits_peer_dropped, last_logit_warnflag,
      score_maxabs     max |score| / n of the final logit fit
    """
    logit_method = LOGIT_METHOD if logit_method is None else logit_method
    sizes = np.asarray(struct["sizes"], dtype=int)
    offs = np.concatenate([[0], np.cumsum(sizes)])
    y_means = np.add.reduceat(np.asarray(y, dtype=float), offs[:-1]) / sizes
    separated = (y_means == 0) | (y_means == 1)
    n_separated = int(separated.sum())
    if not (drop_separated and n_separated > 0):
        out = _npl_core(y, struct, tol, max_iter, logit_method, logit_maxiter, stage)
        out["n_separated_schools"] = n_separated
        NPL_LOG[-1]["n_separated_schools"] = n_separated
        return out
    if n_separated == len(sizes):
        raise ValueError("every school of the cluster has all-0 or all-1 outcomes")
    keep_school = ~separated
    keep = np.repeat(keep_school, sizes)
    FF_sub = csr_matrix(struct["FF_matrix"])[keep][:, keep]
    sub = _add_column_selection(
        {"this_group": struct["this_group"][keep_school],
         "sizes": [int(v) for v in sizes[keep_school]], "n": int(keep.sum()),
         "X": struct["X"][keep], "FF_matrix": FF_sub, "invNF": struct["invNF"][keep],
         "dummies": struct["dummies"][keep][:, keep_school]})
    y = np.asarray(y)
    out = _npl_core(y[keep], sub, tol, max_iter, logit_method, logit_maxiter, stage)
    fe = np.where(y_means > 0.5, np.inf, -np.inf)
    fe[keep_school] = out["school_fe"]
    p_npl = y.astype(float).copy()
    p_npl[keep] = out["prob_npl"]
    p_out = y.astype(float).copy()
    p_out[keep] = out["prob_out"]
    out.update(school_fe=fe, prob_npl=p_npl, prob_out=p_out, n_separated_schools=n_separated)
    NPL_LOG[-1]["n_separated_schools"] = n_separated
    return out


def _npl_core(y: np.ndarray, struct: dict, tol: float, max_iter: int,
              logit_method: str, logit_maxiter: int, stage: str) -> dict:
    """NPL loop of :func:`_npl_fit` (original ``hat_IC`` code + column selection)."""
    X = struct["X"]
    FF_matrix = struct["FF_matrix"]
    invNF = struct["invNF"]
    n = struct["n"]
    p = X.shape[1]
    Q = struct["Q_inv"]
    base_mask = np.concatenate([[True], struct["cov_keep"], struct["dum_keep"]])

    init_keep = struct["init_keep"]
    Xi = X if init_keep.all() else X[:, init_keep]
    initial_fit_failed = False
    try:
        prob = sm.Logit(y, Xi).fit(disp=0, maxiter=20).predict(Xi).reshape(-1, 1)
    except Exception:
        # Deterministic fallbacks (starting values only): covariates without
        # the first-step peer term, then the mean outcome.
        initial_fit_failed = True
        try:
            Xc = X[:, 1:][:, init_keep[1:]]
            prob = sm.Logit(y, Xc).fit(disp=0, maxiter=20).predict(Xc).reshape(-1, 1)
        except Exception:
            prob = np.full((len(y), 1), float(np.mean(y)))

    X_new = np.hstack([FF_matrix @ prob * invNF, X[:, 1:]])
    X_new = np.column_stack((X_new, struct["dummies"]))

    d_val = np.inf
    iter_count = 0
    n_nonconv = 0
    n_fallback = 0
    n_peer_dropped = 0
    prob_fit = None
    mask = base_mask
    while (d_val > tol) and (iter_count < max_iter):
        iter_count += 1
        mask = base_mask.copy()
        mask[0] = _column_kept(X_new[:, 0], Q)
        if not mask[0]:
            n_peer_dropped += 1
        Xd = X_new if mask.all() else X_new[:, mask]
        # hasconst/check_rank skip statsmodels' rank checks and skip_hessian the
        # final Hessian; none of them changes the estimates.
        model = sm.Logit(y, Xd, hasconst=True, check_rank=False)
        if logit_method == "newton":
            # As simulation_lib.hat_IC: Newton, BFGS if Newton raises.
            try:
                prob_fit = model.fit(disp=0, maxiter=logit_maxiter, method="newton",
                                     skip_hessian=True)
                if not np.all(np.isfinite(prob_fit.params)):
                    raise FloatingPointError("non-finite Newton estimates")
            except Exception:
                n_fallback += 1
                prob_fit = model.fit(disp=0, maxiter=logit_maxiter, method="bfgs",
                                     skip_hessian=True)
        else:
            prob_fit = model.fit(disp=0, maxiter=logit_maxiter, method=logit_method,
                                 skip_hessian=True)
        if not prob_fit.mle_retvals.get("converged", True):
            n_nonconv += 1
        prob_new = prob_fit.predict(Xd).reshape((n, 1))
        d_val = float(np.max(np.abs(prob_new - prob)))
        prob = prob_new
        X_new = np.hstack([FF_matrix @ prob * invNF, X_new[:, 1:]])

    params_red = np.asarray(prob_fit.params, dtype=float)
    params = np.full(mask.shape[0], np.nan)
    params[mask] = params_red
    Xd = X_new if mask.all() else X_new[:, mask]
    sign_y = (2 * y - 1).reshape((len(y),))
    neg_loglik = float(-np.sum(log_logit(sign_y * (Xd @ params_red))))
    try:
        score_maxabs = float(np.max(np.abs(prob_fit.model.score(params_red))) / n)
    except Exception:  # pragma: no cover
        score_maxabs = float("nan")
    cov_names = (COVARIATE_COLUMNS if p - 1 == len(COVARIATE_COLUMNS)
                 else [f"x{j}" for j in range(1, p)])
    dropped = [nm for nm, k in zip(cov_names, struct["cov_keep"]) if not k]
    if not mask[0]:
        dropped = ["peer"] + dropped
    n_dum_dropped = int((~struct["dum_keep"]).sum())
    if n_dum_dropped:
        dropped.append(f"{n_dum_dropped} school dummies")
    status = "converged" if d_val <= tol else "cap"
    info = {"stage": stage, "n_iter": int(iter_count), "status": status,
            "hit_cap": status == "cap", "final_gap": float(d_val),
            "n_logit_nonconverged": int(n_nonconv), "n_newton_fallback": int(n_fallback),
            "initial_fit_failed": initial_fit_failed, "dropped_columns": dropped,
            "n_fits_peer_dropped": int(n_peer_dropped)}
    NPL_LOG.append(info)
    return {
        "beta": params[:p].copy(),
        "school_fe": params[p:].copy(),
        "prob_npl": prob.reshape(n).copy(),
        "prob_out": prob_fit.predict(Xd).reshape(len(y)),
        "neg_loglik": neg_loglik,
        "last_logit_warnflag": int(prob_fit.mle_retvals.get("warnflag", 0) or 0),
        "last_logit_iterations": int(prob_fit.mle_retvals.get("iterations", -1) or -1),
        "score_maxabs": score_maxabs,
        **{k: v for k, v in info.items() if k != "stage"},
    }


# ---------------------------------------------------------------------------
# Information criterion + post-classification estimation
# ---------------------------------------------------------------------------

def hat_IC_full(y_list: list[np.ndarray],
                X_list: list[np.ndarray],
                FF_list: list[np.ndarray],
                group: np.ndarray,
                K: int,
                rho: float,
                tol: float = NPL_TOL,
                max_iter: int = NPL_MAX_ITER,
                logit_method: Optional[str] = None,
                drop_separated: bool = True) -> dict:
    """Information criterion and post-classification NPL, full output.

    Returns a dict with
      IC              2 * (-loglik / N) + rho * p * (K - 1)
      post_beta_est   (K, p)
      prob_list       per non-empty cluster, CCPs at the final design (as
                      returned by :func:`hat_IC`; used to draw bootstrap y)
      clusters        list of length K; ``None`` for an empty cluster, else the
                      :func:`_npl_fit` dict plus ``school_index`` (indices into
                      ``y_list``), ``n_obs`` and ``n_schools``.  ``school_fe``
                      and ``prob_npl`` are ordered like ``school_index``.
      log_likelihood  -loglik / N
    """
    p = X_list[0].shape[1]
    obs = np.hstack(y_list).shape[0]

    post_beta_est = np.zeros((K, p))
    likelihood = np.zeros(K)
    prob_list: list[np.ndarray] = []
    clusters: list[Optional[dict]] = [None] * K

    for k in range(K):
        this_group = np.where(group[:, k] == 1)[0]
        n_this_group = int(np.sum([len(y_list[g]) for g in this_group]))
        if n_this_group < 1:
            continue
        struct = _cluster_structure(X_list, FF_list, this_group)
        y = np.hstack([y_list[g] for g in this_group])
        fit = _npl_fit(y, struct, tol=tol, max_iter=max_iter,
                       logit_method=logit_method, stage=f"post_K{K}_c{k}",
                       drop_separated=drop_separated)
        post_beta_est[k, :] = fit["beta"]
        likelihood[k] = fit["neg_loglik"]
        prob_list.append(fit["prob_out"])
        fit.update(school_index=this_group, n_obs=n_this_group,
                   n_schools=int(len(this_group)))
        clusters[k] = fit

    log_likelihood = np.sum(likelihood) / obs
    IC = 2 * log_likelihood + rho * p * (K - 1)
    return {"IC": float(IC), "post_beta_est": post_beta_est, "prob_list": prob_list,
            "clusters": clusters, "log_likelihood": float(log_likelihood)}


def hat_IC(y_list: list[np.ndarray],
           X_list: list[np.ndarray],
           FF_list: list[np.ndarray],
           group: np.ndarray,
           K: int,
           rho: float) -> tuple[float, np.ndarray, list[np.ndarray]]:
    """Information criterion and post-estimation of beta (compatible wrapper).

    Returns ``(IC, post_beta_est, prob_list)`` where ``post_beta_est`` has shape
    ``(K, p)`` and ``prob_list`` is the per-cluster equilibrium CCP vector.
    Use :func:`hat_IC_full` for the school fixed effects, the final-iteration
    CCPs and the convergence diagnostics.
    """
    r = hat_IC_full(y_list, X_list, FF_list, group, K, rho)
    return r["IC"], r["post_beta_est"], r["prob_list"]


# ---------------------------------------------------------------------------
# Data loading (first-step CCP estimation included)
# ---------------------------------------------------------------------------

def _py(x):
    """numpy scalar -> python scalar (for JSON)."""
    return x.item() if hasattr(x, "item") else x


def load_empirical_data(csv_path,
                        min_group_size: int = 10,
                        seed: Optional[int] = 0,
                        peer_bounds: Tuple[float, float] = (0.001, 0.999),
                        tol: float = NPL_TOL,
                        max_iter: int = NPL_MAX_ITER) -> dict:
    """Load the extract, build y/X/FF per school and run the first step.

    Same preprocessing (and the same random-number consumption) as
    :func:`load_empirical_lists`, plus bookkeeping of the sample filters and of
    the first-step convergence.

    Returns a dict with ``y_list``, ``X_list`` (peer term in column 0, the 7
    covariates of ``COVARIATE_COLUMNS`` in columns 1..7), ``FF_list``,
    ``school_ids`` (scid of each retained school), ``dropped_min_size`` and
    ``dropped_first_step`` (lists of dicts with scid and counts),
    ``firststep`` (per-school convergence records), ``n_rows_raw``,
    ``n_rows_female_missing`` (female == 8) and ``n_rows_scid_missing``.
    """
    if seed is not None:
        np.random.seed(seed)

    raw = pd.read_csv(csv_path)
    n_rows_raw = int(len(raw))
    data = raw.loc[raw["female"] != 8].copy()
    n_rows_female_missing = n_rows_raw - int(len(data))
    n_rows_scid_missing = int(data["scid"].isna().sum())
    data["intelligence_5_6"] = data["intelligence"].isin([5, 6]).astype(int)
    data["intelligence_3_4"] = data["intelligence"].isin([3, 4]).astype(int)

    sizes = data.groupby("scid").size()
    dropped_min_size = [{"scid": _py(s), "n_students": int(n)}
                        for s, n in sizes.items() if n < min_group_size]

    grouped = (
        data.groupby("scid")
        .filter(lambda df: df.shape[0] >= min_group_size)
        .groupby("scid")
    )

    y_list: list[np.ndarray] = []
    X_list: list[np.ndarray] = []
    FF_list: list[np.ndarray] = []
    school_ids: list = []
    dropped_first_step: list[dict] = []
    firststep: list[dict] = []

    for scid, group in grouped:
        group = group.reset_index(drop=True)
        y_values = group["risky"].to_numpy()
        X_values = group[COVARIATE_COLUMNS].to_numpy()

        T = len(y_values)
        X_values = np.insert(X_values, 0, np.random.uniform(0, 1, T), axis=1)

        FF_g = np.zeros((T, T))
        aid_values = group["aid"].values
        for i in range(T):
            friend_ids = [group.loc[i, col] for col in FRIEND_COLUMNS]
            for friend_id in friend_ids:
                if friend_id in aid_values:
                    j = group.index[group["aid"] == friend_id][0]
                    FF_g[i, j] = 1

        np.fill_diagonal(FF_g, 0)
        prob_g, info = prob_est_full(y_values, X_values, FF_g, tol=tol, max_iter=max_iter)
        X_values = np.delete(X_values, 0, axis=1)
        X_values = np.insert(X_values, 0, prob_g.reshape(T,), axis=1)

        mean_peer = float(prob_g.mean())
        rec = {"scid": _py(scid), "n_students": int(T), "mean_peer_term": mean_peer,
               **{k: v for k, v in info.items() if k != "stage"}}
        if (mean_peer <= peer_bounds[0]) or (mean_peer >= peer_bounds[1]):
            rec["kept"] = False
            firststep.append(rec)
            dropped_first_step.append({"scid": _py(scid), "n_students": int(T),
                                       "mean_peer_term": mean_peer})
            continue
        rec["kept"] = True
        firststep.append(rec)

        y_list.append(y_values)
        X_list.append(X_values)
        FF_list.append(FF_g)
        school_ids.append(_py(scid))

    return {
        "y_list": y_list, "X_list": X_list, "FF_list": FF_list,
        "school_ids": school_ids,
        "dropped_min_size": dropped_min_size,
        "dropped_first_step": dropped_first_step,
        "firststep": firststep,
        "n_rows_raw": n_rows_raw,
        "n_rows_female_missing": int(n_rows_female_missing),
        "n_rows_scid_missing": n_rows_scid_missing,
        "min_group_size": int(min_group_size),
        "peer_bounds": list(peer_bounds),
    }


def load_empirical_lists(csv_path,
                         min_group_size: int = 10,
                         seed: Optional[int] = 0
                         ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Load the empirical data and construct y/X/FF lists.

    The peer-effect term is placed in column 0 of each ``X_list[g]`` via
    first-step CCP estimation; columns 1..7 are the covariates
    (``COVARIATE_COLUMNS``).  Wrapper of :func:`load_empirical_data`.

    Parameters
    ----------
    csv_path : str or Path
        Path to the Add Health extract.
    min_group_size : int
        Minimum number of students in a school to be retained.
    seed : int or None
        Global numpy seed set before CCP estimation (``0`` in the paper).

    Returns
    -------
    (y_list, X_list, FF_list)
    """
    d = load_empirical_data(csv_path, min_group_size=min_group_size, seed=seed)
    return d["y_list"], d["X_list"], d["FF_list"]


def load_data_with_prob(csv_path,
                        min_group_size: int = 10,
                        seed: Optional[int] = 0
                        ) -> tuple[list[np.ndarray], list[np.ndarray],
                                   list[np.ndarray], list[np.ndarray]]:
    """Legacy loader: ``(y_list, X_list_orig, FF_list, peer_list)``.

    ``X_list_orig`` holds the 7 covariates *without* the peer term and
    ``peer_list`` the first-step peer term (friends' AVERAGE CCP, shape (T, 1)).
    WARNING: ``peer_list`` is not a student's own CCP and must not be used for
    APEs (this was the bug fixed in the revision); use
    ``hat_IC_full(...)['clusters'][k]['prob_npl']``.
    """
    y_list, X_list, FF_list = load_empirical_lists(csv_path, min_group_size, seed)
    X_orig = [X[:, 1:].copy() for X in X_list]
    peer = [X[:, 0].reshape(-1, 1).copy() for X in X_list]
    return y_list, X_orig, FF_list, peer


# ---------------------------------------------------------------------------
# Membership / helper builders
# ---------------------------------------------------------------------------

def build_membership_matrices(group_lengths: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Construct observation-level and school-level group membership arrays."""
    G = len(group_lengths)
    obs_total = sum(group_lengths)

    group_obs = np.zeros((obs_total, G))
    idx = 0
    for g, n_g in enumerate(group_lengths):
        group_obs[idx:(idx + n_g), g] = 1
        idx += n_g

    group_school = np.ones((G, 1))
    return group_obs, group_school


def tuning_n(sizes: Sequence[int], n_rule: Optional[str] = None) -> float:
    """School size ``n`` used in both tuning rules when sizes differ.

    ``"mean"``: the average school size N/G (the paper).
    ``"max"``: the largest school (the pre-revision code)."""
    n_rule = N_RULE if n_rule is None else n_rule
    s = np.asarray(sizes, dtype=float)
    if n_rule == "mean":
        return float(s.mean())
    if n_rule == "max":
        return float(s.max())
    raise ValueError(f"unknown n_rule {n_rule!r}; expected one of {N_RULES}")


def ic_lambda(n: float, p: int, ic_const: Optional[float] = None,
              kappa: Optional[float] = None) -> float:
    """IC penalty of the paper's eq. (10): (1/n) max{c log(log n), kappa_G / p}."""
    ic_const = IC_CONST if ic_const is None else ic_const
    kappa = KAPPA_G if kappa is None else kappa
    return float(max(ic_const * np.log(np.log(n)), kappa / p) / n)


def tuning_parameters(y_list: list[np.ndarray], lam: float = 0.1,
                      n_rule: Optional[str] = None, ic_const: Optional[float] = None,
                      kappa: Optional[float] = None, p: int = len(VARIABLE_NAMES)) -> dict:
    """C-Lasso and IC tuning.

    lambda1 = lam * var(y) * n^(-1/3)  (the paper's rho = c_rho s_Y^2 n^(-1/3)),
    rho     = (1/n) max{ic_const log(log n), kappa / p}  (the paper's lambda, eq. (10)),
    with n = :func:`tuning_n` (``n_rule``).  With ``n_rule="max"`` this is the
    pre-revision rule (T_max in both; the kappa term does not bind).  Note the
    code's names: ``lambda1`` is the C-Lasso penalty, ``rho`` the IC penalty.
    """
    n_rule = N_RULE if n_rule is None else n_rule
    ic_const = IC_CONST if ic_const is None else ic_const
    kappa = KAPPA_G if kappa is None else kappa
    sizes = [len(y) for y in y_list]
    n = tuning_n(sizes, n_rule)
    y = np.hstack(y_list)
    return {"T_max": int(max(sizes)), "n_bar": float(np.mean(sizes)), "n_rule": n_rule,
            "n_used": n, "ic_const": float(ic_const), "kappa": float(kappa),
            "kappa_binds": bool(kappa / p > ic_const * np.log(np.log(n))),
            "lambda1": float(lam * np.power(n, -1 / 3) * np.var(y)),
            "rho": ic_lambda(n, p, ic_const, kappa)}


def classo_metric_matrix(X_list: list[np.ndarray], metric: Optional[str] = None
                         ) -> Optional[np.ndarray]:
    """Scaling matrix M of the paper's eq. (classo-metric), or None (Euclidean).

    ``"within_diag"``: M = D^{1/2} / det(D^{1/2})^{1/p}, D the diagonal of the
    pooled within-school covariance of the C-Lasso regressors (first-step peer
    term and covariates), denominator N - G.  Same as
    ``classo_metric.metric_matrix(..., "within_diag")`` of the simulations.
    """
    metric = CLASSO_METRIC if metric is None else metric
    if metric == "euclid":
        return None
    if metric != "within_diag":
        raise ValueError(f"unknown C-Lasso metric {metric!r}; expected one of {CLASSO_METRICS}")
    Z = np.vstack([np.asarray(X, dtype=float) - np.asarray(X, dtype=float).mean(axis=0)
                   for X in X_list])
    d = np.sum(Z ** 2, axis=0) / max(Z.shape[0] - len(X_list), 1)
    if not np.all(np.isfinite(d)) or np.any(d <= 0):
        raise ValueError(f"within-school variances not positive: {d}")
    m = np.sqrt(d)
    return np.diag(m / np.prod(m) ** (1.0 / len(m)))


def classo_classify(b_initial: np.ndarray, y_list: list[np.ndarray],
                    X_list: list[np.ndarray], group_obs: np.ndarray, K: int,
                    lambda1: float, R: int, tol: float, metric: Optional[str] = None) -> dict:
    """C-Lasso (``PNL_est``) and nearest-centre classification in the metric.

    Since x'b = (x M^{-1})'(M b), the C-Lasso with penalty ||M(b_g - a_k)|| is
    the Euclidean C-Lasso on the regressors X M^{-1}; the classification uses
    the same metric.  ``b_initial`` is in the transformed coordinates (the
    zero start is the same in both).  Returns ``b``, ``a`` (original units),
    ``b_metric``, ``a_metric``, ``c`` (school effects), ``group`` (G, K bool),
    ``M`` (None for "euclid") and ``X_metric`` (the transformed regressors).
    With ``metric="euclid"`` this is exactly ``PNL_est`` + ``classify``.
    """
    M = classo_metric_matrix(X_list, metric)
    if M is None:
        X_cl = X_list
    else:
        Minv = np.diag(1.0 / np.diag(M))
        X_cl = [np.asarray(X, dtype=float) @ Minv for X in X_list]
    b_m, a_m, c = PNL_est(b_initial, y_list, X_cl, group_obs, K, lambda1, R, tol)
    _, grp = classify(b_m, a_m)
    if M is None:
        b, a = b_m, a_m
    else:
        b = np.einsum("gpk,pq->gqk", b_m, Minv)
        a = np.asarray(a_m, dtype=float) @ Minv
    return {"b": b, "a": a, "b_metric": b_m, "a_metric": a_m, "c": c, "group": grp,
            "M": M, "X_metric": X_cl}


# ---------------------------------------------------------------------------
# Homogeneous estimation workflow (Table 2, column 1)
# ---------------------------------------------------------------------------

def estimate_homogeneous_model(y_list: list[np.ndarray],
                               X_list: list[np.ndarray],
                               FF_list: list[np.ndarray],
                               lam: float = 0.1,
                               R: int = 100,
                               tol: float = 1e-3
                               ) -> tuple[float, np.ndarray, list[np.ndarray]]:
    """Estimate the homogeneous model (K=1) and return IC, beta, probabilities.

    The homogeneous model is the K = 1 post-classification fit.  ``lam``, ``R``
    and ``tol`` are kept for the signature only: the K = 1 C-Lasso (PNL_est)
    call of the original code, whose output was discarded, is no longer run.
    """
    T_max = max(len(y) for y in y_list)
    rho = 0.25 * np.log(np.log(T_max)) / T_max
    group_school = np.ones((len(y_list), 1))
    IC, post_b, prob = hat_IC(y_list, X_list, FF_list, group_school, 1, rho)
    return IC, post_b, prob


# ---------------------------------------------------------------------------
# Average Partial Effects
# ---------------------------------------------------------------------------
#
# Model: P = Lambda(beta_bar * W P + X beta + mu_g), W the row-normalised
# friendship matrix (rows without friends are 0), mu_g the school effect.
#   * continuous covariate d (total effect, analytic):
#       APE_d = (1/N) 1'(I - beta_bar D W)^{-1} D beta_d 1,  D = diag(P(1-P)),
#     evaluated at each student's own equilibrium CCP P.
#   * binary covariate d: APE_d = mean(P^{eq}(x_d = 1) - P^{eq}(x_d = 0)), the
#     equilibria solved with the estimated school effects (mutually exclusive
#     intelligence dummies: see DISCRETE_APE_SPECS).

def build_ape_cluster(X_list: list[np.ndarray], FF_list: list[np.ndarray],
                      school_index: Sequence[int], cov_offset: int = 1) -> dict:
    """Invariant APE inputs for the schools ``school_index`` (in that order).

    ``cov_offset`` is the first covariate column of ``X_list[g]`` (1 for the
    ``load_empirical_lists`` layout with the peer term in column 0, 0 for a
    covariate-only layout).  The order of ``school_index`` must match the order
    of the CCP vector and of the school effects passed to :func:`cluster_APE`.
    """
    school_index = np.asarray(school_index, dtype=int)
    sizes = np.array([X_list[g].shape[0] for g in school_index], dtype=int)
    F = block_diag([csr_matrix(np.asarray(FF_list[g], dtype=float)) for g in school_index],
                   format="csr")
    NF = np.asarray(F.sum(axis=1)).ravel()
    invNF = 1.0 / np.where(NF == 0, 1.0, NF)
    W = (diags(invNF) @ F).tocsr()
    X_rest = np.vstack([np.asarray(X_list[g], dtype=float)[:, cov_offset:cov_offset + 7]
                        for g in school_index])
    return {"W": W, "X_rest": X_rest, "N": int(sizes.sum()), "sizes": sizes,
            "school_index": school_index,
            "school_of_obs": np.repeat(np.arange(len(school_index)), sizes)}


def solve_equilibrium_W(W, lin_base: np.ndarray, beta_bar: float,
                        P_init: Optional[np.ndarray] = None,
                        tol: float = EQ_TOL, max_iter: int = EQ_MAX_ITER
                        ) -> tuple[np.ndarray, int, bool]:
    """Solve P = Lambda(beta_bar * W P + lin_base).

    Fixed-point iteration (a contraction when |beta_bar| < 4) with a Newton
    fallback.  Returns ``(P, n_iter, converged)``; convergence means
    ``max |P^(t) - P^(t-1)| <= tol``.
    """
    lin_base = np.asarray(lin_base, dtype=float).reshape(-1)
    P = logit(lin_base) if P_init is None else np.asarray(P_init, float).reshape(-1).copy()
    for it in range(1, max_iter + 1):
        P_new = logit(beta_bar * (W @ P) + lin_base)
        if np.max(np.abs(P_new - P)) <= tol:
            return P_new, it, True
        P = P_new
    # Newton fallback on F(P) = P - Lambda(beta_bar W P + lin_base).
    N = len(P)
    I = identity(N, format="csc")
    for it2 in range(1, 51):
        L = logit(beta_bar * (W @ P) + lin_base)
        J = (I - beta_bar * (diags(L * (1 - L)) @ W)).tocsc()
        step = spsolve(J, P - L)
        P = np.clip(P - step, 0.0, 1.0)
        if np.max(np.abs(step)) <= tol:
            return logit(beta_bar * (W @ P) + lin_base), max_iter + it2, True
    return P, max_iter + 50, False


def ape_average(v: np.ndarray, cluster: Optional[dict] = None,
                weight: Optional[str] = None) -> float:
    """Average of the per-student vector ``v`` over a cluster: over students
    (``"student"``) or over schools of the within-school means (``"school"``,
    the paper's eq. (cluster-APE)); see ``APE_WEIGHT``."""
    weight = APE_WEIGHT if weight is None else weight
    v = np.asarray(v, dtype=float).reshape(-1)
    if weight == "student" or cluster is None:
        return float(np.mean(v))
    if weight != "school":
        raise ValueError(f"unknown APE weight {weight!r}; expected one of {APE_WEIGHTS}")
    sizes = np.asarray(cluster["sizes"], dtype=float)
    sums = np.bincount(cluster["school_of_obs"], weights=v, minlength=len(sizes))
    return float(np.mean(sums / sizes))


def ape_continuous_total(W, P: np.ndarray, beta_bar: float,
                         beta_cont: np.ndarray, cluster: Optional[dict] = None,
                         weight: Optional[str] = None) -> np.ndarray:
    """avg(1'(I - beta_bar D W)^{-1} D 1) * beta_d for each entry of beta_cont,
    with the average of :func:`ape_average` (over students if ``cluster`` is None)."""
    P = np.asarray(P, dtype=float).reshape(-1)
    N = len(P)
    D = np.clip(P * (1.0 - P), 1e-15, 0.25)
    A = (identity(N, format="csc") - beta_bar * (diags(D) @ W)).tocsc()
    m = ape_average(splu(A).solve(D), cluster, weight)
    return m * np.asarray(beta_cont, dtype=float)


def _as_discrete_specs(discrete_covs) -> list:
    """Accept DISCRETE_APE_SPECS-style triples or legacy (col, name) pairs."""
    specs = []
    for item in discrete_covs:
        if len(item) == 3:
            specs.append(item)
            continue
        col, name = item
        if col in (0, 1):  # mutually exclusive intelligence dummies
            other = 1 - col
            specs.append((name, {col: 1.0, other: 0.0}, {col: 0.0, other: 0.0}))
        else:
            specs.append((name, {col: 1.0}, {col: 0.0}))
    return specs


def cluster_APE(cluster: dict, beta_params: np.ndarray, school_fe: np.ndarray,
                P_own: np.ndarray, discrete_specs=None, continuous_covs=None,
                check_observed: bool = False, eq_tol: float = EQ_TOL,
                eq_max_iter: int = EQ_MAX_ITER) -> tuple[dict, dict]:
    """APEs of one cluster.

    Parameters
    ----------
    cluster : dict from :func:`build_ape_cluster`
    beta_params : (8,) [beta_bar, 7 covariate slopes]
    school_fe : (G_k,) school effects ordered like ``cluster['school_index']``
    P_own : (N,) each student's own equilibrium CCP (final NPL iteration),
        ordered like the stacked schools of the cluster
    check_observed : also solve the equilibrium at the observed X and report
        ``max |P_own - P_eq(X)|`` (a consistency check of the NPL fixed point)

    Returns ``(ape, diag)``: ``ape`` maps names (``APE_NAMES`` order) to floats;
    ``diag`` holds equilibrium iteration counts / convergence flags.
    """
    discrete_specs = DISCRETE_APE_SPECS if discrete_specs is None else _as_discrete_specs(discrete_specs)
    continuous_covs = CONTINUOUS_COVS if continuous_covs is None else continuous_covs
    beta_params = np.asarray(beta_params, dtype=float).reshape(-1)
    # NaN = coefficient of a column dropped as constant / collinear (not
    # identified): the fitted index does not use that column, so it enters the
    # equilibria with coefficient 0, and the APE of that covariate is NaN.
    unident = np.isnan(beta_params)
    beta_params = np.where(unident, 0.0, beta_params)
    beta_bar = float(beta_params[0])
    beta_vec = beta_params[1:]
    school_fe = np.asarray(school_fe, dtype=float).reshape(-1)
    if len(school_fe) != len(cluster["school_index"]):
        raise ValueError("school_fe must have one entry per school of the cluster")
    if np.isnan(school_fe).any():
        raise ValueError("school_fe contains NaN")
    mu_obs = school_fe[cluster["school_of_obs"]]
    P_own = np.asarray(P_own, dtype=float).reshape(-1)
    if len(P_own) != cluster["N"]:
        raise ValueError("P_own must have one entry per student of the cluster")
    W, X_rest = cluster["W"], cluster["X_rest"]

    cache: Dict[tuple, tuple] = {}

    def equilibrium(assign: dict):
        key = tuple(sorted(assign.items()))
        if key not in cache:
            Xc = X_rest.copy()
            for col, val in assign.items():
                Xc[:, col] = val
            cache[key] = solve_equilibrium_W(W, Xc @ beta_vec + mu_obs, beta_bar,
                                             tol=eq_tol, max_iter=eq_max_iter)
        return cache[key]

    ape: Dict[str, float] = {}
    for name, treat, control in discrete_specs:
        P1, _, ok1 = equilibrium(treat)
        P0, _, ok0 = equilibrium(control)
        ok = ok1 and ok0 and not any(unident[1 + c] for c in treat)
        ape[name] = ape_average(P1 - P0, cluster) if ok else float("nan")

    cont_idx = [c for c, _ in continuous_covs]
    cont_vals = ape_continuous_total(W, P_own, beta_bar, beta_vec[cont_idx], cluster)
    for (c, name), v in zip(continuous_covs, cont_vals):
        ape[name] = float("nan") if unident[1 + c] else float(v)

    diag = {"eq_iters": [int(v[1]) for v in cache.values()],
            "eq_all_converged": bool(all(v[2] for v in cache.values()))}
    if check_observed:
        P_eq, it, ok = solve_equilibrium_W(W, X_rest @ beta_vec + mu_obs, beta_bar,
                                           tol=eq_tol, max_iter=eq_max_iter)
        diag["max_abs_Pown_minus_Peq"] = float(np.max(np.abs(P_own - P_eq)))
        diag["observed_eq_converged"] = bool(ok)
    return ape, diag


def solve_equilibrium(FF_sparse, NF, invNF, X_base, beta_bar, beta_vec,
                      c_val, mu_arr, max_iter=1000, tol=1e-8):
    """Solve P = Lambda(beta_bar * W * P + X_base * beta_vec + c_val + mu)
    (legacy interface; ``invNF`` row weights, ``mu_arr`` per-student effects)."""
    lin_base = X_base @ beta_vec + c_val + mu_arr
    P = logit(lin_base)
    for _ in range(max_iter):
        P_bar = (FF_sparse @ P) * invNF
        lin = beta_bar * P_bar + lin_base
        P_new = logit(lin)
        if np.max(np.abs(P_new - P)) < tol:
            return P_new
        P = P_new
    return P


def compute_APE_continuous(FF_sparse, NF, invNF, prob, beta_bar, beta_d):
    """Total APE for continuous covariate d (analytical (I - J)^{-1} formula).

    ``prob`` must be each student's OWN equilibrium CCP (not the peer average).
    """
    N = len(prob)
    logit_deriv = prob * (1.0 - prob)
    logit_deriv = np.clip(logit_deriv, 1e-15, 0.25)
    rows, cols = FF_sparse.nonzero()
    F_vals = np.asarray(FF_sparse[rows, cols]).flatten()
    vals = logit_deriv[rows] * beta_bar * F_vals * invNF[rows]
    J = csc_matrix((vals, (rows, cols)), shape=(N, N))
    I_minus_J = csc_matrix((np.ones(N), (np.arange(N), np.arange(N))), shape=(N, N)) - J
    direct = logit_deriv * beta_d
    total = spsolve(I_minus_J, direct)
    return float(np.mean(total))


def compute_all_APE(FF_list, X_list_orig, prob_list, group_mask,
                    beta_params, school_sizes, discrete_covs, continuous_covs,
                    *, school_fe):
    """APEs of one cluster in the legacy calling convention (corrected).

    Parameters
    ----------
    FF_list : list of (T_g, T_g) friendship matrices (all schools)
    X_list_orig : list of (T_g, 7) covariates WITHOUT the peer term
    prob_list : list of (T_g,) each student's OWN equilibrium CCP (all schools,
        or only those in ``group_mask``); NOT the first-step peer average
    group_mask : (G,) bool, schools of this cluster
    beta_params : (8,) [beta_bar, 7 slopes]
    school_sizes : unused (kept for the signature)
    discrete_covs : DISCRETE_APE_SPECS triples or legacy (col, name) pairs
    continuous_covs : list of (col, name)
    school_fe : keyword-only, required.  School effects: length G (all
        schools) or the number of schools in the mask (in mask order).
    """
    mask = np.asarray(group_mask, dtype=bool)
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return {name: np.nan for name in
                [s[0] for s in _as_discrete_specs(discrete_covs)] + [n for _, n in continuous_covs]}
    fe = np.asarray(school_fe, dtype=float).reshape(-1)
    fe = fe[idx] if len(fe) == len(mask) else fe
    P = (np.concatenate([np.asarray(prob_list[g]).reshape(-1) for g in idx])
         if len(prob_list) == len(mask) else
         np.concatenate([np.asarray(p).reshape(-1) for p in prob_list]))
    cl = build_ape_cluster(X_list_orig, FF_list, idx, cov_offset=0)
    ape, _ = cluster_APE(cl, beta_params, fe, P, discrete_specs=discrete_covs,
                         continuous_covs=continuous_covs)
    return ape


def compute_APE_discrete(*args, **kwargs):  # pragma: no cover - removed
    raise NotImplementedError(
        "compute_APE_discrete was removed in the revision (it used observed X "
        "as the baseline and zero school effects). Use cluster_APE.")


def prepare_APE_cluster(*args, **kwargs):  # pragma: no cover - removed
    raise NotImplementedError(
        "prepare_APE_cluster was removed in the revision (it used first-step peer "
        "averages as CCPs and zero school effects). Use build_ape_cluster + cluster_APE.")


def compute_APE_cluster_fast(*args, **kwargs):  # pragma: no cover - removed
    raise NotImplementedError(
        "compute_APE_cluster_fast was removed in the revision. "
        "Use build_ape_cluster + cluster_APE.")


# ---------------------------------------------------------------------------
# Parametric bootstrap (coefficients, school effects and APEs per draw)
# ---------------------------------------------------------------------------

def cluster_parametric_bootstrap(prob: list[np.ndarray],
                                 y_list: list[np.ndarray],
                                 X_list: list[np.ndarray],
                                 FF_list: list[np.ndarray],
                                 group: np.ndarray,
                                 B: int = 1000,
                                 seed: int = 2024,
                                 desc: str = "Parametric bootstrap",
                                 compute_ape: bool = True,
                                 discrete_specs=None,
                                 continuous_covs=None,
                                 tol: float = NPL_TOL,
                                 max_iter: int = NPL_MAX_ITER,
                                 logit_method: Optional[str] = None,
                                 drop_separated: bool = True,
                                 progress=True) -> dict:
    """Parametric bootstrap of the post-classification model with a KNOWN
    cluster assignment ``group`` (G, K) (K = 1: homogeneous model).

    Each replication draws ``y_k ~ Bernoulli(prob[k])`` for the non-empty
    clusters in order k = 0, 1, ... (``prob`` = ``hat_IC(...)[2]``; the same
    random draws as the original ``parametric_bootstrap`` /
    ``heterogeneous_parametric_bootstrap``), re-runs the NPL with school
    effects for every cluster and, if ``compute_ape``, evaluates the APEs of
    every cluster at that replication's coefficients, school effects and
    equilibrium CCPs, plus the school-share-weighted average over clusters.

    Schools with all-0 / all-1 draws are handled as in :func:`_npl_fit`
    (``drop_separated``).  A replication in which any fit raises is marked
    failed (NaN everywhere).
    ``progress``: True -> tqdm bar, int m -> print every m replications,
    False -> silent.

    Returns a dict with ``beta`` (B, K, p) [zeros for empty clusters],
    ``school_fe`` (list of (B, G_k)), ``ape`` (B, K, n_ape), ``ape_weighted``
    (B, n_ape), ``ape_names``, ``weights`` (K,), ``n_iter`` / ``hit_cap`` /
    ``final_gap`` / ``n_logit_nonconverged`` / ``n_separated_schools`` (schools
    with all-0 or all-1 draws) / ``n_newton_fallback`` (B, K),
    ``eq_nonconverged`` (B, K),
    ``failed`` (B,), ``fail_messages``, ``school_index`` (list), ``seconds``.
    """
    t0 = time.time()
    np.random.seed(seed)
    G = len(y_list)
    p = X_list[0].shape[1]
    K = group.shape[1]
    clusters = [np.where(group[:, k] == 1)[0] for k in range(K)]
    nonempty = [k for k in range(K) if len(clusters[k]) > 0]
    if len(prob) < len(nonempty):
        raise ValueError("prob must hold one CCP vector per non-empty cluster")
    prob_by_k = {k: prob[i] for i, k in enumerate(nonempty)}

    # Invariants hoisted out of the loop.
    structs = {k: _cluster_structure(X_list, FF_list, clusters[k]) for k in nonempty}
    ape_structs = ({k: build_ape_cluster(X_list, FF_list, clusters[k]) for k in nonempty}
                   if compute_ape else {})
    spec_names = [s[0] for s in (DISCRETE_APE_SPECS if discrete_specs is None
                                 else _as_discrete_specs(discrete_specs))]
    cont = CONTINUOUS_COVS if continuous_covs is None else continuous_covs
    ape_names = spec_names + [n for _, n in cont]
    n_ape = len(ape_names)
    weights = np.array([len(c) for c in clusters], dtype=float) / G

    beta = np.zeros((B, K, p))
    school_fe = [np.full((B, len(clusters[k])), np.nan) for k in range(K)]
    ape = np.full((B, K, n_ape), np.nan)
    ape_w = np.full((B, n_ape), np.nan)
    n_iter = np.zeros((B, K), dtype=int)
    hit_cap = np.zeros((B, K), dtype=bool)
    final_gap = np.full((B, K), np.nan)
    n_nonconv = np.zeros((B, K), dtype=int)
    eq_nonconv = np.zeros((B, K), dtype=int)
    n_separated = np.zeros((B, K), dtype=int)
    n_fallback = np.zeros((B, K), dtype=int)
    n_dropped_cols = np.zeros((B, K), dtype=int)
    init_failed = np.zeros((B, K), dtype=bool)
    failed = np.zeros(B, dtype=bool)
    fail_messages: list[str] = []

    if progress is True:
        iterator = tqdm(range(B), desc=desc, ncols=80, mininterval=30)
    else:
        iterator = range(B)
    for b in iterator:
        ys = {}
        for k in nonempty:
            ys[k] = np.random.binomial(1, prob_by_k[k])
        try:
            for k in nonempty:
                y_k = np.asarray(ys[k]).reshape(-1)
                fit = _npl_fit(y_k, structs[k], tol=tol, max_iter=max_iter,
                               logit_method=logit_method, stage=f"boot_K{K}_c{k}",
                               drop_separated=drop_separated)
                beta[b, k, :] = fit["beta"]
                school_fe[k][b, :] = fit["school_fe"]
                n_iter[b, k] = fit["n_iter"]
                hit_cap[b, k] = fit["hit_cap"]
                final_gap[b, k] = fit["final_gap"]
                n_nonconv[b, k] = fit["n_logit_nonconverged"]
                n_separated[b, k] = fit["n_separated_schools"]
                n_fallback[b, k] = fit["n_newton_fallback"]
                n_dropped_cols[b, k] = len(fit["dropped_columns"])
                init_failed[b, k] = fit["initial_fit_failed"]
                if compute_ape:
                    a, dg = cluster_APE(ape_structs[k], fit["beta"], fit["school_fe"],
                                        fit["prob_npl"], discrete_specs=discrete_specs,
                                        continuous_covs=continuous_covs)
                    ape[b, k, :] = [a[nm] for nm in ape_names]
                    eq_nonconv[b, k] = int(not dg["eq_all_converged"])
            if compute_ape:
                ape_w[b, :] = sum(weights[k] * ape[b, k, :] for k in nonempty)
        except Exception as exc:  # replication failed: discard it entirely
            failed[b] = True
            beta[b] = np.nan
            ape[b] = np.nan
            ape_w[b] = np.nan
            for k in range(K):
                school_fe[k][b, :] = np.nan
            fail_messages.append(f"rep {b}: {type(exc).__name__}: {exc}")
        if (progress is not True) and progress and ((b + 1) % int(progress) == 0 or b + 1 == B):
            print(f"[{desc}] {b + 1}/{B} reps, {time.time() - t0:.0f}s, "
                  f"failed {int(failed.sum())}, NPL cap hits {int(hit_cap.sum())}",
                  flush=True)

    return {"beta": beta, "school_fe": school_fe, "ape": ape, "ape_weighted": ape_w,
            "ape_names": ape_names, "weights": weights, "n_iter": n_iter,
            "hit_cap": hit_cap, "final_gap": final_gap,
            "n_logit_nonconverged": n_nonconv, "eq_nonconverged": eq_nonconv,
            "n_separated_schools": n_separated, "n_newton_fallback": n_fallback,
            "n_dropped_columns": n_dropped_cols, "initial_fit_failed": init_failed,
            "failed": failed, "fail_messages": fail_messages,
            "school_index": clusters, "B": int(B), "seed": int(seed),
            "seconds": float(time.time() - t0)}


def parametric_bootstrap(post_b: np.ndarray,
                         prob: list[np.ndarray],
                         y_list: list[np.ndarray],
                         X_list: list[np.ndarray],
                         FF_list: list[np.ndarray],
                         rho: float,
                         B: int = 1000,
                         seed: int = 2024,
                         desc: str = "Parametric bootstrap") -> np.ndarray:
    """Parametric bootstrap replicates for a single-cluster (homogeneous) model.

    Returns an array of shape ``(B, 1, p)`` of post-estimation coefficients
    (NaN rows for failed replications).  Wrapper of
    :func:`cluster_parametric_bootstrap` without APEs.
    """
    res = cluster_parametric_bootstrap(prob[:1], y_list, X_list, FF_list,
                                       np.ones((len(y_list), 1)), B=B, seed=seed,
                                       desc=desc, compute_ape=False)
    return res["beta"]


def heterogeneous_parametric_bootstrap(post_b: np.ndarray,
                                       prob: list[np.ndarray],
                                       y_list: list[np.ndarray],
                                       X_list: list[np.ndarray],
                                       FF_list: list[np.ndarray],
                                       group: np.ndarray,
                                       rho: float,
                                       B: int = 1000,
                                       seed: int = 2024,
                                       desc: str = "Parametric bootstrap"
                                       ) -> np.ndarray:
    """Parametric bootstrap replicates for the heterogeneous model.

    Each replication draws y from the cluster CCPs (cluster 1 first) and
    re-estimates the post-classification model with the *known* assignment.
    Returns an array of shape ``(B, K, p)`` (K = 2 in the paper).  Wrapper of
    :func:`cluster_parametric_bootstrap` without APEs.
    """
    res = cluster_parametric_bootstrap(prob, y_list, X_list, FF_list, group, B=B,
                                       seed=seed, desc=desc, compute_ape=False)
    return res["beta"]


# ---------------------------------------------------------------------------
# Bootstrap inference
# ---------------------------------------------------------------------------

def bootstrap_inference(point: np.ndarray, boot: np.ndarray, alpha: float = 0.05) -> dict:
    """Debiased estimate and basic-bootstrap CI, elementwise.

    debiased = point - median(boot - point);
    CI = [point - q_{1-alpha/2}, point - q_{alpha/2}] of (boot - point).
    NaN replications are ignored.  ``boot`` has shape (B,) + point.shape.
    """
    point = np.asarray(point, dtype=float)
    boot = np.asarray(boot, dtype=float)
    diff = boot - point
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(diff, axis=0)
        q_lo = np.nanpercentile(diff, 100 * alpha / 2, axis=0)
        q_hi = np.nanpercentile(diff, 100 * (1 - alpha / 2), axis=0)
        sd = np.nanstd(boot, axis=0, ddof=1)
    return {"raw": point, "debiased": point - med, "lower": point - q_hi,
            "upper": point - q_lo, "median_bias": med, "boot_sd": sd,
            "n_valid": np.sum(np.isfinite(diff), axis=0)}


# ---------------------------------------------------------------------------
# Debiased estimates + confidence intervals (legacy table helpers)
# ---------------------------------------------------------------------------

def debiased_results(post_b: np.ndarray,
                     boot: np.ndarray) -> pd.DataFrame:
    """Compute debiased point estimates and bootstrap CIs.

    For a single-cluster model ``post_b`` has shape ``(1, p)`` and ``boot`` has
    shape ``(B, 1, p)``; for the 2-cluster model ``post_b`` has shape
    ``(2, p)`` and ``boot`` has shape ``(B, 2, p)``.

    Returns a DataFrame with columns ``beta1, lower1, upper1, beta2, lower2,
    upper2`` (cluster 2 columns are NaN for the homogeneous model).
    """
    centre = boot - post_b  # broadcast over (B, K, p)
    lower = post_b - np.percentile(centre, 97.5, axis=0)
    upper = post_b - np.percentile(centre, 2.5, axis=0)

    # Debiased point estimate: 2 * post_b - median(bootstrap)
    debiased = 2 * post_b - np.median(boot, axis=0)

    K = post_b.shape[0] if post_b.ndim == 2 else 1
    if K == 1:
        post_b_ = post_b.reshape(1, -1)
        debiased_ = debiased.reshape(1, -1)
        lower_ = lower.reshape(1, -1)
        upper_ = upper.reshape(1, -1)
        results = pd.DataFrame({
            'beta1': np.round(debiased_[0], 3),
            'lower1': np.round(lower_[0], 3),
            'upper1': np.round(upper_[0], 3),
        }, index=VARIABLE_NAMES)
        return results

    results1 = pd.DataFrame({
        'beta': np.round(debiased[0], 3),
        'lower': np.round(lower[0], 3),
        'upper': np.round(upper[0], 3),
    })
    results2 = pd.DataFrame({
        'beta': np.round(debiased[1], 3),
        'lower': np.round(lower[1], 3),
        'upper': np.round(upper[1], 3),
    })
    results = pd.concat([results1, results2], axis=1)
    results.columns = ['beta1', 'lower1', 'upper1', 'beta2', 'lower2', 'upper2']
    results.index = VARIABLE_NAMES
    return results


def raw_results(post_b: np.ndarray, boot: np.ndarray) -> pd.DataFrame:
    """Raw (non-debiased) point estimate + percentile bootstrap CIs.

    Used for the **homogeneous** column of Table 2 in the submitted paper
    (raw ``post_b``), whereas the 2-cluster columns used
    :func:`debiased_results`.  ``post_b`` (1, p), ``boot`` (B, 1, p).
    """
    centre = boot - post_b  # broadcast over (B, K, p)
    lower = post_b - np.percentile(centre, 97.5, axis=0)
    upper = post_b - np.percentile(centre, 2.5, axis=0)

    post_b_ = post_b.reshape(1, -1)
    lower_ = lower.reshape(1, -1)
    upper_ = upper.reshape(1, -1)
    results = pd.DataFrame({
        'beta1': np.round(post_b_[0], 3),
        'lower1': np.round(lower_[0], 3),
        'upper1': np.round(upper_[0], 3),
    }, index=VARIABLE_NAMES)
    return results


def stars(p: float) -> str:
    """Significance stars matching the paper's convention."""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def two_sample_ttests(X_group1: list[np.ndarray], X_group2: list[np.ndarray],
                      y_group1: list[np.ndarray], y_group2: list[np.ndarray],
                      FF_group1, FF_group2, equal_var: bool = False) -> dict:
    """Run the two-sample t-tests reported in Table 4.

    ``FF_group1`` / ``FF_group2`` are the per-student friend COUNTS.
    Welch (unequal-variance) tests by default; ``equal_var=True``
    gives the Student tests of the submitted version.
    Returns a dict mapping variable name -> t-statistic float.
    """
    from functools import partial
    ttest_ind_ = partial(ttest_ind, equal_var=equal_var)
    X1 = np.vstack(X_group1)
    X2 = np.vstack(X_group2)
    tests = {
        "Risky Behavior": ttest_ind_(np.hstack(y_group1), np.hstack(y_group2), alternative="two-sided"),
        "Number of Friends": ttest_ind_(np.asarray(FF_group1).reshape(-1),
                                       np.asarray(FF_group2).reshape(-1), alternative="two-sided"),
        "Intelligence (3~4)": ttest_ind_(X1[:, 1], X2[:, 1], alternative="two-sided"),
        "Intelligence (5~6)": ttest_ind_(X1[:, 2], X2[:, 2], alternative="two-sided"),
        "White": ttest_ind_(X1[:, 3], X2[:, 3], alternative="two-sided"),
        "Female": ttest_ind_(X1[:, 4], X2[:, 4], alternative="two-sided"),
        "(Log) Income": ttest_ind_(X1[:, 5], X2[:, 5], alternative="two-sided"),
        "Age": ttest_ind_(X1[:, 6], X2[:, 6], alternative="two-sided"),
        "GPA": ttest_ind_(X1[:, 7], X2[:, 7], alternative="two-sided"),
        "School size": ttest_ind_([len(y) for y in y_group1],
                                 [len(y) for y in y_group2], alternative="two-sided"),
    }
    return {k: v.statistic for k, v in tests.items()}
