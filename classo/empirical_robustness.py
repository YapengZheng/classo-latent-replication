"""Robustness checks for the empirical application of
"Social Interactions Models with Latent Structures":

1. network descriptives (overall, by latent cluster, by school);
2. cross-cluster Wald tests built from parametric-bootstrap draws;
3. classification robustness: IC path, tuning sensitivity, random starting
   values, subsample stability, K-means on per-school estimates;
4. network robustness variants (isolated egos, sparse schools, reciprocated
   ties), each re-running first step + C-Lasso + IC + post-classification,
   plus first-step-noise references (recomputed first step, other seeds);
5. contextual effects (friends' averages of the covariates as regressors).

Only the stable entry points of ``empirical_core`` are used
(``load_empirical_lists``, ``prob_est``, ``PNL_est``, ``classify``, ``hat_IC``,
``parametric_bootstrap``, ``heterogeneous_parametric_bootstrap``).  Their
return values are read positionally (the first *n* elements), so extra return
values appended to the core later do not break this module.  The core cannot
exclude egos from the likelihood while keeping them in the network, so that
one case is re-implemented here (``prob_est_masked``, ``hat_IC_masked``) as a
line-by-line mirror of the core functions; ``masked_equivalence_check``
verifies that with an all-True mask they reproduce the core.

Every function takes its inputs as arguments (no hard-coded paths).  Random
draws made by this module use local ``np.random.RandomState(seed)`` objects so
they do not disturb the global-seed pattern of the core; the only global seed
set here is the one that reproduces ``load_empirical_lists``'s first step.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
import time
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from scipy.sparse import block_diag

warnings.filterwarnings("ignore")

# Same order as empirical_core.VARIABLE_NAMES (kept locally so this module does
# not depend on that constant).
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
COVARIATE_NAMES = VARIABLE_NAMES[1:]
CONTEXTUAL_NAMES = VARIABLE_NAMES + [f"Friends' {n}" for n in COVARIATE_NAMES]

# Baseline tuning constants (replication.ipynb, cell 10).
LAM_C, RHO_C, R_ITER, TOL = 0.1, 0.25, 100, 1e-3

# ---------------------------------------------------------------------------
# Access to empirical_core
# ---------------------------------------------------------------------------
_CORE = None


def set_core(module) -> None:
    """Register the ``empirical_core`` module to use."""
    global _CORE
    _CORE = module


def load_core(path: Optional[str] = None):
    """Import ``empirical_core`` (sibling file by default, or an explicit path)."""
    if path is None:
        here = str(Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.insert(0, here)
        mod = importlib.import_module("empirical_core")
    else:
        spec = importlib.util.spec_from_file_location("empirical_core", str(path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["empirical_core"] = mod
        spec.loader.exec_module(mod)
    set_core(mod)
    return mod


def get_core():
    if _CORE is None:
        load_core()
    return _CORE


def _first(res, n: int):
    """First ``n`` return values of a core call (robust to appended outputs)."""
    if isinstance(res, tuple):
        if len(res) < n:
            raise ValueError(f"expected >= {n} return values, got {len(res)}")
        return res[0] if n == 1 else tuple(res[:n])
    if n == 1:
        return res
    raise ValueError(f"expected a tuple with >= {n} elements, got {type(res)}")


def load_data(csv_path, seed: int = 0):
    """``empirical_core.load_empirical_lists`` -> (y_list, X_list, FF_list)."""
    ec = get_core()
    y_list, X_list, FF_list = _first(ec.load_empirical_lists(csv_path, seed=seed), 3)
    return ([np.asarray(y) for y in y_list],
            [np.asarray(X, dtype=float) for X in X_list],
            [np.asarray(F, dtype=float) for F in FF_list])


# ---------------------------------------------------------------------------
# Tuning, membership and partition utilities
# ---------------------------------------------------------------------------

# n rule, C-Lasso metric and kappa_G (2026-11-29).  None = the
# defaults of empirical_core (the paper: n = N/G, scaled C-Lasso); the drivers
# set these from their command lines.  N_RULE = "max" with CLASSO_METRIC =
# "euclid" is the pre-revision rule (bit-identical to the earlier runs).
N_RULE: Optional[str] = None
CLASSO_METRIC: Optional[str] = None
KAPPA: Optional[float] = None


def _settings():
    ec = get_core()
    return (getattr(ec, "N_RULE", "max") if N_RULE is None else N_RULE,
            getattr(ec, "CLASSO_METRIC", "euclid") if CLASSO_METRIC is None else CLASSO_METRIC,
            getattr(ec, "KAPPA_G", 0.0) if KAPPA is None else KAPPA)


def tuning_n(y_list) -> float:
    """n of both tuning rules: N/G ("mean") or the largest school ("max")."""
    n_rule, _, _ = _settings()
    sizes = np.array([len(y) for y in y_list], dtype=float)
    if n_rule == "mean":
        return float(sizes.mean())
    if n_rule == "max":
        return float(sizes.max())
    raise ValueError(f"unknown n rule {n_rule!r}")


def tuning(y_list, lam_c: float = LAM_C, rho_c: float = RHO_C, p: int = 8):
    """lambda1 = lam_c * n^(-1/3) * var(y),  rho = (1/n) max{rho_c log(log n), kappa/p}
    (the paper's C-Lasso penalty and eq. (10)); returns (lambda1, rho, n)."""
    n = tuning_n(y_list)
    y_all = np.hstack(y_list)
    lambda1 = lam_c * np.power(n, -1 / 3) * np.var(y_all)
    return float(lambda1), rho_from_c(rho_c, n, p), float(n)


def rho_from_c(rho_c: float, n: float, p: int = 8) -> float:
    kappa = _settings()[2]
    return float(max(rho_c * np.log(np.log(n)), kappa / p) / n)


def group_obs_matrix(sizes: Sequence[int]) -> np.ndarray:
    """(obs, G) observation-to-school indicator matrix used by ``PNL_est``."""
    G, obs = len(sizes), int(sum(sizes))
    M = np.zeros((obs, G))
    i0 = 0
    for g, n in enumerate(sizes):
        M[i0:i0 + n, g] = 1
        i0 += n
    return M


def labels_from_group(group) -> np.ndarray:
    return np.argmax(np.asarray(group), axis=1).astype(int)


def group_from_labels(labels, K: int) -> np.ndarray:
    labels = np.asarray(labels, dtype=int)
    grp = np.zeros((len(labels), K), dtype=bool)
    grp[np.arange(len(labels)), labels] = True
    return grp


def contingency_table(a, b) -> np.ndarray:
    _, ai = np.unique(np.asarray(a), return_inverse=True)
    _, bi = np.unique(np.asarray(b), return_inverse=True)
    C = np.zeros((ai.max() + 1, bi.max() + 1), dtype=np.int64)
    np.add.at(C, (ai, bi), 1)
    return C


def adjusted_rand_index(a, b) -> float:
    """Adjusted Rand index (Hubert-Arabie); same formula/edge cases as sklearn 1.7."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError("label arrays must have the same length")
    n = a.size
    if n == 0:
        return 1.0
    C = contingency_table(a, b).astype(np.float64)
    n_c, n_k = C.sum(axis=1), C.sum(axis=0)
    sum_sq = float((C ** 2).sum())
    tp = sum_sq - n
    fp = float(C.dot(n_k).sum()) - sum_sq
    fn = float(C.T.dot(n_c).sum()) - sum_sq
    tn = float(n) ** 2 - fp - fn - sum_sq
    if fn == 0 and fp == 0:
        return 1.0
    return float(2.0 * (tp * tn - fn * fp) / ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)))


def label_agreement(a, b) -> float:
    """Share of units classified identically after the best matching of labels."""
    C = contingency_table(a, b)
    r, c = linear_sum_assignment(-C)
    return float(C[r, c].sum() / C.sum())


def align_labels(labels, ref, K: Optional[int] = None):
    """Relabel ``labels`` to best match ``ref`` (Hungarian on the contingency table).

    Returns ``(new_labels, mapping)`` with ``new_labels = mapping[labels]``.
    """
    labels = np.asarray(labels, dtype=int)
    ref = np.asarray(ref, dtype=int)
    K = int(K or max(labels.max(), ref.max()) + 1)
    C = np.zeros((K, K))
    np.add.at(C, (labels, ref), 1)
    r, c = linear_sum_assignment(-C)
    mapping = np.arange(K)
    mapping[r] = c
    return mapping[labels], mapping


def permute_clusters(post_b, mapping, sizes=None) -> np.ndarray:
    """Reorder cluster rows: row k of ``post_b`` goes to row ``mapping[k]``.

    Rows of empty clusters (``sizes[k] == 0``; ``hat_IC`` leaves them at zero)
    are set to NaN.
    """
    post_b = np.asarray(post_b, dtype=float)
    out = np.full_like(post_b, np.nan)
    for k in range(post_b.shape[0]):
        if sizes is not None and sizes[k] == 0:
            continue
        out[mapping[k]] = post_b[k]
    return out


# ---------------------------------------------------------------------------
# 1. Network statistics
# ---------------------------------------------------------------------------

def _binary_network(F) -> np.ndarray:
    F = (np.asarray(F) != 0).astype(float)
    np.fill_diagonal(F, 0)
    return F


def school_network_table(FF_list, X_list=None, labels=None) -> pd.DataFrame:
    """One row per school: size, ties, degrees, reciprocity, peer-term spread."""
    rows = []
    for g, F in enumerate(FF_list):
        F = _binary_network(F)
        n = F.shape[0]
        out_d, in_d = F.sum(1), F.sum(0)
        ties = F.sum()
        row = {
            "school": g,
            "cluster": int(labels[g]) + 1 if labels is not None else np.nan,
            "n_students": n,
            "n_ties": int(ties),
            "mean_degree": ties / n,
            "share_out0": float(np.mean(out_d == 0)),
            "share_in0": float(np.mean(in_d == 0)),
            "share_isolated": float(np.mean((out_d == 0) & (in_d == 0))),
            "max_out": int(out_d.max()),
            "max_in": int(in_d.max()),
            "reciprocity": float((F * F.T).sum() / ties) if ties > 0 else np.nan,
        }
        if X_list is not None:
            peer = np.asarray(X_list[g])[:, 0]
            has = out_d > 0
            row["peer_mean"] = float(peer.mean())
            row["peer_sd"] = float(peer.std(ddof=1)) if n > 1 else np.nan
            row["peer_sd_with_friends"] = (float(peer[has].std(ddof=1))
                                           if has.sum() > 1 else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def _network_summary(FF_sub, X_sub=None) -> Dict[str, float]:
    Fs = [_binary_network(F) for F in FF_sub]
    out_d = np.concatenate([F.sum(1) for F in Fs])
    in_d = np.concatenate([F.sum(0) for F in Fs])
    sizes = np.array([F.shape[0] for F in Fs])
    ties = np.array([F.sum() for F in Fs])
    mutual = np.array([(F * F.T).sum() for F in Fs])
    max_in = np.array([F.sum(0).max() for F in Fs])
    mean_deg = ties / sizes
    s: Dict[str, float] = {
        "Schools": len(Fs),
        "Students": int(sizes.sum()),
        "Students per school: mean": sizes.mean(),
        "Students per school: min": sizes.min(),
        "Students per school: max": sizes.max(),
        "Out-degree (in-sample friends): mean": out_d.mean(),
        "Out-degree: median": np.median(out_d),
        "Out-degree: max": out_d.max(),
        "In-degree: mean": in_d.mean(),
        "In-degree: median": np.median(in_d),
        "In-degree: 99th percentile": np.percentile(in_d, 99),
        "In-degree: max": in_d.max(),
        "Share with no in-sample friends (out-degree 0)": np.mean(out_d == 0),
        "Share never nominated (in-degree 0)": np.mean(in_d == 0),
        "Share isolated (in- and out-degree 0)": np.mean((out_d == 0) & (in_d == 0)),
        "Share of reciprocated ties": mutual.sum() / ties.sum() if ties.sum() > 0 else np.nan,
        "Max in-degree per school: min": max_in.min(),
        "Max in-degree per school: median": np.median(max_in),
        "Max in-degree per school: mean": max_in.mean(),
        "Max in-degree per school: 90th percentile": np.percentile(max_in, 90),
        "Max in-degree per school: max": max_in.max(),
        "Mean degree per school: min": mean_deg.min(),
        "Mean degree per school: median": np.median(mean_deg),
        "Mean degree per school: max": mean_deg.max(),
        "Share of schools with mean degree < 0.5": np.mean(mean_deg < 0.5),
    }
    if X_sub is not None:
        peers = [np.asarray(X)[:, 0] for X in X_sub]
        has = [F.sum(1) > 0 for F in Fs]
        sd_all = [p.std(ddof=1) for p in peers if len(p) > 1]
        sd_fr = [p[h].std(ddof=1) for p, h in zip(peers, has) if h.sum() > 1]
        allp = np.concatenate(peers)
        within = sum(((p - p.mean()) ** 2).sum() for p in peers)
        total = ((allp - allp.mean()) ** 2).sum()
        s.update({
            "Peer term: mean": allp.mean(),
            "Peer term: overall SD": allp.std(ddof=1),
            "Within-school SD of peer term (mean over schools)": np.mean(sd_all),
            "Within-school SD of peer term, students with friends (mean over schools)":
                np.mean(sd_fr) if sd_fr else np.nan,
            "Within-school share of peer-term variance": within / total if total > 0 else np.nan,
        })
    return {k: float(v) for k, v in s.items()}


def network_statistics(FF_list, X_list=None, labels=None,
                       cluster_names: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Network descriptives overall and by cluster.

    ``labels`` (per school, 0-based) defines the partition; ``X_list[g][:, 0]``
    must hold the peer term (friends' average of first-step CCPs).  Out-degree
    is the number of in-sample friends a student nominates, in-degree the
    number of in-sample nominations received.  Within-school SDs use ddof=1.
    """
    cols = {"All": _network_summary(FF_list, X_list)}
    if labels is not None:
        labels = np.asarray(labels, dtype=int)
        for k in np.unique(labels):
            idx = np.where(labels == k)[0]
            name = cluster_names[k] if cluster_names is not None else f"Cluster {k + 1}"
            cols[name] = _network_summary([FF_list[g] for g in idx],
                                          None if X_list is None else [X_list[g] for g in idx])
    return pd.DataFrame(cols)


# ---------------------------------------------------------------------------
# 2. Cross-cluster Wald tests
# ---------------------------------------------------------------------------

def default_subsets(p: int) -> Dict[str, List[int]]:
    return {
        f"All {p} coefficients": list(range(p)),
        f"Covariates only ({p - 1}, excl. peer effect)": list(range(1, p)),
        "Peer effect only": [0],
    }


def _joint_wald(est, e_boot, idx):
    V = np.atleast_2d(np.cov(e_boot[:, idx], rowvar=False))
    d = est[idx]
    try:
        Vinv = np.linalg.inv(V)
        rank = len(idx)
    except np.linalg.LinAlgError:
        Vinv = np.linalg.pinv(V)
        rank = int(np.linalg.matrix_rank(V))
    W = float(d @ Vinv @ d)
    Wb = np.einsum("bi,ij,bj->b", e_boot[:, idx], Vinv, e_boot[:, idx])
    return {
        "W": W, "df": rank,
        "p_chi2": float(stats.chi2.sf(W, rank)),
        "p_boot": float(np.mean(Wb >= W)),
        "cond_V": float(np.linalg.cond(V)),
    }


def cross_cluster_wald(post_b, boot, names: Optional[Sequence[str]] = None,
                       debias: bool = False,
                       subsets: Optional[Dict[str, List[int]]] = None):
    """Cluster-1 minus cluster-2 differences and Wald tests of equality.

    Parameters
    ----------
    post_b : (2, p) post-classification estimates.
    boot   : (B, 2, p) parametric-bootstrap draws (same cluster order).
    debias : if True, the tested difference is the difference of the paper's
             bias-corrected estimates, ``(2 b_1 - med b_1*) - (2 b_2 - med b_2*)``;
             otherwise the raw difference ``b_1 - b_2``.

    Returns ``(coef_table, joint_table, info)``.  SEs and the covariance ``V``
    of the difference are the bootstrap SD / covariance of ``b_1* - b_2*``.
    ``p_wald`` uses N(0,1) (chi2 with ``df`` for joint tests); ``p_boot`` is
    the bootstrap-calibrated p-value: the share of centred draws
    ``e_b = d_b* - median(d*)`` with ``|e_b| >= |d|`` (joint:
    ``e_b' V^-1 e_b >= W``).  Non-finite draws are discarded.
    """
    post_b = np.asarray(post_b, dtype=float)
    boot = np.asarray(boot, dtype=float)
    if post_b.ndim != 2 or post_b.shape[0] != 2 or boot.shape[1:] != post_b.shape:
        raise ValueError(f"shapes post_b {post_b.shape}, boot {boot.shape} not (2,p)/(B,2,p)")
    ok = np.isfinite(boot.reshape(len(boot), -1)).all(axis=1)
    boot = boot[ok]
    p = post_b.shape[1]
    names = list(names) if names is not None else (
        VARIABLE_NAMES if p == len(VARIABLE_NAMES) else [f"b{j}" for j in range(p)])
    if debias:
        est_k = 2 * post_b - np.median(boot, axis=0)
    else:
        est_k = post_b.copy()
    est = est_k[0] - est_k[1]
    d_boot = boot[:, 0, :] - boot[:, 1, :]
    e_boot = d_boot - np.median(d_boot, axis=0)
    se = d_boot.std(axis=0, ddof=1)
    z = est / se
    coef = pd.DataFrame({
        "cluster1": est_k[0], "cluster2": est_k[1], "diff": est, "se": se, "z": z,
        "p_wald": 2 * stats.norm.sf(np.abs(z)),
        "p_boot": (np.abs(e_boot) >= np.abs(est)).mean(axis=0),
    }, index=names)
    subsets = subsets or default_subsets(p)
    joint = pd.DataFrame({k: _joint_wald(est, e_boot, idx) for k, idx in subsets.items()}).T
    info = {"B_used": int(len(boot)), "B_dropped_nonfinite": int((~ok).sum()), "debias": debias}
    return coef, joint, info


def wald_zero(est, boot, idx, center: str = "median"):
    """Joint Wald test of H0: est[idx] = 0 using the bootstrap covariance.

    ``est`` is (p,), ``boot`` (B, p).  Returns dict(W, df, p_chi2, p_boot).
    """
    est = np.asarray(est, float)
    boot = np.asarray(boot, float)
    boot = boot[np.isfinite(boot).all(axis=1)]
    c = np.median(boot, axis=0) if center == "median" else boot.mean(axis=0)
    return _joint_wald(est, boot - c, list(idx))


# ---------------------------------------------------------------------------
# Masked (ego-excluding) mirrors of prob_est / hat_IC
# ---------------------------------------------------------------------------

def _npl_rule():
    """NPL stopping rule of the core (paper's Algorithm 1): stop when
    max_i |P_i^(t) - P_i^(t-1)| <= NPL_TOL, at most NPL_MAX_ITER iterations."""
    ec = get_core()
    return float(getattr(ec, "NPL_TOL", 1e-5)), int(getattr(ec, "NPL_MAX_ITER", 100))


def _col_helpers():
    """The core's deterministic column-selection helpers (``_select_columns``,
    ``_column_kept``), used as-is so that the masked mirrors apply exactly the
    same rule; ``(None, None)`` for a core without them (no selection)."""
    ec = get_core()
    sel, kept = getattr(ec, "_select_columns", None), getattr(ec, "_column_kept", None)
    return (sel, kept) if (callable(sel) and callable(kept)) else (None, None)


def prob_est_masked(y_l, X_l, FF_l, ego) -> np.ndarray:
    """Mirror of ``empirical_core.prob_est`` where only ``ego`` rows enter the
    logit likelihood (and the column selection), while CCPs are predicted (and
    averaged over friends) for every student.  Same column selection, fallbacks
    and stopping rule as the revised core; with ``ego`` all True it reproduces
    the core (checked by ``masked_equivalence_check``)."""
    import statsmodels.discrete.discrete_model as smd

    tol, max_iter = _npl_rule()
    sel, kept = _col_helpers()
    ego = np.asarray(ego, dtype=bool)
    y_l = np.asarray(y_l)
    n = len(y_l)
    X_aug = np.column_stack((np.ones((n, 1)), X_l))
    m = X_aug.shape[1]
    inv_idx = np.array([0] + list(range(2, m)))
    base_mask = np.ones(m, dtype=bool)
    Q = None
    if sel is not None:
        inv_keep, Q = sel(X_aug[ego][:, inv_idx])
        base_mask[inv_idx] = inv_keep

    def fit_ccp():
        mask = base_mask.copy()
        if kept is not None:
            mask[1] = kept(X_aug[ego, 1], Q)
        Xd = X_aug if mask.all() else X_aug[:, mask]
        fit = smd.Logit(y_l[ego], Xd[ego]).fit(disp=0, maxiter=20)
        return fit.predict(Xd).reshape((n, 1))

    try:
        prob = fit_ccp()
    except Exception:
        try:
            Xd = X_aug[:, np.r_[[True, False], base_mask[2:]]]
            prob = smd.Logit(y_l[ego], Xd[ego]).fit(disp=0, maxiter=20).predict(Xd).reshape((n, 1))
        except Exception:
            prob = np.full((n, 1), float(np.mean(y_l[ego])))

    NF = np.sum(FF_l, axis=1)
    NF = np.where(NF == 0, 1, NF)
    invNF = (1 / NF).reshape((n, 1))

    iter_count = 0
    gap = np.inf
    while (gap > tol) and (iter_count < max_iter):
        iter_count += 1
        X_aug[:, 1] = (FF_l @ prob * invNF).reshape((n,))
        try:
            prob_new = fit_ccp()
        except Exception:
            break  # core: status "fit_failed", keep the last successful CCPs
        gap = float(np.max(np.abs(prob_new - prob)))
        prob = prob_new

    return FF_l @ prob * invNF


def _core_logit_settings():
    """Refit optimiser and separated-school rule of the loaded core.

    ``LOGIT_METHOD`` ("newton" in the revised core: exact MLE, BFGS fallback;
    "bfgs" in the pre-revision core) and whether ``hat_IC_full`` drops schools
    whose outcomes are all 0 or all 1 from the NPL refits.
    """
    import inspect
    ec = get_core()
    method = str(getattr(ec, "LOGIT_METHOD", "bfgs"))
    drop = False
    if hasattr(ec, "hat_IC_full"):
        try:
            drop = "drop_separated" in inspect.signature(ec.hat_IC_full).parameters
        except (TypeError, ValueError):
            drop = False
    return method, drop


def _logit_refit(y, X, method: str, logit_maxiter: int = 100):
    """One NPL refit, as in the core: Newton (BFGS if Newton raises or returns
    non-finite estimates) or a plain statsmodels ``method``."""
    import statsmodels.api as sm
    model = sm.Logit(y, X, hasconst=True, check_rank=False)
    if method == "newton":
        try:
            fit = model.fit(disp=0, maxiter=logit_maxiter, method="newton", skip_hessian=True)
            if not np.all(np.isfinite(fit.params)):
                raise FloatingPointError("non-finite Newton estimates")
        except Exception:
            fit = model.fit(disp=0, maxiter=logit_maxiter, method="bfgs", skip_hessian=True)
        return fit
    return model.fit(disp=0, maxiter=logit_maxiter, method=method, skip_hessian=True)


def _npl_masked(y, ego, X, FF_matrix, invNF, dummies, tol, max_iter, method):
    """Post-classification NPL loop of the core with an ego mask (see
    ``hat_IC_masked``).  Column selection (school dummies first, then the
    covariates; the peer column checked before every refit) is computed on the
    ego rows with the core's helpers; dropped coefficients are NaN."""
    import statsmodels.api as sm

    sel, kept = _col_helpers()
    n = len(y)
    p = X.shape[1]
    G_k = dummies.shape[1]
    Xe, De = X[ego], dummies[ego]
    if sel is not None:
        keep, Q = sel(np.column_stack([De, Xe[:, 1:]]))
        dum_keep, cov_keep = keep[:G_k], keep[G_k:]
        init_keep = sel(Xe)[0]
    else:
        Q, dum_keep = None, np.ones(G_k, dtype=bool)
        cov_keep, init_keep = np.ones(p - 1, dtype=bool), np.ones(p, dtype=bool)
    base_mask = np.concatenate([[True], cov_keep, dum_keep])

    Xi = X if init_keep.all() else X[:, init_keep]
    try:
        prob = sm.Logit(y[ego], Xi[ego]).fit(disp=0, maxiter=20).predict(Xi).reshape(-1, 1)
    except Exception:
        try:
            Xc = X[:, 1:][:, init_keep[1:]]
            prob = sm.Logit(y[ego], Xc[ego]).fit(disp=0, maxiter=20).predict(Xc).reshape(-1, 1)
        except Exception:
            prob = np.full((n, 1), float(np.mean(y[ego])))

    X_new = np.hstack([FF_matrix @ prob * invNF, X[:, 1:]])
    X_new = np.column_stack((X_new, dummies))
    d_val = np.inf
    iter_count = 0
    prob_fit = None
    mask = base_mask
    while (d_val > tol) and (iter_count < max_iter):
        iter_count += 1
        mask = base_mask.copy()
        if kept is not None:
            mask[0] = kept(X_new[ego, 0], Q)
        Xd = X_new if mask.all() else X_new[:, mask]
        prob_fit = _logit_refit(y[ego], Xd[ego], method)
        prob_new = prob_fit.predict(Xd).reshape((n, 1))
        d_val = float(np.max(np.abs(prob_new - prob)))
        prob = prob_new
        X_new = np.hstack([FF_matrix @ prob * invNF, X_new[:, 1:]])

    params_red = np.asarray(prob_fit.params, dtype=float)
    params = np.full(mask.shape[0], np.nan)
    params[mask] = params_red
    Xd = X_new if mask.all() else X_new[:, mask]
    sign_y = (2 * y - 1).reshape((n,))
    neg_loglik = float(-np.sum(np.log(1 / (1 + np.exp(-(sign_y[ego] * (Xd[ego] @ params_red)))))))
    return {"beta": params[:p].copy(), "prob_out": prob_fit.predict(Xd).reshape(n),
            "neg_loglik": neg_loglik, "hit_cap": bool(d_val > tol), "n_iter": iter_count}


def hat_IC_masked(y_list, X_list, FF_list, ego_list, group, K: int, rho: float):
    """Mirror of ``empirical_core.hat_IC`` with an ego mask.

    Students with ``ego_list[g][i] == False`` stay in the network: their
    equilibrium CCP is predicted from the current estimates (own covariates,
    school effect, own peer term) and enters their friends' peer terms in
    every NPL update, but their own outcome is excluded from the logit
    likelihood, from the column selection and from the IC (``obs`` counts
    egos only).

    Follows the loaded core (``_npl_rule``, ``_core_logit_settings``,
    ``_col_helpers``): the paper's stopping rule, Newton refits, deterministic
    column selection, and schools whose EGO outcomes are all 0 or all 1 left
    out of the refits with their students' CCPs set to 0 / 1 (the MLE limit).
    Returns ``(IC, post_beta_est, prob_list)``; ``prob_list[k]`` covers all
    students of cluster k (egos and non-egos) in school order.
    ``hat_IC_masked.last_n_cap`` = clusters whose NPL hit the cap in the last call.
    """
    from scipy.sparse import csr_matrix

    tol, max_iter = _npl_rule()
    method, drop_sep = _core_logit_settings()
    n_cap = 0
    p = X_list[0].shape[1]
    obs = int(sum(int(np.sum(e)) for e in ego_list))

    post_beta_est = np.zeros((K, p))
    likelihood = np.zeros(K)
    prob_list: List[np.ndarray] = []

    for k in range(K):
        this_group = np.where(group[:, k] == 1)[0]
        group_number = [len(y_list[g]) for g in this_group]
        n_this_group = int(np.sum(group_number))
        if n_this_group < 1:
            continue

        group_transformation = np.zeros((n_this_group, len(this_group)))
        idx = 0
        for g in range(len(this_group)):
            n_g = group_number[g]
            group_transformation[idx:(idx + n_g), g] = 1
            idx += n_g

        y = np.hstack([y_list[g] for g in this_group])
        X = np.vstack([X_list[g] for g in this_group])
        ego = np.hstack([np.asarray(ego_list[g], dtype=bool) for g in this_group])
        FF_matrix = FF_list[this_group[0]]
        for g in this_group[1:]:
            FF_matrix = block_diag((FF_matrix, FF_list[g]))
        NF = np.sum(FF_matrix, axis=1)
        NF = np.where(NF == 0, 1, NF)
        invNF = (1 / NF).reshape((n_this_group, 1))

        sizes = np.asarray(group_number, dtype=int)
        n_ego = np.array([int(np.sum(ego_list[g])) for g in this_group])
        if np.any(n_ego == 0):
            raise ValueError("hat_IC_masked: a school without egos (drop it beforehand)")
        ego_mean = np.array([float(np.mean(np.asarray(y_list[g])[np.asarray(ego_list[g], bool)]))
                             for g in this_group])
        separated = (ego_mean == 0) | (ego_mean == 1)
        if drop_sep and separated.any():
            if separated.all():
                raise ValueError("every school of the cluster has all-0 or all-1 ego outcomes")
            keep_school = ~separated
            keep = np.repeat(keep_school, sizes)
            fit = _npl_masked(np.asarray(y)[keep], ego[keep], X[keep],
                              csr_matrix(FF_matrix)[keep][:, keep], invNF[keep],
                              group_transformation[keep][:, keep_school], tol, max_iter, method)
            p_out = np.repeat((ego_mean > 0.5).astype(float), sizes)
            p_out[keep] = fit["prob_out"]
        else:
            fit = _npl_masked(np.asarray(y), ego, X, FF_matrix, invNF, group_transformation,
                              tol, max_iter, method)
            p_out = fit["prob_out"]
        n_cap += int(fit["hit_cap"])
        post_beta_est[k, :] = fit["beta"]
        likelihood[k] = fit["neg_loglik"]
        prob_list.append(p_out)

    log_likelihood = np.sum(likelihood) / obs
    IC = 2 * log_likelihood + rho * p * (K - 1)
    hat_IC_masked.last_n_cap = n_cap
    return IC, post_beta_est, prob_list


def _hat_IC(y_list, X_list, FF_list, group, K, rho, ego_list=None):
    if ego_list is None:
        return _first(get_core().hat_IC(y_list, X_list, FF_list, group, K, rho), 3)
    return hat_IC_masked(y_list, X_list, FF_list, ego_list, group, K, rho)


# ---------------------------------------------------------------------------
# First step on a (possibly modified) network
# ---------------------------------------------------------------------------

def first_step_peer_terms(y_list, cov_list, FF_list, seed: Optional[int] = 0,
                          ego_list=None) -> List[np.ndarray]:
    """Recompute the first-step peer term (friends' average of first-step CCPs).

    Follows ``load_empirical_lists``: the global seed is set once, then per
    school a U(0,1) placeholder column is inserted at position 0 of the
    covariates and ``empirical_core.prob_est`` is called (``prob_est_masked``
    when an ego mask is given).  ``cov_list[g]`` holds the covariates WITHOUT
    the peer term (any number of columns).

    The random stream is NOT identical to the loader's: the loader also draws
    for schools it later drops, and ``prob_est`` draws U(0,1) starting CCPs
    when the per-school logit raises (rank-deficient designs).  In schools
    where the first-step NPL converges the stream is irrelevant (same fixed
    point up to the NPL tolerance); in the failing schools the peer term is
    friends' averages of those U(0,1) draws.  The ``r0`` network variant
    measures what this re-drawing alone does to the classification.
    """
    ec = get_core()
    if seed is not None:
        np.random.seed(seed)
    peers = []
    for g, (y, C, F) in enumerate(zip(y_list, cov_list, FF_list)):
        T = len(y)
        X_l = np.insert(np.asarray(C, dtype=float), 0, np.random.uniform(0, 1, T), axis=1)
        if ego_list is None:
            pg = _first(ec.prob_est(y, X_l, F), 1)
        else:
            pg = prob_est_masked(y, X_l, F, ego_list[g])
        peers.append(np.asarray(pg, dtype=float).reshape(T))
    return peers


def peer_filter(peers) -> np.ndarray:
    """Schools kept by the core's sample rule: 0.001 < mean(peer term) < 0.999."""
    m = np.array([np.mean(p) for p in peers])
    return (m > 0.001) & (m < 0.999)


def first_step_diagnostics(y_list, X_list) -> pd.DataFrame:
    """Per-school checks of the first-step design [1, peer, covariates].

    Flags constant outcomes, rank-deficient designs (e.g. a covariate constant
    within the school) and whether a per-school ``Logit`` fit raises -- in
    ``prob_est`` a raising first fit falls back to U(0,1) starting CCPs.
    """
    import statsmodels.discrete.discrete_model as smd
    rows = []
    for g, (y, X) in enumerate(zip(y_list, X_list)):
        D = np.column_stack([np.ones(len(y)), X])
        rank = int(np.linalg.matrix_rank(D))
        try:
            fit = smd.Logit(y, D).fit(disp=0, maxiter=20)
            raised, maxcoef = False, float(np.max(np.abs(fit.params)))
        except Exception:
            raised, maxcoef = True, np.nan
        rows.append({"school": g, "n": len(y), "ybar": float(np.mean(y)),
                     "y_constant": bool(np.all(y == y[0])), "rank": rank,
                     "n_cols": D.shape[1], "full_rank": rank == D.shape[1],
                     "logit_raised": raised, "max_abs_coef": maxcoef})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# C-Lasso path (first step taken as given) + IC + post-classification
# ---------------------------------------------------------------------------

def classo_objective(b_K, a_K, c_K, y_fit, X_fit, lambda1):
    """C-Lasso objective at the last block's solution.

    ``PNL_est`` returns one coefficient matrix per block and the school
    effects of the last block only, so the objective is evaluated at
    ``(b_K[:, :, K-1], c_K)`` with the full product penalty:
    ``Q + lambda1/G * sum_g prod_k ||b_g - a_k||``.  Returns ``(objective, Q)``
    where ``Q`` is the mean negative log-likelihood.  NaN if shapes differ
    from the current core's conventions.
    """
    try:
        b = np.asarray(b_K, float)
        a = np.asarray(a_K, float)
        c = np.asarray(c_K, float).reshape(-1)
        G, K = len(y_fit), a.shape[0]
        sizes = np.array([len(y) for y in y_fit])
        sid = np.repeat(np.arange(G), sizes)
        X, y = np.vstack(X_fit), np.hstack(y_fit)
        bl = b[:, :, K - 1]
        xb = np.einsum("ij,ij->i", X, bl[sid]) + c[sid]
        Q = float(np.mean(np.logaddexp(0.0, -(2 * y - 1) * xb)))
        dist = np.stack([np.linalg.norm(bl - a[k], axis=1) for k in range(K)], axis=1)
        return Q + lambda1 / G * float(np.prod(dist, axis=1).sum()), Q
    except Exception:
        return np.nan, np.nan


def _initial(b_init, K, G, p):
    if b_init is None:
        return np.zeros((G, p, K))
    if callable(b_init):
        return np.asarray(b_init(K, G, p), dtype=float)
    return np.asarray(b_init[K], dtype=float)


def classo_path(y_list, X_list, FF_list, K_values=(1, 2, 3), lam_c: float = LAM_C,
                rho_c: float = RHO_C, R: int = R_ITER, tol: float = TOL,
                b_init=None, ego_list=None, verbose: bool = False, tag: str = "") -> dict:
    """Second step for K in ``K_values``: C-Lasso, classification, IC, post-estimates.

    Mirrors the notebook (``run_c_lasso``): zero starting values unless
    ``b_init`` (dict K -> (G,p,K) array, or callable(K, G, p)) is given;
    ``classify`` for K >= 2; ``hat_IC`` for the IC and post-classification
    estimates.  For K = 1 the partition is trivial, so ``PNL_est`` is not run
    (its output is not used by the IC).  With ``ego_list`` the C-Lasso uses
    the ego rows only and ``hat_IC_masked`` replaces ``hat_IC``; tuning uses
    the ego sample (T_max = largest number of egos in a school).

    Returns a dict with per-K ``IC``, ``loglik2`` (= IC - rho p (K-1)),
    ``groups`` (G,K bool), ``post_b`` (K,p), ``probs``, ``a``, ``objective``,
    ``sizes``, ``seconds`` and the scalars ``lambda1``, ``rho``, ``T_max``.
    """
    ec = get_core()
    G, p = len(y_list), X_list[0].shape[1]
    if ego_list is not None:
        ego_list = [np.asarray(e, dtype=bool) for e in ego_list]
        y_fit = [y[e] for y, e in zip(y_list, ego_list)]
        X_fit = [X[e] for X, e in zip(X_list, ego_list)]
    else:
        y_fit, X_fit = y_list, X_list
    sizes_fit = [len(y) for y in y_fit]
    if min(sizes_fit) < 1:
        raise ValueError("a school has no ego observations")
    log = getattr(ec, "NPL_LOG", None)
    n_log0 = len(log) if isinstance(log, list) else None
    lambda1, rho, n_ic = tuning(y_fit, lam_c, rho_c, p)
    n_rule, metric, kappa = _settings()
    gobs = None
    res = {"K_values": list(K_values), "lam_c": lam_c, "rho_c": rho_c, "lambda1": lambda1,
           "rho": rho, "T_max": int(max(sizes_fit)), "n_ic": n_ic, "n_rule": n_rule,
           "classo_metric": metric, "kappa": kappa, "G": G, "p": p, "n_obs": int(sum(sizes_fit)),
           "IC": {}, "loglik2": {}, "groups": {}, "post_b": {}, "probs": {}, "a": {},
           "objective": {}, "Q": {}, "sizes": {}, "seconds": {}}
    for K in K_values:
        t0 = time.time()
        if K == 1:
            grp = np.ones((G, 1))
            res["objective"][K] = res["Q"][K] = np.nan
        else:
            if gobs is None:
                gobs = group_obs_matrix(sizes_fit)
            if hasattr(ec, "classo_classify"):
                cl = ec.classo_classify(_initial(b_init, K, G, p), y_fit, X_fit, gobs, K,
                                        lambda1, R, tol, metric=metric)
                grp = np.asarray(cl["group"]).astype(bool)
                res["a"][K] = np.asarray(cl["a"], dtype=float)
                # objective in the C-Lasso's own coordinates (penalty in the metric)
                res["objective"][K], res["Q"][K] = classo_objective(
                    cl["b_metric"], cl["a_metric"], cl["c"], y_fit, cl["X_metric"], lambda1)
            else:  # pre-revision core (Euclidean only)
                if metric != "euclid":
                    raise ValueError("this empirical_core has no classo_classify (metric)")
                out = ec.PNL_est(_initial(b_init, K, G, p), y_fit, X_fit, gobs, K, lambda1, R,
                                 tol)
                b_K, a_K, c_K = out[0], out[1], out[2]
                grp = np.asarray(_first(ec.classify(b_K, a_K), 2)[1]).astype(bool)
                res["a"][K] = np.asarray(a_K, dtype=float)
                res["objective"][K], res["Q"][K] = classo_objective(b_K, a_K, c_K, y_fit, X_fit,
                                                                    lambda1)
        IC, post_b, prob = _hat_IC(y_list, X_list, FF_list, grp, K, rho, ego_list)
        res["IC"][K] = float(IC)
        res["loglik2"][K] = float(IC) - rho * p * (K - 1)
        res["groups"][K] = np.asarray(grp)
        res["post_b"][K] = np.asarray(post_b, dtype=float)
        res["probs"][K] = [np.asarray(q) for q in prob]
        res["sizes"][K] = np.asarray(grp).sum(axis=0).astype(int).tolist()
        res["seconds"][K] = time.time() - t0
        if verbose:
            print(f"  [{tag}] K={K} IC={IC:.6f} sizes={res['sizes'][K]} "
                  f"({res['seconds'][K]:.0f}s)", flush=True)
    Ks = list(K_values)
    res["K_selected"] = int(Ks[int(np.argmin([res["IC"][K] for K in Ks]))])
    res["npl"] = _npl_log_summary(ec, n_log0)
    return res


def _npl_log_summary(ec, n_log0):
    """Diagnostic only: convergence summary of the core's NPL loops run since
    ``n_log0`` (``empirical_core.NPL_LOG``, if the core keeps one)."""
    try:
        if n_log0 is None:
            return None
        recs = ec.NPL_LOG[n_log0:]
        s = {"n_loops": len(recs), "n_hit_cap": int(sum(bool(r.get("hit_cap")) for r in recs))}
        if recs:
            s["iter_max"] = int(max(r.get("n_iter", 0) for r in recs))
        return s
    except Exception:
        return None


def ic_for_rho(path: dict, rho_c: float, K_values=None) -> Dict[int, float]:
    """IC of a fitted path under another IC constant (rho = c log log T / T)."""
    rho = rho_from_c(rho_c, path.get("n_ic", path["T_max"]), path["p"])
    K_values = K_values or sorted(path["loglik2"])
    return {K: path["loglik2"][K] + rho * path["p"] * (K - 1) for K in K_values}


def ic_path_table(path: dict) -> pd.DataFrame:
    """(a) IC vector for every K of a path, with its components."""
    rows = []
    for K in path["K_values"]:
        rows.append({"K": K, "IC": path["IC"][K], "2 x mean neg. loglik": path["loglik2"][K],
                     "penalty": path["rho"] * path["p"] * (K - 1),
                     "selected": K == path["K_selected"],
                     "cluster sizes": "/".join(str(s) for s in path["sizes"][K]),
                     "nonempty clusters": int(np.sum(np.array(path["sizes"][K]) > 0)),
                     "C-Lasso objective": path["objective"][K]})
    return pd.DataFrame(rows).set_index("K")


# ---------------------------------------------------------------------------
# 3b. Tuning sensitivity
# ---------------------------------------------------------------------------

def tuning_sensitivity(y_list, X_list, FF_list, base_path: dict,
                       lam_grid=(0.05, 0.1, 0.2), rho_grid=(0.125, 0.25, 0.5),
                       K_values=(1, 2, 3), R=R_ITER, tol=TOL, verbose=False, base_labels=None):
    """Selected K, cluster sizes and ARI(K=2 vs baseline) over a tuning grid.

    The C-Lasso is re-run for each lam constant (K >= 2; K = 1 does not depend
    on lam and is taken from ``base_path``; the baseline lam re-uses
    ``base_path``).  The IC constant only shifts the penalty, so the IC for
    each rho constant is recomputed from the fitted log-likelihoods.  Returns
    ``(table, paths)``.  ARIs are against ``base_labels`` (reference K = 2 partition;
    default: the K = 2 partition of ``base_path``).
    """
    base_lab = (labels_from_group(base_path["groups"][2]) if base_labels is None
                else np.asarray(base_labels, dtype=int))
    paths = {}
    for lam in lam_grid:
        if np.isclose(lam, base_path["lam_c"]) and all(K in base_path["groups"] for K in K_values):
            paths[lam] = base_path
            continue
        Ks = [K for K in K_values if K != 1]
        pth = classo_path(y_list, X_list, FF_list, Ks, lam_c=lam, rho_c=base_path["rho_c"],
                          R=R, tol=tol, verbose=verbose, tag=f"lam={lam}")
        if 1 in K_values:
            for key in ("IC", "loglik2", "groups", "post_b", "probs", "objective", "Q",
                        "sizes", "seconds"):
                pth[key][1] = base_path[key][1]
            pth["K_values"] = list(K_values)
            pth["K_selected"] = int(min(K_values, key=lambda K: pth["IC"][K]))
        paths[lam] = pth
    rows = []
    for lam in lam_grid:
        pth = paths[lam]
        lab2 = labels_from_group(pth["groups"][2])
        for rc in rho_grid:
            ic = ic_for_rho(pth, rc, list(K_values))
            ksel = int(min(ic, key=ic.get))
            lab_sel = labels_from_group(pth["groups"][ksel])
            row = {"lam_c": lam, "rho_c": rc, "lambda1": pth["lambda1"],
                   "rho": rho_from_c(rc, pth.get("n_ic", pth["T_max"]), pth["p"])}
            row.update({f"IC_K{K}": ic[K] for K in K_values})
            row.update({"K_selected": ksel,
                        "sizes_selected": "/".join(map(str, pth["sizes"][ksel])),
                        "sizes_K2": "/".join(map(str, pth["sizes"][2])),
                        "ARI_K2_vs_base": adjusted_rand_index(lab2, base_lab),
                        "agree_K2_vs_base": label_agreement(lab2, base_lab),
                        "ARI_selected_vs_base_K2": adjusted_rand_index(lab_sel, base_lab)})
            rows.append(row)
    return pd.DataFrame(rows), paths


# ---------------------------------------------------------------------------
# 3c. Random starting values
# ---------------------------------------------------------------------------

def random_start_replicate(i: int, y_list, X_list, FF_list, base_path: dict,
                           K_values=(2, 3), sd: float = 0.1, seed_base: int = 1000,
                           R=R_ITER, tol=TOL, verbose=False) -> dict:
    """C-Lasso from b_initial = sd * N(0,1) (seed ``seed_base + i``) vs the zero start.

    Reports, per K, the IC, the C-Lasso objective, cluster sizes, and the ARI
    / agreement of the partition with the zero-start partition of the same K
    (``base_path``).  ``K_selected`` combines K = 1 from ``base_path`` (start
    independent) with the K >= 2 runs from this start.
    """
    seed = seed_base + i
    rs = np.random.RandomState(seed)
    G, p = len(y_list), X_list[0].shape[1]
    b0 = {K: sd * rs.standard_normal((G, p, K)) for K in K_values}
    pth = classo_path(y_list, X_list, FF_list, K_values, lam_c=base_path["lam_c"],
                      rho_c=base_path["rho_c"], R=R, tol=tol, b_init=b0, verbose=verbose,
                      tag=f"start {i}")
    out = {"start": i, "seed": seed, "sd": sd}
    for K in K_values:
        lab = labels_from_group(pth["groups"][K])
        base = labels_from_group(base_path["groups"][K])
        _, mapping = align_labels(lab, base, K)
        out.update({
            f"IC_K{K}": pth["IC"][K], f"IC_K{K}_zero": base_path["IC"][K],
            f"obj_K{K}": pth["objective"][K], f"obj_K{K}_zero": base_path["objective"][K],
            f"sizes_K{K}": "/".join(map(str, np.array(pth["sizes"][K])[np.argsort(mapping)])),
            f"ARI_K{K}_vs_zero": adjusted_rand_index(lab, base),
            f"agree_K{K}_vs_zero": label_agreement(lab, base),
            f"post_b_K{K}_aligned": permute_clusters(pth["post_b"][K], mapping,
                                                     pth["sizes"][K]).tolist(),
        })
    ic = {K: pth["IC"][K] for K in K_values}
    if 1 in base_path["IC"]:
        ic[1] = base_path["IC"][1]
    out["K_selected"] = int(min(ic, key=ic.get))
    out["seconds"] = float(sum(pth["seconds"].values()))
    return out


def summarize_random_starts(reps: List[dict], K_values=(2, 3)) -> dict:
    s = {"n_starts": len(reps)}
    if not reps:
        return s
    for K in K_values:
        if f"ARI_K{K}_vs_zero" not in reps[0]:
            continue
        ari = np.array([r[f"ARI_K{K}_vs_zero"] for r in reps])
        dic = np.array([r[f"IC_K{K}"] - r[f"IC_K{K}_zero"] for r in reps])
        dob = np.array([r[f"obj_K{K}"] - r[f"obj_K{K}_zero"] for r in reps])
        s[f"K{K}"] = {"ARI_mean": ari.mean(), "ARI_min": ari.min(),
                      "share_identical": float(np.mean(ari >= 1 - 1e-12)),
                      "IC_minus_zero_min": dic.min(), "IC_minus_zero_max": dic.max(),
                      "share_lower_IC_than_zero": float(np.mean(dic < -1e-9)),
                      "obj_minus_zero_min": float(np.nanmin(dob)) if np.isfinite(dob).any() else np.nan,
                      "obj_minus_zero_max": float(np.nanmax(dob)) if np.isfinite(dob).any() else np.nan}
    ks = [r["K_selected"] for r in reps]
    s["K_selected_counts"] = {int(k): int(ks.count(k)) for k in sorted(set(ks))}
    return s


# ---------------------------------------------------------------------------
# 3d. Subsample stability
# ---------------------------------------------------------------------------

def subsample_replicate(rep: int, y_list, X_list, FF_list, base_labels, frac: float = 0.1,
                        seed_base: int = 5000, K_values=(1, 2, 3), lam_c=LAM_C, rho_c=RHO_C,
                        R=R_ITER, tol=TOL, verbose=False) -> dict:
    """Drop a random ``frac`` of schools (seed ``seed_base + rep``) and re-run.

    The first step is per school, so the kept schools' inputs are unchanged;
    tuning (T_max, var y) is recomputed on the subsample.  The K = 2 partition
    is compared with the baseline partition restricted to the kept schools.
    """
    seed = seed_base + rep
    rs = np.random.RandomState(seed)
    G = len(y_list)
    n_drop = int(round(frac * G))
    drop = np.sort(rs.choice(G, size=n_drop, replace=False))
    keep = np.setdiff1d(np.arange(G), drop)
    pth = classo_path([y_list[g] for g in keep], [X_list[g] for g in keep],
                      [FF_list[g] for g in keep], K_values, lam_c=lam_c, rho_c=rho_c,
                      R=R, tol=tol, verbose=verbose, tag=f"sub {rep}")
    base = np.asarray(base_labels, dtype=int)[keep]
    out = {"rep": rep, "seed": seed, "dropped": drop.tolist(), "n_schools": int(len(keep)),
           "IC": [pth["IC"][K] for K in K_values], "K_values": list(K_values),
           "K_selected": pth["K_selected"], "seconds": float(sum(pth["seconds"].values()))}
    if 2 in K_values:
        lab2 = labels_from_group(pth["groups"][2])
        _, mapping = align_labels(lab2, base, 2)
        out.update({
            "ARI_K2": adjusted_rand_index(lab2, base),
            "agree_K2": label_agreement(lab2, base),
            "sizes_K2_aligned": np.array(pth["sizes"][2])[np.argsort(mapping)].tolist(),
            "post_b_K2_aligned": permute_clusters(pth["post_b"][2], mapping,
                                                  pth["sizes"][2]).tolist(),
        })
    return out


def summarize_subsamples(reps: List[dict]) -> dict:
    s = {"n_reps": len(reps)}
    if not reps:
        return s
    ari = np.array([r["ARI_K2"] for r in reps])
    agr = np.array([r["agree_K2"] for r in reps])
    ks = [r["K_selected"] for r in reps]
    pb = np.array([r["post_b_K2_aligned"] for r in reps])  # (n, 2, p)
    s.update({
        "ARI_mean": ari.mean(), "ARI_median": float(np.median(ari)), "ARI_min": ari.min(),
        "ARI_q10": float(np.percentile(ari, 10)), "ARI_q90": float(np.percentile(ari, 90)),
        "share_ARI_eq_1": float(np.mean(ari >= 1 - 1e-12)),
        "share_ARI_ge_0.8": float(np.mean(ari >= 0.8)),
        "agree_mean": agr.mean(), "agree_min": agr.min(),
        "share_K2_selected": float(np.mean(np.array(ks) == 2)),
        "K_selected_counts": {int(k): int(ks.count(k)) for k in sorted(set(ks))},
        "peer_c1_mean": float(np.nanmean(pb[:, 0, 0])), "peer_c1_sd": float(np.nanstd(pb[:, 0, 0])),
        "peer_c2_mean": float(np.nanmean(pb[:, 1, 0])), "peer_c2_sd": float(np.nanstd(pb[:, 1, 0])),
        "peer_c1_q05_q95": np.nanpercentile(pb[:, 0, 0], [5, 95]).tolist(),
        "peer_c2_q05_q95": np.nanpercentile(pb[:, 1, 0], [5, 95]).tolist(),
    })
    return s


# ---------------------------------------------------------------------------
# 3e. Per-school estimates + K-means
# ---------------------------------------------------------------------------

def per_school_estimates(y_list, X_list, FF_list, extreme: float = 10.0):
    """Per-school NPL estimates: ``hat_IC`` on each school alone (K = 1).

    Returns ``(est (G,p), info DataFrame)``.  ``info`` flags rank-deficient
    designs [X, 1] (estimates not identified; set to NaN), failures, and
    estimates with max |coef| > ``extreme`` (quasi-separation).
    """
    G, p = len(y_list), X_list[0].shape[1]
    est = np.full((G, p), np.nan)
    rows = []
    for g in range(G):
        y, X, F = y_list[g], X_list[g], FF_list[g]
        rank = int(np.linalg.matrix_rank(np.column_stack([X, np.ones(len(y))])))
        ok, b = rank == p + 1, np.full(p, np.nan)
        if ok:
            try:
                b = np.asarray(_hat_IC([y], [X], [F], np.ones((1, 1)), 1, 0.0)[1][0], float)
            except Exception:
                ok = False
        est[g] = b if ok else np.nan
        rows.append({"school": g, "n": len(y), "rank_ok": rank == p + 1, "fit_ok": ok,
                     "max_abs_coef": float(np.nanmax(np.abs(b))) if ok else np.nan,
                     "extreme": bool(ok and np.nanmax(np.abs(b)) > extreme)})
    return est, pd.DataFrame(rows)


def _kmeanspp(X, k, rs):
    n = X.shape[0]
    centers = [X[rs.randint(n)]]
    for _ in range(1, k):
        d2 = np.min(((X[:, None, :] - np.array(centers)[None]) ** 2).sum(2), axis=1)
        tot = d2.sum()
        idx = rs.randint(n) if tot <= 0 else rs.choice(n, p=d2 / tot)
        centers.append(X[idx])
    return np.array(centers, dtype=float)


def kmeans(X, k: int = 2, n_init: int = 100, max_iter: int = 300, seed: int = 0):
    """Lloyd's K-means with k-means++ seeding and ``n_init`` restarts.

    Returns ``(labels, centers, inertia)`` of the restart with the lowest
    within-cluster sum of squares.  Uses a local RandomState(seed).
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    rs = np.random.RandomState(seed)
    best = (np.inf, None, None)
    for _ in range(n_init):
        C = _kmeanspp(X, k, rs)
        lab = None
        for _ in range(max_iter):
            d2 = ((X[:, None, :] - C[None]) ** 2).sum(2)
            new = d2.argmin(1)
            if lab is not None and np.array_equal(new, lab):
                break
            lab = new
            for j in range(k):
                m = lab == j
                C[j] = X[m].mean(0) if m.any() else X[d2.min(1).argmax()]
        d2 = ((X[:, None, :] - C[None]) ** 2).sum(2)
        lab = d2.argmin(1)
        inertia = float(d2[np.arange(len(X)), lab].sum())
        if inertia < best[0] - 1e-12:
            best = (inertia, lab.copy(), C.copy())
    return best[1], best[2], best[0]


def _scale(F, how: str):
    F = np.asarray(F, float)
    if how == "z":
        sd = F.std(0, ddof=1)
        return (F - F.mean(0)) / np.where(sd > 0, sd, 1)
    if how == "robust":  # median / MAD, winsorised at +-3
        med = np.median(F, 0)
        mad = 1.4826 * np.median(np.abs(F - med), 0)
        return np.clip((F - med) / np.where(mad > 0, mad, 1), -3, 3)
    raise ValueError(how)


def kmeans_vs_classo(est, sizes, classo_labels, min_sizes=(10, 30, 50),
                     feature_sets=None, scalings=("z", "robust"), k: int = 2,
                     n_init: int = 200, seed: int = 7, extra_samples=None) -> pd.DataFrame:
    """K-means (k clusters) on standardised per-school estimates vs C-Lasso.

    Samples: schools with a per-school estimate (full-rank design) and at
    least ``min_size`` students, for each ``min_size``; plus ``extra_samples``
    (dict name -> boolean school mask, intersected with "estimate exists").
    ``z``: z-scores; ``robust``: (x - median) / (1.4826 MAD) clipped at +-3.
    ARI and agreement are computed against the C-Lasso labels on the same
    schools.
    """
    est = np.asarray(est, float)
    sizes = np.asarray(sizes)
    classo_labels = np.asarray(classo_labels, int)
    p = est.shape[1]
    feature_sets = feature_sets or {f"all {p} coefficients": list(range(p)),
                                    "peer effect only": [0]}
    finite = np.isfinite(est).all(axis=1)
    samples = {f"n>={m}": finite & (sizes >= m) for m in min_sizes}
    for name, mask in (extra_samples or {}).items():
        samples[name] = finite & np.asarray(mask, bool)
    rows = []
    for sname, ok in samples.items():
        for fname, idx in feature_sets.items():
            for sc in scalings:
                if ok.sum() < k + 1:
                    continue
                F = _scale(est[ok][:, idx], sc)
                lab, _, inertia = kmeans(F, k=k, n_init=n_init, seed=seed)
                cl = classo_labels[ok]
                rows.append({"sample": sname, "features": fname, "scaling": sc,
                             "n_schools": int(ok.sum()),
                             "kmeans_sizes": "/".join(map(str, np.bincount(lab, minlength=k))),
                             "classo_sizes": "/".join(map(str, np.bincount(cl, minlength=k))),
                             "ARI": adjusted_rand_index(lab, cl),
                             "agreement": label_agreement(lab, cl), "inertia": inertia})
    return pd.DataFrame(rows)


def per_school_by_cluster(est, classo_labels, mask, names=None) -> pd.DataFrame:
    """Median per-school estimate by C-Lasso cluster and a Wilcoxon rank-sum
    (Mann-Whitney) p-value per coefficient, over schools in ``mask``.
    Descriptive only: the clusters were estimated from the same data."""
    est = np.asarray(est, float)
    lab = np.asarray(classo_labels, int)
    ok = np.asarray(mask, bool) & np.isfinite(est).all(axis=1)
    p = est.shape[1]
    names = names or (VARIABLE_NAMES if p == len(VARIABLE_NAMES) else [f"b{j}" for j in range(p)])
    rows = []
    for j in range(p):
        a, b = est[ok & (lab == 0), j], est[ok & (lab == 1), j]
        rows.append({"median C1": np.median(a), "median C2": np.median(b),
                     "IQR C1": np.subtract(*np.percentile(a, [75, 25])),
                     "IQR C2": np.subtract(*np.percentile(b, [75, 25])),
                     "p (rank-sum)": stats.mannwhitneyu(a, b, alternative="two-sided").pvalue,
                     "n C1": int(len(a)), "n C2": int(len(b))})
    return pd.DataFrame(rows, index=names)


# ---------------------------------------------------------------------------
# Bootstrap helpers (optional for the variants)
# ---------------------------------------------------------------------------

def masked_parametric_bootstrap(probs, y_list, X_list, FF_list, ego_list, group, K, rho,
                                B: int = 100, seed: int = 2024) -> np.ndarray:
    """Parametric bootstrap for ``hat_IC_masked`` (partition held fixed).

    Outcomes of all students are redrawn from the cluster CCPs ``probs`` (as
    returned by ``hat_IC_masked``, school order within cluster); only egos'
    outcomes enter the re-estimation.  Returns (B, K, p).
    """
    rs = np.random.RandomState(seed)
    G = len(y_list)
    members = [np.where(np.asarray(group)[:, k] == 1)[0] for k in range(K)]
    draws = []
    for _ in range(B):
        y_new = [None] * G
        for k in range(K):
            yk = rs.binomial(1, probs[k])
            i0 = 0
            for g in members[k]:
                n = len(y_list[g])
                y_new[g] = yk[i0:i0 + n]
                i0 += n
        try:
            draws.append(hat_IC_masked(y_new, X_list, FF_list, ego_list, group, K, rho)[1])
        except Exception:  # failed replication -> NaN row, as in the core
            draws.append(np.full((K, X_list[0].shape[1]), np.nan))
    return np.array(draws)


def bootstrap_path(path: dict, y_list, X_list, FF_list, B: int, seed: int = 2024,
                   ego_list=None) -> dict:
    """Bootstrap draws for the K = 1 and K = 2 post-classification estimates."""
    ec = get_core()
    out = {}
    if 1 in path["groups"]:
        if ego_list is None:
            boot1 = _first(ec.parametric_bootstrap(path["post_b"][1], path["probs"][1], y_list,
                                                   X_list, FF_list, rho=path["rho"], B=B,
                                                   seed=seed), 1)
        else:
            boot1 = masked_parametric_bootstrap(path["probs"][1], y_list, X_list, FF_list,
                                                ego_list, path["groups"][1], 1, path["rho"],
                                                B, seed)
        out[1] = np.asarray(boot1, float).reshape(B, 1, -1)
    if 2 in path["groups"] and min(path["sizes"][2]) > 0:
        if ego_list is None:
            boot2 = _first(ec.heterogeneous_parametric_bootstrap(
                path["post_b"][2], path["probs"][2], y_list, X_list, FF_list,
                path["groups"][2], path["rho"], B=B, seed=seed), 1)
        else:
            boot2 = masked_parametric_bootstrap(path["probs"][2], y_list, X_list, FF_list,
                                                ego_list, path["groups"][2], 2, path["rho"],
                                                B, seed)
        out[2] = np.asarray(boot2, float)
    return out


# ---------------------------------------------------------------------------
# 4. Network robustness variants
# ---------------------------------------------------------------------------

def _covariates(X_list):
    return [np.asarray(X, float)[:, 1:] for X in X_list]


def _with_peer(peers, cov_list):
    return [np.column_stack([pe, C]) for pe, C in zip(peers, cov_list)]


def variant_isolated_egos(y_list, X_list, FF_list, first_step: str = "unchanged",
                          seed: int = 0) -> dict:
    """(a) Students with out-degree 0 dropped as egos, kept as alters.

    ``first_step='unchanged'``: first-step CCPs as in the baseline (network
    unchanged, all students in the first-step logit).  ``'masked'``: they are
    also excluded from the first-step likelihood (``prob_est_masked``).  In
    both cases they remain in ``FF``; their CCPs enter friends' peer terms in
    the C-Lasso inputs and in every NPL update of ``hat_IC_masked``, while
    their outcomes are excluded from the C-Lasso and post-classification
    likelihoods and from the IC.
    """
    ego = [np.asarray(F).sum(1) > 0 for F in FF_list]
    if first_step == "masked":
        peers = first_step_peer_terms(y_list, _covariates(X_list), FF_list, seed, ego_list=ego)
        Xn = _with_peer(peers, _covariates(X_list))
    elif first_step == "unchanged":
        Xn = [np.asarray(X, float) for X in X_list]
    else:
        raise ValueError(first_step)
    keep = [g for g in range(len(y_list)) if ego[g].sum() > 0]
    if first_step == "masked":
        keep = [g for g in keep if peer_filter([Xn[g][:, 0]])[0]]
    return {
        "name": "a1_isolated_not_egos" if first_step == "unchanged" else "a2_isolated_not_egos_fs",
        "description": ("No-friend students excluded as egos (2nd step), kept as alters"
                        if first_step == "unchanged" else
                        "No-friend students excluded as egos (1st and 2nd step), kept as alters"),
        "y_list": [y_list[g] for g in keep], "X_list": [Xn[g] for g in keep],
        "FF_list": [FF_list[g] for g in keep], "ego_list": [ego[g] for g in keep],
        "school_index": np.array(keep),
    }


def variant_drop_isolated(y_list, X_list, FF_list, seed: int = 0,
                          min_group_size: int = 10) -> dict:
    """(a, fallback) Students with out-degree 0 dropped entirely (egos and alters).

    The network is restricted to the remaining students, the first step is
    recomputed, and the core's sample rules (>= ``min_group_size`` students,
    0.001 < mean peer term < 0.999) are re-applied.  Unlike the ego-mask
    variant, dropped students' CCPs no longer enter anyone's peer term.
    """
    ys, Cs, Fs, idx0 = [], [], [], []
    cov = _covariates(X_list)
    for g, (y, C, F) in enumerate(zip(y_list, cov, FF_list)):
        k = np.asarray(F).sum(1) > 0
        if k.sum() < min_group_size:
            continue
        ys.append(y[k]); Cs.append(C[k]); Fs.append(np.asarray(F)[np.ix_(k, k)]); idx0.append(g)
    peers = first_step_peer_terms(ys, Cs, Fs, seed)
    ok = peer_filter(peers)
    sel = np.where(ok)[0]
    return {"name": "a3_isolated_dropped", "description":
            "No-friend students dropped entirely (egos and alters); first step recomputed",
            "y_list": [ys[i] for i in sel], "X_list": [_with_peer([peers[i]], [Cs[i]])[0] for i in sel],
            "FF_list": [Fs[i] for i in sel], "ego_list": None,
            "school_index": np.array(idx0)[sel]}


def variant_drop_sparse_schools(y_list, X_list, FF_list, threshold: float = 0.5) -> dict:
    """(b) Drop schools with mean out-degree < ``threshold``.  The first step is
    per school, so the kept schools' inputs are unchanged."""
    md = np.array([np.asarray(F).sum() / len(y) for F, y in zip(FF_list, y_list)])
    keep = np.where(md >= threshold)[0]
    return {"name": "b_sparse_schools_dropped",
            "description": f"Schools with mean out-degree < {threshold} dropped",
            "y_list": [y_list[g] for g in keep], "X_list": [X_list[g] for g in keep],
            "FF_list": [FF_list[g] for g in keep], "ego_list": None, "school_index": keep}


def variant_reciprocated(y_list, X_list, FF_list, seed: int = 0) -> dict:
    """(c) Only reciprocated ties (F_ij = F_ji = 1); first step recomputed with
    ``prob_est`` on the new network; the core's peer-mean sample rule re-applied."""
    Fr = [np.asarray(F) * np.asarray(F).T for F in FF_list]
    cov = _covariates(X_list)
    peers = first_step_peer_terms(y_list, cov, Fr, seed)
    keep = np.where(peer_filter(peers))[0]
    return {"name": "c_reciprocated_ties", "description": "Only reciprocated ties; first step recomputed",
            "y_list": [y_list[g] for g in keep],
            "X_list": [np.column_stack([peers[g], cov[g]]) for g in keep],
            "FF_list": [Fr[g] for g in keep], "ego_list": None, "school_index": keep}


def variant_recomputed_first_step(y_list, X_list, FF_list, seed: int = 0) -> dict:
    """(r0) Reference: ORIGINAL network, first step recomputed by
    ``first_step_peer_terms`` (this module's seed stream: one U(0,1) draw per
    retained school).  ``load_empirical_lists`` also draws for schools it later
    drops and ``prob_est`` falls back to U(0,1) CCPs where the per-school logit
    raises, so in those schools the peer term is re-drawn noise.  Variants with
    a recomputed first step (a2, a3, c) should be read against this reference."""
    cov = _covariates(X_list)
    peers = first_step_peer_terms(y_list, cov, FF_list, seed)
    keep = np.where(peer_filter(peers))[0]
    return {"name": "r0_first_step_recomputed",
            "description": "Original network, first step recomputed (module seed stream)",
            "y_list": [y_list[g] for g in keep],
            "X_list": [np.column_stack([peers[g], cov[g]]) for g in keep],
            "FF_list": [FF_list[g] for g in keep], "ego_list": None, "school_index": keep}


def variant_first_step_seed(csv_path, seed: int, ref_y_list) -> dict:
    """(s<seed>) ``load_empirical_lists(csv, seed=seed)``: same data and code,
    other U(0,1) placeholders / fallback draws in the first step."""
    y, X, F = load_data(csv_path, seed=seed)
    if len(y) != len(ref_y_list) or any(len(a) != len(b) for a, b in zip(y, ref_y_list)):
        raise ValueError(f"seed {seed}: retained schools differ from the baseline")
    return {"name": f"s{seed}_first_step_seed", "description":
            f"load_empirical_lists(seed={seed}) instead of seed=0",
            "y_list": y, "X_list": X, "FF_list": F, "ego_list": None,
            "school_index": np.arange(len(y))}


# Groups left out by variant "q" (first-step logit quasi-separated).  Identifiers of
# restricted-use data are not printed here; set them in the environment variable
# ADDHEALTH_QUASI_SEPARATED_SCIDS (integers separated by commas).  Not used for the
# savings application.
QUASI_SEPARATED_SCIDS = tuple(
    int(_s) for _s in __import__("os").environ.get("ADDHEALTH_QUASI_SEPARATED_SCIDS", "")
    .replace(",", " ").split())


def variant_drop_schools(y_list, X_list, FF_list, csv_path, scids=QUASI_SEPARATED_SCIDS) -> dict:
    """(q) Drop the schools ``scids``; the first step is per school, so the
    other schools' inputs are unchanged.  School ids come from the loader."""
    if csv_path is None:
        raise ValueError("variant q needs csv_path (school ids)")
    ids = list(get_core().load_empirical_data(csv_path, seed=0)["school_ids"])
    if len(ids) != len(y_list):
        raise ValueError("school ids do not match the loaded data")
    missing = [s for s in scids if s not in ids]
    if missing:
        raise ValueError(f"schools {missing} are not in the analysis sample")
    keep = np.array([g for g, s in enumerate(ids) if s not in set(scids)])
    return {"name": "q_quasi_separated_dropped",
            "description": f"Schools with quasi-separated first-step logits dropped (scid {list(scids)})",
            "y_list": [y_list[g] for g in keep], "X_list": [X_list[g] for g in keep],
            "FF_list": [FF_list[g] for g in keep], "ego_list": None, "school_index": keep}


def variant_has_friends_dummy(y_list, X_list, FF_list, seed: int = 0) -> dict:
    """(d) Original network and sample, with the dummy 1{N_i > 0} (the student
    names at least one friend in the sample) added as a covariate (last
    column), so that the peer effect is not identified from the contrast
    between students with and without friends (peer average 0).  The first
    step is recomputed with the dummy among its regressors (it is dropped as
    constant in schools where every student has a friend); the core's
    peer-mean sample rule is re-applied."""
    cov = _covariates(X_list)
    dummy = [(np.asarray(F).sum(1) > 0).astype(float).reshape(-1, 1) for F in FF_list]
    cov2 = [np.column_stack([C, d]) for C, d in zip(cov, dummy)]
    peers = first_step_peer_terms(y_list, cov2, FF_list, seed)
    keep = np.where(peer_filter(peers))[0]
    return {"name": "d_has_friends_dummy",
            "description": "Dummy for having at least one friend in the sample added as a covariate",
            "y_list": [y_list[g] for g in keep],
            "X_list": [np.column_stack([peers[g], cov2[g]]) for g in keep],
            "FF_list": [FF_list[g] for g in keep], "ego_list": None, "school_index": keep}


def make_variant(name: str, y_list, X_list, FF_list, seed: int = 0, csv_path=None) -> dict:
    """Variants: a1, a2, a3 (isolated students), b (sparse schools), c
    (reciprocated ties), q (quasi-separated schools dropped; needs
    ``csv_path``), r0 (recomputed first step, original network) and
    s<k> (first-step seed k; needs ``csv_path``)."""
    if name == "q":
        return variant_drop_schools(y_list, X_list, FF_list, csv_path)
    builders: Dict[str, Callable[[], dict]] = {
        "a1": lambda: variant_isolated_egos(y_list, X_list, FF_list, "unchanged", seed),
        "a2": lambda: variant_isolated_egos(y_list, X_list, FF_list, "masked", seed),
        "a3": lambda: variant_drop_isolated(y_list, X_list, FF_list, seed),
        "b": lambda: variant_drop_sparse_schools(y_list, X_list, FF_list),
        "c": lambda: variant_reciprocated(y_list, X_list, FF_list, seed),
        "d": lambda: variant_has_friends_dummy(y_list, X_list, FF_list, seed),
        "r0": lambda: variant_recomputed_first_step(y_list, X_list, FF_list, seed),
    }
    if name.startswith("s") and name[1:].isdigit():
        if csv_path is None:
            raise ValueError("first-step seed variants need csv_path")
        return variant_first_step_seed(csv_path, int(name[1:]), y_list)
    return builders[name]()


def summarize_variant(spec: dict, path: dict, base_labels, base_path: Optional[dict] = None,
                      boot: Optional[dict] = None, names=None) -> dict:
    """Selected K, sizes, ARI vs baseline and cluster estimates aligned to the
    baseline clusters (raw post-classification estimates)."""
    idx = np.asarray(spec["school_index"], int)
    base = np.asarray(base_labels, int)[idx]
    lab2 = labels_from_group(path["groups"][2])
    _, mapping = align_labels(lab2, base, 2)
    n_students = int(sum(len(y) for y in spec["y_list"]))
    n_egos = (int(sum(int(np.sum(e)) for e in spec["ego_list"]))
              if spec.get("ego_list") is not None else n_students)
    out = {
        "name": spec["name"], "description": spec["description"],
        "n_schools": int(len(idx)), "n_students": n_students, "n_egos": n_egos,
        "IC": {int(K): path["IC"][K] for K in path["K_values"]},
        "K_selected": path["K_selected"],
        "sizes_selected": path["sizes"][path["K_selected"]],
        "sizes_K2_aligned": np.array(path["sizes"][2])[np.argsort(mapping)].tolist(),
        "ARI_K2_vs_base": adjusted_rand_index(lab2, base),
        "agree_K2_vs_base": label_agreement(lab2, base),
        "post_b_K1": path["post_b"][1][0].tolist() if 1 in path["post_b"] else None,
        "post_b_K2_aligned": permute_clusters(path["post_b"][2], mapping, path["sizes"][2]).tolist(),
        "lambda1": path["lambda1"], "rho": path["rho"], "T_max": path["T_max"],
        "school_index": idx.tolist(),
        "labels_K2_aligned": mapping[lab2].tolist(),
        "npl": path.get("npl"),
    }
    if base_path is not None:
        out["base_IC"] = {int(K): base_path["IC"][K] for K in base_path["K_values"]}
    if boot:
        if 1 in boot:
            out["se_K1"] = np.nanstd(boot[1][:, 0, :], axis=0, ddof=1).tolist()
        if 2 in boot:
            b2 = boot[2][:, np.argsort(mapping), :]  # aligned cluster order
            out["se_K2_aligned"] = np.nanstd(b2, axis=0, ddof=1).tolist()
            coef, joint, _ = cross_cluster_wald(np.array(out["post_b_K2_aligned"]), b2, names=names)
            out["wald_coef"] = coef.reset_index().to_dict(orient="list")
            out["wald_joint"] = joint.reset_index().to_dict(orient="list")
    return out


def run_network_variant(name: str, y_list, X_list, FF_list, base_labels, base_path=None,
                        K_values=(1, 2, 3), lam_c=LAM_C, rho_c=RHO_C, boot_B: int = 0,
                        boot_seed: int = 2024, seed: int = 0, R=R_ITER, tol=TOL,
                        verbose=False, csv_path=None):
    """Build variant ``name`` (see ``make_variant``), re-run the second step for
    ``K_values`` and summarise.  Returns ``(summary, path, spec)``."""
    spec = make_variant(name, y_list, X_list, FF_list, seed, csv_path)
    path = classo_path(spec["y_list"], spec["X_list"], spec["FF_list"], K_values, lam_c=lam_c,
                       rho_c=rho_c, R=R, tol=tol, ego_list=spec["ego_list"], verbose=verbose,
                       tag=name)
    boot = (bootstrap_path(path, spec["y_list"], spec["X_list"], spec["FF_list"], boot_B,
                           boot_seed, spec["ego_list"]) if boot_B > 0 else None)
    return summarize_variant(spec, path, base_labels, base_path, boot), path, spec


# ---------------------------------------------------------------------------
# 5. Contextual effects
# ---------------------------------------------------------------------------

def contextual_design(X_list, FF_list) -> List[np.ndarray]:
    """[peer, x (7), W x (7)] with W the row-normalised friendship matrix
    (students without in-sample friends get W x = 0, as for the peer term)."""
    out = []
    for X, F in zip(X_list, FF_list):
        X = np.asarray(X, float)
        F = np.asarray(F, float)
        NF = F.sum(1)
        NF = np.where(NF == 0, 1, NF)
        WX = (F @ X[:, 1:]) / NF[:, None]
        out.append(np.column_stack([X[:, 0], X[:, 1:], WX]))
    return out


def contextual_inputs(y_list, X_list, FF_list, first_step: str = "contextual",
                      seed: int = 0) -> List[np.ndarray]:
    """Contextual design; ``first_step='contextual'`` re-estimates the first
    step with W x among the first-step regressors (``prob_est`` handles any
    number of columns); ``'baseline'`` keeps the baseline peer term."""
    Xc = contextual_design(X_list, FF_list)
    if first_step == "contextual":
        peers = first_step_peer_terms(y_list, [X[:, 1:] for X in Xc], FF_list, seed)
        Xc = [np.column_stack([pe, X[:, 1:]]) for pe, X in zip(peers, Xc)]
    elif first_step != "baseline":
        raise ValueError(first_step)
    return Xc


def run_contextual(y_list, X_list, FF_list, base_group, first_step: str = "contextual",
                   K_values=(1, 2, 3), lam_c=LAM_C, rho_c=RHO_C, boot_B: int = 0,
                   boot_seed: int = 2024, seed: int = 0, R=R_ITER, tol=TOL, verbose=False):
    """Contextual-effects model: homogeneous, re-classified K = 2 (C-Lasso on the
    15-column design) and K = 2 with the baseline partition held fixed.

    Returns ``(coef_table, summary, path)``; the coefficient table has columns
    Pooled, C1/C2 (re-classified, aligned to the baseline clusters) and C1/C2
    (baseline partition).
    """
    Xc = contextual_inputs(y_list, X_list, FF_list, first_step, seed)
    p = Xc[0].shape[1]
    path = classo_path(y_list, Xc, FF_list, K_values, lam_c=lam_c, rho_c=rho_c, R=R, tol=tol,
                       verbose=verbose, tag=f"ctx-{first_step}")
    base_group = np.asarray(base_group).astype(bool)
    base_lab = labels_from_group(base_group)
    IC_f, pb_f, pr_f = _hat_IC(y_list, Xc, FF_list, base_group, 2, path["rho"])
    lab2 = labels_from_group(path["groups"][2])
    _, mapping = align_labels(lab2, base_lab, 2)
    pb2 = permute_clusters(path["post_b"][2], mapping, path["sizes"][2])
    names = CONTEXTUAL_NAMES if p == len(CONTEXTUAL_NAMES) else [f"b{j}" for j in range(p)]
    tab = pd.DataFrame({"Pooled": path["post_b"][1][0],
                        "C1 (re-classified)": pb2[0], "C2 (re-classified)": pb2[1],
                        "C1 (baseline partition)": pb_f[0], "C2 (baseline partition)": pb_f[1]},
                       index=names)
    summ = {"first_step": first_step, "p": p, "IC": {int(K): path["IC"][K] for K in K_values},
            "K_selected": path["K_selected"],
            "sizes_K2_aligned": np.array(path["sizes"][2])[np.argsort(mapping)].tolist(),
            "ARI_K2_vs_base": adjusted_rand_index(lab2, base_lab),
            "agree_K2_vs_base": label_agreement(lab2, base_lab),
            "IC_K2_baseline_partition": float(IC_f),
            "core_shapes_ok": bool(pb_f.shape == (2, p) and path["post_b"][1].shape == (1, p))}
    if boot_B > 0:
        ctx_idx = list(range(8, p))
        ec = get_core()
        b1 = np.asarray(_first(ec.parametric_bootstrap(path["post_b"][1], path["probs"][1],
                                                       y_list, Xc, FF_list, rho=path["rho"],
                                                       B=boot_B, seed=boot_seed), 1),
                        float).reshape(boot_B, -1)
        b2 = np.asarray(_first(ec.heterogeneous_parametric_bootstrap(
            pb_f, pr_f, y_list, Xc, FF_list, base_group, path["rho"], B=boot_B,
            seed=boot_seed), 1), float)
        tab["SE Pooled"] = np.nanstd(b1, axis=0, ddof=1)
        tab["SE C1 (baseline partition)"] = np.nanstd(b2[:, 0, :], axis=0, ddof=1)
        tab["SE C2 (baseline partition)"] = np.nanstd(b2[:, 1, :], axis=0, ddof=1)
        summ["wald_contextual_zero_pooled"] = wald_zero(path["post_b"][1][0], b1, ctx_idx)
        summ["wald_contextual_zero_C1"] = wald_zero(pb_f[0], b2[:, 0, :], ctx_idx)
        summ["wald_contextual_zero_C2"] = wald_zero(pb_f[1], b2[:, 1, :], ctx_idx)
        coef, joint, _ = cross_cluster_wald(pb_f, b2, names=names)
        summ["wald_equal_clusters"] = joint.reset_index().to_dict(orient="list")
    return tab, summ, path


# ---------------------------------------------------------------------------
# Self-checks
# ---------------------------------------------------------------------------

def _maxdiff(a, b) -> float:
    """max |a - b| treating NaN == NaN; inf if the NaN patterns differ."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return float("inf")
    d = np.abs(a - b)[~np.isnan(a)]
    return float(d.max()) if d.size else 0.0


def masked_equivalence_check(y_list, X_list, FF_list, group, K, rho, n_schools: int = 5,
                             seed: int = 0) -> dict:
    """With an all-True mask, ``hat_IC_masked`` / ``prob_est_masked`` must
    reproduce ``empirical_core.hat_IC`` / ``prob_est`` (guards against the core
    changing underneath the mirrored code).  Cases: the given partition; the
    same with one school's outcomes set to 0 (separated school, as in bootstrap
    draws); one rank-deficient school estimated alone (column selection); and
    the first step on the first ``n_schools`` and on up to ``n_schools``
    rank-deficient schools."""
    ec = get_core()
    ego = [np.ones(len(y), dtype=bool) for y in y_list]

    def cmp(r1, r2, tag, out):
        out[f"{tag}_IC_absdiff"] = float(abs(r1[0] - r2[0]))
        out[f"{tag}_post_b_maxabsdiff"] = _maxdiff(r1[1], r2[1])
        out[f"{tag}_prob_maxabsdiff"] = (max(_maxdiff(x, y) for x, y in zip(r1[2], r2[2]))
                                         if len(r1[2]) == len(r2[2]) else float("inf"))

    out: dict = {}
    cmp(_first(ec.hat_IC(y_list, X_list, FF_list, group, K, rho), 3),
        hat_IC_masked(y_list, X_list, FF_list, ego, group, K, rho), "hat_IC", out)
    k0 = int(np.where(np.asarray(group)[:, 0] == 1)[0][0])
    y_sep = [np.zeros_like(y) if g == k0 else y for g, y in enumerate(y_list)]
    cmp(_first(ec.hat_IC(y_sep, X_list, FF_list, group, K, rho), 3),
        hat_IC_masked(y_sep, X_list, FF_list, ego, group, K, rho), "separated", out)
    rank_def = [g for g in range(len(y_list))
                if np.linalg.matrix_rank(np.column_stack([np.ones(len(y_list[g])), X_list[g]]))
                < X_list[g].shape[1] + 1]
    out["n_rank_deficient_schools"] = len(rank_def)
    if rank_def:
        g = rank_def[0]
        one = np.ones((1, 1))
        try:
            cmp(_first(ec.hat_IC([y_list[g]], [X_list[g]], [FF_list[g]], one, 1, rho), 3),
                hat_IC_masked([y_list[g]], [X_list[g]], [FF_list[g]], [ego[g]], one, 1, rho),
                "single_rank_deficient_school", out)
        except Exception as exc:  # both may legitimately fail; record it
            out["single_rank_deficient_school_error"] = f"{type(exc).__name__}: {exc}"
    pd_ = []
    for g in list(range(min(n_schools, len(y_list)))) + rank_def[:n_schools]:
        T = len(y_list[g])
        X_l = np.insert(X_list[g][:, 1:], 0, np.random.RandomState(seed + g).uniform(0, 1, T), axis=1)
        np.random.seed(seed + g)
        r1 = np.asarray(_first(ec.prob_est(y_list[g], X_l.copy(), FF_list[g]), 1)).reshape(-1)
        np.random.seed(seed + g)
        r2 = np.asarray(prob_est_masked(y_list[g], X_l.copy(), FF_list[g], ego[g])).reshape(-1)
        pd_.append(_maxdiff(r1, r2))
    out["prob_est_maxabsdiff"] = float(max(pd_)) if pd_ else float("nan")
    out["core_logit_method"], out["core_drop_separated"] = _core_logit_settings()
    out["core_column_selection"] = _col_helpers()[0] is not None
    vals = [v for k, v in out.items() if isinstance(v, float) and "diff" in k]
    out["ok_1e-8"] = bool(vals) and bool(max(vals) < 1e-8)
    return out
