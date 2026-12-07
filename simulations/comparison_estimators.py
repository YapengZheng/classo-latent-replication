#!/usr/bin/env python3
"""
Comparison estimators (would a random effects model suffice?).

All estimators are fitted separately within each (true, oracle) cluster and
return the slopes (beta_bar on the peer term, beta on x), the total APE and
convergence information. Failures are caught per cluster and method: NaN
outputs and a printed warning.

Pooled logits (no integration over the group effect mu_g; their slopes are
attenuated by the variance of whatever part of mu_g they leave out):

  pooled_nofe     NPL with a common intercept instead of group dummies; the
                  peer term is recomputed from its own CCPs every iteration
                  (same loop as the post-classification step).
  pooled_mundlak  same NPL, plus the group means of x and of the peer term
                  (recomputed every iteration) as regressors.
  pooled_fp       one pooled logit on (peer, x, 1) with the peer term FIXED at
                  the oracle FE-NPL value below: the sigma = 0 restriction of
                  re_gh (also its starting value), so pooled_fp vs re_gh differ
                  only in the treatment of mu_g.

Random-effects logits, likelihood integrated over mu_g by adaptive
Gauss-Hermite quadrature (N_GH nodes per group, centred at the posterior mode
of mu_g and scaled by its curvature, as in glmer's nAGQ; plain GH with 20
nodes is inaccurate here because with n_g >= 15 the group likelihood is much
narrower than the N(0, sigma^2) prior), maximised by BFGS with an analytic
gradient on (coefficients, log sigma). The peer term is FIXED at the oracle
FE-NPL value (the post-classification estimator with the true clusters:
hat_IC's own NPL, recomputed with the library's _npl_fit_cluster), so only the
treatment of mu_g differs from FE:

  re_gh        y_ig = 1{peer_ig bbar + x_ig b + c + mu_g > eps_ig},
               mu_g ~ N(0, sigma^2) independent of the regressors.
  cre_gh       Chamberlain-Mundlak: mu_g = pi_x xbar_g + v_g, v_g ~ N(0, sigma^2).
  cre_peer_gh  mu_g = pi_x xbar_g + pi_p pbar_g + v_g (pbar_g: group mean of the
               fixed peer term), i.e. the Mundlak device on every regressor, as
               in pooled_mundlak. In this DGP the peer term depends on mu_g
               through the equilibrium CCPs, so re_gh and cre_gh are
               misspecified for the peer coefficient even when x is independent
               of mu_g.

APE (total) of each estimator: compute_APE with its slopes and CCPs: the
pooled estimators' own CCPs; for the RE estimators Lambda(index + E[mu_g |
data]) (posterior mean of mu_g, empirical Bayes), i.e. the conditional APE
that is comparable to the true APE computed by the runner.

Random numbers: none (statsmodels/scipy optimisation only; a failed starting
fit falls back to the sample mean, not to a random draw). The oracle runner
calls these estimators after every oracle computation anyway.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Iterable, Optional

import numpy as np
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.sparse import block_diag
from scipy.special import expit

from simulation_lib import compute_APE

METHODS = ("pooled_nofe", "pooled_mundlak", "pooled_fp", "re_gh", "cre_gh", "cre_peer_gh",
           "sre_gh", "scre_gh")
# 2026-11-12: sre_gh / scre_gh = structural RE / CRE (structural_re.py): the peer term is the model's
# equilibrium at each value of the random effect (not the FE-NPL value), estimated by maximum likelihood.
# They start from the plug-in re_gh / cre_gh fits, which are computed (not stored) when not requested.
STRUCTURAL = {"sre_gh": ("re_gh", False), "scre_gh": ("cre_gh", True)}
SIGMA_START_FLOOR = 0.5   # 2026-11-13: lowest starting sigma of the structural fits (see estimate_all)
NPL_TOL = 1e-5
NPL_MAXITER = 100
N_GH = 20
_GH_T, _GH_W = np.polynomial.hermite.hermgauss(N_GH)
Z95 = 1.959963984540054   # z_{0.975}, for the RE/CRE Wald intervals (2026-11-10)


# ----------------------------------------------------------------------------- data
def _cluster_data(y, X, FF, n_vec_arr, group, k):
    """Rows of true cluster k (same order as hat_IC) and related objects."""
    this_group = np.where(group[:, k] == 1)[0]
    if this_group.size == 0:
        return None
    offsets = np.concatenate([[0], np.cumsum(n_vec_arr)]).astype(int)
    rows = np.concatenate([np.arange(offsets[g], offsets[g + 1]) for g in this_group])
    sizes = np.asarray(n_vec_arr[this_group], dtype=int)
    blocks = [FF[offsets[g]:offsets[g + 1], :int(n_vec_arr[g])] for g in this_group]
    FFk = block_diag(blocks, format="csr")  # one call: linear in the number of groups
    NF = np.asarray(FFk.sum(axis=1)).ravel()
    NF = np.where(NF == 0, 1, NF)
    gid = np.repeat(np.arange(this_group.size), sizes)
    return {"y": y[rows], "X": X[rows, :], "FF_rows": FF[rows, :], "FFk": FFk, "invNF": 1.0 / NF,
            "gid": gid, "sizes": sizes}


def _group_mean(v: np.ndarray, gid: np.ndarray) -> np.ndarray:
    counts = np.bincount(gid)
    return (np.bincount(gid, weights=v) / counts)[gid]


def _logit(yv, Z):
    """Same fallback as hat_IC: Newton, then BFGS if Newton raises."""
    try:
        return sm.Logit(yv, Z).fit(disp=0, maxiter=100, method="newton"), False
    except Exception:
        return sm.Logit(yv, Z).fit(disp=0, maxiter=100, method="bfgs"), True


# ----------------------------------------------------------------------------- oracle FE-NPL peer term
def fe_npl_ccps(d: Dict[str, Any], p: int) -> Dict[str, Any]:
    """Oracle FE-NPL fit of one cluster, exactly as hat_IC's point estimate
    (library helpers, same arguments). Returns its converged CCPs and slopes."""
    yk, Xk, sizes = d["y"], d["X"], d["sizes"]
    n = len(yk)
    NFk = np.sum(d["FF_rows"], axis=1)
    NFk = np.where(NFk == 0, 1, NFk)
    invNFk = (1 / NFk).reshape((n, 1))
    dummy = np.zeros((n, len(sizes)))
    dummy[np.arange(n), d["gid"]] = 1
    X_fixed = np.column_stack((Xk[:, 1:], dummy))
    try:
        from simulation_lib import _cluster_FF_matrix, _new_npl_diag, _npl_fit_cluster
    except ImportError:
        _npl_fit_cluster = None
    if _npl_fit_cluster is not None:
        FF_matrix = _cluster_FF_matrix(d["FF_rows"], sizes)
        npl = _npl_fit_cluster(yk, Xk, FF_matrix, invNFk, X_fixed, sizes, p, _new_npl_diag(),
                               init_maxiter=50, init_fallback=True, drop_separated=True,
                               all_separated="fit", fast_fe=True)
        return {"prob": np.asarray(npl["prob"], dtype=float).ravel(), "beta": np.asarray(npl["beta"], dtype=float)}
    # Older library without the helpers: the previous hat_IC loop.
    try:
        prob = sm.Logit(yk, Xk).fit(disp=0, maxiter=50).predict(Xk).reshape((n, 1))
    except Exception:
        prob = np.clip(np.mean(yk) * np.ones((n, 1)), 0.01, 0.99)
    FFk = d["FFk"]
    Z = np.hstack([FFk @ prob * invNFk, X_fixed])
    dd, it = 1.0, 0
    while dd >= NPL_TOL and it < NPL_MAXITER:
        it += 1
        res, _ = _logit(yk, Z)
        prob_new = res.predict(Z).reshape((n, 1))
        dd = float(np.max(np.abs(prob_new - prob)))
        prob = prob_new
        Z = np.hstack([FFk @ prob * invNFk, X_fixed])
    return {"prob": prob.ravel(), "beta": np.asarray(res.params[:p], dtype=float)}


# ----------------------------------------------------------------------------- pooled NPL
def npl_common_intercept(yk, Xk, FFk, invNF, gid, *, mundlak: bool,
                         tol: float = NPL_TOL, maxiter: int = NPL_MAXITER) -> Dict[str, Any]:
    """NPL with a common intercept (and Mundlak terms if ``mundlak``)."""
    n, p = Xk.shape
    try:
        prob = sm.Logit(yk, Xk).fit(disp=0, maxiter=50).predict(Xk).reshape(-1)
    except Exception:
        prob = np.full(n, np.clip(np.mean(yk), 0.01, 0.99))
    x_rest = Xk[:, 1:]
    ones = np.ones(n)
    xbar = np.column_stack([_group_mean(x_rest[:, c], gid) for c in range(x_rest.shape[1])]) if mundlak else None

    def design(pr):
        peer = FFk @ pr * invNF
        cols = [peer, x_rest]
        if mundlak:
            cols += [xbar, _group_mean(peer, gid)]
        cols.append(ones)
        return np.column_stack(cols)

    Z = design(prob)
    d, it, n_bfgs, res = 1.0, 0, 0, None
    while (d >= tol) and (it < maxiter):
        it += 1
        res, used_bfgs = _logit(yk, Z)
        n_bfgs += int(used_bfgs)
        prob_new = res.predict(Z).reshape(-1)
        d = float(np.max(np.abs(prob_new - prob)))
        prob = prob_new
        Z = design(prob)
    params = np.asarray(res.params, dtype=float)
    return {"beta": params[:p], "params": params, "prob": prob,
            "n_iter": it, "converged": bool(d < tol), "n_bfgs": n_bfgs}


# ----------------------------------------------------------------------------- RE logit (AGQ)
def _modes(eta, s, gid, nG, sigma, mu0, maxit=50, tol=1e-10):
    """Posterior mode and curvature of mu_g for every group (vectorised Newton)."""
    mu = mu0.copy()
    inv_s2 = 1.0 / sigma ** 2
    for _ in range(maxit):
        a = eta + mu[gid]
        lam = expit(a)
        g1 = np.bincount(gid, weights=s * expit(-s * a), minlength=nG) - mu * inv_s2
        h2 = -np.bincount(gid, weights=lam * (1 - lam), minlength=nG) - inv_s2
        step = g1 / h2
        step = np.clip(step, -2.0, 2.0)
        mu = mu - step
        if np.max(np.abs(step)) < tol:
            break
    a = eta + mu[gid]
    lam = expit(a)
    h2 = -np.bincount(gid, weights=lam * (1 - lam), minlength=nG) - inv_s2
    return mu, 1.0 / np.sqrt(-h2)


class _AGQ:
    """Negative mean log likelihood of the RE logit and its gradient."""

    def __init__(self, y, W, gid):
        self.s = 2.0 * np.asarray(y, dtype=float) - 1.0
        self.W, self.gid = W, gid
        self.nG = int(gid.max()) + 1
        if np.any(np.diff(gid) < 0):
            raise ValueError("rows must be sorted by group")
        self.starts = np.flatnonzero(np.r_[True, np.diff(gid) != 0])  # first row of each group
        self.n = len(y)
        self.mu = np.zeros(self.nG)
        self.last = None

    def _eval(self, theta):
        m = self.W.shape[1]
        gam, log_sigma = theta[:m], theta[m]
        sigma = float(np.exp(log_sigma))
        eta = self.W @ gam
        mu_hat, tau = _modes(eta, self.s, self.gid, self.nG, sigma, self.mu)
        if np.all(np.isfinite(mu_hat)):
            self.mu = mu_hat  # warm start for the next evaluation
        nodes = mu_hat[:, None] + np.sqrt(2.0) * tau[:, None] * _GH_T[None, :]       # (G, Q)
        a = eta[:, None] + nodes[self.gid]                                            # (n, Q)
        sa = self.s[:, None] * a
        ell = -np.logaddexp(0.0, -sa)                                                 # log Lambda(s a)
        log_prior = -np.log(sigma) - 0.5 * np.log(2 * np.pi) - 0.5 * (nodes / sigma) ** 2
        A = (np.log(_GH_W) + _GH_T ** 2)[None, :] + np.log(np.sqrt(2.0) * tau)[:, None] + log_prior
        A = A + np.add.reduceat(ell, self.starts, axis=0)                            # group sums
        Amax = A.max(axis=1, keepdims=True)
        lse = Amax[:, 0] + np.log(np.exp(A - Amax).sum(axis=1))
        omega = np.exp(A - lse[:, None])                                              # posterior node weights
        r = self.s[:, None] * expit(-sa)                                              # d ell / d a
        d_eta = (omega[self.gid] * r).sum(axis=1)                                     # (n,)
        grad_gam = self.W.T @ d_eta
        grad_ls = np.sum(omega * (-1.0 + (nodes / sigma) ** 2))
        ll = float(lse.sum())
        grad = np.concatenate([grad_gam, [grad_ls]])
        self.last = {"omega": omega, "nodes": nodes, "eta": eta, "sigma": sigma}
        return ll, grad

    def fun(self, theta):
        ll, grad = self._eval(theta)
        if not np.isfinite(ll):
            return np.inf, np.zeros_like(theta)
        return -ll / self.n, -grad / self.n


def re_logit_gh(y, W, gid, start: np.ndarray, sigma0: float = 1.0,
                gtol: float = 1e-6, maxiter: int = 500) -> Dict[str, Any]:
    """Maximise the AGQ RE-logit likelihood on (coefficients of W, log sigma)."""
    obj = _AGQ(y, W, gid)
    theta0 = np.concatenate([np.asarray(start, dtype=float), [np.log(sigma0)]])
    res = minimize(obj.fun, theta0, jac=True, method="BFGS", options={"gtol": gtol, "maxiter": maxiter})
    ll, grad = obj._eval(res.x)  # final state at the optimum
    gmax = float(np.max(np.abs(grad / obj.n)))
    m = W.shape[1]
    post_mean = (obj.last["omega"] * obj.last["nodes"]).sum(axis=1)
    out = {"coef": res.x[:m], "sigma": float(np.exp(res.x[m])), "loglik": ll,
           "converged": bool(res.success or gmax < 1e-5), "grad_max": gmax, "n_iter": int(res.nit),
           "mu_post": post_mean, "eta": obj.last["eta"]}
    # 2026-11-12: posterior SD of mu_g (starting proposal of the structural RE); output-only
    out["mu_post_sd"] = np.sqrt(np.maximum(
        (obj.last["omega"] * (obj.last["nodes"] - post_mean[:, None]) ** 2).sum(axis=1), 1e-12))
    # 2026-11-10: standard errors (computed after every output above is fixed).
    # Observed information = minus the Hessian of the total log likelihood in
    # (coefficients, log sigma), by central differences of the analytic gradient;
    # SEs are conditional on the first-stage peer term.
    out["se"] = _re_se(obj, np.asarray(res.x, dtype=float))[:m]
    return out


def _re_se(obj: "_AGQ", x: np.ndarray) -> np.ndarray:
    k = len(x)
    H = np.empty((k, k))
    try:
        for j in range(k):
            h = 1e-5 * max(1.0, abs(x[j]))
            e = np.zeros(k); e[j] = h
            gp = obj._eval(x + e)[1]
            gm = obj._eval(x - e)[1]
            H[:, j] = (gp - gm) / (2 * h)
        info = -(H + H.T) / 2
        V = np.linalg.inv(info)
        d = np.diag(V)
        return np.where(d > 0, np.sqrt(np.abs(d)), np.nan)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        return np.full(k, np.nan)


# ----------------------------------------------------------------------------- driver
def _empty(K, p, m):
    return {"beta": np.full((K, p), np.nan), "ape_partial": np.full((K, p), np.nan),
            "ape_total": np.full((K, p), np.nan), "n_iter": np.full(K, np.nan),
            "converged": np.full(K, np.nan), "ok": np.zeros(K), "sigma": np.full(K, np.nan),
            "pi": np.full((K, 2), np.nan), "time_sec": 0.0, "method": m,
            "se": np.full((K, p), np.nan)}   # 2026-11-10: SEs of the slopes (RE methods)


def _store_ape(res, k, FFk, prob, beta, T, sizes, m):
    try:
        ape = compute_APE(FFk, prob, beta, T, sizes)
        for d in range(len(beta)):
            res["ape_partial"][k, d] = ape["APE_partial"][d]
            res["ape_total"][k, d] = ape["APE_total"][d]
    except Exception as e:  # APE failure keeps the slopes
        print(f"WARNING: comparison estimator {m}, cluster {k}: APE failed ({e!r})")


def estimate_all(y, X, FF, T: int, group: np.ndarray, K: int,
                 n_vec: Optional[np.ndarray] = None,
                 methods: Iterable[str] = METHODS) -> Dict[str, Dict[str, Any]]:
    """Fit every method in every cluster.

    ``X[:, 0]`` must hold the first-step peer average, as for hat_IC. Returns
    ``{method: {'beta': (K,p), 'ape_partial'/'ape_total': (K,p), 'n_iter',
    'converged', 'ok', 'sigma': (K,), 'pi': (K,2) Mundlak coefficients on
    (xbar, pbar), 'time_sec': float}}`` with NaN where a fit failed.
    """
    methods = list(methods)
    for m in methods:
        if m not in METHODS:
            raise ValueError(f"unknown comparison estimator {m!r}; choose from {METHODS}")
    p = X.shape[1]
    n_vec_arr = np.full(y.shape[0] // T, T) if n_vec is None else np.asarray(n_vec)
    out = {m: _empty(K, p, m) for m in methods}
    for sm in STRUCTURAL:   # 2026-11-13: structural fits only (log likelihood, whether the sigma floor started it)
        if sm in out:
            out[sm].update({"loglik": np.full(K, np.nan), "start_floor": np.full(K, np.nan)})
    out["_fe"] = {"beta": np.full((K, p), np.nan)}   # FE-NPL slopes behind the fixed peer term
    need_fe = any(m in ("pooled_fp", "re_gh", "cre_gh", "cre_peer_gh", "sre_gh", "scre_gh") for m in methods)
    # plug-in fits needed only as starting values of a requested structural method
    start_only = {base for sm, (base, _) in STRUCTURAL.items() if sm in methods and base not in methods}
    for k in range(K):
        try:
            d = _cluster_data(y, X, FF, n_vec_arr, group, k)
            if d is None:
                raise ValueError("empty cluster")
        except Exception as e:
            print(f"WARNING: comparison estimators, cluster {k}: data step failed ({e!r}); outputs NaN")
            continue
        yk, Xk, FFk, invNF, gid, sizes = d["y"], d["X"], d["FFk"], d["invNF"], d["gid"], d["sizes"]

        for m in ("pooled_nofe", "pooled_mundlak"):
            if m not in methods:
                continue
            t0 = time.time()
            try:
                fit = npl_common_intercept(yk, Xk, FFk, invNF, gid, mundlak=(m == "pooled_mundlak"))
                beta = fit["beta"]
                if not np.all(np.isfinite(beta)):
                    raise FloatingPointError("non-finite slope estimates")
                r = out[m]
                r["beta"][k, :] = beta
                r["n_iter"][k] = fit["n_iter"]
                r["converged"][k] = float(fit["converged"])
                r["ok"][k] = 1.0
                if m == "pooled_mundlak":
                    r["pi"][k, :] = fit["params"][p:p + 2]
                _store_ape(r, k, FFk, fit["prob"], beta, T, sizes, m)
            except Exception as e:
                print(f"WARNING: comparison estimator {m}, cluster {k} failed ({e!r}); outputs set to NaN")
            out[m]["time_sec"] += time.time() - t0

        if not need_fe:
            continue
        t0 = time.time()
        try:
            fe = fe_npl_ccps(d, p)
            out["_fe"]["beta"][k, :] = fe["beta"]
            peer = FFk @ fe["prob"] * invNF   # oracle FE-NPL peer term, held fixed below
            if not np.all(np.isfinite(peer)):
                raise FloatingPointError("non-finite FE-NPL peer term")
        except Exception as e:
            print(f"WARNING: comparison estimators, cluster {k}: FE-NPL peer term failed ({e!r}); "
                  f"pooled_fp / RE / CRE outputs set to NaN")
            continue
        t_fe = time.time() - t0
        x_rest = Xk[:, 1:]
        ones = np.ones(len(yk))
        W_re = np.column_stack([peer, x_rest, ones])
        xbar = np.column_stack([_group_mean(x_rest[:, c], gid) for c in range(x_rest.shape[1])])
        pbar = _group_mean(peer, gid)
        designs = {"re_gh": W_re,
                   "cre_gh": np.column_stack([peer, x_rest, xbar, ones]),
                   "cre_peer_gh": np.column_stack([peer, x_rest, xbar, pbar, ones])}

        # pooled logits with the fixed peer term (sigma = 0): starting values;
        # the one on (peer, x, 1) is also the pooled_fp estimator
        start, t_start = {}, {}
        for name, W in designs.items():
            if name not in methods and not (name == "re_gh" and "pooled_fp" in methods) and name not in start_only:
                continue
            t1 = time.time()
            try:
                start[name] = np.asarray(_logit(yk, W)[0].params, dtype=float)
            except Exception as e:
                start[name] = None
                print(f"WARNING: comparison estimators, cluster {k}: pooled start for {name} failed ({e!r})")
            t_start[name] = time.time() - t1
        if "pooled_fp" in methods:
            t1 = time.time()
            r = out["pooled_fp"]
            try:
                coef = start["re_gh"]
                if coef is None or not np.all(np.isfinite(coef)):
                    raise FloatingPointError("pooled logit failed")
                r["beta"][k, :] = coef[:p]
                r["n_iter"][k] = 1
                r["converged"][k] = 1.0
                r["ok"][k] = 1.0
                _store_ape(r, k, FFk, expit(W_re @ coef), coef[:p], T, sizes, "pooled_fp")
            except Exception as e:
                print(f"WARNING: comparison estimator pooled_fp, cluster {k} failed ({e!r}); outputs set to NaN")
            r["time_sec"] += t_fe + t_start["re_gh"] + time.time() - t1

        plug = {}   # plug-in fits, starting values of the structural methods
        for m, W in designs.items():
            if m in start_only:
                t2 = time.time()
                try:
                    if start[m] is None:
                        raise FloatingPointError("no starting values")
                    plug[m] = re_logit_gh(yk, W, gid, start[m])
                except Exception as e:
                    plug[m] = None
                    print(f"WARNING: comparison estimators, cluster {k}: plug-in {m} (start only) failed ({e!r})")
                plug.setdefault("_time_" + m, t_fe + t_start.get(m, 0.0) + time.time() - t2)
                continue
            if m not in methods:
                continue
            t2 = time.time()
            r = out[m]
            try:
                if start[m] is None:
                    raise FloatingPointError("no starting values")
                fit = re_logit_gh(yk, W, gid, start[m])
                plug[m] = fit
                coef = fit["coef"]
                if not (np.all(np.isfinite(coef)) and np.isfinite(fit["sigma"])):
                    raise FloatingPointError("non-finite estimates")
                if not fit["converged"]:
                    print(f"WARNING: comparison estimator {m}, cluster {k}: BFGS did not converge "
                          f"(max |grad| {fit['grad_max']:.2e})")
                r["beta"][k, :] = coef[:p]
                r["se"][k, :] = fit["se"][:p]
                r["sigma"][k] = fit["sigma"]
                if m != "re_gh":
                    npi = W.shape[1] - p - 1
                    r["pi"][k, :npi] = coef[p:p + npi]
                r["n_iter"][k] = fit["n_iter"]
                r["converged"][k] = float(fit["converged"])
                r["ok"][k] = 1.0
                prob = expit(fit["eta"] + fit["mu_post"][gid])
                _store_ape(r, k, FFk, prob, coef[:p], T, sizes, m)
            except Exception as e:
                print(f"WARNING: comparison estimator {m}, cluster {k} failed ({e!r}); outputs set to NaN")
            # each method's time includes the shared FE-NPL step and its own start
            r["time_sec"] += t_fe + t_start.get(m, 0.0) + time.time() - t2

        # 2026-11-12: structural RE / CRE (equilibrium peer term at every value of the random effect)
        for sm, (base, cre) in STRUCTURAL.items():
            if sm not in methods:
                continue
            t3 = time.time()
            r = out[sm]
            try:
                from structural_re import fit_structural_re
                f0 = plug.get(base)
                if f0 is None or not np.all(np.isfinite(f0["coef"])):
                    raise FloatingPointError(f"no plug-in {base} fit for the starting values")
                c0 = np.asarray(f0["coef"], dtype=float)      # order of designs[base]: peer, x, (xbar), 1
                kx = x_rest.shape[1]
                theta0 = [c0[0], *c0[1:1 + kx], c0[-1]]
                if cre:
                    theta0 += list(c0[1 + kx:1 + 2 * kx])
                theta0.append(np.log(max(f0["sigma"], 1e-3)))
                # 2026-11-13: sigma floor on the start. From the plug-in start the fit stays at sigma ~ 0 whenever
                # the plug-in sigma is ~ 0 (the fixed FE peer term absorbs the group effect): CRE at (400,25) in
                # 9 of 16 seeds, log likelihood 21-48 below the maximum. If the plug-in sigma is below
                # SIGMA_START_FLOOR, start at sigma = SIGMA_START_FLOOR with the proposal N(0, floor^2) for every
                # group; otherwise the plug-in start is unchanged (same fit as before). Test: in 60 fits (30 seeds
                # x RE/CRE, five designs) this reached the larger of the plug-in and sigma = 1 maxima (|dll| < 2e-6).
                prop_mean, prop_sd = f0["mu_post"], f0["mu_post_sd"]
                floored = f0["sigma"] < SIGMA_START_FLOOR
                if floored:
                    theta0[-1] = np.log(SIGMA_START_FLOOR)
                    prop_mean = np.zeros_like(prop_mean)
                    prop_sd = np.full_like(prop_sd, SIGMA_START_FLOOR)
                fit = fit_structural_re(yk, x_rest, FFk, invNF, gid, np.asarray(theta0), prop_mean, prop_sd, cre=cre)
                r["loglik"][k] = fit["loglik"]
                r["start_floor"][k] = float(floored)
                beta = np.r_[fit["bbar"], fit["b"]]
                if not (np.all(np.isfinite(beta)) and np.isfinite(fit["sigma"])):
                    raise FloatingPointError("non-finite estimates")
                if not fit["converged"]:
                    print(f"WARNING: comparison estimator {sm}, cluster {k}: not converged "
                          f"(max |grad| {fit['grad_max']:.2e}, rounds {fit['n_rounds']})")
                r["beta"][k, :] = beta
                r["se"][k, :] = fit["se"][:p]
                r["sigma"][k] = fit["sigma"]
                if cre:
                    r["pi"][k, :kx] = fit["pi"]
                r["n_iter"][k] = fit["n_iter"]
                r["converged"][k] = float(fit["converged"])
                r["ok"][k] = 1.0
            except Exception as e:
                print(f"WARNING: comparison estimator {sm}, cluster {k} failed ({e!r}); outputs set to NaN")
            # time: the shared FE-NPL step, the plug-in start (if not stored separately) and the fit
            r["time_sec"] += plug.get("_time_" + base, 0.0) + time.time() - t3
    return out


def comparison_columns(cmp: Dict[str, Dict[str, Any]], a0: np.ndarray,
                       true_ape_total: Dict[int, Dict[int, float]], K: int,
                       post_beta_est: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Flat parquet columns cmp_<method>_*: estimate, bias vs truth, total APE
    and its bias, sigma / Mundlak coefficients (RE methods), diagnostics.
    With ``post_beta_est`` (the oracle hat_IC estimate) also
    cmp_fe_peer_check_maxdiff = max |FE-NPL slopes recomputed for the fixed
    peer term - post_beta_est| (0 when the peer term is hat_IC's own)."""
    rec: Dict[str, float] = {}
    p = a0.shape[1]
    for m, res in cmp.items():
        if m.startswith("_"):
            continue
        for k in range(K):
            for j in range(p):
                est = float(res["beta"][k, j])
                rec[f"cmp_{m}_beta_{k}_{j}"] = est
                rec[f"cmp_{m}_bias_beta_{k}_{j}"] = est - float(a0[k, j]) if np.isfinite(est) else np.nan
            for d in range(p):
                est = float(res["ape_total"][k, d])
                tru = float(true_ape_total.get(k, {}).get(d, np.nan))
                rec[f"cmp_{m}_ape_total_beta_{k}_{d}"] = est
                rec[f"cmp_{m}_ape_total_bias_beta_{k}_{d}"] = (
                    est - tru if np.isfinite(est) and np.isfinite(tru) else np.nan)
            if m in ("re_gh", "cre_gh", "cre_peer_gh", "sre_gh", "scre_gh"):
                rec[f"cmp_{m}_sigma_{k}"] = float(res["sigma"][k])
            if m in ("pooled_mundlak", "cre_gh", "cre_peer_gh", "scre_gh"):
                rec[f"cmp_{m}_pi_x_{k}"] = float(res["pi"][k, 0])
            if m in ("pooled_mundlak", "cre_peer_gh"):
                rec[f"cmp_{m}_pi_p_{k}"] = float(res["pi"][k, 1])
            if m in STRUCTURAL:   # 2026-11-13
                rec[f"cmp_{m}_loglik_{k}"] = float(res["loglik"][k])
                rec[f"cmp_{m}_start_floor_{k}"] = float(res["start_floor"][k])
            rec[f"cmp_{m}_n_iter_{k}"] = float(res["n_iter"][k])
            rec[f"cmp_{m}_converged_{k}"] = float(res["converged"][k])
            rec[f"cmp_{m}_ok_{k}"] = float(res["ok"][k])
            if m in ("re_gh", "cre_gh", "cre_peer_gh", "sre_gh", "scre_gh"):   # SE, Wald coverage (2026-11-10)
                for j in range(p):
                    est, se = float(res["beta"][k, j]), float(res["se"][k, j])
                    rec[f"cmp_{m}_se_{k}_{j}"] = se
                    rec[f"cmp_{m}_coverage_beta_{k}_{j}"] = (
                        float(abs(est - float(a0[k, j])) <= Z95 * se) if np.isfinite(est) and np.isfinite(se)
                        else np.nan)
        rec[f"cmp_{m}_time_sec"] = float(res["time_sec"])
    if post_beta_est is not None and "_fe" in cmp:
        diff = np.abs(cmp["_fe"]["beta"] - np.asarray(post_beta_est, dtype=float))
        rec["cmp_fe_peer_check_maxdiff"] = float(np.nanmax(diff)) if np.any(np.isfinite(diff)) else np.nan
    return rec
