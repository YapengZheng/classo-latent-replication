#!/usr/bin/env python3
"""
Structural random effects logit for the social interactions game (2026-11-12).

Model within one cluster (groups g, individuals i):
    Y_ig = 1{ bbar * Pbar_ig + X_ig' b + c + mu_g > eps_ig },   eps logistic,
    Pbar_ig = sum_j W_ij P_jg,   P_g(mu_g) solves  P = Lambda(bbar * W P + X b + c + mu_g),
and the group effect is a random effect:
    RE  (cre=False):  mu_g = v_g,                v_g ~ N(0, sigma^2), independent of (X, network);
    CRE (cre=True):   mu_g = pi' Xbar_g + v_g,   v_g ~ N(0, sigma^2)   (Chamberlain-Mundlak).
Unlike the plug-in RE/CRE of comparison_estimators (peer term fixed at the FE-NPL value), the peer term
here is the equilibrium of the model at each value of the random effect: the likelihood of group g is
    L_g = int prod_i Lambda(s_ig * idx_ig(v)) phi(v; 0, sigma^2) dv,
    idx(v) = a0(v) + bbar * W P(v),  a0(v) = X b + c + pi' Xbar_g + v,  P(v) = Lambda(idx(v)),
so the estimator is consistent when the random-effects assumption holds (e.g. X independent of mu_g for
RE) and has no incidental parameter problem. Equilibria are unique here (|bbar|/4 < 1, contraction).

Estimation: maximum likelihood with the equilibrium solved inside (nested fixed point), not NPL. In games
the NPL fixed point is not the MLE, and the MLE gives standard errors from the observed information.
  * Integral: iterated adaptive Gauss-Hermite quadrature. In each round the proposal N(m_g, s_g^2) of every
    group is fixed, so the nodes v_gq = m_g + sqrt(2) s_g z_q do not move with the parameters (smooth
    objective); between rounds (m_g, s_g) are reset to the posterior mean and SD of v_g. Rounds stop when the
    parameters change by less than ROUND_TOL.
  * Equilibrium at every node: fixed-point iteration, warm-started from the previous evaluation.
  * Exact gradient through the equilibrium by one adjoint solve per evaluation:
      d idx / d theta_j = (I - bbar W D)^{-1} b_j,  b_j = d a / d theta_j at fixed P  (b_bbar = W P),
      so  d ell / d theta_j = sum_q lambda_q' b_jq  with  lambda_q = u_q + bbar D_q W' lambda_q,
      u_iq = omega_gq * s_i * Lambda(-s_i idx_iq), D_q = diag(P_q (1 - P_q)).
  * Selection: the simulation drops groups whose outcomes are all 0 or all 1 (as the FE estimator must), so
    each group's likelihood is conditioned on a non-degenerate outcome, L_g / Pr_g with
    Pr_g = int [1 - prod_i (1 - P_i(v)) - prod_i P_i(v)] phi(v; 0, sigma^2) dv. Pr_g is integrated over the
    prior with its own Gauss-Hermite nodes v_r = sqrt(2) sigma z_r (they move with sigma; the equilibrium is
    solved at them too, and the gradient includes d v_r / d log sigma). Using the posterior-centred nodes for
    Pr_g instead biases sigma upwards (found and fixed in testing, 2026-11-12).
  * Optimiser: BFGS on (bbar, b, c, [pi], log sigma).
  * Standard errors: inverse observed information, by central differences of the exact gradient at the
    optimum (final proposal fixed).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

N_NODES = 20
_Z, _W = np.polynomial.hermite.hermgauss(N_NODES)
EQ_TOL = 1e-12          # equilibrium fixed point: max |P_new - P|
ADJ_TOL = 1e-12         # adjoint fixed point: max |lambda_new - lambda| / max(1, max |u|)
EQ_MAXIT = 5000
ROUND_TOL = 1e-5        # stop the quadrature rounds when max |theta change| < ROUND_TOL
MAX_ROUNDS = 8


class _NonConvergence(RuntimeError):
    pass


class StructuralRE:
    """Negative mean log likelihood and exact gradient of the structural RE/CRE logit (one cluster)."""

    def __init__(self, y, x_rest, FFk, invNF, gid, cre: bool, select: bool = True):
        self.select = bool(select)
        self.s = 2.0 * np.asarray(y, dtype=float) - 1.0
        self.n = len(self.s)
        self.x = np.asarray(x_rest, dtype=float).reshape(self.n, -1)
        self.k_x = self.x.shape[1]
        self.gid = np.asarray(gid)
        if np.any(np.diff(self.gid) < 0):
            raise ValueError("rows must be sorted by group")
        self.nG = int(self.gid.max()) + 1
        self.starts = np.flatnonzero(np.r_[True, np.diff(self.gid) != 0])
        counts = np.bincount(self.gid, minlength=self.nG)
        self.xbar = (np.vstack([np.bincount(self.gid, weights=self.x[:, c], minlength=self.nG)
                                for c in range(self.k_x)]).T / counts[:, None])[self.gid]   # (n, k_x)
        self.cre = bool(cre)
        self.F = FFk.tocsr()
        self.FT = self.F.T.tocsr()
        self.invNF = np.asarray(invNF, dtype=float).reshape(-1, 1)
        # parameter layout: [bbar, b (k_x), c, pi (k_x if cre), log sigma]
        self.n_par = 1 + self.k_x + 1 + (self.k_x if self.cre else 0) + 1
        self.P = None          # equilibrium CCPs at the nodes (n, Q), warm start
        self.lam = None        # adjoint (n, Q), warm start
        self.set_proposal(np.zeros(self.nG), np.ones(self.nG))
        self.last: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------ helpers
    def Wv(self, v):
        return (self.F @ v) * self.invNF

    def WTv(self, v):
        return self.FT @ (v * self.invNF)

    def set_proposal(self, m, sd):
        self.m = np.asarray(m, dtype=float)
        self.sd = np.maximum(np.asarray(sd, dtype=float), 1e-4)
        self.nodes = self.m[:, None] + np.sqrt(2.0) * self.sd[:, None] * _Z[None, :]          # (G, Q) in v
        self.logc = (np.log(_W) + _Z ** 2)[None, :] + np.log(np.sqrt(2.0) * self.sd)[:, None]  # (G, Q)
        self.P = None
        self.lam = None

    def unpack(self, theta):
        k = self.k_x
        bbar = float(theta[0])
        b = np.asarray(theta[1:1 + k], dtype=float)
        c = float(theta[1 + k])
        pi = np.asarray(theta[2 + k:2 + 2 * k], dtype=float) if self.cre else None
        sigma = float(np.exp(theta[-1]))
        return bbar, b, c, pi, sigma

    def _lin(self, b, c, pi):
        lin = self.x @ b + c
        if self.cre:
            lin = lin + self.xbar @ pi
        return lin                                                                             # (n,)

    def equilibrium(self, a0, bbar):
        P = expit(a0) if self.P is None or self.P.shape != a0.shape else self.P
        for _ in range(EQ_MAXIT):
            P_new = expit(a0 + bbar * self.Wv(P))
            d = np.max(np.abs(P_new - P))
            P = P_new
            if not np.isfinite(d):
                break
            if d < EQ_TOL:
                return P
        raise _NonConvergence("equilibrium fixed point did not converge")

    # ------------------------------------------------------------------ likelihood and gradient
    def evaluate(self, theta, need_grad=True):
        bbar, b, c, pi, sigma = self.unpack(theta)
        lin = self._lin(b, c, pi)
        Q = self.nodes.shape[1]
        # columns 0..Q-1: the likelihood nodes v_gq (adaptive, fixed in this round);
        # columns Q..Q+R-1 (selection only): the prior nodes v_r = sqrt(2) sigma z_r, common to all groups
        cols = [lin[:, None] + self.nodes[self.gid]]
        v_den = np.sqrt(2.0) * sigma * _Z if self.select else None
        if self.select:
            cols.append(lin[:, None] + v_den[None, :])
        a0 = np.hstack(cols) if self.select else cols[0]
        P_all = self.equilibrium(a0, bbar)
        self.P = P_all
        WP_all = self.Wv(P_all)
        idx_all = a0 + bbar * WP_all
        idx, P = idx_all[:, :Q], P_all[:, :Q]
        sa = self.s[:, None] * idx
        ell = -np.logaddexp(0.0, -sa)                                                          # log Lambda(s idx)
        log_prior = -np.log(sigma) - 0.5 * np.log(2 * np.pi) - 0.5 * (self.nodes / sigma) ** 2
        A = self.logc + log_prior + np.add.reduceat(ell, self.starts, axis=0)
        Amax = A.max(axis=1, keepdims=True)
        lse = Amax[:, 0] + np.log(np.exp(A - Amax).sum(axis=1))
        omega = np.exp(A - lse[:, None])                                                       # (G, Q)
        ll = float(lse.sum())
        # Selection: groups whose outcomes are all 0 or all 1 are dropped from the sample (as for the FE
        # estimator), so each group's likelihood is conditioned on a non-degenerate outcome:
        #   log L_g - log Pr_g,  Pr_g = int h_g(v) phi(v; 0, sigma^2) dv,  h = 1 - prod(1-P) - prod(P),
        # by Gauss-Hermite on the prior: Pr_g = sum_r (w_r / sqrt(pi)) h_g(sqrt(2) sigma z_r).
        if self.select:
            idx_d, P_d = idx_all[:, Q:], P_all[:, Q:]
            log_pi1 = np.add.reduceat(-np.logaddexp(0.0, -idx_d), self.starts, axis=0)         # (G, R)
            log_pi0 = np.add.reduceat(-np.logaddexp(0.0, idx_d), self.starts, axis=0)
            pi1, pi0 = np.exp(log_pi1), np.exp(log_pi0)
            h = np.maximum(1.0 - pi1 - pi0, 1e-300)
            wr = (_W / np.sqrt(np.pi))[None, :]
            Pr = (wr * h).sum(axis=1)                                                          # (G,)
            ll -= float(np.log(Pr).sum())
        self.last = {"omega": omega, "P": P}
        if not need_grad:
            return ll, None
        u = omega[self.gid] * (self.s[:, None] * expit(-sa))                                  # (n, Q)
        if self.select:
            # minus d log Pr_g / d idx_ir = -(w_r / sqrt(pi) / Pr_g) [pi0 P - pi1 (1 - P)]
            coef = (wr / Pr[:, None])[self.gid]
            u_d = -coef * (pi0[self.gid] * P_d - pi1[self.gid] * (1.0 - P_d))
            u = np.hstack([u, u_d])
        D = P_all * (1.0 - P_all)
        lam = u if self.lam is None or self.lam.shape != u.shape else self.lam
        scale = max(1.0, float(np.max(np.abs(u))))
        for _ in range(EQ_MAXIT):
            lam_new = u + bbar * D * self.WTv(lam)
            d = np.max(np.abs(lam_new - lam)) / scale
            lam = lam_new
            if not np.isfinite(d):
                break
            if d < ADJ_TOL:
                break
        else:
            raise _NonConvergence("adjoint fixed point did not converge")
        if not np.all(np.isfinite(lam)):
            raise _NonConvergence("adjoint fixed point did not converge")
        self.lam = lam
        lam_row = lam.sum(axis=1)                                                              # (n,)
        g = [float(np.sum(lam * WP_all))]                                                      # bbar
        g += list(self.x.T @ lam_row)                                                          # b
        g.append(float(lam_row.sum()))                                                         # c
        if self.cre:
            g += list(self.xbar.T @ lam_row)                                                   # pi
        # log sigma: the prior density at the fixed likelihood nodes, and (selection) the prior nodes,
        # which move with sigma: d v_r / d log sigma = v_r
        gs = float(np.sum(omega * (-1.0 + (self.nodes / sigma) ** 2)))
        if self.select:
            gs += float(np.sum(lam[:, Q:] * v_den[None, :]))
        g.append(gs)
        return ll, np.asarray(g, dtype=float)

    def fun(self, theta):
        try:
            ll, g = self.evaluate(theta)
        except _NonConvergence:
            self.P = None
            self.lam = None
            return np.inf, np.zeros_like(theta)
        if not np.isfinite(ll):
            return np.inf, np.zeros_like(theta)
        return -ll / self.n, -g / self.n

    def posterior_moments(self):
        om = self.last["omega"]
        m = (om * self.nodes).sum(axis=1)
        sd = np.sqrt(np.maximum((om * (self.nodes - m[:, None]) ** 2).sum(axis=1), 1e-12))
        return m, sd


def fit_structural_re(y, x_rest, FFk, invNF, gid, theta0, prop_mean, prop_sd, cre: bool,
                      gtol: float = 1e-6, maxiter: int = 500) -> Dict[str, Any]:
    """Structural RE (cre=False) or CRE (cre=True) logit of one cluster by maximum likelihood.
    theta0 = [bbar, b, c, (pi), log sigma]; prop_mean/prop_sd: initial proposal for v_g (e.g. the posterior
    of the plug-in RE). Returns coef, se (of bbar and b), sigma, pi, loglik, convergence information."""
    obj = StructuralRE(y, x_rest, FFk, invNF, gid, cre)
    obj.set_proposal(prop_mean, prop_sd)
    theta = np.asarray(theta0, dtype=float).copy()
    n_bfgs, rounds, ok_round = 0, 0, False
    res = None
    for rounds in range(1, MAX_ROUNDS + 1):
        res = minimize(obj.fun, theta, jac=True, method="BFGS", options={"gtol": gtol, "maxiter": maxiter})
        n_bfgs += int(res.nit)
        step = float(np.max(np.abs(res.x - theta)))
        theta = np.asarray(res.x, dtype=float)
        obj.evaluate(theta, need_grad=False)
        m, sd = obj.posterior_moments()
        obj.set_proposal(m, sd)
        if step < ROUND_TOL and rounds > 1:
            ok_round = True
            break
    ll, grad = obj.evaluate(theta)                         # final state, final proposal
    gmax = float(np.max(np.abs(grad / obj.n)))
    k = obj.k_x
    se_all = _se(obj, theta)
    out = {"coef": theta, "bbar": float(theta[0]), "b": theta[1:1 + k], "c": float(theta[1 + k]),
           "pi": theta[2 + k:2 + 2 * k] if cre else None, "sigma": float(np.exp(theta[-1])), "loglik": ll,
           "grad_max": gmax, "converged": bool((res is not None and res.success or gmax < 1e-5) and ok_round),
           "n_rounds": rounds, "n_iter": n_bfgs, "se": se_all[:1 + k],
           "mu_post": obj.posterior_moments()[0] + ((obj.xbar @ theta[2 + k:2 + 2 * k])[obj.starts] if cre else 0.0)}
    return out


def _se(obj: StructuralRE, x: np.ndarray) -> np.ndarray:
    k = len(x)
    H = np.empty((k, k))
    try:
        for j in range(k):
            h = 1e-5 * max(1.0, abs(x[j]))
            e = np.zeros(k)
            e[j] = h
            gp = obj.evaluate(x + e)[1]
            gm = obj.evaluate(x - e)[1]
            H[:, j] = (gp - gm) / (2 * h)
        info = -(H + H.T) / 2
        V = np.linalg.inv(info)
        d = np.diag(V)
        return np.where(d > 0, np.sqrt(np.abs(d)), np.nan)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError, _NonConvergence):
        return np.full(k, np.nan)
