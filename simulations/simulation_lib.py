import sys
import itertools
import numpy as np
import time
import cvxpy as cp 
import statsmodels.api as sm
from scipy.stats import norm
from scipy.sparse import block_diag, coo_matrix
import statsmodels.discrete.discrete_model as smd
from tqdm import tqdm
# suppress the warning
import warnings
warnings.filterwarnings("ignore")


# Data generating process
def logit(x):
    return 1/(1+np.exp(-x))
def log_logit(x):
    return np.log(logit(x))

def FF_DGP(G, k, maxNF = 10):
    # This function generates the FF matrix
    # k can be int (balanced) or array of length G (unbalanced group sizes)
    if isinstance(k, int):
        n_vec = np.full(G, k)
    else:
        n_vec = np.asarray(k)
    total = int(np.sum(n_vec))
    max_k = int(np.max(n_vec))
    FF = np.zeros((total, max_k))
    offset = 0
    for g in range(G):
        ng = int(n_vec[g])
        NF = np.random.choice(np.arange(0, maxNF), ng, replace=True)
        for i in range(ng):
            location = np.random.choice(np.arange(0, ng), NF[i], replace=False)
            FF[offset + i, location] = 1
            FF[offset + i, i] = 0
        FF[offset + i, ng:max_k] = 0  # zero-pad to max_k columns
        offset += ng
    return FF, n_vec

MU_DESIGNS = ("normal", "nonlinear", "quadratic", "scale", "scale_int", "factor_lin", "scale_fs")
FACTOR_DISTS = ("normal", "uniform", "tnorm2")
_TNORM2_SD = 0.8796256610342398   # sd of N(0, 1) truncated to [-2, 2] (scipy truncnorm(-2, 2).std())


def _group_factor(G, dist):
    """G draws of a mean-0, variance-1 group factor (2026-11-30)."""
    if dist == "normal":
        return np.random.normal(0, 1, G)
    if dist == "uniform":
        return np.random.uniform(-np.sqrt(3.0), np.sqrt(3.0), G)
    out = np.empty(0)                       # "tnorm2": N(0, 1) truncated to [-2, 2], rescaled
    while out.size < G:
        z = np.random.normal(0, 1, 2 * (G - out.size) + 8)
        out = np.concatenate([out, z[np.abs(z) <= 2.0]])
    return out[:G] / _TNORM2_SD


def DGP_NL(G, k, a0, cst, maxNF = 10, return_prob = False, gamma_x = 0.1, mu_design = "normal",
           scale_delta = 0.3, factor_dist = "normal", factor_sd = 1.0, exclude_self = False):
    """Generate one cluster of G groups from the social-interactions logit DGP.

    y_ig = 1{ a0[0] * (F p)_ig / N_ig + a0[1] * x1_ig + mu_g + cst + e_ig > 0 },
    e_ig ~ Logistic(0, 1), with p the equilibrium CCPs (fixed point of the
    same index without e).  Friendships: each i draws NF_i ~ U{0..maxNF-1},
    then min(NF_i, n_g - 1) members of its group uniformly without replacement
    (i itself may be drawn; self-links are then removed, so i has NF_i or
    NF_i - 1 friends).  exclude_self=True (2026-12-02): i draws
    from the n_g - 1 other members only, so i has exactly min(NF_i, n_g - 1)
    friends, as the paper's text says; the default False keeps the draw above
    and every earlier output bit-identical.  revision: the cap at n_g - 1 makes any group size
    n_g >= 1 work (previously n_g < maxNF - 1 raised ValueError); it is never
    binding when n_g >= maxNF, so those designs (all runners: maxNF=5,
    n_g >= 30) are bit-identical.

    Parameters
    ----------
    G : int                 number of groups in the cluster.
    k : int (Python or numpy) for balanced groups, or array (G,) of sizes.
    a0 : array (2,)         (peer effect, slope of x1).
    cst : float             intercept.
    maxNF : int             friends are drawn from {0, ..., maxNF-1}.
    return_prob : bool      also return the equilibrium CCPs p0.
    gamma_x : float         loading of the regressor on the group effect,
                            x1_ig = gamma_x * mu_g + u_ig, u_ig ~ N(0, 1)
                            ("quadratic": on a_g, see below).
                            Default 0.1 = original design.
    mu_design : str
        "normal" (default): mu_g ~ N(0, 1), drawn exactly as in the original
            code; with gamma_x=0.1 the random-draw sequence and every output
            are bit-identical to the pre-revision DGP_NL.
        "nonlinear": the group effect is a nonlinear function of the group's
            covariates, so a correlated-random-effects (Mundlak) model that is
            linear in the group mean of x1 is misspecified.  u_ig is drawn
            first; with ubar_g the group mean of u and n_g the group size,
                chi_g = (n_g * ubar_g**2 - 1) / sqrt(2)   (n_g ubar_g^2 ~ chi2(1),
                                                            so chi_g has mean 0, var 1)
                mu_g  = (chi_g + 0.5 * z_g) / sqrt(1.25),  z_g ~ N(0, 1),
            i.e. mean 0 and variance 1 as in the normal design (but right-skewed,
            skewness about 2.0), and x1_ig = gamma_x * mu_g + u_ig.  E[mu_g | ubar_g]
            is quadratic in ubar_g and Cov(mu_g, ubar_g) = 0.  Since
            xbar_g = gamma_x * mu_g + ubar_g with sd(ubar_g) = n_g^{-1/2}, the
            nonlinearity of E[mu_g | xbar_g] is strong only when gamma_x is small
            relative to n_g^{-1/2}: R^2 of mu_g on (1, xbar_g) vs a quartic in
            xbar_g is 0.00 vs 0.79 (gamma_x=0, n=50), 0.33 vs 0.39 (0.1, n=50),
            0.67 vs 0.68 (0.1, n=200), 0.81 vs 0.82 (0.3, n=50).
            Draw order: e (logistic), u (normal, total), z (normal, G), p0.
        "quadratic": the group effect is correlated with, and quadratic in, a
            group-level variable a_g that also drives the regressor, so a CRE
            (Mundlak) model linear in the group mean of x1 is misspecified even
            when that mean nearly reveals a_g:
                a_g, z_g ~ N(0, 1),  e_ig ~ N(0, 1)  (independent),
                mu_g  = (a_g + (a_g**2 - 1) / sqrt(2) + 0.5 * z_g) / sqrt(2.25),
                x1_ig = gamma_x * a_g + e_ig,
            so mu_g has mean 0, variance 1, Cov(mu_g, a_g) = 1/1.5 and
            E[mu_g | a_g] = (a_g + (a_g**2 - 1)/sqrt(2)) / 1.5.  R^2 of mu_g on
            (1, xbar_g) vs (1, xbar_g, xbar_g^2) at n=50: 0.41 vs 0.79
            (gamma_x=0.5) and 0.44 vs 0.86 (gamma_x=1); mu_g is right-skewed
            (skewness about 2.1).
            Draw order: e (logistic, total), a (normal, G), z (normal, G),
            e_ig (normal, total), p0.
        "scale" / "scale_int" (revision, 2026-11-30, factor-type covariate):
            two group factors shift the regressor, a_g its mean and b_g its
            within-group dispersion, and the group effect depends on both:
                a_g, b_g, e_ig ~ N(0, 1)  (independent),
                s_g   = exp(scale_delta * b_g - scale_delta**2)   (E[s_g^2] = 1),
                x1_ig = gamma_x * a_g + s_g * e_ig,
                mu_g  = (a_g + b_g) / sqrt(2)                 ("scale", mu_g ~ N(0, 1))
                mu_g  = (a_g + b_g + a_g * b_g) / sqrt(3)     ("scale_int", mean 0, var 1).
            Given (a_g, b_g) the x1_ig are i.i.d. N(gamma_x a_g, s_g^2), so the group
            mean of x1 reveals a_g and its within-group SD reveals b_g: a CRE
            (Mundlak) model in the group mean of x1 alone is misspecified.
            Draw order: e (logistic, total), a (normal, G), b (normal, G),
            e_ig (normal, total), p0.  scale_delta is used only by these designs.
        "scale_fs" (2026-11-30): as "scale", with factor_sd applied to both factors in mu_g:
                mu_g = (a_g + factor_sd * b_g) / sqrt(2)  (a_g already multiplied by factor_sd),
            so sd(mu_g) = factor_sd, while s_g uses the standardized b_g as in "scale".
        "factor_lin" (2026-11-30): as "scale" with mu_g = a_g and s_g = 1, i.e. the
            baseline design (x1_ig = gamma_x a_g + e_ig, mu_g = a_g) with the group
            factors drawn as in the scale designs (b_g is drawn and not used).
        factor_dist (scale, scale_int, factor_lin, scale_fs only): distribution of a_g and b_g,
            mean 0 and variance 1: "normal" (default), "uniform" on [-sqrt3, sqrt3], or
            "tnorm2", N(0, 1) truncated to [-2, 2] and rescaled (support +-2.27), so that
            the fixed effects have bounded support as in Assumption 1.
        factor_sd (same designs; 2026-11-30): standard deviation of a_g (a_g is multiplied by
            factor_sd after it is drawn; b_g is not), so with mu_g = a_g and x1 = gamma_x a_g + e
            the correlation of mu_g and x1_ig is gamma_x factor_sd / sqrt(gamma_x^2 factor_sd^2 + 1).

    Returns
    -------
    FF_ret (total, max n_g), y (total,), x (total, 2) = [peer average of p0, x1],
    [p0 (total,) if return_prob], n_vec (G,).
    """
    if mu_design not in MU_DESIGNS:
        raise ValueError(f"mu_design must be one of {MU_DESIGNS}, got {mu_design!r}")
    if isinstance(k, (int, np.integer)):
        n_vec = np.full(G, int(k))
    else:
        n_vec = np.asarray(k)
    total = int(np.sum(n_vec))

    # Generate friendship matrix per group and assemble block-diagonal
    FF_blocks = []
    for g in range(G):
        ng = int(n_vec[g])
        FF_g = np.zeros((ng, ng))
        NF_g = np.random.choice(np.arange(0, maxNF), ng, replace=True)
        for i in range(ng):
            if exclude_self:
                location = np.random.choice(np.delete(np.arange(0, ng), i), min(NF_g[i], ng - 1), replace=False)
            else:
                location = np.random.choice(np.arange(0, ng), min(NF_g[i], ng - 1), replace=False)
            FF_g[i, location] = 1
            FF_g[i, i] = 0
        FF_blocks.append(FF_g)
    # revision: one sparse block-diagonal with nonzeros only (was a chained
    # block_diag per group, O(G^2) copying, storing every zero of every block,
    # crashing for G == 1). FF has 0/1 entries and the CCPs are >= 0, so the
    # row sums in Friend @ p0 are bit-identical (same column order, only +0.0 dropped).
    Friend = block_diag([coo_matrix(FF_g) for FF_g in FF_blocks], format='csr')

    NF = np.sum(Friend, axis=1)
    if hasattr(NF, 'A1'):
        NF = NF.A1  # sparse sum returns a matrix
    NF = np.where(NF==0, 1, NF)
    invNF = 1.0 / NF
    # generate the data
    e = np.random.logistic(0, 1, total)
    if mu_design == "normal":
        mu = np.random.normal(0, 1, G)
        x1 = gamma_x * np.repeat(mu, n_vec) + np.random.normal(0, 1, total)
    elif mu_design == "nonlinear":  # (see docstring)
        u = np.random.normal(0, 1, total)
        n_float = n_vec.astype(float)
        ubar = np.bincount(np.repeat(np.arange(G), n_vec), weights=u, minlength=G) / n_float
        chi = (n_float * ubar ** 2 - 1.0) / np.sqrt(2.0)
        mu = (chi + 0.5 * np.random.normal(0, 1, G)) / np.sqrt(1.25)
        x1 = gamma_x * np.repeat(mu, n_vec) + u
    elif mu_design == "quadratic":  # (see docstring)
        a_g = np.random.normal(0, 1, G)
        z_g = np.random.normal(0, 1, G)
        e_x = np.random.normal(0, 1, total)
        mu = (a_g + (a_g ** 2 - 1.0) / np.sqrt(2.0) + 0.5 * z_g) / np.sqrt(2.25)
        x1 = gamma_x * np.repeat(a_g, n_vec) + e_x
    else:  # "scale" / "scale_int" / "factor_lin" (see docstring)
        if factor_dist not in FACTOR_DISTS:
            raise ValueError(f"factor_dist must be one of {FACTOR_DISTS}, got {factor_dist!r}")
        a_g = _group_factor(G, factor_dist)
        b_g = _group_factor(G, factor_dist)
        if factor_sd != 1.0:
            a_g = factor_sd * a_g
        e_x = np.random.normal(0, 1, total)
        if mu_design == "scale":
            mu = (a_g + b_g) / np.sqrt(2.0)
        elif mu_design == "scale_fs":
            mu = (a_g + factor_sd * b_g) / np.sqrt(2.0)
        elif mu_design == "scale_int":
            mu = (a_g + b_g + a_g * b_g) / np.sqrt(3.0)
        else:  # "factor_lin"
            mu = a_g
        if mu_design == "factor_lin":
            s_g = np.ones(G)
        else:
            s_g = np.exp(scale_delta * b_g - scale_delta ** 2)
        x1 = gamma_x * np.repeat(a_g, n_vec) + np.repeat(s_g, n_vec) * e_x
    maxiter = 100
    t2 = 0 
    p0 = np.random.uniform(0, 1, total)
    d = 1
    p1 = np.zeros(total)    
    while(d>1e-5):
        t2 +=1 
        if t2 > maxiter:
            break   
        else:
            p1 = logit(a0[0] * (Friend @ p0) * invNF + a0[1]*x1 + np.repeat(mu, n_vec) + cst)
            d = np.max(np.abs(p1-p0))
            p0 = p1
    y = (a0[0]*(Friend @ p0)*invNF + a0[1]*x1 + np.repeat(mu, n_vec) + cst + e > 0).astype(int)
    x = np.column_stack(((Friend @ p0) * invNF, x1))
    # Build FF_ret in original (G*k, k) format for backward compat:
    # vertically stack each group's T×T block (filled directly from the blocks;
    # the dense total x total Friend.toarray() is no longer formed)
    max_ng = int(np.max(n_vec))
    FF_ret = np.zeros((total, max_ng))
    offset = 0
    for g in range(G):
        ng = int(n_vec[g])
        FF_ret[offset:offset+ng, :ng] = FF_blocks[g]
        offset += ng
    if return_prob:
        return FF_ret, y, x, p0, n_vec
    return FF_ret, y, x, n_vec

# estimatation functions 
def PNL_est_FF(b_initial, y, X, n_vec, K, lam, R, tol, weights=None):
    # n_vec: array of group sizes (len=G).  For balanced, pass [T]*G.
    G = len(n_vec)
    p = X.shape[1]
    obs = int(np.sum(n_vec))
    pen = np.ones((G, K))
    sign_y=(2*y-1).reshape(-1,1)
    # generate a G*p*K matrix to store the coefficient
    b_out = b_initial
    a_out = np.zeros((K, p))
    c_out = np.zeros((G, 1))

    b_old = np.ones((G, p))
    a_old = np.zeros((1, p))

    # Group-specific penalty weights (√n scaling, normalized to mean 1)
    if weights is None:
        weights = np.ones(G)
    weights = np.asarray(weights, dtype=float)
    weights = np.clip(weights, 0.01, None)
    weights = weights / np.mean(weights * np.ones(G))

    # Build group indicator matrix R: (obs, G), R[i,g]=1 if i in group g
    R_mat = np.zeros((obs, G))
    offset = 0
    for g in range(G):
        ng = int(n_vec[g])
        R_mat[offset:offset + ng, g] = 1
        offset += ng

    mosek_opts = {
        'MSK_DPAR_INTPNT_CO_TOL_REL_GAP': 1e-4,
        'MSK_DPAR_INTPNT_CO_TOL_PFEAS': 1e-4,
        'MSK_DPAR_INTPNT_CO_TOL_DFEAS': 1e-4,
        'MSK_IPAR_NUM_THREADS': 1,
    }

    if K == 1:
        b = cp.Variable((1, p))
        c = cp.Variable((G, 1))
        cst = R_mat @ c
        indx = cp.multiply(cp.sum(cp.multiply(X, np.ones((obs, 1)) @ b), axis=1, keepdims=True) + cst, sign_y)
        Q = -cp.sum(indx-cp.logistic(indx)) / obs

        prob = cp.Problem(cp.Minimize(Q))
        prob.solve(solver=cp.MOSEK, verbose=False, mosek_params=mosek_opts)

        a_out = b.value
        b_out = b.value
        c_out = c.value

    else:
        b = cp.Variable((G, p))
        a = cp.Variable((1, p))
        c = cp.Variable((G, 1))
        penalty_out = cp.Parameter(G, nonneg=True)
        indx = cp.multiply(cp.sum(cp.multiply(X, R_mat @ b), axis=1, keepdims=True) + R_mat @ c, sign_y)
        Q = -cp.sum(indx-cp.logistic(indx))/obs
        pen_k = cp.norm(b - a, axis=1)
        penalty = penalty_out @ pen_k
        objective = cp.Minimize(Q + lam / G * penalty)

        prob = cp.Problem(objective)
        # revision (speed, bit-identical): if the penalty vector is
        # byte-identical to the one of the immediately preceding *successful*
        # solve, the MOSEK problem is identical (only penalty_out changes within
        # this call; MOSEK interior point, 1 thread, fresh task, no warm start),
        # so its solution is reused instead of re-solving. With zero starting
        # values this skips the zero-penalty solves at r = 0 for 0 < k < K-1.
        # Only the *preceding* solve is reused so the cvxpy variables a, b, c
        # (read after the k loop) hold exactly what a re-solve would leave.
        last_pen_bytes = None
        for r in range(R):
            for k in range(K):
                for kk in set(np.arange(K)) - {k}:
                    pen[:, kk] = np.linalg.norm(b_out[:, :, kk] - a_out[kk, :], axis=1)
                pen[:, k] = np.ones(G)
                pen_vec = np.prod(pen, axis=1) * weights
                penalty_out.value = pen_vec
                pen_bytes = pen_vec.tobytes()
                if last_pen_bytes is not None and pen_bytes == last_pen_bytes:
                    b_out[:, :, k] = b.value
                    a_out[k, :] = a.value
                    c_out = c.value
                    continue
                last_pen_bytes = None
                try:
                    prob.solve(solver=cp.MOSEK, verbose=False, mosek_params=mosek_opts)
                    if (a.value is None) or (b.value is None) or (c.value is None):
                        b_out[:, :, k] = b_out[:, :, k]
                        a_out[k, :] = a_out[k, :]
                        c_out = c_out
                    else:
                        b_out[:, :, k] = b.value
                        a_out[k, :] = a.value
                        c_out = c.value
                        last_pen_bytes = pen_bytes

                except Exception as exc:
                    # revision: keep the previous iterate as before, but say so
                    # (this also catches e.g. MOSEK licence errors).
                    msg = str(exc).replace("\n", " | ")
                    print(f"WARNING: PNL_est_FF: solve failed (K={K}, r={r}, k={k}); "
                          f"keeping previous iterate: {type(exc).__name__}: {msg}",
                          file=sys.stderr)
                    b_out[:, :, k] = b_out[:,:,k]
                    a_out[k, :] = a_out[k, :]
                    c_out = c_out
            if a.value is None:
                a_new = a_old+0.01
                b_new = b_old+0.01
            else:
                a_new = np.nan_to_num(a.value, nan=0.0)
                b_new = np.nan_to_num(b.value, nan=0.0)

            if criterion(a_old, a_new, b_old, b_new, tol) == 1:
                break

            a_old = a_new
            b_old = b_new
    return b_out, a_out, c_out

def criterion(a_old, a_new, b_old, b_new, tol):
    d = 0
    a_nominator = np.sum(np.abs(a_old - a_new))
    a_denominator = np.sum(np.abs(a_old)) + 0.001

    b_nominator = np.mean(np.abs(b_old - b_new))
    b_denominator = np.mean(np.abs(b_old)) + 0.001

    if ((a_nominator/a_denominator) < tol) & ((b_nominator/b_denominator) < tol):
        d = 1
    return d

def classify(b, a):
    # This function classify the coefficients into K groups
    G = b.shape[0]
    K = b.shape[2]
    # for each group g and each k, select l(k) such that the norm of b[g,:,l]-a[k,:] is the smallest, record the distance as d(g,k); then select the k with the smallest d(g,k) as the group of g
    group = np.zeros((G, K))
    for g in range(G):
        d = np.zeros((K, K))
        dlk = np.zeros(K)
        for k in range(K):
            for l in range(K):
                d[l, k] = np.linalg.norm(b[g, :, l] - a[k, :])
            # determine l(k) for each k
            l_k = np.argmin(d[:, k])
            dlk[k] = d[l_k, k]
        group[g, np.argmin(dlk)] = 1
    hat_b = group @ a
    return hat_b, group

def classify_a(a, a0):
    """Match estimated cluster centres to true ones, one-to-one.

    a : (K_est, p) estimated centres; a0 : (K_true, p) true centres.
    Returns group (K_est, K_true) of 0/1 with group[k, l] = 1 iff estimated
    cluster k is matched to true cluster l. revision: the matching is the
    one-to-one assignment of min(K_est, K_true) pairs minimising the total
    Euclidean distance sum ||a[k] - a0[l]|| (exhaustive search over
    permutations when max(K_est, K_true) <= 4, first minimum in lexicographic
    order; scipy.optimize.linear_sum_assignment otherwise). Unmatched
    estimated rows / true columns are all zero (align_confidence_intervals
    gives unmatched true clusters NaN). The previous version matched each
    estimated cluster to its nearest true cluster independently, which could
    map two estimated clusters to one true cluster and leave another true
    cluster unmatched; when that nearest-neighbour map was one-to-one it is
    also the optimal assignment, so the result is unchanged in that case
    (barring exact distance ties).
    """
    a = np.atleast_2d(np.asarray(a, dtype=float))
    a0 = np.atleast_2d(np.asarray(a0, dtype=float))
    K_est, K_true = a.shape[0], a0.shape[0]
    d = np.zeros((K_est, K_true))
    for k in range(K_est):
        for l in range(K_true):
            d[k, l] = np.linalg.norm(a[k, :] - a0[l, :])
    d = np.where(np.isnan(d), np.inf, d)   # NaN estimates are matched last
    group = np.zeros((K_est, K_true))
    if K_est == 0 or K_true == 0:
        return group
    if max(K_est, K_true) <= 4:
        best_pairs, best_cost = None, None
        if K_est <= K_true:
            # estimated k -> true perm[k]
            for perm in itertools.permutations(range(K_true), K_est):
                cost = sum(d[k, perm[k]] for k in range(K_est))
                if best_cost is None or cost < best_cost:
                    best_pairs, best_cost = [(k, perm[k]) for k in range(K_est)], cost
        else:
            # true l -> estimated perm[l]
            for perm in itertools.permutations(range(K_est), K_true):
                cost = sum(d[perm[l], l] for l in range(K_true))
                if best_cost is None or cost < best_cost:
                    best_pairs, best_cost = [(perm[l], l) for l in range(K_true)], cost
    else:
        from scipy.optimize import linear_sum_assignment
        finite = d[np.isfinite(d)]
        big = (finite.max() + 1.0) * 1e6 if finite.size else 1.0
        rows, cols = linear_sum_assignment(np.where(np.isfinite(d), d, big))
        best_pairs = list(zip(rows, cols))
    for k, l in best_pairs:
        group[k, l] = 1
    return group


def _matched_estimated_index(group_a):
    # For each true cluster l (column of group_a), the matched estimated
    # cluster, or -1 when the column does not contain exactly one 1.
    group_a = np.asarray(group_a)
    match = np.full(group_a.shape[1], -1, dtype=int)
    for l in range(group_a.shape[1]):
        nz = np.flatnonzero(group_a[:, l])
        if nz.size == 1:
            match[l] = int(nz[0])
    return match

def align_confidence_intervals(bootstrap_results, group_a):
    """
    对齐置信区间到真实参数位置
    
    Parameters:
    -----------
    bootstrap_results : dict
        包含confidence_intervals和original_estimates的bootstrap结果
    group_a : np.ndarray
        参数对齐矩阵 (K_est x K_true), from classify_a

    Returns:
    --------
    aligned_results : dict
        对齐后的置信区间结果

    revision: pure relabelling. True cluster l takes the arrays' rows and
    the confidence-interval entries (every key, values copied exactly) of the
    estimated cluster matched to it; a true cluster without exactly one match
    gets NaN rows and no confidence-interval entries (never cluster 0). The
    previous version multiplied by group_a (summing estimates when two
    estimated clusters shared a true cluster, spreading NaN) and rebuilt the
    bounds as est' + (ci - est), which added rounding noise.
    """
    K, p = bootstrap_results['original_estimates'].shape
    confidence_intervals = bootstrap_results['confidence_intervals']
    match = _matched_estimated_index(group_a)
    K_true = len(match)

    def _relabel(M):
        M = np.asarray(M)
        out = np.full((K_true, p), np.nan)
        for l_, k_ in enumerate(match):
            if k_ >= 0:
                out[l_, :] = M[k_, :]
        return out

    # 对齐原始估计
    post_beta_aligned = _relabel(bootstrap_results['original_estimates'])

    # 对齐 debiased estimator（如果存在）
    debiased_aligned = None
    if 'debiased_estimator' in bootstrap_results:
        debiased_aligned = _relabel(bootstrap_results['debiased_estimator'])

    # 对齐 bootstrap_median（如果存在）
    bootstrap_median_aligned = None
    if 'bootstrap_median' in bootstrap_results:
        bootstrap_median_aligned = _relabel(bootstrap_results['bootstrap_median'])

    # 对齐置信区间
    aligned_confidence_intervals = {}
    for k in range(K_true):
        original_k = match[k]
        if original_k < 0:
            continue   # unmatched true cluster: no interval (NaN downstream)
        for j in range(p):
            original_ci_key = f'beta_{original_k}_{j}'
            if original_ci_key in confidence_intervals:
                aligned_confidence_intervals[f'beta_{k}_{j}'] = dict(confidence_intervals[original_ci_key])

    result = {
        'confidence_intervals': aligned_confidence_intervals,
        'original_estimates': post_beta_aligned,
        'alpha': bootstrap_results['alpha'],
        'B': bootstrap_results['B']
    }
    
    # 添加对齐后的 debiased estimator 和 bootstrap median
    if debiased_aligned is not None:
        result['debiased_estimator'] = debiased_aligned
    if bootstrap_median_aligned is not None:
        result['bootstrap_median'] = bootstrap_median_aligned
    # revision: diagnostics are cluster-free counts; pass them through
    for key in ('diagnostics', 'diagnostics_point'):
        if key in bootstrap_results:
            result[key] = bootstrap_results[key]

    return result

def prob_est(y_l, X_l, FF_l):
    # This function estimate the probability of y=1 given X and FF
    # First-step NPL for one group (Algorithm 1 applied to group g). Column 1 of the
    # augmented design holds the peer average; the caller's initial value (a uniform
    # placeholder) only provides the starting CCPs.
    # revision: the peer average is now updated *before* each refit, so the
    # NPL fixed point is actually iterated. Previously the loop refitted on unchanged
    # data, found d == 0 and stopped after one pass.
    iter = 0
    d = 1
    X_l = np.column_stack((np.ones((len(y_l),1)), X_l))
    try:
        prob_fit = smd.Logit(y_l, X_l).fit(disp=0, maxiter=20)
        prob = prob_fit.predict(X_l).reshape((len(y_l),1))
    except:
        prob = np.random.uniform(0,1,len(y_l)).reshape((len(y_l),1))
    NF = np.sum(FF_l, axis=1)
    NF = np.where(NF==0, 1, NF)
    invNF = (1/NF).reshape((len(y_l),1))
    while (d >= 1e-5)&(iter < 100):
        iter = iter + 1
        X_l[:,1] = (FF_l@prob*invNF).reshape((len(y_l),))
        try:
            prob_fit = smd.Logit(y_l, X_l).fit(disp=0, maxiter=20)
            prob_new = prob_fit.predict(X_l).reshape((len(y_l),1))
        except:
            prob_new = prob
        d = np.max(np.abs(prob_new-prob))
        prob = prob_new
    prob = FF_l@prob*invNF
    return prob

def NP_est(b_initial, y, X, FF, n_vec, K, lam, R, tol, weights=None):
    # estimate the coefficients using PNL_est_FF
    # n_vec can be int (balanced) or array of group sizes
    if isinstance(n_vec, (int, np.integer)):  # revision: numpy ints too
        G_est = int(y.shape[0] / n_vec)
        n_vec_arr = np.full(G_est, n_vec)
    else:
        n_vec_arr = np.asarray(n_vec)
    b_K, a_K, c_K = PNL_est_FF(b_initial, y, X, n_vec_arr, K, lam, R, tol, weights=weights)
    return b_K, a_K, c_K



def _noop_callback(*args, **kwargs):
    # Passed as `callback` to the dummy-augmented Logit fits in hat_IC. The
    # statsmodels default callback, DiscreteModel._check_perfect_pred, only
    # issues a PerfectSeparationWarning in statsmodels 0.14.6 (its
    # raise_on_perfect_prediction is hard-set to False in __init__) and the
    # warning is ignored by this module, so skipping it does not change results.
    return None


def _logit_fe(y, X):
    # Logit on a dummy-augmented NPL design. The group dummies span the
    # constant, so hasconst=True skips statsmodels' implicit-constant search
    # (two SVD rank computations) while keeping its NaN/inf check;
    # check_rank=False skips a QR rank computation that only sets df_model.
    # Neither affects params / predict.
    return sm.Logit(y, X, hasconst=True, check_rank=False)


def _cluster_FF_matrix(FFk, sizes):
    # Block-diagonal friendship matrix of one estimated cluster from its rows
    # FFk of the padded (obs, max n_g) FF array; sizes = per-group sizes.
    # One group: the dense block (as before). Several groups: one sparse
    # block_diag of nonzeros only (CSR), built once. The previous chained
    # block_diag stored every zero of every block (O(G_k^2) copying); since FF
    # is 0/1 and the CCPs are >= 0, FF_matrix @ prob is bit-identical, and the
    # (I - J) matrix built in compute_APE has identical structure and values.
    sizes = [int(s) for s in sizes]
    if len(sizes) == 1:
        return FFk[0:sizes[0], :sizes[0]]
    blocks = []
    offset_k = 0
    for ng in sizes:
        blocks.append(coo_matrix(FFk[offset_k:offset_k + ng, :ng]))
        offset_k += ng
    return block_diag(blocks, format='csr')


def _new_npl_diag():
    return {'n_npl_loops': 0, 'n_bfgs_fallback': 0, 'n_npl_maxiter': 0,
            'n_separated_groups': 0, 'n_npl_with_separated': 0, 'n_all_separated': 0,
            'n_npl_iter': 0, 'n_fe_fits': 0, 'n_fast_fe_fallback': 0}


# Limits used by _fe_newton to declare a fit fragile (then statsmodels refits it).
_FE_COND_MAX = 1e10     # condition number of the p x p Schur complement
_FE_C_RATIO_MIN = 1e-10  # smallest / largest group weight sum


def _fe_newton(y, Z, offs, maxiter=100, tol=1e-8, ridge=1e-10):
    """Newton-Raphson MLE of the logit with regressors Z and group dummies.

    Same iteration as statsmodels' Logit(y, [Z, D]).fit(method='newton')
    (_fit_newton: start at 0; score and Hessian divided by N; ridge 1e-10
    added to the diagonal of the Hessian; stop when max |step| <= tol=1e-8 or
    after maxiter=100 steps), but the dummy block of the Hessian is diagonal
    and is eliminated through the p x p Schur complement: O(N p^2) per step
    instead of O(N (p+G)^2). Rows must be sorted by group; offs = group
    offsets (len G+1, all groups non-empty). Equal to statsmodels up to
    floating-point rounding.

    Returns (params (p+G,) = [coefficients on Z, group effects], predicted
    probabilities (N,)) or None when the fit is fragile -- maxiter reached,
    a non-finite value, a group weight sum <= _FE_C_RATIO_MIN * the largest,
    or a Schur complement with condition number >= _FE_COND_MAX, at any
    step or at the solution (where statsmodels inverts the unridged Hessian
    and raises if it is singular). The caller then refits with statsmodels so
    such fits are handled exactly as before.
    """
    n, m = Z.shape
    G = len(offs) - 1
    starts = offs[:-1]
    N = float(n)
    sizes = np.diff(offs)
    beta = np.zeros(m)
    alpha = np.zeros(G)
    eye_m = np.eye(m)

    def _blocks(beta, alpha, rdg):
        lin = Z @ beta + np.repeat(alpha, sizes)
        L = 1.0 / (1.0 + np.exp(-lin))
        w = L * (1.0 - L)
        r = y - L
        c = np.add.reduceat(w, starts) / N - rdg                     # (G,) dummy block
        MZD = np.add.reduceat(Z * w[:, None], starts, axis=0) / N     # (G, m)
        MZZ = (Z.T @ (Z * w[:, None])) / N - rdg * eye_m
        gZ = (Z.T @ r) / N
        gD = np.add.reduceat(r, starts) / N
        return L, c, MZD, MZZ, gZ, gD

    def _ok(c, S):
        if not (np.all(np.isfinite(c)) and np.all(np.isfinite(S))):
            return False
        cmax = np.max(c)
        if not (cmax > 0 and np.min(c) > _FE_C_RATIO_MIN * cmax):
            return False
        return np.linalg.cond(S) < _FE_COND_MAX

    iterations = 0
    step_max = np.inf
    while iterations < maxiter and step_max > tol:
        L, c, MZD, MZZ, gZ, gD = _blocks(beta, alpha, ridge)
        MZD_c = MZD / c[:, None]
        S = MZZ - MZD.T @ MZD_c
        if not _ok(c, S):
            return None
        d_beta = np.linalg.solve(S, gZ - MZD_c.T @ gD)
        d_alpha = (gD - MZD @ d_beta) / c
        beta = beta + d_beta
        alpha = alpha + d_alpha
        step_max = max(np.max(np.abs(d_beta)), np.max(np.abs(d_alpha)))
        if not np.isfinite(step_max):
            return None
        iterations += 1
    if iterations == maxiter:
        return None
    # statsmodels then inverts the (unridged) Hessian at the solution
    L, c, MZD, MZZ, gZ, gD = _blocks(beta, alpha, 0.0)
    if not _ok(c, MZZ - MZD.T @ (MZD / c[:, None])) or not np.all(np.isfinite(L)):
        return None
    return np.concatenate([beta, alpha]), L


def _npl_core(yk, Xk, FF_matrix, invNFk, X_fixed, diag, init_maxiter, init_fallback,
              sizes=None, fast_fe=False):
    # Post-classification NPL loop of one cluster (Algorithm 1), exactly the
    # loop hat_IC has always run. Design of each refit:
    # [peer term FF P / N, X_fixed] with X_fixed = [X_rest, group dummies].
    # init_fallback: point estimation replaces a failing initial logit by the
    # clipped sample mean; the bootstrap lets it raise (draw dropped).
    # fast_fe: each refit by _fe_newton; a fit it flags as
    # fragile is redone by the statsmodels path below (Newton, BFGS fallback).
    # Returns (prob (n,1), final design Xk_new, params of the last refit).
    n = len(yk)
    if init_fallback:
        try:
            prob_fit = sm.Logit(yk, Xk).fit(disp=0, maxiter=init_maxiter)
            prob = prob_fit.predict(Xk).reshape((n, 1))
        except Exception:
            prob = np.clip(np.mean(yk) * np.ones((n, 1)), 0.01, 0.99)
    else:
        prob_fit = sm.Logit(yk, Xk).fit(disp=0, maxiter=init_maxiter)
        prob = prob_fit.predict(Xk).reshape((n, 1))
    if fast_fe:
        n_common = X_fixed.shape[1] - len(sizes)       # p - 1 (X_rest)
        X_rest = X_fixed[:, :n_common]
        offs = np.concatenate([[0], np.cumsum(np.asarray(sizes, dtype=int))])
        y_f = np.asarray(yk, dtype=float)
        peer = FF_matrix @ prob * invNFk
        d = 1
        iter = 0
        while(d>=1e-5)&(iter<100):
            iter = iter + 1
            diag['n_fe_fits'] += 1
            res = _fe_newton(y_f, np.hstack([peer, X_rest]), offs)
            if res is None:
                diag['n_fast_fe_fallback'] += 1
                Xk_new = np.hstack([peer, X_fixed])
                try:
                    prob_fit = _logit_fe(yk, Xk_new).fit(disp=0, maxiter=100, method='newton',
                                                         callback=_noop_callback)
                except Exception:
                    diag['n_bfgs_fallback'] += 1
                    prob_fit = _logit_fe(yk, Xk_new).fit(disp=0, maxiter=100, method='bfgs',
                                                         callback=_noop_callback)
                params = np.asarray(prob_fit.params)
                prob_new = prob_fit.predict(Xk_new).reshape((n, 1))
            else:
                params, L = res
                prob_new = L.reshape((n, 1))
            d = np.max(np.abs(prob_new - prob))
            prob = prob_new
            peer = FF_matrix @ prob * invNFk
        Xk_new = np.hstack([peer, X_fixed])
    else:
        Xk_new = np.hstack([FF_matrix @ prob * invNFk, X_fixed])
        d = 1
        iter = 0
        while(d>=1e-5)&(iter<100):
            iter = iter + 1
            diag['n_fe_fits'] += 1
            try:
                prob_fit = _logit_fe(yk, Xk_new).fit(disp=0, maxiter=100, method='newton',
                                                     callback=_noop_callback)
            except Exception:
                diag['n_bfgs_fallback'] += 1
                prob_fit = _logit_fe(yk, Xk_new).fit(disp=0, maxiter=100, method='bfgs',
                                                     callback=_noop_callback)
            prob_new = prob_fit.predict(Xk_new).reshape((n, 1))
            d = np.max(np.abs(prob_new - prob))
            prob = prob_new
            Xk_new = np.hstack([FF_matrix @ prob * invNFk, X_fixed])
        params = prob_fit.params
    diag['n_npl_loops'] += 1
    diag['n_npl_iter'] += iter
    if d >= 1e-5:  # stopped by the 100-iteration cap
        diag['n_npl_maxiter'] += 1
    return prob, Xk_new, params


def _npl_fit_cluster(yk, Xk, FF_matrix, invNFk, X_fixed, sizes, p, diag,
                     init_maxiter, init_fallback, drop_separated, all_separated,
                     fast_fe=False):
    """NPL for one cluster with the revised treatment of separated groups.

    A group whose y are all 0 (all 1) has no finite fixed-effect MLE
    (mu_g -> -inf (+inf)); its rows add nothing to the profile likelihood of
    the other parameters but make the Newton Hessian singular. With
    drop_separated such groups are left out of the whole NPL (initial logit and
    every refit, as in empirical_core._npl_fit); their fixed effect is +/-inf
    and their CCPs 1/0 (the limit of the MLE). With no separated group the
    computation is exactly the previous one. If every group is separated,
    all_separated='fit' runs the previous full-design NPL (point estimate) and
    'raise' raises ValueError (bootstrap: the draw is dropped).

    fast_fe: refits by _fe_newton (see _npl_core).

    Returns dict(prob (n,1), Xk_new (n, p+G_k) final design, params (p+G_k,)
    of the last refit (fixed effects of dropped groups not included), beta
    (p,), lin (n,) linear index with +/-inf for separated groups, or None when
    the full design was fitted, in which case the linear index is
    Xk_new @ params as before).
    """
    sizes = np.asarray(sizes, dtype=int)
    n = len(yk)
    offs = np.concatenate([[0], np.cumsum(sizes)])
    y_sums = np.array([np.sum(np.asarray(yk, dtype=float)[offs[g]:offs[g + 1]])
                       for g in range(len(sizes))]) if np.any(sizes == 0) else \
        np.add.reduceat(np.asarray(yk, dtype=float), offs[:-1])
    y_means = y_sums / np.maximum(sizes, 1)
    separated = (sizes > 0) & ((y_means == 0) | (y_means == 1))
    n_sep = int(separated.sum())
    diag['n_separated_groups'] += n_sep
    if drop_separated and 0 < n_sep == len(sizes):
        diag['n_all_separated'] += 1
        if all_separated == 'raise':
            raise ValueError("every group of the cluster has all-0 or all-1 outcomes")
        print("WARNING: hat_IC: every group of a cluster has all-0 or all-1 outcomes; "
              "fitting the full design as before", file=sys.stderr)
    fast_fe = bool(fast_fe) and bool(np.all(sizes > 0))
    if not drop_separated or n_sep == 0 or n_sep == len(sizes):
        prob, Xk_new, params = _npl_core(yk, Xk, FF_matrix, invNFk, X_fixed, diag,
                                         init_maxiter, init_fallback, sizes, fast_fe)
        return {'prob': prob, 'Xk_new': Xk_new, 'params': params, 'beta': params[:p], 'lin': None}

    diag['n_npl_with_separated'] += 1
    keep_g = ~separated
    keep = np.repeat(keep_g, sizes)
    cols = np.concatenate([np.ones(X_fixed.shape[1] - len(sizes), dtype=bool), keep_g])
    FF_sub = FF_matrix[keep][:, keep] if hasattr(FF_matrix, 'tocsr') else FF_matrix[np.ix_(keep, keep)]
    yk_arr = np.asarray(yk)
    prob_s, Xk_new_s, params = _npl_core(yk_arr[keep], Xk[keep], FF_sub, invNFk[keep],
                                         X_fixed[keep][:, cols], diag, init_maxiter, init_fallback,
                                         sizes[keep_g], fast_fe)
    prob = yk_arr.astype(float).reshape((n, 1)).copy()   # separated groups: CCP = y (0 or 1)
    prob[keep] = prob_s
    lin = np.where(np.repeat(y_means > 0.5, sizes), np.inf, -np.inf)
    lin[keep] = Xk_new_s @ params
    Xk_new = np.hstack([FF_matrix @ prob * invNFk, X_fixed])
    return {'prob': prob, 'Xk_new': Xk_new, 'params': params, 'beta': params[:p], 'lin': lin}


def hat_IC(y, X, FF, T, group, K, rho, bootstrap=False, B=500, alpha=0.05, n_vec=None,
           drop_separated=True, fast_fe=True):
    """Post-classification NPL estimation, IC, APEs and (optionally) bootstrap.

    Returns (IC, post_beta_est) when bootstrap=False, else
    (IC, post_beta_est, bootstrap_results). revision: bootstrap_results also
    contains 'diagnostics' (n_valid, n_failed, n_bfgs_fallback, n_npl_maxiter,
    n_npl_loops, n_separated_groups, n_npl_with_separated, n_all_separated,
    failure_types for the bootstrap NPL fits) and 'diagnostics_point' (the
    same NPL counts for the point-estimation loops), and each
    confidence_intervals['beta_k_j'] entry has 'naive_ci_lower'/'naive_ci_upper'
    = estimate -/+ z_{1-alpha/2} * bootstrap_std.

    drop_separated (default True): groups whose y are all 0 or
    all 1 are left out of the NPL refits (fixed effect -/+inf, CCPs 0/1, the
    limit of the MLE) instead of making the Newton Hessian singular; see
    _npl_fit_cluster. Results are unchanged for clusters/draws without such
    groups. drop_separated=False restores the previous treatment.

    fast_fe (default True): each NPL refit (logit on the peer
    term, X_rest and the group dummies) is solved by _fe_newton, the same
    Newton iteration as statsmodels with the diagonal dummy block eliminated
    (p x p Schur complement), O(N p^2) instead of O(N (p+G_k)^2) per step.
    Results agree with the statsmodels path up to floating-point rounding;
    fits _fe_newton flags as fragile (maxiter, non-finite, near-singular
    Hessian) are refitted by the statsmodels path, so their handling (Newton,
    BFGS fallback, failures) is unchanged. fast_fe=False gives the statsmodels
    path for every refit (bit-identical to the previous code).
    """
    obs = y.shape[0]
    p = X.shape[1]
    post_beta_est = np.zeros((K,p))
    likelihood = np.zeros(K)
    ape_est = {'APE_partial': {}, 'APE_total': {}, 'social_multiplier': {}}
    
    # Compute group offsets for balanced/unbalanced indexing
    if n_vec is None:
        n_vec_arr = np.full(int(obs / T), T) if T > 0 else np.array([obs])
    else:
        n_vec_arr = np.asarray(n_vec)
    G = len(n_vec_arr)
    group_offsets = np.concatenate([[0], np.cumsum(n_vec_arr)])
    # T_bal = T (for APE: balanced case uses T as group size; unbalanced uses n_vec per group)
    T_bal = T if n_vec is None else None
    
    # Store all necessary information for bootstrap
    bootstrap_info = {}
    # revision: NPL diagnostics (counts only; returned when bootstrap=True)
    diag_point = _new_npl_diag()

    for k in range(K):
        this_group = np.where(group[:, k]==1)[0]
        # Compute total observations for this cluster
        n_this_group = int(np.sum(n_vec_arr[this_group]))
        if n_this_group < 1:
            continue
            
        idk = np.zeros(obs, dtype=bool)
        for g in this_group:
            g0 = group_offsets[g]
            g1 = group_offsets[g + 1]
            idk[g0:g1] = True
        yk = y[idk]
        Xk = X[idk, :]
        FFk = FF[idk, :]
        NFk = np.sum(FFk, axis=1)
        NFk = np.where(NFk==0, 1, NFk)
        invNFk = (1/NFk).reshape((n_this_group,1))
        # construct the diagonal FF matrix with variable per-group sizes
        FF_matrix = _cluster_FF_matrix(FFk, n_vec_arr[this_group])
        # add dummy variable for each group (variable sizes)
        dummy = np.zeros((n_this_group, len(this_group)))
        d_offset = 0
        for gi, g in enumerate(this_group):
            ng = int(n_vec_arr[g])
            dummy[d_offset:d_offset+ng, gi] = 1
            d_offset += ng
        # Columns 1: of the NPL design never change: [X_rest (p-1 cols), dummies]
        X_fixed = np.column_stack((Xk[:, 1:], dummy))
        # initial logit + NPL loop (separated groups: see _npl_fit_cluster)
        npl = _npl_fit_cluster(yk, Xk, FF_matrix, invNFk, X_fixed, n_vec_arr[this_group], p,
                               diag_point, init_maxiter=50, init_fallback=True,
                               drop_separated=drop_separated, all_separated='fit',
                               fast_fe=fast_fe)
        prob, Xk_new, params_k = npl['prob'], npl['Xk_new'], npl['params']

        post_beta_est[k, :] = npl['beta']
        
        # Compute APE for this cluster using converged CCPs
        # For unbalanced, pass the per-group sizes to compute_APE
        ng_vec_cluster = n_vec_arr[this_group]
        ape_cluster = compute_APE(FF_matrix, prob.flatten(), post_beta_est[k, :], T, ng_vec_cluster)
        for key in ['APE_partial', 'APE_total', 'social_multiplier']:
            ape_est[key][k] = ape_cluster[key]
        
        # Store all necessary information for bootstrap
        if bootstrap:
            bootstrap_info[k] = {
                'this_group': this_group,
                'n_this_group': n_this_group,
                'idk': idk,
                'Xk_new': Xk_new.copy(),  # Final Xk_new after convergence
                'FF_matrix': FF_matrix,
                'invNFk': invNFk,
                'dummy': dummy,
                # For generating bootstrap y (+/-inf for separated groups)
                'linear_pred': Xk_new @ params_k if npl['lin'] is None else npl['lin'],
                'params': params_k,  # params of the last NPL refit
                'Xk': Xk,            # X[idk, :] (invariant across bootstrap draws)
                'X_fixed': X_fixed,  # invariant columns 1: of the NPL design
                'sizes': n_vec_arr[this_group],
                'lin_separated': npl['lin'],  # None unless groups were dropped
            }

        sign_yk = (2 * yk - 1).reshape((len(yk),))
        if npl['lin'] is None:
            likelihood[k] = -np.sum(log_logit(sign_yk*(Xk_new @ params_k)))
        else:  # separated groups contribute log(1) = 0 (limit of the MLE)
            likelihood[k] = -np.sum(log_logit(sign_yk*npl['lin']))
    
    # Compute weighted APE: delta_0 = sum_k (G_k / G) * delta_k
    group_counts = group.sum(axis=0).astype(float)
    group_weights = group_counts / group_counts.sum()
    weighted_ape_est = {}
    p_val = post_beta_est.shape[1]
    for atype in ['APE_partial', 'APE_total']:
        weighted_ape_est[atype] = {}
        for d in range(p_val):
            w_sum = 0.0
            for k in range(K):
                if k in ape_est.get(atype, {}):
                    w_sum += group_weights[k] * ape_est[atype][k].get(d, 0.0)
            weighted_ape_est[atype][d] = w_sum
    
    # calculate the log likelihood and IC
    log_likelihood = np.sum(likelihood)/obs
    IC = 2 * log_likelihood + rho * p * (K-1)
    
    # Perform parametric bootstrap if requested
    if bootstrap:
        print(f"Starting parametric bootstrap with {B} replications...")
        bootstrap_delta_k = []  # List to store only valid bootstrap coefficient samples
        ape_bootstrap_list = []  # List to store APE for each valid bootstrap rep
        weighted_ape_bootstrap_list = []  # weighted APE per bootstrap rep
        valid_count = 0
        diag_boot = _new_npl_diag()
        failure_types = {}  # exception type name -> number of dropped draws

        # Linear index used to generate bootstrap y: the same for every draw,
        # so computed once (same expression on the same stored arrays).
        # Xk_new already contains the converged peer term and all other regressors
        # (columns: [peer_term, X_rest (p-1 cols), dummy cols]). Groups separated
        # in the point estimate have index +/-inf, so they are all-1/all-0 in
        # every draw.
        lin_star_k = {}
        for k in bootstrap_info:
            info = bootstrap_info[k]
            if info['lin_separated'] is None:
                lin_star = info['Xk_new'] @ info['params']
            else:
                lin_star = info['lin_separated']
            lin_star_k[k] = lin_star.reshape((info['n_this_group'], 1))

        for b in range(B):
            if b % 10 == 0:
                print(f"Bootstrap iteration {b}/{B}, valid samples so far: {valid_count}")
            
            # Simulate bootstrap data using structural fixed-point generation
            y_bootstrap = np.zeros_like(y)
            
            for k in range(K):
                if k not in bootstrap_info:
                    continue
                
                info = bootstrap_info[k]
                n_k = info['n_this_group']
                # Generate bootstrap responses directly using stored Xk_new
                eps = np.random.logistic(0, 1, n_k).reshape((n_k, 1))
                y_bootstrap[info['idk']] = (lin_star_k[k] - eps > 0).astype(int).reshape((n_k,))
            
            # Re-estimate parameters using stored information and same iterative procedure
            post_beta_est_bootstrap = np.zeros((K, p))
            ape_bootstrap_rep = {'APE_partial': {}, 'APE_total': {}, 'social_multiplier': {}}
            estimation_success = True  # Track if all estimations succeed
            
            for k in range(K):
                if k not in bootstrap_info:
                    continue
                
                # Use all stored information
                info = bootstrap_info[k]
                yk_bootstrap = y_bootstrap[info['idk']]
                n_k = info['n_this_group']
                FF_matrix = info['FF_matrix']
                invNFk = info['invNFk']
                Xk = info['Xk']            # = X[info['idk'], :]
                X_fixed = info['X_fixed']  # = [Xk[:, 1:], dummy]

                try:
                    # Initial fit (maxiter=20) + the same iterative procedure;
                    # separated groups: see _npl_fit_cluster
                    npl_b = _npl_fit_cluster(yk_bootstrap, Xk, FF_matrix, invNFk, X_fixed,
                                             info['sizes'], p, diag_boot, init_maxiter=20,
                                             init_fallback=False, drop_separated=drop_separated,
                                             all_separated='raise', fast_fe=fast_fe)
                    prob = npl_b['prob']

                    post_beta_est_bootstrap[k, :] = npl_b['beta']

                    # Compute APE for this bootstrap replication
                    ape_bk = compute_APE(FF_matrix, prob.flatten(), post_beta_est_bootstrap[k, :], T)
                    ape_bootstrap_rep['APE_partial'][k] = ape_bk['APE_partial']
                    ape_bootstrap_rep['APE_total'][k] = ape_bk['APE_total']
                    ape_bootstrap_rep['social_multiplier'][k] = ape_bk['social_multiplier']

                except Exception as exc:
                    # If estimation fails, skip this bootstrap sample
                    # (the failure type is counted)
                    name = type(exc).__name__
                    failure_types[name] = failure_types.get(name, 0) + 1
                    estimation_success = False
                    break
            
            # Only store this bootstrap sample if all estimations succeeded
            if estimation_success:
                bootstrap_delta_k.append(post_beta_est_bootstrap)
                ape_bootstrap_list.append(ape_bootstrap_rep)
                # Weighted APE for this bootstrap rep
                w_ape_b = {'APE_partial': {}, 'APE_total': {}}
                for atype in ['APE_partial', 'APE_total']:
                    for d in range(p_val):
                        w_sum = 0.0
                        for k in range(K):
                            if k in ape_bootstrap_rep.get(atype, {}):
                                w_sum += group_weights[k] * ape_bootstrap_rep[atype][k].get(d, 0.0)
                        w_ape_b[atype][d] = w_sum
                weighted_ape_bootstrap_list.append(w_ape_b)
                valid_count += 1
        
        # Convert list to array
        if valid_count == 0:
            bootstrap_delta_k = np.array([], dtype=float).reshape(0, K, p)
        else:
            bootstrap_delta_k = np.array(bootstrap_delta_k)  # shape: (valid_count, K, p)
        # revision: one line (the valid_count == 0 line lacked its f prefix)
        print(f"Bootstrap completed. Valid samples: {valid_count}/{B}"
              + (" (returning NaN CIs)" if valid_count == 0 else ""))
        
        conf_intervals = {}
        bootstrap_beta_median = np.zeros((K, p))
        debiased_estimator = np.full((K, p), np.nan)
        if valid_count > 0:
            bootstrap_beta_median = np.median(bootstrap_delta_k - post_beta_est, axis=0)
            debiased_estimator = post_beta_est - bootstrap_beta_median
        
        # Calculate confidence intervals
        confidence_intervals = {}
        z_crit = norm.ppf(1 - alpha / 2)
        if valid_count >= 5:
            for k in range(K):
                for j in range(p):
                    bootstrap_diffs = bootstrap_delta_k[:, k, j] - post_beta_est[k, j]
                    q_lower = np.percentile(bootstrap_diffs, 100 * alpha / 2)
                    q_upper = np.percentile(bootstrap_diffs, 100 * (1 - alpha / 2))
                    ci_lower = post_beta_est[k, j] - q_upper
                    ci_upper = post_beta_est[k, j] - q_lower
                    bootstrap_std = np.std(bootstrap_delta_k[:, k, j])
                    confidence_intervals[f'beta_{k}_{j}'] = {
                        'estimate': post_beta_est[k, j],
                        'ci_lower': ci_lower,
                        'ci_upper': ci_upper,
                        'bootstrap_std': bootstrap_std,
                        # revision: uncorrected Wald interval around the
                        # original (not debiased) estimate, bootstrap s.e.
                        'naive_ci_lower': post_beta_est[k, j] - z_crit * bootstrap_std,
                        'naive_ci_upper': post_beta_est[k, j] + z_crit * bootstrap_std,
                    }
        
        # Compute APE confidence intervals from bootstrap distribution
        ape_confidence_intervals = {}
        for atype in ['APE_partial', 'APE_total']:
            for k in range(K):
                for d in range(p):
                    # Collect bootstrap APE values for this (k, d, atype)
                    ape_vals = []
                    for rep in ape_bootstrap_list:
                        if k in rep.get(atype, {}):
                            ape_vals.append(rep[atype][k].get(d, np.nan))
                    ape_vals = np.array(ape_vals)
                    ape_vals = ape_vals[np.isfinite(ape_vals)]
                    
                    if len(ape_vals) < 5:
                        continue
                    
                    # Point estimate APE (from original estimation)
                    ape_point = ape_est.get(atype, {}).get(k, {}).get(d, np.nan)
                    
                    # Bootstrap differences for percentile CI
                    ape_diffs = ape_vals - ape_point
                    q_lower = np.percentile(ape_diffs, 100 * alpha / 2)
                    q_upper = np.percentile(ape_diffs, 100 * (1 - alpha / 2))
                    
                    ci_lower = ape_point - q_upper
                    ci_upper = ape_point - q_lower
                    
                    ape_confidence_intervals[f'ape_{atype}_{k}_{d}'] = {
                        'estimate': ape_point,
                        'ci_lower': ci_lower,
                        'ci_upper': ci_upper,
                        'bootstrap_std': np.std(ape_vals),
                        'bootstrap_n': len(ape_vals),
                    }
        
        # Compute debiased APE from bootstrap distribution
        # debiased_ape = ape_point - median(ape_bootstrap - ape_point)
        debiased_ape = {'APE_partial': {}, 'APE_total': {}}
        for atype in ['APE_partial', 'APE_total']:
            for k in range(K):
                debiased_ape[atype][k] = {}
                for d in range(p):
                    ape_vals = []
                    for rep in ape_bootstrap_list:
                        if k in rep.get(atype, {}):
                            ape_vals.append(rep[atype][k].get(d, np.nan))
                    ape_vals = np.array(ape_vals)
                    ape_vals = ape_vals[np.isfinite(ape_vals)]
                    ape_point = ape_est.get(atype, {}).get(k, {}).get(d, np.nan)
                    if len(ape_vals) >= 5 and np.isfinite(ape_point):
                        ape_diffs = ape_vals - ape_point
                        median_bias = np.median(ape_diffs)
                        debiased_ape[atype][k][d] = ape_point - median_bias
                    else:
                        debiased_ape[atype][k][d] = np.nan

        # --- Weighted APE: CI and debiased ---
        weighted_ape_conf_intervals = {}
        weighted_debiased_ape = {'APE_partial': {}, 'APE_total': {}}
        for atype in ['APE_partial', 'APE_total']:
            weighted_debiased_ape[atype] = {}
            for d in range(p_val):
                w_vals = []
                for rep in weighted_ape_bootstrap_list:
                    w_vals.append(rep.get(atype, {}).get(d, np.nan))
                w_vals = np.array(w_vals)
                w_vals = w_vals[np.isfinite(w_vals)]
                w_point = weighted_ape_est.get(atype, {}).get(d, np.nan)
                if len(w_vals) >= 5:
                    w_diffs = w_vals - w_point
                    ql = np.percentile(w_diffs, 100 * alpha / 2)
                    qu = np.percentile(w_diffs, 100 * (1 - alpha / 2))
                    cilo = w_point - qu
                    cihi = w_point - ql
                    weighted_ape_conf_intervals[f'weighted_{atype}_{d}'] = {
                        'estimate': w_point, 'ci_lower': cilo, 'ci_upper': cihi,
                        'bootstrap_std': np.std(w_vals), 'bootstrap_n': len(w_vals)}
                    weighted_debiased_ape[atype][d] = w_point - np.median(w_diffs)
                else:
                    weighted_debiased_ape[atype][d] = np.nan

        # Return confidence intervals and debiased estimator
        bootstrap_results = {
            'confidence_intervals': confidence_intervals,
            'original_estimates': post_beta_est,
            'debiased_estimator': debiased_estimator,
            'bootstrap_median': bootstrap_beta_median,
            'alpha': alpha,
            'B': B,
            'valid_samples': valid_count,
            'ape_est': ape_est,
            'ape_debiased': debiased_ape,
            'ape_confidence_intervals': ape_confidence_intervals,
            'weighted_ape_est': weighted_ape_est,
            'weighted_ape_debiased': weighted_debiased_ape,
            'weighted_ape_confidence_intervals': weighted_ape_conf_intervals,
            'group_weights': group_weights,
            # revision: bootstrap / NPL diagnostics (counts)
            'diagnostics': {
                'n_valid': int(valid_count),
                'n_failed': int(B - valid_count),   # draws dropped: estimation failed
                'n_bfgs_fallback': int(diag_boot['n_bfgs_fallback']),
                'n_npl_maxiter': int(diag_boot['n_npl_maxiter']),
                'n_npl_loops': int(diag_boot['n_npl_loops']),
                # separated groups (all-0/all-1 y) summed over draws x clusters,
                # NPL loops that dropped >= 1 group, clusters with every group
                # separated (draw dropped, counted in failure_types as ValueError)
                'n_separated_groups': int(diag_boot['n_separated_groups']),
                'n_npl_with_separated': int(diag_boot['n_npl_with_separated']),
                'n_all_separated': int(diag_boot['n_all_separated']),
                'failure_types': dict(failure_types),  # exception name -> dropped draws
                # NPL iterations, fixed-effect logit refits, refits that
                # fast_fe handed back to statsmodels (fragile fits)
                'n_npl_iter': int(diag_boot['n_npl_iter']),
                'n_fe_fits': int(diag_boot['n_fe_fits']),
                'n_fast_fe_fallback': int(diag_boot['n_fast_fe_fallback']),
            },
            'diagnostics_point': {k_: int(v_) for k_, v_ in diag_point.items()},
        }
        print(f"Bootstrap diagnostics: valid={valid_count}/{B}, failed={B - valid_count} {failure_types}, "
              f"bfgs_fallback={diag_boot['n_bfgs_fallback']}, "
              f"npl_maxiter={diag_boot['n_npl_maxiter']}/{diag_boot['n_npl_loops']} NPL loops, "
              f"separated groups={diag_boot['n_separated_groups']}, "
              f"fast_fe->statsmodels {diag_boot['n_fast_fe_fallback']}/{diag_boot['n_fe_fits']} refits; "
              f"point estimate: bfgs_fallback={diag_point['n_bfgs_fallback']}, "
              f"npl_maxiter={diag_point['n_npl_maxiter']}/{diag_point['n_npl_loops']}, "
              f"separated groups={diag_point['n_separated_groups']}")

        print("Parametric bootstrap completed.")
        return IC, post_beta_est, bootstrap_results
    else:
        return IC, post_beta_est


def compute_APE(FF_block, prob, beta_hat, T, group_sizes=None):
    """
    Compute Average Partial Effects for one cluster.

    APE definitions:
      - Partial APE: derivative of choice probability w.r.t. covariate,
        holding CCPs (P) fixed.  APE_partial^(d) = mean_i [Lambda'_i * beta^(d)].
      - Total APE: derivative allowing CCPs to re-equilibrate through the
        social network.  Uses the social multiplier (I - J)^{-1}.
        APE_total = mean[(I-J)^{-1} @ direct_effect].

    Parameters
    ----------
    FF_block : ndarray (N, N_ff)
        Block-diagonal friendship matrix for the cluster.  Each row i
        contains N_i non-zero entries (the friends of i).
    prob : ndarray (N,)
        Estimated CCPs (P_ig) after NPL convergence, shape (N,).
    beta_hat : ndarray (p,)
        Estimated slope coefficients.  beta_hat[0] = peer effect (beta_bar);
        beta_hat[1:] = covariate slopes.
    T : int
        Number of individuals per group (balanced).
    group_sizes : ndarray (G_k,) or None
        Per-group sizes (for future unbalanced support).  If None, uses T.

    Returns
    -------
    dict with keys:
        'APE_partial'  : dict {param_idx: float}
        'APE_total'    : dict {param_idx: float}
        'social_multiplier' : dict {param_idx: float}
    where param_idx 0 = peer effect, 1,2,... = covariates.
    """
    from scipy.sparse.linalg import splu
    from scipy.sparse import csc_matrix, issparse

    N = len(prob)
    p = len(beta_hat)

    # Logistic derivative: Lambda'(x) = Lambda(x) * (1 - Lambda(x))
    logit_deriv = prob * (1.0 - prob)
    logit_deriv = np.clip(logit_deriv, 1e-15, 0.25)

    # Number of friends per individual (N_i)
    if issparse(FF_block):
        NF = np.asarray(FF_block.sum(axis=1)).flatten()
        F_coo = FF_block.tocoo()
        rows, cols = F_coo.row, F_coo.col
        F_vals = F_coo.data
    else:
        NF = np.sum(FF_block, axis=1)
        rows, cols = np.nonzero(FF_block)
        F_vals = FF_block[rows, cols]

    NF = np.where(NF == 0, 1, NF)
    invNF = 1.0 / NF

    beta_bar = beta_hat[0]

    # Build sparse Jacobian J: J_{ij} = Lambda'_i * beta_bar * F_{ij} / N_i
    vals = logit_deriv[rows] * beta_bar * F_vals * invNF[rows]
    J = csc_matrix((vals, (rows, cols)), shape=(N, N))
    I_minus_J = csc_matrix(
        (np.ones(N), (np.arange(N), np.arange(N))), shape=(N, N)
    ) - J

    APE_partial = {}
    APE_total = {}
    social_multiplier = {}

    # revision: factor (I - J) once and reuse it for every covariate
    # (was one spsolve per covariate). splu uses the same SuperLU routine and
    # default options (COLAMD, DiagPivotThresh=1) as spsolve and each solve is
    # a single right-hand side, so the results are bit-identical. spsolve
    # returns NaN for an exactly singular matrix; splu raises RuntimeError,
    # which is mapped back to NaN here.
    try:
        lu = splu(I_minus_J)
    except RuntimeError:
        lu = None

    for d in range(p):
        direct = logit_deriv * beta_hat[d]
        APE_partial[d] = float(np.mean(direct))
        total = lu.solve(direct) if lu is not None else np.full(N, np.nan)
        APE_total[d] = float(np.mean(total))
        if abs(APE_partial[d]) > 1e-12:
            social_multiplier[d] = APE_total[d] / APE_partial[d]
        else:
            social_multiplier[d] = 1.0

    return {
        'APE_partial': APE_partial,
        'APE_total': APE_total,
        'social_multiplier': social_multiplier,
    }


"""
This module provides reusable simulation and inference functions that are
imported by other scripts (e.g., simulation_runner.py). Any top-level
executable simulation routines have been removed to keep this file as a
pure function library.
"""
