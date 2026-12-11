#!/usr/bin/env python3
"""Figure 3: first-step estimates of the peer effect, group by group, in one replication.

The first step of the procedure applies NPL to each group separately.  Figure 3 shows how noisy
these estimates are: for the baseline design (i) with G = 400 and n = 25, 50, 100, 200, it plots
the histogram over the 400 groups of the first-step estimate of the peer effect minus the group's
true value, in the replication with seed 2024.

The main runner keeps only the conditional choice probabilities of the first step.  This script
therefore repeats the runner's steps up to the first step with the same random draws (the seed,
the data of each cluster, the removal of groups whose outcomes are all 0 or all 1, the uniform
placeholder for the peer average) and keeps the coefficients of each group's last NPL logit.
The NPL loop is ``simulation_lib.prob_est`` with the coefficients returned as well, and every
group's probabilities are checked against ``prob_est`` for exact equality.

Usage (from the repository root)::

    python simulations/first_step_figure.py              # text set by LaTeX, as in the paper
    python simulations/first_step_figure.py --no-tex     # without a LaTeX installation

It writes ``fig_first_step.pdf`` and ``first_step_estimates.csv`` (one row per group and n) to
``output/simulations`` and prints the mean and the standard deviation of the errors for each n.
It compares them and the heights of the bars with ``first_step_reference.json``, which holds the
values of the paper's figure, and checks the two standard deviations quoted in Section 4 (1.91
at n = 50 and 0.86 at n = 200).  It stops with an error if anything differs.

Run time: about one minute on one core (measured on the test machine).  No convex solver is
needed.  The paper's figure is set in the fonts of the paper (LaTeX packages newtxtext and
newtxmath).  ``--no-tex`` uses the STIX fonts of matplotlib instead and changes nothing else.

Each panel is symmetric about zero and reaches the 0.5th or the 99.5th percentile of the errors,
whichever is farther from zero.  Errors beyond that range are counted in the outermost bars, so
every group is shown.  The dashed line is the mean of all errors.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                        # noqa: E402
import numpy as np                                     # noqa: E402
import pandas as pd                                    # noqa: E402
import statsmodels.discrete.discrete_model as smd      # noqa: E402
from matplotlib.ticker import MaxNLocator              # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))                          # the sibling modules, also under python -I

import rev_config as rc                                # noqa: E402
from simulation_lib import DGP_NL, prob_est            # noqa: E402

warnings.filterwarnings("ignore")

G, SEED, NS = 400, 2024, (25, 50, 100, 200)
CONFIG = "configs/unified_v5/uni_anchor_G{G}_T{n}.yaml"   # design (i); T is the group size n
REFERENCE = HERE / "first_step_reference.json"
BINS = 24                                # even, so that zero is a bin edge
QUOTED_SD = {50: 1.91, 200: 0.86}        # standard deviations quoted in Section 4
TOL = 1e-6                               # mean, standard deviation and axis limit against the reference
TEXT_WIDTH_IN = 6.27                     # text width of the paper (A4, 1in margins)
TITLE, LABEL, TICK = 10.0, 9.0, 8.0      # font sizes in points


def prob_est_coef(y_l, X_l, FF_l):
    """``simulation_lib.prob_est``, returning also the coefficients of the last NPL logit.

    Returns the peer average of the CCPs (n, 1), the coefficients (intercept, peer effect, slope;
    NaN if no logit succeeded), the number of NPL iterations, the last sup-distance between two
    iterates, and the number of failed logits.
    """
    it, d, n_fail = 0, 1, 0
    params = np.full(3, np.nan)
    X_l = np.column_stack((np.ones((len(y_l), 1)), X_l))
    try:
        prob_fit = smd.Logit(y_l, X_l).fit(disp=0, maxiter=20)
        prob = prob_fit.predict(X_l).reshape((len(y_l), 1))
    except Exception:
        prob = np.random.uniform(0, 1, len(y_l)).reshape((len(y_l), 1))
    NF = np.sum(FF_l, axis=1)
    NF = np.where(NF == 0, 1, NF)
    invNF = (1 / NF).reshape((len(y_l), 1))
    while (d >= 1e-5) & (it < 100):
        it = it + 1
        X_l[:, 1] = (FF_l @ prob * invNF).reshape((len(y_l),))
        try:
            prob_fit = smd.Logit(y_l, X_l).fit(disp=0, maxiter=20)
            prob_new = prob_fit.predict(X_l).reshape((len(y_l), 1))
            params = np.asarray(prob_fit.params, dtype=float).copy()
        except Exception:
            prob_new = prob
            n_fail += 1
        d = np.max(np.abs(prob_new - prob))
        prob = prob_new
    return FF_l @ prob * invNF, params, it, float(d), n_fail


def first_step(cfg: dict, seed: int) -> list:
    """The first-step coefficients of every group in one replication, one dict per group.

    The lines up to the loop over the groups are those of ``run_one_replication`` in
    ``simulation_runner_rev.py``, so the data and the state of the random generator are the same.
    """
    G, T, K = cfg["G"], cfg["T"], cfg["K0"]
    p = rc.P_DIM
    G_number, a0, cst0 = cfg["G_number"], cfg["a0"], cfg["cst0"]
    kw = rc.dgp_kwargs(cfg)

    np.random.seed(int(seed))
    n_vec_full = np.full(G, T)
    total_obs = int(np.sum(n_vec_full))
    y_flat = np.zeros(total_obs)
    X_flat = np.zeros((total_obs, p))
    FF_padded = np.zeros((total_obs, T))
    ff_offset = 0
    offset_g = 0
    for i in range(K):
        ng_i = int(G_number[i])
        nvi = n_vec_full[offset_g:offset_g + ng_i]
        FFi, yi, Xi, p0_i, nvec_i = DGP_NL(ng_i, nvi, a0[i], cst0[i], cfg["maxNF"],
                                           return_prob=True, **kw)
        n_i = int(np.sum(nvec_i))
        y_flat[ff_offset:ff_offset + n_i] = yi
        X_flat[ff_offset:ff_offset + n_i, :] = Xi
        FF_padded[ff_offset:ff_offset + n_i, :] = FFi
        ff_offset += n_i
        offset_g += ng_i

    offsets_full = np.concatenate([[0], np.cumsum(n_vec_full)])
    ybar_g = np.array([np.mean(y_flat[offsets_full[g]:offsets_full[g + 1]]) for g in range(G)])
    valid_mask = (ybar_g != 0) & (ybar_g != 1)
    row_keep = np.repeat(valid_mask, n_vec_full)
    y = y_flat[row_keep]
    X = X_flat[row_keep, :]
    FF = FF_padded[row_keep, :]
    n_vec = n_vec_full[valid_mask]
    cluster_true = np.repeat(np.arange(K), G_number)[valid_mask]
    group_id = np.arange(G)[valid_mask]

    X[:, 0] = np.random.uniform(0, 1, y.shape[0])
    rows = []
    off = 0
    for g in range(len(n_vec)):
        ng = int(n_vec[g])
        y_l = y[off:off + ng]
        X_l = X[off:off + ng, :]
        FF_l = FF[off:off + ng, :ng]
        state = np.random.get_state()
        peer_lib = prob_est(y_l, X_l, FF_l)
        np.random.set_state(state)
        peer, params, it, d, n_fail = prob_est_coef(y_l, X_l, FF_l)
        if not np.array_equal(peer, peer_lib):
            raise RuntimeError(f"seed {seed}, group {group_id[g]}: CCPs differ from prob_est")
        k = int(cluster_true[g])
        rows.append({
            "design": cfg["name"], "G": G, "n": T, "seed": int(seed), "group": int(group_id[g]),
            "cluster": k + 1, "ybar": float(np.mean(y_l)),
            "c_hat": params[0], "peer_hat": params[1], "slope_hat": params[2],
            "peer_true": float(a0[k, 0]), "slope_true": float(a0[k, 1]),
            "npl_iter": it, "npl_d": d, "n_fail": n_fail,
        })
        off += ng
    return rows


def errors(df: pd.DataFrame, n: int) -> np.ndarray:
    """Estimate of the peer effect minus the group's own true value, for the groups of size n."""
    d = df[df["n"] == n]
    return d["peer_hat"].to_numpy() - d["peer_true"].to_numpy()


def panel(err: np.ndarray) -> dict:
    """What one panel shows: the axis limit, the heights of the bars, the mean, and the spread."""
    lim = float(np.max(np.abs(np.percentile(err, [0.5, 99.5])))) * 1.04
    counts, _ = np.histogram(np.clip(err, -lim, lim), bins=np.linspace(-lim, lim, BINS + 1))
    return {"groups": int(err.size), "mean": float(np.mean(err)), "sd": float(np.std(err, ddof=1)),
            "axis_limit": lim, "beyond_axis": int(np.sum(np.abs(err) > lim)),
            "counts": [int(c) for c in counts]}


def draw(df: pd.DataFrame, out: Path, tex: bool) -> None:
    """One histogram per group size.  Solid line: zero.  Dashed line: the mean."""
    if tex and shutil.which("latex") is None:
        raise SystemExit("LaTeX was not found. Install it (with the packages newtxtext and newtxmath) "
                         "or run with --no-tex.")
    fonts = ({"text.usetex": True,
              "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{amsmath,newtxtext,newtxmath}",
              "font.family": "serif"} if tex else
             {"text.usetex": False, "mathtext.fontset": "stix", "font.family": "STIXGeneral"})
    plt.rcParams.update({
        **fonts, "font.size": TITLE, "axes.titlesize": TITLE, "axes.labelsize": LABEL,
        "xtick.labelsize": TICK, "ytick.labelsize": TICK, "legend.fontsize": TICK,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    })
    fig, axes = plt.subplots(1, len(NS), sharey=True, figsize=(TEXT_WIDTH_IN, 1.95), layout="constrained")
    for ax, n in zip(axes, NS):
        err = errors(df, n)
        lim = panel(err)["axis_limit"]
        ax.hist(np.clip(err, -lim, lim), bins=np.linspace(-lim, lim, BINS + 1), color="0.80",
                edgecolor="black", linewidth=0.3)
        ax.axvline(0.0, color="black", linewidth=0.8, label="Zero")
        ax.axvline(float(np.mean(err)), color="black", linewidth=0.8, linestyle=(0, (4, 2.5)), label="Mean")
        ax.set_xlim(-lim, lim)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True, steps=[1, 2, 2.5, 5, 10]))
        ax.set_title(f"$n={n}$")
    axes[0].set_ylabel("Frequency")
    axes[0].legend(loc="upper left", frameon=False, handlelength=1.6, handletextpad=0.5,
                   borderpad=0.2, borderaxespad=0.3, labelspacing=0.25)
    fig.supxlabel(r"$\widetilde{\overline{\beta}}_g-\overline{\beta}_{g0}$", fontsize=LABEL)
    fig.savefig(out)
    plt.close(fig)


def make_reference(csv: Path) -> None:
    df = pd.read_csv(csv)
    df = df[(df["G"] == G) & (df["seed"] == SEED)]
    head = {"figure": "Figure 3", "design": f"(i) baseline, G = {G}", "seed": SEED, "bins": BINS,
            "source": "the estimates of the paper's figure"}
    lines = [f" {json.dumps(k)}: {json.dumps(v)}," for k, v in head.items()]   # one panel per line
    panels = ",\n".join(f"  {json.dumps(str(n))}: {json.dumps(panel(errors(df, n)))}" for n in NS)
    text = "\n".join(["{", *lines, ' "panels": {', panels, " }", "}"]) + "\n"
    json.loads(text)
    REFERENCE.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {REFERENCE}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(ROOT / "output" / "simulations"))
    ap.add_argument("--no-tex", action="store_true", help="set the text with matplotlib instead of LaTeX")
    ap.add_argument("--make-reference", default=None, metavar="CSV",
                    help="(author) write first_step_reference.json from the estimates of the paper's figure")
    a = ap.parse_args(argv)
    if a.make_reference:
        make_reference(Path(a.make_reference))
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows, t0 = [], time.time()
    for n in NS:
        t = time.time()
        rows.extend(first_step(rc.load_design(HERE / CONFIG.format(G=G, n=n)), SEED))
        print(f"first step, G = {G}, n = {n}, seed {SEED}: {time.time() - t:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "first_step_estimates.csv", index=False)
    draw(df, out / "fig_first_step.pdf", tex=not a.no_tex)
    print(f"wrote {out / 'fig_first_step.pdf'} and first_step_estimates.csv in {time.time() - t0:.0f}s\n")

    ref = json.loads(REFERENCE.read_text(encoding="utf-8"))["panels"]
    ok = True
    for n in NS:
        s, r = panel(errors(df, n)), ref[str(n)]
        line = (f"n = {n:3d}: {s['groups']} groups, mean {s['mean']:+.3f}, SD {s['sd']:.3f}, "
                f"{s['beyond_axis']} beyond the axis limit {s['axis_limit']:.2f}")
        same = all(s[k] == r[k] for k in ("groups", "beyond_axis", "counts"))
        diff = max(abs(s[k] - r[k]) for k in ("mean", "sd", "axis_limit"))
        line += f"; bars {'equal to' if same else 'DIFFER from'} the paper's figure, max |difference| {diff:.1e}"
        if n in QUOTED_SD:
            quoted = f"{s['sd']:.2f}" == f"{QUOTED_SD[n]:.2f}"
            line += f"; SD quoted in the text {QUOTED_SD[n]:.2f} {'ok' if quoted else 'DIFFERS'}"
            ok = ok and quoted
        ok = ok and same and diff <= TOL
        print(line)
    print("\nFigure 3", "agrees with the paper's figure." if ok else "DIFFERS from the paper's figure.")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
