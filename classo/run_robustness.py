"""Driver for the empirical robustness checks.

Runs the analyses of ``empirical_robustness.py`` on the Add Health extract and
writes CSV + LaTeX tables and JSON summaries to ``--out``.

Usage (from any directory; data are read in place, never copied)::

    python run_robustness.py --data <Add_health_risky.csv> --out <dir> [sections] [options]

Sections (default ``all``; several may be given)::

    checks      self-checks (first-step reproduction, masked mirrors vs core,
                first-step design diagnostics, ARI/K-means vs sklearn)
    network     network statistics overall / by baseline cluster / by school
    wald        cross-cluster Wald tests from bootstrap draws
                (--wald-boot file, or --wald-B to draw them here)
    ic          IC for K = 1..--kmax-ic (baseline tuning)
    tuning      lam constant x IC constant grid
    starts      random starting values for the C-Lasso  (--n-starts, --start-range)
    subsample   drop 10% of schools at random           (--n-subsamples, --sub-range)
    kmeans      K-means on per-school NPL estimates vs C-Lasso
    netvar      network variants a1 a2 a3 b c, first-step references r0 s1 s2 s3
                (--variants; --boot-B N adds bootstrap SEs and Wald tests)
    contextual  friends' average covariates as regressors (--ctx-first-step)
    report      collect all section JSONs into summary.json
    all         everything above, in this order

The baseline second step (C-Lasso K = 1..--kmax-ic, zero start) is cached in
``<out>/baseline.pkl`` keyed on the data and the core file's hash, so parallel
jobs for ``starts`` / ``subsample`` should be started after one run has
created it.  Replicates of ``starts`` / ``subsample`` are written one file per
replicate to ``<out>/reps/`` (existing ones are skipped unless --force), so
they can be split across jobs with --start-range / --sub-range (``a:b``) and
aggregated by any later run of the same section (``--sub-range 0:0`` only
aggregates).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import empirical_robustness as er  # noqa: E402

SECTIONS = ["checks", "network", "wald", "ic", "tuning", "starts", "subsample", "kmeans",
            "netvar", "contextual", "report"]
SHORT = ["Peer", "Int34", "Int56", "White", "Female", "Inc", "Age", "GPA"]


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, pd.DataFrame):
        return jsonable(o.reset_index().to_dict(orient="list"))
    return o


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(obj), indent=2))
    tmp.replace(path)


def _tex(s: str) -> str:
    if "$" in s or "\\" in s:
        return s
    for a, b in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        s = s.replace(a, b)
    return s


def _cell(v, digits: int, int_shortcut: bool = False) -> str:
    if v is None:
        return "--"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "--"
        if int_shortcut and float(v).is_integer() and abs(v) >= 1:
            return str(int(v))
        return f"{v:.{digits}f}"
    return _tex(str(v))


def to_latex(df: pd.DataFrame, caption: str, label: str, digits: int = 3,
             col_digits: dict | None = None, index: bool = True, notes: str | None = None,
             int_shortcut: bool = False) -> str:
    """Booktabs LaTeX table.  ``int_shortcut``: print integer-valued floats
    without decimals (for tables mixing counts and shares in one column)."""
    col_digits = col_digits or {}
    cols = list(df.columns)
    align = ("l" if index else "") + "".join("l" if df[c].dtype == object else "r" for c in cols)
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small", rf"\caption{{{_tex(caption)}}}",
             rf"\label{{{label}}}", rf"\begin{{tabular}}{{{align}}}", r"\toprule"]
    head = ([""] if index else []) + [_tex(str(c)) for c in cols]
    lines += [" & ".join(head) + r" \\", r"\midrule"]
    for idx, row in df.iterrows():
        cells = ([_tex(str(idx))] if index else []) + [
            _cell(row[c], col_digits.get(c, digits), int_shortcut) for c in cols]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if notes:
        lines.append(r"\par\smallskip\parbox{0.95\linewidth}{\footnotesize " + _tex(notes) + "}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def write_table(df, out: Path, stem: str, caption: str, label: str, **kw) -> None:
    df.to_csv(out / f"{stem}.csv", index=kw.get("index", True))
    (out / f"{stem}.tex").write_text(to_latex(df, caption, label, **kw))


def parse_list(s, typ=float):
    return [typ(x) for x in str(s).split(",") if x.strip() != ""]


def parse_range(s, n):
    if s is None:
        return range(n)
    a, b = s.split(":")
    return range(int(a or 0), int(b) if b else n)


# ---------------------------------------------------------------------------
# Context: data + cached baseline
# ---------------------------------------------------------------------------

class Ctx:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "reps").mkdir(exist_ok=True)
        self.ec = er.load_core(args.core)
        core_file = Path(self.ec.__file__)
        self.core_hash = hashlib.sha1(core_file.read_bytes()).hexdigest()[:12]
        t0 = time.time()
        self.y, self.X, self.FF = er.load_data(args.data, seed=0)
        print(f"data: G={len(self.y)} obs={sum(len(v) for v in self.y)} "
              f"({time.time() - t0:.0f}s); core={core_file} [{self.core_hash}]", flush=True)
        self._base = None

    @property
    def fingerprint(self):
        return {"G": len(self.y), "obs": int(sum(len(v) for v in self.y)),
                "peer_sum": round(float(sum(X[:, 0].sum() for X in self.X)), 8),
                "core_hash": self.core_hash, "kmax_ic": self.args.kmax_ic,
                "settings": [str(v) for v in er._settings()]}

    @property
    def base(self):
        if self._base is None:
            f = self.out / "baseline.pkl"
            if f.exists():
                with open(f, "rb") as fh:
                    d = pickle.load(fh)
                if d.get("fingerprint") == self.fingerprint:
                    self._base = d["path"]
                    print("baseline: loaded cache", flush=True)
            if self._base is None:
                print("baseline: C-Lasso K=1..%d" % self.args.kmax_ic, flush=True)
                self._base = er.classo_path(self.y, self.X, self.FF,
                                            list(range(1, self.args.kmax_ic + 1)),
                                            verbose=True, tag="baseline")
                tmp = f.with_suffix(".pkl.tmp")
                with open(tmp, "wb") as fh:
                    pickle.dump({"fingerprint": self.fingerprint, "path": self._base}, fh)
                tmp.replace(f)
        return self._base

    @property
    def own_labels(self):
        """K = 2 partition of this run's baseline C-Lasso (zero start)."""
        return er.labels_from_group(self.base["groups"][2])

    @property
    def base_labels(self):
        """Reference K = 2 partition for every comparison: --base-partition if
        given (cluster_K2 = 1/2, schools in load order, sizes checked), else
        this run's baseline."""
        if getattr(self, "_ref", None) is None:
            f = self.args.base_partition
            if f:
                ref = pd.read_csv(f)
                sizes = np.array([len(v) for v in self.y])
                if len(ref) != len(sizes) or not np.array_equal(ref["n_students"].values, sizes):
                    raise ValueError(f"{f}: schools/sizes do not match the loaded data")
                self._ref = ref["cluster_K2"].values.astype(int) - 1
            else:
                self._ref = self.own_labels
        return self._ref

    @property
    def base_post_b2(self):
        """Baseline K = 2 post-classification estimates, rows in the order of
        the reference clusters."""
        _, mp = er.align_labels(self.own_labels, self.base_labels, 2)
        return er.permute_clusters(self.base["post_b"][2], mp, self.base["sizes"][2])

    @property
    def base_sizes2(self):
        return np.bincount(self.base_labels, minlength=2).tolist()

    @property
    def kvals(self):
        return list(range(1, self.args.kmax + 1))


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def sec_checks(c: Ctx):
    a = c.args
    res = {}
    cov = [X[:, 1:] for X in c.X]
    peers = er.first_step_peer_terms(c.y, cov, c.FF, seed=0)
    d = np.concatenate([p - X[:, 0] for p, X in zip(peers, c.X)])
    res["first_step_recompute_vs_load_maxabsdiff"] = float(np.max(np.abs(d)))
    res["first_step_recompute_vs_load_meanabsdiff"] = float(np.mean(np.abs(d)))
    b = c.base
    res["masked_vs_core"] = er.masked_equivalence_check(c.y, c.X, c.FF, b["groups"][2], 2, b["rho"])
    diag = er.first_step_diagnostics(c.y, c.X)
    diag.to_csv(c.out / "first_step_diagnostics.csv", index=False)
    res["first_step_design"] = {
        "schools": int(len(diag)), "rank_deficient": int((~diag.full_rank).sum()),
        "logit_raises_without_column_selection": int(diag.logit_raised.sum()), "y_constant": int(diag.y_constant.sum()),
        "n_lt_30": int((diag.n < 30).sum()),
        "students_in_rank_deficient": int(diag.n[~diag.full_rank].sum()),
        "students_in_logit_raises_without_column_selection": int(diag.n[diag.logit_raised].sum()),
        "rank_deficient_school_sizes": sorted(int(v) for v in diag.n[~diag.full_rank])}
    rs = np.random.RandomState(0)
    try:
        from sklearn.cluster import KMeans
        from sklearn.metrics import adjusted_rand_score
        diffs = []
        for _ in range(200):
            u, v = rs.randint(0, rs.randint(1, 5), 50), rs.randint(0, rs.randint(1, 5), 50)
            diffs.append(abs(er.adjusted_rand_index(u, v) - adjusted_rand_score(u, v)))
        Z = np.vstack([rs.normal(0, 1, (40, 3)), rs.normal(2.5, 1, (30, 3))])
        lab, _, inertia = er.kmeans(Z, 2, n_init=50, seed=1)
        km = KMeans(2, n_init=50, random_state=1).fit(Z)
        res["sklearn"] = {"ARI_maxabsdiff_200_random_pairs": float(max(diffs)),
                          "kmeans_ARI_vs_sklearn": er.adjusted_rand_index(lab, km.labels_),
                          "kmeans_inertia_rel_diff": float(abs(inertia - km.inertia_) / km.inertia_)}
    except ImportError:
        res["sklearn"] = "not installed"
    res["own_baseline_vs_reference"] = {
        "reference": a.base_partition or "own baseline",
        "ARI_K2": er.adjusted_rand_index(c.own_labels, c.base_labels),
        "agree_K2": er.label_agreement(c.own_labels, c.base_labels),
        "sizes_own": b["sizes"][2], "sizes_reference": c.base_sizes2,
        "IC_own": [b["IC"][K] for K in b["K_values"]]}
    if a.wald_point and Path(a.wald_point).exists():
        s = np.load(a.wald_point, allow_pickle=True)
        if "group_K2" in s.files and "post_b_K2" in s.files:
            res["baseline_vs_file"] = {
                "file": a.wald_point,
                "ARI_K2": er.adjusted_rand_index(er.labels_from_group(s["group_K2"]), c.base_labels),
                "post_b_K2_maxabsdiff": float(np.max(np.abs(s["post_b_K2"] - b["post_b"][2]))),
                "IC_file": s["IC"].tolist() if "IC" in s.files else None,
                "IC_here": [b["IC"][K] for K in b["K_values"]]}
    write_json(c.out / "checks.json", res)
    print(json.dumps(jsonable(res), indent=2))
    return res


def sec_network(c: Ctx):
    lab = c.base_labels
    tab = er.network_statistics(c.FF, c.X, lab)
    write_table(tab, c.out, "network_stats", "Friendship network statistics",
                "tab:network_stats", digits=3, int_shortcut=True,
                notes="Out-degree: in-sample friends nominated (at most 5 male + 5 female). "
                      "In-degree: in-sample nominations received. Clusters: baseline K=2 C-Lasso "
                      "partition. Peer term: friends' average of first-step CCPs (0 for students "
                      "without in-sample friends). Within-school SDs use ddof=1.")
    by_school = er.school_network_table(c.FF, c.X, lab)
    by_school.to_csv(c.out / "network_by_school.csv", index=False)
    res = {"table": tab.to_dict(), "max_in_degree_overall": float(by_school.max_in.max()),
           "max_out_degree_overall": float(by_school.max_out.max())}
    write_json(c.out / "network.json", res)
    print(tab.round(3).to_string())
    return res


def _wald_inputs(c: Ctx):
    a = c.args
    src = {}
    if a.wald_boot:
        zb = np.load(a.wald_boot, allow_pickle=True)
        bkey = next(k for k in ("post_b_parametric_list", "beta_clusters") if k in zb.files)
        boot = zb[bkey]
        src["boot"] = f"{a.wald_boot} [{bkey}]"
        zp = np.load(a.wald_point, allow_pickle=True) if a.wald_point else zb
        pkey = next((k for k in ("post_b_K2", "point_beta_clusters") if k in zp.files), None)
        if pkey is not None:
            post_b = zp[pkey]
            src["point"] = f"{a.wald_point or a.wald_boot} [{pkey}]"
        else:
            post_b = c.base_post_b2
            src["point"] = "baseline (this run, reference cluster order)"
        src["point_vs_own_baseline_maxabsdiff"] = float(np.nanmax(np.abs(post_b - c.base_post_b2)))
        return post_b, boot, src
    if a.wald_B > 0:
        f = c.out / f"boot_hetero_B{a.wald_B}.npz"
        b = c.base
        if f.exists() and not a.force:
            boot = np.load(f)["post_b_parametric_list"]
        else:
            boot = er._first(c.ec.heterogeneous_parametric_bootstrap(
                b["post_b"][2], b["probs"][2], c.y, c.X, c.FF, b["groups"][2], b["rho"],
                B=a.wald_B, seed=a.boot_seed), 1)
            np.savez(f, post_b_parametric_list=boot, post_b=b["post_b"][2])
        _, mp = er.align_labels(c.own_labels, c.base_labels, 2)
        boot = np.asarray(boot)[:, np.argsort(mp), :]  # reference cluster order
        return c.base_post_b2, boot, {"boot": str(f), "point": "baseline (this run)"}
    return None, None, None


def sec_wald(c: Ctx):
    post_b, boot, src = _wald_inputs(c)
    if post_b is None:
        print("wald: skipped (give --wald-boot <npz> [--wald-point <npz>] or --wald-B N)")
        return None
    coef_d, joint_d, info = er.cross_cluster_wald(post_b, boot, debias=True)
    coef_r, joint_r, _ = er.cross_cluster_wald(post_b, boot, debias=False)
    tab = pd.DataFrame({
        "C1 (debiased)": coef_d.cluster1, "C2 (debiased)": coef_d.cluster2,
        "Diff": coef_d["diff"], "SE": coef_d.se, "p (Wald)": coef_d.p_wald,
        "p (boot)": coef_d.p_boot, "Diff (raw)": coef_r["diff"], "p (Wald, raw)": coef_r.p_wald})
    joint = pd.DataFrame({"W": joint_d.W, "df": joint_d.df.astype(int),
                          "p (chi2)": joint_d.p_chi2, "p (boot)": joint_d.p_boot,
                          "W (raw)": joint_r.W, "p (chi2, raw)": joint_r.p_chi2})
    note = (f"Cluster 1 minus cluster 2. SE and covariance from B={info['B_used']} parametric-"
            "bootstrap draws of the difference (classification held fixed). Debiased: "
            "2*b - median(b*). p (boot): share of centred bootstrap statistics at least as large.")
    write_table(tab, c.out, "wald_coefficients", "Cross-cluster differences in coefficients",
                "tab:wald_coef", notes=note)
    write_table(joint, c.out, "wald_joint", "Joint Wald tests of equal coefficients across clusters",
                "tab:wald_joint", col_digits={"W": 2, "W (raw)": 2}, notes=note)
    res = {"source": src, "info": info, "coef": tab, "joint": joint}
    write_json(c.out / "wald.json", res)
    print(tab.round(3).to_string())
    print(joint.round(4).to_string())
    return res


def sec_ic(c: Ctx):
    tab = er.ic_path_table(c.base)
    write_table(tab, c.out, "ic_path", "Information criterion by number of clusters",
                "tab:ic_path", digits=6,
                notes=f"lambda1 = {c.base['lambda1']:.5f} (constant 0.1), rho = {c.base['rho']:.6f} "
                      f"(constant 1/4), n = {c.base.get('n_ic', c.base['T_max']):.3f} "
                      f"({c.base.get('n_rule', 'max')}), C-Lasso metric "
                      f"{c.base.get('classo_metric', 'euclid')}, p = {c.base['p']}.")
    res = {"IC": c.base["IC"], "K_selected": c.base["K_selected"],
           "K_selected_Kmax3": int(min([K for K in c.base["IC"] if K <= 3], key=c.base["IC"].get)),
           "sizes": c.base["sizes"], "post_b": c.base["post_b"], "lambda1": c.base["lambda1"],
           "rho": c.base["rho"], "T_max": c.base["T_max"], "seconds": c.base["seconds"]}
    write_json(c.out / "ic.json", res)
    print(tab.to_string())
    return res


def sec_tuning(c: Ctx):
    a = c.args
    tab, paths = er.tuning_sensitivity(c.y, c.X, c.FF, c.base, parse_list(a.lam_grid),
                                       parse_list(a.rho_grid), c.kvals, verbose=True,
                                       base_labels=c.base_labels)
    show = tab.drop(columns=["lambda1", "rho"])
    write_table(show, c.out, "tuning", "Tuning sensitivity",
                "tab:tuning", digits=4, index=False, col_digits={f"IC_K{K}": 6 for K in c.kvals},
                notes="lambda1 = lam_c * n^(-1/3) * var(y); rho = (1/n) max{rho_c log(log n), kappa/p}. "
                      "ARI of the K=2 partition with the reference K=2 partition.")
    res = {"table": tab, "post_b_K2": {lam: p["post_b"][2] for lam, p in paths.items()}}
    write_json(c.out / "tuning.json", res)
    print(show.to_string())
    return res


def _run_reps(c: Ctx, prefix, idx, fn):
    done = []
    for i in idx:
        f = c.out / "reps" / f"{prefix}_{i:03d}.json"
        if f.exists() and not c.args.force:
            continue
        t0 = time.time()
        r = fn(i)
        write_json(f, r)
        done.append(i)
        print(f"{prefix} {i}: done ({time.time() - t0:.0f}s)", flush=True)
    reps = [json.loads(f.read_text()) for f in sorted((c.out / "reps").glob(f"{prefix}_*.json"))]
    return reps


def sec_starts(c: Ctx):
    a = c.args
    Ks = parse_list(a.start_K, int)
    idx = parse_range(a.start_range, a.n_starts)
    b = c.base
    reps = _run_reps(c, f"start_sd{a.start_sd:g}_s{a.start_seed}", idx,
                     lambda i: er.random_start_replicate(i, c.y, c.X, c.FF, b, Ks, sd=a.start_sd,
                                                         seed_base=a.start_seed, verbose=a.verbose))
    if not reps:
        return None
    df = pd.DataFrame(reps).set_index("start")
    keep = ["seed"] + [x for K in Ks for x in (f"IC_K{K}", f"obj_K{K}", f"sizes_K{K}",
                                                  f"ARI_K{K}_vs_zero")] + ["K_selected"]
    zero = {"seed": "zero"}
    for K in Ks:
        zero.update({f"IC_K{K}": b["IC"][K], f"obj_K{K}": b["objective"][K],
                     f"sizes_K{K}": "/".join(map(str, b["sizes"][K])), f"ARI_K{K}_vs_zero": 1.0})
    zero["K_selected"] = int(min([K for K in b["IC"] if K <= max(Ks)], key=b["IC"].get))
    tab = pd.concat([pd.DataFrame([zero], index=["zero"]), df[keep]])
    write_table(tab, c.out, "random_starts", "C-Lasso from random starting values",
                "tab:random_starts", digits=4,
                col_digits={f"IC_K{K}": 6 for K in Ks} | {f"obj_K{K}": 6 for K in Ks},
                notes=f"b_initial = {a.start_sd} * N(0,1), seed = {a.start_seed} + start. "
                      "Objective: C-Lasso criterion at the last block's solution. ARI with the "
                      "zero-start partition of the same K.")
    summ = er.summarize_random_starts(reps, Ks)
    write_json(c.out / "starts.json", {"summary": summ, "reps": reps})
    print(tab.to_string())
    print(json.dumps(jsonable(summ), indent=2))
    return summ


def sec_subsample(c: Ctx):
    a = c.args
    idx = parse_range(a.sub_range, a.n_subsamples)
    lab = c.base_labels
    reps = _run_reps(c, f"sub_f{a.sub_frac:g}_s{a.sub_seed}_k{a.kmax}", idx,
                     lambda i: er.subsample_replicate(
        i, c.y, c.X, c.FF, lab, frac=a.sub_frac, seed_base=a.sub_seed, K_values=c.kvals,
        verbose=a.verbose))
    if not reps:
        return None
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("dropped", "post_b_K2_aligned")}
                       for r in reps]).set_index("rep")
    df["peer_C1"] = [r["post_b_K2_aligned"][0][0] for r in reps]
    df["peer_C2"] = [r["post_b_K2_aligned"][1][0] for r in reps]
    df.to_csv(c.out / "subsample_reps.csv")
    summ = er.summarize_subsamples(reps)
    flat = {k: (str(v) if isinstance(v, (dict, list)) else v) for k, v in summ.items()}
    tab = pd.DataFrame({"value": pd.Series(flat, dtype=object)})
    write_table(tab, c.out, "subsample", "Subsample stability (10% of schools dropped)",
                "tab:subsample", digits=3, int_shortcut=True,
                notes=f"Each replicate drops round({a.sub_frac}*G) schools at random (seed "
                      f"{a.sub_seed}+rep) and re-runs the C-Lasso for K=1..{a.kmax}. ARI/agreement "
                      "of the K=2 partition with the full-sample partition on the kept schools. "
                      "Peer effects: raw post-classification estimates, clusters aligned to the "
                      "baseline.")
    write_json(c.out / "subsample.json", {"summary": summ, "n_reps": len(reps)})
    print(json.dumps(jsonable(summ), indent=2))
    return summ


def sec_kmeans(c: Ctx):
    a = c.args
    est, info = er.per_school_estimates(c.y, c.X, c.FF)
    pe = pd.DataFrame(est, columns=SHORT)
    pe = pd.concat([info, pe], axis=1)
    pe["classo_cluster"] = c.base_labels + 1
    pe.to_csv(c.out / "per_school_estimates.csv", index=False)
    sizes = np.array([len(v) for v in c.y])
    tame = ~info.extreme.values
    tab = er.kmeans_vs_classo(est, sizes, c.base_labels, parse_list(a.kmeans_min_sizes, int),
                              n_init=a.kmeans_n_init, seed=a.kmeans_seed,
                              extra_samples={"n>=30, max|b|<=10": (sizes >= 30) & tame})
    bycl = er.per_school_by_cluster(est, c.base_labels, sizes >= 30)
    write_table(bycl, c.out, "per_school_by_cluster",
                "Per-school estimates by C-Lasso cluster (schools with >= 30 students)",
                "tab:per_school_by_cluster", digits=3,
                notes="Per-school NPL estimates (school fixed effect, no penalty). Wilcoxon "
                      "rank-sum p-values are descriptive: the clusters were estimated on the "
                      "same data.")
    print(bycl.round(3).to_string())
    write_table(tab, c.out, "kmeans",
                "K-means (k=2) on per-school estimates vs C-Lasso", "tab:kmeans", digits=3,
                index=False, col_digits={"inertia": 1},
                notes="Per-school NPL estimates (hat_IC on each school alone). Schools with a "
                      "rank-deficient design are excluded; max|b|<=10 also drops quasi-separated "
                      "schools. z: z-scores; robust: (x-median)/"
                      "(1.4826 MAD) winsorised at +-3. ARI/agreement with the C-Lasso K=2 "
                      "partition on the same schools.")
    ok = info.fit_ok.values
    res = {"table": tab, "n_fit_ok": int(ok.sum()), "n_rank_deficient": int((~info.rank_ok).sum()),
           "n_extreme": int(info.extreme.sum()),
           "per_school_peer_median_by_cluster": {
               int(k) + 1: float(np.nanmedian(est[(c.base_labels == k) & ok, 0])) for k in (0, 1)},
           "per_school_peer_iqr": np.nanpercentile(est[ok, 0], [25, 75]).tolist(),
           "by_cluster_n30": bycl}
    write_json(c.out / "kmeans.json", res)
    print(tab.to_string())
    print({k: v for k, v in res.items() if k != "table"})
    return res


def sec_netvar(c: Ctx):
    a = c.args
    out = {}
    b = c.base
    for name in parse_list(a.variants, str):
        f = c.out / f"netvar_{name}.json"
        if f.exists() and not a.force:
            out[name] = json.loads(f.read_text())
            continue
        t0 = time.time()
        summ, path, spec = er.run_network_variant(name, c.y, c.X, c.FF, c.base_labels, b,
                                                  c.kvals, boot_B=a.boot_B, boot_seed=a.boot_seed,
                                                  verbose=True, csv_path=a.data)
        summ["seconds"] = time.time() - t0
        if name in ("a2", "c", "a3"):
            # peer-term change relative to the baseline for the students present in both
            if name == "a2":
                d = np.concatenate([spec["X_list"][i][:, 0] - c.X[g][:, 0]
                                    for i, g in enumerate(spec["school_index"])])
                summ["peer_term_change_maxabs"] = float(np.max(np.abs(d)))
            summ["share_no_friends_in_variant"] = float(np.mean(np.concatenate(
                [np.asarray(F).sum(1) == 0 for F in spec["FF_list"]])))
        write_json(f, summ)
        out[name] = jsonable(summ)
    rows, coef_rows = [], []
    Ks = c.kvals
    base_row = {"variant": "baseline", "schools": len(c.y), "students": sum(len(v) for v in c.y),
                "egos": sum(len(v) for v in c.y),
                "K_sel": int(min(Ks, key=lambda K: b["IC"][K]))}
    base_row.update({f"IC_K{K}": b["IC"][K] for K in Ks})
    pb2b = c.base_post_b2
    base_row.update({"sizes_K2": "/".join(map(str, c.base_sizes2)),
                     "ARI_K2": er.adjusted_rand_index(c.own_labels, c.base_labels),
                     "peer_pooled": b["post_b"][1][0][0], "peer_C1": pb2b[0][0],
                     "peer_C2": pb2b[1][0]})
    rows.append(base_row)
    coef_rows += [("baseline", "Pooled", b["post_b"][1][0]), ("baseline", "C1", pb2b[0]),
                  ("baseline", "C2", pb2b[1])]
    for name, s in out.items():
        pb2 = np.array(s["post_b_K2_aligned"], dtype=float)
        r = {"variant": name, "schools": s["n_schools"], "students": s["n_students"],
             "egos": s["n_egos"], "K_sel": s["K_selected"]}
        r.update({f"IC_K{K}": s["IC"].get(str(K)) for K in Ks})
        r.update({"sizes_K2": "/".join(map(str, s["sizes_K2_aligned"])), "ARI_K2": s["ARI_K2_vs_base"],
                  "peer_pooled": s["post_b_K1"][0], "peer_C1": pb2[0, 0], "peer_C2": pb2[1, 0]})
        if "r0" in out and "labels_K2_aligned" in s and "labels_K2_aligned" in out["r0"]:
            r0i = {g: l for g, l in zip(out["r0"]["school_index"], out["r0"]["labels_K2_aligned"])}
            pairs = [(l, r0i[g]) for g, l in zip(s["school_index"], s["labels_K2_aligned"])
                     if g in r0i]
            r["ARI_K2_vs_r0"] = er.adjusted_rand_index([u for u, _ in pairs], [v for _, v in pairs])
        if "wald_joint" in s:  # bootstrap Wald tests of C1 = C2 (raw estimates, --boot-B draws)
            wj = dict(zip(s["wald_joint"]["index"], s["wald_joint"]["p_chi2"]))
            r["p_equal_all"] = next((v for k, v in wj.items() if k.startswith("All")), None)
            r["p_equal_peer"] = wj.get("Peer effect only")
        rows.append(r)
        coef_rows += [(name, "Pooled", np.array(s["post_b_K1"])), (name, "C1", pb2[0]),
                      (name, "C2", pb2[1])]
        if "se_K2_aligned" in s:
            se = np.array(s["se_K2_aligned"])
            coef_rows += [(name, "SE C1", se[0]), (name, "SE C2", se[1])]
    tab = pd.DataFrame(rows).set_index("variant")
    write_table(tab, c.out, "network_variants", "Network robustness variants", "tab:netvar",
                digits=3, col_digits={f"IC_K{K}": 5 for K in Ks},
                notes="a1: students without in-sample friends excluded as egos (C-Lasso and "
                      "post-classification likelihoods), kept as alters; a2: also excluded from the "
                      "first-step likelihood; a3: dropped entirely (next-best variant); b: schools with "
                      "mean out-degree < 0.5 dropped; c: reciprocated ties only; q: schools with "
                      "quasi-separated first-step logits dropped; r0: original network, "
                      "first step recomputed with this module's seed stream; s1-s3: "
                      "load_empirical_lists with seed 1-3 (r0 and s1-s3 measure first-step noise). "
                      "Raw post-classification estimates; clusters aligned to the baseline; ARI on "
                      "common schools. p_equal_*: Wald tests of equal cluster coefficients with the "
                      "bootstrap covariance (only with --boot-B > 0).")
    width = max(len(v) for _, _, v in coef_rows)  # variant d has one extra covariate
    cols = SHORT + [f"x{j}" for j in range(len(SHORT), width)]
    ctab = pd.DataFrame([list(v) + [np.nan] * (width - len(v)) for _, _, v in coef_rows],
                        columns=cols, index=[f"{n}: {t}" for n, t, _ in coef_rows])
    write_table(ctab, c.out, "network_variants_coefs", "Coefficients under network variants",
                "tab:netvar_coefs", digits=3)
    write_json(c.out / "netvar.json", {"variants": out, "table": tab})
    print(tab.to_string())
    print(ctab.round(3).to_string())
    return out


def sec_contextual(c: Ctx):
    a = c.args
    res = {}
    for fs in parse_list(a.ctx_first_step, str):
        t0 = time.time()
        tab, summ, path = er.run_contextual(c.y, c.X, c.FF, er.group_from_labels(c.base_labels, 2),
                                            fs, c.kvals,
                                            boot_B=a.boot_B, boot_seed=a.boot_seed, verbose=True)
        summ["seconds"] = time.time() - t0
        write_table(tab, c.out, f"contextual_{fs}",
                    f"Contextual effects (first step: {fs})", f"tab:contextual_{fs}", digits=3,
                    notes="Regressors: peer effect, 7 covariates and friends' averages of the 7 "
                          "covariates (0 without in-sample friends); school fixed effects. Raw "
                          "post-classification estimates; re-classified clusters aligned to the "
                          f"baseline. IC: {summ['IC']}; K selected {summ['K_selected']}; ARI of the "
                          f"re-classified K=2 partition with the baseline {summ['ARI_K2_vs_base']:.3f}.")
        summ["table"] = tab
        res[fs] = summ
        print(tab.round(3).to_string())
        print({k: v for k, v in summ.items() if k != "table"})
    write_json(c.out / "contextual.json", res)
    return res


def sec_report(c: Ctx):
    summ = {"core_hash": c.core_hash, "data": str(c.args.data), "fingerprint": c.fingerprint}
    for name in ("checks", "network", "wald", "ic", "tuning", "starts", "subsample", "kmeans",
                 "netvar", "contextual"):
        f = c.out / f"{name}.json"
        if f.exists():
            d = json.loads(f.read_text())
            if name == "starts":
                d = d["summary"]
            if name == "netvar":
                d = d["table"]
            summ[name] = d
    write_json(c.out / "summary.json", summ)
    print(f"wrote {c.out / 'summary.json'}")
    return summ


# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sections", nargs="*", default=["all"], help="sections to run (default: all)")
    ap.add_argument("--data", required=True, help="Add_health_risky.csv (read in place)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--core", default=None, help="path to empirical_core.py (default: sibling file)")
    ap.add_argument("--kmax-ic", type=int, default=4, help="largest K for the IC path")
    ap.add_argument("--kmax", type=int, default=3,
                    help="largest K for tuning / subsample / variants / contextual")
    ap.add_argument("--lam-grid", default="0.05,0.1,0.2")
    ap.add_argument("--rho-grid", default="0.125,0.25,0.5")
    ap.add_argument("--n-starts", type=int, default=10)
    ap.add_argument("--start-range", default=None, help="a:b subset of start indices")
    ap.add_argument("--start-sd", type=float, default=0.1)
    ap.add_argument("--start-seed", type=int, default=1000)
    ap.add_argument("--start-K", default="2,3")
    ap.add_argument("--n-subsamples", type=int, default=50)
    ap.add_argument("--sub-range", default=None, help="a:b subset of subsample indices")
    ap.add_argument("--sub-frac", type=float, default=0.1)
    ap.add_argument("--sub-seed", type=int, default=5000)
    ap.add_argument("--kmeans-min-sizes", default="10,30,50")
    ap.add_argument("--kmeans-n-init", type=int, default=200)
    ap.add_argument("--kmeans-seed", type=int, default=7)
    ap.add_argument("--variants", default="r0,s1,s2,s3,a1,a2,a3,b,c")
    ap.add_argument("--ctx-first-step", default="contextual,baseline")
    ap.add_argument("--boot-B", type=int, default=0, help="bootstrap draws for variants/contextual")
    ap.add_argument("--boot-seed", type=int, default=2024)
    ap.add_argument("--base-partition", default=None,
                    help="CSV with n_students and cluster_K2 (1/2) per school, in load order: "
                         "reference partition for all comparisons (default: own baseline)")
    ap.add_argument("--wald-boot", default=None,
                    help="npz with bootstrap draws (B,2,p): post_b_parametric_list or beta_clusters")
    ap.add_argument("--wald-point", default=None,
                    help="npz with post_b_K2 or point_beta_clusters (default: --wald-boot file, "
                         "then the own baseline)")
    ap.add_argument("--wald-B", type=int, default=0, help="draw the K=2 bootstrap here if no file")
    ap.add_argument("--quick", action="store_true", help="10 subsamples, 3 random starts")
    ap.add_argument("--force", action="store_true", help="recompute cached replicates/variants")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--n_rule", default=None, choices=["mean", "max"],
                    help="n of both tuning rules (default: empirical_core.N_RULE, the paper's N/G)")
    ap.add_argument("--classo_metric", default=None, choices=["euclid", "within_diag"],
                    help="C-Lasso metric (default: empirical_core.CLASSO_METRIC, the scaled one)")
    a = ap.parse_args(argv)
    er.N_RULE, er.CLASSO_METRIC = a.n_rule, a.classo_metric
    if a.quick:
        a.n_subsamples = min(a.n_subsamples, 10)
        a.n_starts = min(a.n_starts, 3)
    secs = SECTIONS if "all" in a.sections else a.sections
    bad = [s for s in secs if s not in SECTIONS]
    if bad:
        ap.error(f"unknown sections {bad}; choose from {SECTIONS + ['all']}")
    c = Ctx(a)
    timing = {}
    for s in secs:
        t0 = time.time()
        print(f"\n===== {s} =====", flush=True)
        globals()[f"sec_{s}"](c)
        timing[s] = time.time() - t0
        print(f"===== {s}: {timing[s]:.0f}s", flush=True)
    tf = c.out / "timing.json"
    old = json.loads(tf.read_text()) if tf.exists() else {}
    old.update(timing)
    write_json(tf, old)


if __name__ == "__main__":
    main()
