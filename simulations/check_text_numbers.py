#!/usr/bin/env python3
"""Check the simulation numbers quoted in the text against the simulation tables.

Section 4 and Appendix C of the paper quote numbers from
Tables 1 to 4 and C.1 to C.4 (for example "to 0.798 for beta_1 at (400, 25)").  This script
reads the LaTeX files of the tables, as the table script writes them, and checks every quoted
number.  It needs no simulation output.

Usage (from the repository root)::

    python -I simulations/check_text_numbers.py                       # the paper's tables
    python -I simulations/check_text_numbers.py --tables <folder>     # a rebuilt folder

The classification rates of designs (ii) to (vii) are not printed in Table C.4.  They are in
``tab_app_dialpc.csv``, which the table script writes next to the table (14 rows of Monte Carlo
averages, one per design and cluster).  The paper's copy is in ``reference_tables/simulations``.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRID = [(G, n) for G in (100, 200, 400) for n in (25, 50, 100, 200)]
DESIGNS = ["(i)", "(ii)", "(iii)", "(iv)", "(v)", "(vi)", "(vii)"]
NUM = re.compile(r"^-?\d+(\.\d+)?$")


def panels(path: Path, keys: list) -> list:
    """Data rows of a table, split into panels of ``len(keys)`` rows: [{key: [numbers]}, ...]."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if "&" not in line or not line.rstrip().endswith("\\\\"):
            continue
        cells = [c.strip().replace("\\textbf{", "").replace("}", "") for c in line.rstrip()[:-2].split("&")]
        if all(NUM.match(c) for c in cells[1:]) and (NUM.match(cells[0]) or cells[0] in DESIGNS):
            rows.append(cells)
    k = len(keys)
    assert rows and len(rows) % k == 0, f"{path.name}: {len(rows)} data rows, expected a multiple of {k}"
    out = []
    for i in range(0, len(rows), k):
        pan = {}
        for key, cells in zip(keys, rows[i:i + k]):
            if isinstance(key, tuple):
                assert (int(cells[0]), int(cells[1])) == key, f"{path.name}: row {cells[:2]}, expected {key}"
                pan[key] = [float(c) for c in cells[2:]]
            else:
                assert cells[0] == key, f"{path.name}: row {cells[0]}, expected {key}"
                pan[key] = [float(c) for c in cells[1:]]
        out.append(pan)
    return out


class Checks:
    def __init__(self):
        self.n = self.bad = 0

    def eq(self, what, got, want):
        ok = got == want
        self.n += 1
        self.bad += not ok
        print(f"{'ok       ' if ok else 'DIFFERENT'}  {what}: {got}" + ("" if ok else f"   (text: {want})"))

    def true(self, what, cond):
        self.n += 1
        self.bad += not cond
        print(f"{'ok       ' if cond else 'FALSE    '}  {what}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tables", default=str(ROOT / "reference_tables" / "simulations"))
    a = ap.parse_args(argv)
    T = Path(a.tables)
    c = Checks()

    # ---- Table 1: columns K=1, K=2, K=3, K=4, % correct --------------------------------
    (t1,) = panels(T / "tab_ksel.tex", GRID)
    print("Table 1 (selection of the number of clusters)")
    c.eq("smallest percentage of replications with K = 2 selected", min(r[1] for r in t1.values()), 99.9)
    c.true("the classification rate does not fall as n grows, for every G",
           all(t1[(G, n1)][4] <= t1[(G, n2)][4] for G in (100, 200, 400)
               for n1, n2 in ((25, 50), (50, 100), (100, 200))))
    c.eq("(100, 200): K = 2 selected (%), groups classified correctly (%)", [t1[(100, 200)][1], t1[(100, 200)][4]],
         [100.0, 100.0])
    c.eq("(400, 25): groups misclassified (%)", round(100 - t1[(400, 25)][4], 1), 2.9)

    # ---- Table 2: beta_bar original (bias, RMSE, CR), debiased; beta original, debiased ----
    o1, o2 = panels(T / "tab_oracle.tex", GRID)
    print("\nTable 2 (oracle grouping)")
    c.eq("largest |bias| of the original estimator of beta_bar_k", max(abs(r[0]) for p in (o1, o2) for r in p.values()), 0.032)
    c.eq("coverage of the original interval of beta_1 at (400, 25)", o1[(400, 25)][8], 0.798)
    deb_cr = [r[j] for p in (o1, o2) for r in p.values() for j in (5, 11)]
    c.eq("coverage of the debiased intervals, smallest and largest", [min(deb_cr), max(deb_cr)], [0.933, 0.971])
    c.eq("largest |bias| of the debiased estimators", max(abs(r[j]) for p in (o1, o2) for r in p.values() for j in (3, 9)), 0.011)
    c.true("the debiased estimator of beta_k has the smaller |bias| and RMSE in every cell",
           all(abs(r[9]) <= abs(r[6]) and r[10] <= r[7] for p in (o1, o2) for r in p.values()))
    c.eq("RMSE of the estimator of beta_1 at (400, 25), original and debiased", [o1[(400, 25)][7], o1[(400, 25)][10]],
         [0.059, 0.035])
    c.eq("coverage of the debiased interval of beta_1 at (400, 25)", o1[(400, 25)][11], 0.962)

    # ---- Table 3: beta_bar pooled, original, debiased; beta pooled, original, debiased ----
    p1, p2 = panels(T / "tab_postclass.tex", GRID)
    print("\nTable 3 (post-classification)")
    c.eq("coverage of the debiased interval of beta_1 at (400, 25)", p1[(400, 25)][17], 0.906)
    c.true("the debiased estimator of beta_k has a |bias| of at most 0.003 once n >= 50",
           all(abs(p[k][15]) <= 0.003 for p in (p1, p2) for k in GRID if k[1] >= 50))

    # ---- Table 4: true value, pooled, original, debiased, oracle (bias, RMSE, CR each) ----
    a1, a2, aw = panels(T / "tab_ape.tex", GRID)
    print("\nTable 4 (average partial effects)")
    c.eq("bias of the pooled APE, cluster 1 and cluster 2 (rounded to two digits)",
         sorted({round(r[1], 2) for r in a1.values()}) + sorted({round(r[1], 2) for r in a2.values()}), [0.21, -0.23])
    c.true("the pooled APE of cluster 2 has the wrong sign in every cell",
           all(r[0] > 0 and r[0] + r[1] < 0 for r in a2.values()))
    c.eq("largest |bias| of the original APE when n >= 50",
         max(abs(p[k][4]) for p in (a1, a2, aw) for k in GRID if k[1] >= 50), 0.002)
    w25 = [aw[k][9] for k in GRID if k[1] == 25]
    c.eq("n = 25: coverage of the debiased weighted APE, smallest and largest", [min(w25), max(w25)], [0.928, 0.931])
    c25 = [a1[k][9] for k in GRID if k[1] == 25]
    c.eq("n = 25: coverage of the debiased APE of cluster 1, smallest and largest", [min(c25), max(c25)], [0.809, 0.878])
    c.true("n = 25: the debiased weighted APE has the smaller |bias| than that of cluster 1",
           all(abs(aw[k][7]) < abs(a1[k][7]) for k in GRID if k[1] == 25))

    # ---- Table C.1: (% K = 2, % correct) for c_rho = 0.05, 0.1, 0.2, 0.4 -----------------
    (tu,) = panels(T / "tab_app_tuning.tex", GRID)
    print("\nTable C.1 (C-Lasso tuning constant)")
    c.eq("smallest percentage of replications with K = 2 selected", min(r[j] for r in tu.values() for j in (0, 2, 4, 6)), 99.3)
    c.eq("n = 25: groups classified correctly (%) with c_rho = 0.1", sorted({tu[k][3] for k in GRID if k[1] == 25}), [97.1])
    c.eq("n = 25: groups classified correctly (%) with c_rho = 0.4", sorted({tu[k][7] for k in GRID if k[1] == 25}), [93.5, 93.6])
    c.true("n >= 100: the classification rate is the same for the four values of c_rho",
           all(len({tu[k][j] for j in (1, 3, 5, 7)}) == 1 for k in GRID if k[1] >= 100))

    # ---- Table C.2: beta_bar RE, CRE; beta RE, CRE ---------------------------------------
    r1, r2 = panels(T / "tab_fe_re.tex", GRID)
    print("\nTable C.2 (random effects and correlated random effects)")
    c.eq("coverage of the RE interval of beta_bar_1 at (400, 25)", r1[(400, 25)][2], 0.093)
    c.eq("largest |bias| of CRE", max(abs(r[j]) for p in (r1, r2) for r in p.values() for j in (3, 9)), 0.012)
    cre = [r[j] for p in (r1, r2) for r in p.values() for j in (5, 11)]
    c.eq("coverage of the CRE intervals, smallest and largest", [min(cre), max(cre)], [0.935, 0.961])
    c.true("the |bias| of RE falls as n grows, for every G, cluster and coefficient",
           all(abs(p[(G, n1)][j]) > abs(p[(G, n2)][j]) for p in (r1, r2) for j in (0, 6)
               for G in (100, 200, 400) for n1, n2 in ((25, 50), (50, 100), (100, 200))))

    # ---- Table C.4: beta_bar original, debiased; beta original, debiased, by design -------
    d1, d2 = panels(T / "tab_app_dialpc.tex", DESIGNS)
    print("\nTable C.4 (designs (i) to (vii) at (400, 50))")
    orig = [p[d][8] for p in (d1, d2) for d in DESIGNS]
    c.eq("coverage of the original intervals of beta_1 and beta_2, smallest and largest", [min(orig), max(orig)], [0.848, 0.915])
    deb = [p[d][11] for p in (d1, d2) for d in DESIGNS if not (p is d1 and d == "(iii)")]
    c.eq("coverage of the debiased intervals of beta_1 and beta_2 (without beta_1 in design (iii)), smallest and largest",
         [min(deb), max(deb)], [0.938, 0.962])
    c.eq("design (iii), debiased beta_1: bias and coverage", [d1["(iii)"][9], d1["(iii)"][11]], [0.011, 0.908])
    c.eq("design (v), beta_bar_1: coverage of the original and the debiased interval", [d1["(v)"][2], d1["(v)"][5]], [0.888, 0.962])
    c.eq("design (v), beta_bar_1: bias of the original and the debiased estimator", [d1["(v)"][0], d1["(v)"][3]], [0.063, -0.001])
    c.eq("designs (ii), (i), (iii): bias of the original estimator of beta_2", [d2[d][6] for d in ("(ii)", "(i)", "(iii)")],
         [0.022, 0.023, 0.028])
    c.eq("designs (ii), (i), (iii): bias of the original estimator of beta_1", [d1[d][6] for d in ("(ii)", "(i)", "(iii)")],
         [-0.025, -0.020, -0.012])
    deb3 = [p[d][11] for p in (d1, d2) for d in ("(i)", "(ii)", "(iii)") if not (p is d1 and d == "(iii)")]
    c.eq("designs (i) to (iii): coverage of the debiased intervals of beta_1 and beta_2 (without beta_1 in (iii))",
         [min(deb3), max(deb3)], [0.950, 0.962])
    c.eq("design (vi), debiased beta_bar_1 and beta_1: bias and coverage",
         [d1["(vi)"][3], d1["(vi)"][5], d1["(vi)"][9], d1["(vi)"][11]], [-0.002, 0.951, 0.001, 0.946])

    # ---- classification in the designs (CSV written next to Table C.4) --------------------
    f = T / "tab_app_dialpc.csv"
    print("\nClassification in designs (i) to (vii)")
    if f.exists():
        rows = [r for r in csv.DictReader(f.open(encoding="utf-8")) if r.get("cluster") in ("1", "1.0")]
        want = ["uni_anchor", "uni_gx0", "uni_gx1", "uni_bb0p5", "uni_bb3", "uni_nf2", "uni_nf10"]
        by = {w: next(r for r in rows if r["design"].startswith(w + "_")) for w in want}
        c.eq("replications with K = 2 selected (%), designs (i) to (vii)",
             [round(float(by[w]["pct_K2"]), 1) for w in want], [100.0] * 7)
        pc = [round(float(by[w]["pct_correct"]), 1) for w in want]
        c.eq("groups classified correctly (%), design (iii)", pc[2], 98.9)
        c.eq("groups classified correctly (%), the other designs, smallest and largest",
             [min(pc[:2] + pc[3:]), max(pc[:2] + pc[3:])], [99.7, 99.8])
    else:
        print("skipped    tab_app_dialpc.csv is not in the folder")

    print(f"\n{c.n} checks, {c.bad} differ from the text.")
    if c.bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
