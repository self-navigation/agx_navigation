"""Job 269 registered read (rules in run_data/2026-11-26_job269_dk-sweep/README.md, written before the run).
Part B (calibrated tyre, v_max 0.9): per-plan mean door-line deviation (job 268's measure, door_margin.py unchanged),
F<m> minus T, Wilcoxon over plans, Holm over 18 tests. Part A (original tyre): contact runs per plan, P<m> vs F<m>,
Wilcoxon over plans, Holm over 12 tests; F<m> vs T, F100/P100/T vs jobs 255-257. usage: read269.py > read269.txt"""
import os, sys, json, glob, collections
import numpy as np
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.abspath(os.path.join(HERE, "../../.."))
sys.argv = [sys.argv[0]]
P = os.path.join(R, "figures/2026-10-13/job267_read/door_margin.py")
g = {"__file__": P}; exec(open(P).read().split('\nJ = "2026')[0], g)
RD = g["RD"]; J = "2026-11-26_job269_dk-sweep"
LOC = {"Q": "amcl", "R": "rtab", "T": "truth"}
MS = ["050", "075", "090", "100", "110", "125", "150"]


def rows(parts, cell):
    return [json.loads(l) for p in parts for f in sorted(glob.glob(f"{RD}/{J}/{p}/{cell}/rows.s*.jsonl"))
            for l in open(f) if l.strip()]


def contact(r): return (r.get("wall_overlap_s") or 0) > 0


def per_plan_dev(parts, cell):
    d = g["per_door"]("+".join(f"{J}/{p}:{cell}" for p in parts))
    acc = collections.defaultdict(list)
    for (plan, di), v in d.items():
        acc[plan] += [x[1] for x in v if np.isfinite(x[1])]
    return {p: np.mean(v) for p, v in acc.items() if v}


def holm(ps):
    """Holm-adjusted p-values, same order as ps."""
    o = np.argsort(ps); n = len(ps); adj = np.empty(n); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (n - i) * ps[j])); adj[j] = run
    return adj


def wx(d):
    d = np.asarray(d, float)
    return wilcoxon(d).pvalue if np.any(d != 0) else 1.0


def describe(parts, cells):
    for c in cells:
        rs = rows(parts, c)
        fe = np.array([r["final_err"] for r in rs if r.get("final_err") is not None])
        tt = [r["travel_time"] for r in rs if r.get("travel_time") is not None]
        print(f"  {c:6s}: n {len(rs):3d} contact {sum(map(contact, rs)):3d} arrived {sum(r['outcome'] == 'arrived' for r in rs):3d} "
              f"miss>0.5 {int((fe > 0.5).sum()):2d} median final_err {np.median(fe):.3f} median travel {np.median(tt):.1f} s")


# ------------------------------------------------------------------ part B
B = ["B_test", "B_dev"]
print("=" * 100 + "\nPART B: calibrated tyre, v_max 0.9, k_true (nominal-speed calibration) -0.10, 63 plans x seeds 3-5")
devB = {f"{a}{l}": per_plan_dev(B, f"{a}{l}") for l in LOC for a in ["T"] + [f"F{m}" for m in MS] + ["P100"]}
print("\nPRIMARY: F<m> minus T, per-plan mean door deviation (m, + = inward), Wilcoxon over plans, Holm over 18 (m != 1)")
tests = []; res = {}
for l, ln in LOC.items():
    T = devB[f"T{l}"]
    for m in MS:
        F = devB[f"F{m}{l}"]; ks = sorted(set(T) & set(F)); d = np.array([F[k] - T[k] for k in ks])
        res[(l, m)] = (len(ks), np.median([T[k] for k in ks]), np.median([F[k] for k in ks]), np.median(d), d.mean(),
                       int((d > 0).sum()), wx(d))
        if m != "100": tests.append((l, m))
adj = dict(zip(tests, holm([res[t][-1] for t in tests])))
for l, ln in LOC.items():
    print(f"  {ln}:")
    for m in MS:
        n, mt, mf, md, mn, pos, p = res[(l, m)]
        tag = "  (job 268 replication, own test)" if m == "100" else f"  Holm p {adj[(l, m)]:.3g}"
        print(f"    m {int(m) / 100:.2f} (k {-0.10 * int(m) / 100:+.3f}): plans {n} | T median {mt:+.4f} | F median {mf:+.4f} | "
              f"shift median {md:+.4f} mean {mn:+.4f} | inward {pos}/{n} | p {p:.3g}{tag}")
for sign, sub in (("smaller |k| (m < 1)", ["090", "075", "050"]), ("larger |k| (m > 1)", ["110", "125", "150"])):
    ok = [m for m in sub if all(adj[(l, m)] < 0.05 and res[(l, m)][3] > 0 for l in LOC)]
    # largest |m-1| such that it (and, reading the rule literally, that multiplier alone) survives under all three
    print(f"  tolerated error, {sign}: multipliers surviving Holm with an inward shift under all 3 localizers: "
          f"{[int(m) / 100 for m in ok]} -> largest |m-1| = {max([abs(int(m) / 100 - 1) for m in ok], default=None)}")

print("\nMedian per-plan door deviation against m (m, + = inward); T = TVLQR k 0")
print("  " + " " * 6 + "".join(f"{x:>9s}" for x in ["T"] + [f"{int(m) / 100:.2f}" for m in MS] + ["P1.00"]))
for l, ln in LOC.items():
    print(f"  {ln:6s}" + "".join(f"{np.median(list(devB[c].values())):+9.4f}" for c in [f"T{l}"] + [f"F{m}{l}" for m in MS] + [f"P100{l}"]))

print("\nSECONDARY: P100 vs F100 door deviation (P minus F), Wilcoxon over plans")
for l, ln in LOC.items():
    Pd, Fd = devB[f"P100{l}"], devB[f"F100{l}"]; ks = sorted(set(Pd) & set(Fd)); d = np.array([Pd[k] - Fd[k] for k in ks])
    print(f"  {ln:5s}: plans {len(ks)} | median diff {np.median(d):+.4f} | p {wx(d):.3g}")
print("\nSECONDARY (descriptive): runs per cell (189 = 63 plans x 3 seeds)")
for l in LOC: describe(B, [f"T{l}"] + [f"F{m}{l}" for m in MS] + [f"P100{l}"])

# ------------------------------------------------------------------ part A
A = ["A_test"]
print("\n" + "=" * 100 + "\nPART A: original tyre, mu 0.5, k_true -0.33, 42 test plans x seeds 0-2")


def contacts_per_plan(cell):
    c = collections.Counter(); seen = set()
    for r in rows(A, cell):
        p = os.path.basename(r["plan"]); seen.add(p); c[p] += contact(r)
    return {p: c[p] for p in seen}


cA = {f"{a}{l}": contacts_per_plan(f"{a}{l}") for l in LOC
      for a in ["T"] + [f"F{m}" for m in MS] + [f"P{m}" for m in ["050", "075", "100", "125", "150"]]}
print("\nPRIMARY: P<m> vs F<m>, contact runs per plan (0-3), Wilcoxon over plans (P minus F), Holm over 12")
tests = []; resA = {}
for l in LOC:
    for m in ["050", "075", "125", "150"]:
        Pc, Fc = cA[f"P{m}{l}"], cA[f"F{m}{l}"]; ks = sorted(set(Pc) & set(Fc)); d = np.array([Pc[k] - Fc[k] for k in ks])
        resA[(l, m)] = (len(ks), sum(Fc[k] for k in ks), sum(Pc[k] for k in ks), int((d < 0).sum()), int((d > 0).sum()), wx(d))
        tests.append((l, m))
adjA = dict(zip(tests, holm([resA[t][-1] for t in tests])))
for l, ln in LOC.items():
    for m in ["050", "075", "125", "150"]:
        n, sf, sp, better, worse, p = resA[(l, m)]
        print(f"  {ln:5s} m {int(m) / 100:.2f} (k {-0.33 * int(m) / 100:+.3f}): plans {n} | contacts fixed {sf:3d} adaptive {sp:3d} | "
              f"adaptive fewer on {better}, more on {worse} | p {p:.3g} Holm {adjA[(l, m)]:.3g}")

print("\nSECONDARY: contact runs per cell (of 126); F<m> vs T and P<m> vs T Wilcoxon over plans (cell minus T)")
print("  " + " " * 6 + "".join(f"{x:>8s}" for x in ["T"] + [f"F{int(m) / 100:.2f}" for m in MS]))
for l, ln in LOC.items():
    print(f"  {ln:6s}" + "".join(f"{sum(cA[c].values()):8d}" for c in [f"T{l}"] + [f"F{m}{l}" for m in MS]))
print("  " + " " * 6 + "".join(f"{x:>8s}" for x in ["", "P0.50", "P0.75", "", "P1.00", "", "P1.25", "P1.50"]))
for l, ln in LOC.items():
    print(f"  {ln:6s}" + " " * 8 + "".join(f"{sum(cA[f'P{m}{l}'].values()):8d}" if f"P{m}{l}" in cA else " " * 8 for m in MS))
for l, ln in LOC.items():
    T = cA[f"T{l}"]
    s = []
    for c in [f"F{m}{l}" for m in MS] + [f"P{m}{l}" for m in ["050", "075", "100", "125", "150"]]:
        X = cA[c]; ks = sorted(set(T) & set(X)); s.append(f"{c[:-1]} {wx([X[k] - T[k] for k in ks]):.2g}")
    print(f"  {ln:5s} vs T: " + " | ".join(s))

print("\nSECONDARY: door-line deviation per m, part A (median per-plan mean, m, + = inward)")
devA = {f"{a}{l}": per_plan_dev(A, f"{a}{l}") for l in LOC for a in ["T"] + [f"F{m}" for m in MS]}
print("  " + " " * 6 + "".join(f"{x:>9s}" for x in ["T"] + [f"{int(m) / 100:.2f}" for m in MS]))
for l, ln in LOC.items():
    print(f"  {ln:6s}" + "".join(f"{np.median(list(devA[c].values())):+9.4f}" for c in [f"T{l}"] + [f"F{m}{l}" for m in MS]))

print("\nSECONDARY: plant-drift check vs the same layouts (contacts of 126): job 255 TVLQR QR/RR(256)/TR, job 257 F*/P*")
ref = {"T": (50, 57, 52), "F100": (9, 14, 8), "P100": (10, 20, 9)}
for a, rr in ref.items():
    now = [sum(cA[f"{a}{l}"].values()) for l in LOC]
    print(f"  {a:5s}: then amcl/rtab/truth {rr} | now {tuple(now)}")
print("\nSECONDARY (descriptive): runs per cell, part A")
for l in LOC: describe(A, [f"T{l}"] + [f"F{m}{l}" for m in MS] + [f"P{m}{l}" for m in ["050", "075", "100", "125", "150"]])
