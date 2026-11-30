"""Job 272 read (#64; rule in run_data/2026-11-30_job272_catalogue-k/README.md, written before the run).
Two templates per route: k = 0 (v090) and k = -0.10 (catalogue-k). Cells: TR/KT plain TVLQR, FT/CT fixed k -0.10,
truth; FQ/CQ fixed k, amcl. K*/C* replay the k-aware template.
PRIMARY: C minus F, per-plan mean door-line deviation from the REPLAYED plan (+ = inward; door_margin.py's per_door
unchanged), Wilcoxon over plans, two-sided, truth and amcl, Holm over the two.
SECONDARY (descriptive): K minus T (the template alone); door position against the k = 0 plan's door line for every
cell (a fixed reference); contact runs; arrival; miss > 0.5 m; median peak cross-track; correction effort
int ||u_bar|| dt, u_bar = executed wheel command minus the replayed plan's command at the same index [rad/s * s].
usage: read272.py > read272.txt"""
import os, sys, json, glob, collections
import numpy as np
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.abspath(os.path.join(HERE, "../../.."))
sys.argv = [sys.argv[0]]
P = os.path.join(R, "figures/2026-10-13/job267_read/door_margin.py")
g = {"__file__": P}; exec(open(P).read().split('\nJ = "2026')[0], g)
J = "2026-11-30_job272_catalogue-k"
K0 = os.path.join(R, "run_data/2026-10-12_nojob_plan-set-v3-fast/v090/plans")
CELLS = ["TR", "KT", "FT", "CT", "FQ", "CQ"]
data = {c: g["per_door"](f"{J}/runs:{c}") for c in CELLS}


def per_plan(d):
    acc = collections.defaultdict(list)
    for (plan, di), v in d.items():
        acc[plan] += [x[1] for x in v if np.isfinite(x[1])]
    return {p: np.mean(v) for p, v in acc.items() if v}


def holm(ps):
    o = np.argsort(ps); out = np.empty(len(ps)); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(ps) - i) * ps[j])); out[j] = run
    return out


def paired(a, b):
    A, B = per_plan(data[a]), per_plan(data[b]); ks = sorted(set(A) & set(B))
    d = np.array([A[k] - B[k] for k in ks])
    return ks, A, B, d, (wilcoxon(d).pvalue if (d != 0).any() else 1.0)


def show(lab, ks, A, B, d, p, ph=None):
    print(f"  {lab}: plans {len(ks)} | {np.median([B[k] for k in ks]):+.4f} -> {np.median([A[k] for k in ks]):+.4f} | "
          f"paired median {np.median(d):+.4f} mean {d.mean():+.4f} | inward on {int((d > 0).sum())}/{len(d)} | p {p:.3g}"
          + (f" Holm {ph:.3g}" if ph is not None else ""))


print("PRIMARY: C minus F, door deviation from the replayed plan (m, + = inward), Wilcoxon over plans, Holm over 2")
prim = {"truth": paired("CT", "FT"), "amcl": paired("CQ", "FQ")}
for (loc, v), ph in zip(prim.items(), holm([v[4] for v in prim.values()])):
    show(f"{loc:5s} F -> C", *v, ph)
print("\nSECONDARY: K minus T (template alone, plain TVLQR, truth)")
show("truth T -> K", *paired("KT", "TR"))


def rows(c):
    return [json.loads(l) for f in glob.glob(f"{g['RD']}/{J}/runs/{c}/rows.s*.jsonl") for l in open(f) if l.strip()]


def track(r, c):
    tp = f"{g['RD']}/{J}/runs/{c}/s{r['seed']}/{os.path.basename(r.get('track_path') or 'x')}"
    return np.load(tp) if os.path.isfile(tp) else None


print("\nSECONDARY: door position against the k = 0 plan's door line (m, + = inward), per-plan mean, median over plans")
absd = {}
for c in CELLS:
    acc = collections.defaultdict(list)
    for r in rows(c):
        z = track(r, c)
        if z is None or len(z["track"]) < 5: continue
        ref = os.path.join(K0, os.path.basename(r["plan_path"]))
        P0 = np.load(ref)["poses"][:, :2]
        for o, h, m, *_ in g["doors"](ref.replace(R + "/", "/home/programmer/")):
            dev = g["y_at_door"](g["to_frame"](z["track"][:, 1:3], o, h, m)) - g["y_at_door"](g["to_frame"](P0, o, h, m))
            if np.isfinite(dev): acc[os.path.basename(r["plan"])].append(dev)
    absd[c] = {p: np.mean(v) for p, v in acc.items()}
    print(f"  {c}: plans {len(absd[c])} median {np.median(list(absd[c].values())):+.4f}")
for a, b in [("CT", "FT"), ("CQ", "FQ"), ("KT", "TR")]:
    ks = sorted(set(absd[a]) & set(absd[b])); d = np.array([absd[a][k] - absd[b][k] for k in ks])
    print(f"  {b} -> {a}: paired median {np.median(d):+.4f} inward on {int((d > 0).sum())}/{len(d)} p {wilcoxon(d).pvalue:.3g}")

print("\nSECONDARY: per cell: runs, contact runs, arrived, miss > 0.5 m, median peak cross-track, median int ||u_bar|| dt")
eff = {}
for c in CELLS:
    rs = rows(c); fe = np.array([r["final_err"] for r in rs if r.get("final_err") is not None])
    e = collections.defaultdict(list)
    for r in rs:
        z = track(r, c)
        if z is None or r.get("drive_t0") is None or not len(z["wheel_t"]): continue
        pc = np.load(r["plan_path"].replace("/home/programmer/", R + "/"))["wheel_cmds"]
        t = z["wheel_t"]; k = np.clip(np.round((t - r["drive_t0"]) / 0.1).astype(int), 0, len(pc) - 1)
        u = z["wheel_cmd"][:, [0, 2]] - pc[k]
        dt = np.diff(np.append(t, t[-1]))
        e[os.path.basename(r["plan"])].append(float((np.hypot(*u.T) * dt).sum()))
    eff[c] = {p: np.mean(v) for p, v in e.items()}
    print(f"  {c}: n {len(rs)} contact {sum((r.get('wall_overlap_s') or 0) > 0 for r in rs)} arrived "
          f"{sum(r['outcome'] == 'arrived' for r in rs)} miss {int((fe > 0.5).sum())} peakXT "
          f"{np.median([r['max_cross_track'] for r in rs if r.get('max_cross_track') is not None]):.3f} "
          f"effort {np.median(list(eff[c].values())) if eff[c] else float('nan'):.2f}")
for a, b in [("CT", "FT"), ("CQ", "FQ"), ("KT", "TR")]:
    ks = sorted(set(eff[a]) & set(eff[b])); d = np.array([eff[a][k] - eff[b][k] for k in ks])
    print(f"  effort {b} -> {a}: paired median {np.median(d):+.3f} lower on {int((d < 0).sum())}/{len(d)} p {wilcoxon(d).pvalue:.3g}")
