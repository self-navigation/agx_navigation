"""Job 271 read (rule in run_data/2026-11-30_job271_door-deviation-new40/README.md, written before the run): job 268's
registered read on 40 new routes. Primary: per plan, mean signed door-line deviation (+ = inward) over its doors and
seeds (door_margin.py's per_door unchanged); fixed k minus TVLQR, Wilcoxon over plans, two-sided, per localizer, Holm
over the three. Secondary (descriptive): contact runs, arrival, miss > 0.5 m. usage: read271.py > read271.txt"""
import os, sys, json, glob, collections
import numpy as np
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.abspath(os.path.join(HERE, "../../.."))
sys.argv = [sys.argv[0]]
P = os.path.join(R, "figures/2026-10-13/job267_read/door_margin.py")
g = {"__file__": P}; exec(open(P).read().split('\nJ = "2026')[0], g)
J = "2026-11-30_job271_door-deviation-new40"
data = {c: g["per_door"](f"{J}/runs:{c}") for c in ["QR", "FQ", "RR", "FR", "TR", "FT"]}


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


print("PRIMARY: fixed k minus TVLQR, per-plan mean door deviation (m, + = inward), Wilcoxon over plans, two-sided, Holm over 3")
res = {}
for loc, (b, f) in {"amcl": ("QR", "FQ"), "rtab": ("RR", "FR"), "truth": ("TR", "FT")}.items():
    B, F = per_plan(data[b]), per_plan(data[f]); ks = sorted(set(B) & set(F))
    d = np.array([F[k] - B[k] for k in ks])
    res[loc] = (ks, B, F, d, wilcoxon(d).pvalue)
for (loc, (ks, B, F, d, p)), ph in zip(res.items(), holm([v[4] for v in res.values()])):
    print(f"  {loc:5s}: plans {len(ks)} | TVLQR median {np.median([B[k] for k in ks]):+.4f} | fixed median {np.median([F[k] for k in ks]):+.4f} | "
          f"paired shift median {np.median(d):+.4f} mean {d.mean():+.4f} | inward on {int((d > 0).sum())}/{len(d)} plans | p {p:.3g} Holm {ph:.3g}")

print("\nSECONDARY (descriptive): contact runs, arrival, miss > 0.5 m")
for c in data:
    rs = [json.loads(l) for f in glob.glob(f"{g['RD']}/{J}/runs/{c}/rows.s*.jsonl") for l in open(f) if l.strip()]
    fe = np.array([r["final_err"] for r in rs if r.get("final_err") is not None])
    print(f"  {c}: n {len(rs)} contact {sum((r.get('wall_overlap_s') or 0) > 0 for r in rs)} arrived {sum(r['outcome'] == 'arrived' for r in rs)} miss {int((fe > 0.5).sum())}")
