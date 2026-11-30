"""Job 272 add-on: door line of the k-aware plan against the k = 0 plan's (m, + = inward), per plan mean.
Explains the read's two door references. usage: plan_offset272.py > plan_offset272.txt"""
import os, sys, glob, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.abspath(os.path.join(HERE, "../../.."))
sys.argv = [sys.argv[0]]
P = os.path.join(R, "figures/2026-10-13/job267_read/door_margin.py")
g = {"__file__": P}; exec(open(P).read().split('\nJ = "2026')[0], g)
K0 = os.path.join(R, "run_data/2026-10-12_nojob_plan-set-v3-fast/v090/plans")
KK = os.path.join(R, "run_data/2026-11-30_nojob_catalogue-k/k010_v090/plans")
names = [l.split()[0] for l in open(os.path.join(R, "tools/jobs/v090_cat83.txt")) if l.strip() and not l.startswith("#")]
off = {}
for n in names:
    b = os.path.basename(n); b = b if b.endswith(".npz") else b + ".npz"
    ref, kk = os.path.join(K0, b), os.path.join(KK, b)
    if not (os.path.isfile(ref) and os.path.isfile(kk)): continue
    P0, PK = np.load(ref)["poses"][:, :2], np.load(kk)["poses"][:, :2]
    v = []
    for o, h, m, *_ in g["doors"](ref.replace(R + "/", "/home/programmer/")):
        d = g["y_at_door"](g["to_frame"](PK, o, h, m)) - g["y_at_door"](g["to_frame"](P0, o, h, m))
        if np.isfinite(d): v.append(d)
    if v: off[b] = np.mean(v)
x = np.array(list(off.values()))
print(f"k-aware plan door line minus k = 0 plan's: plans {len(x)} median {np.median(x):+.4f} mean {x.mean():+.4f} "
      f"inward on {(x > 0).sum()}/{len(x)} | quartiles {np.percentile(x, 25):+.4f} {np.percentile(x, 75):+.4f}")
