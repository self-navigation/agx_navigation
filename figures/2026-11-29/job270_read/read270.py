#!/usr/bin/env python3
"""Job 270 read (review item 5): the numbers of the paper's Table tab:zones.

Runs whose planner timed out (no drive_t0; Fi f6_medium_0260, S4 f6_corridor_0257, A f6_long_0140) are excluded,
and every comparison with S0 is paired over the plans completed in both cells. Contacts = wall_overlap_s > 0
(phantom walls), exact two-sided sign test; peak cross-track: Wilcoxon on the paired differences. Holm over the
seven comparisons of each column.

    .venv/bin/python figures/2026-11-29/job270_read/read270.py run_data/2026-11-29_job270_scenario-zones
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import binomtest, wilcoxon

D = sys.argv[1]
CELLS = ["T", "Fo", "Fi", "S0", "S1", "S2", "S4", "A"]
rows = {}
for c in CELLS:
    rows[c] = {}
    for f in glob.glob(os.path.join(D, c, "rows.s*.jsonl")):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                rows[c][os.path.basename(r["plan"])] = r


def done(r):
    return r.get("outcome") != "stack-failed" and r.get("drive_t0") is not None


def contact(r):
    return int((r.get("wall_overlap_s") or 0) > 0)


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    out, run = np.empty_like(ps), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        out[j] = run
    return out


ref = rows["S0"]
res = {}
for c in CELLS:
    R = {p: r for p, r in rows[c].items() if done(r)}
    P = sorted(p for p in R if p in ref and done(ref[p]))
    dc = np.array([contact(R[p]) - contact(ref[p]) for p in P])
    dx = np.array([R[p]["max_cross_track"] - ref[p]["max_cross_track"] for p in P])
    npos, nneg = int((dc > 0).sum()), int((dc < 0).sum())
    pc = binomtest(npos, npos + nneg).pvalue if npos + nneg else 1.0
    px = wilcoxon(dx).pvalue if (dx != 0).any() else 1.0
    res[c] = dict(n=len(R), timeouts=sorted(set(rows[c]) - set(R)), cont=sum(contact(r) for r in R.values()),
                  xt=float(np.median([r["max_cross_track"] for r in R.values()])), n_pair=len(P),
                  dxt=float(np.median(dx)), pc=pc, px=px)
others = [c for c in CELLS if c != "S0"]
for key in ("pc", "px"):
    for c, h in zip(others, holm([res[c][key] for c in others])):
        res[c][key + "_holm"] = float(h)

print(f"{'cell':4} {'n':>3} {'cont':>4} {'medXT':>6} {'pairs':>5} {'dXT cm':>7} {'p_cont Holm':>11} {'p_XT Holm':>10}  timeouts")
for c in CELLS:
    r = res[c]
    hc = f"{r['pc_holm']:.2g}" if c != "S0" else "-"
    hx = f"{r['px_holm']:.2g}" if c != "S0" else "-"
    print(f"{c:4} {r['n']:3d} {r['cont']:4d} {r['xt']:6.3f} {r['n_pair']:5d} {100 * r['dxt']:+7.1f} {hc:>11} {hx:>10}  "
          f"{' '.join(r['timeouts'])}")
