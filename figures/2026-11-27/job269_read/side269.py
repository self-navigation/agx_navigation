"""Job 269 follow-up (post hoc, descriptive): door contacts split by turn side (dev < 0 = outward) for selected cells. usage: side269.py > side269.txt"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.abspath(os.path.join(HERE, "../../..")); sys.argv=[sys.argv[0]]
P = os.path.join(R, "figures/2026-10-13/job267_read/door_margin.py")
g = {"__file__": P}; exec(open(P).read().split('\nJ = "2026')[0], g)
J = "2026-11-26_job269_dk-sweep"
for part, cells in (("B", ["TQ","F100Q","F125Q","F150Q","TT","F150T","TR","F150R"]), ("A", ["TQ","F100Q","F150Q","TT","F150T"])):
    ps = ["B_test","B_dev"] if part=="B" else ["A_test"]
    for c in cells:
        d = g["per_door"]("+".join(f"{J}/{p}:{c}" for p in ps))
        hits = [x[1] for v in d.values() for x in v if x[2] and np.isfinite(x[1])]
        print(part, c, "door contacts", len(hits), "outward(dev<0)", sum(h < 0 for h in hits), "inward", sum(h > 0 for h in hits))
