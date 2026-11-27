"""Job 269 follow-up (post hoc, descriptive): job 269 vs job 268 same-layout cells, per-plan door deviation, Wilcoxon (plant/rig drift check: job 269 ran without a GPU). usage: drift269.py > drift269.txt"""
import os, sys, json, glob, collections, numpy as np
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.abspath(os.path.join(HERE, "../../..")); sys.argv=[sys.argv[0]]
P = os.path.join(R, "figures/2026-10-13/job267_read/door_margin.py")
g = {"__file__": P}; exec(open(P).read().split('\nJ = "2026')[0], g)
def pp(spec):
    acc = collections.defaultdict(list)
    for (plan, di), v in g["per_door"](spec).items(): acc[plan] += [x[1] for x in v if np.isfinite(x[1])]
    return {p: np.mean(v) for p, v in acc.items() if v}
J8="2026-10-13_job268_door-deviation"; J9="2026-11-26_job269_dk-sweep"
for old, new in [("QR","TQ"),("FQ","F100Q"),("RR","TR"),("FR","F100R"),("TR","TT"),("FT","F100T")]:
    a = pp(f"{J8}/test:{old}+{J8}/dev:{old}"); b = pp(f"{J9}/B_test:{new}+{J9}/B_dev:{new}")
    ks = sorted(set(a)&set(b)); d = np.array([b[k]-a[k] for k in ks])
    rt = lambda pat: np.median([json.loads(l).get("rtf") or np.nan for f in glob.glob(pat) for l in open(f) if l.strip()])
    print(f"{old:3s}->{new:6s} plans {len(ks)} 268 median {np.median([a[k] for k in ks]):+.4f} 269 median {np.median([b[k] for k in ks]):+.4f} diff median {np.median(d):+.4f} p {wilcoxon(d).pvalue:.3g}")
