#!/usr/bin/env python3
"""Job 271 in the form of tab:highspeed: per-plan door deviation (TVLQR vs fixed k), cluster-bootstrap CI of the
median paired shift, r_rb, Wilcoxon p, Holm over 3; plus pooled 268+271 (80 plans), descriptive.

    .venv/bin/python figures/2026-11-30/job271_read/stats271.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../tools"))
import effect_sizes as E  # noqa: E402

J271 = "2026-11-30_job271_door-deviation-new40"
CELLS = {"amcl": ("QR", "FQ"), "rtab": ("RR", "FR"), "truth": ("TR", "FT")}


def stats(sources, label):
    res, ps = {}, []
    for l, (b, f) in CELLS.items():
        B, F = {}, {}
        for job, parts in sources:
            B.update({(job, k): v for k, v in E.door_dev_plans(job, parts, b).items()})
            F.update({(job, k): v for k, v in E.door_dev_plans(job, parts, f).items()})
        ks = sorted(set(B) & set(F))
        d = np.array([F[k] - B[k] for k in ks])
        lo, hi = E.boot_ci(len(ks), E.rng_for(label), lambda idx: np.median(d[idx], axis=1))
        p = E.wx_p(d)
        res[l] = (len(ks), np.median([B[k] for k in ks]), np.median([F[k] for k in ks]), np.median(d), lo, hi,
                  E.rank_biserial(d), p)
        ps.append(p)
    print(label)
    for (l, r), h in zip(res.items(), E.holm(ps)):
        n, mb, mf, md, lo, hi, rb, p = r
        print(f"  {l:5} plans {n} | TVLQR {mb:+.3f} | fixed {mf:+.3f} | shift {md:+.3f} [{lo:.3f},{hi:.3f}] | "
              f"r_rb {rb:.2f} | p {p:.2g} Holm {h:.2g}")


stats([(J271, ("runs",))], "job 271 (40 new routes; no-GPU VM)")
stats([(E.J268, ("test", "dev")), (J271, ("runs",))], "pooled 268 + 271 (80 routes; descriptive: amcl crosses the GPU boundary)")
