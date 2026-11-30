#!/usr/bin/env python3
"""Job 272 in the form of tab:highspeed: per-plan door deviation from the replayed plan, F (k = 0 template) vs C
(k-aware template), and T vs K; cluster-bootstrap CI of the median paired shift, r_rb, Wilcoxon p; Holm over the
registered two (truth, amcl). Same estimator as stats271.py.

    .venv/bin/python figures/2026-11-30/job272_read/stats272.py > figures/2026-11-30/job272_read/stats272.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../tools"))
import effect_sizes as E  # noqa: E402

J = "2026-11-30_job272_catalogue-k"


def one(b, f, label):
    B, F = E.door_dev_plans(J, ("runs",), b), E.door_dev_plans(J, ("runs",), f)
    ks = sorted(set(B) & set(F)); d = np.array([F[k] - B[k] for k in ks])
    lo, hi = E.boot_ci(len(ks), E.rng_for(label), lambda idx: np.median(d[idx], axis=1))
    return len(ks), np.median([B[k] for k in ks]), np.median([F[k] for k in ks]), np.median(d), lo, hi, \
        E.rank_biserial(d), E.wx_p(d)


rows = {"truth C-F": one("FT", "CT", "272 truth"), "amcl C-F": one("FQ", "CQ", "272 amcl"),
        "truth K-T (secondary)": one("TR", "KT", "272 KT")}
hp = list(E.holm([rows["truth C-F"][-1], rows["amcl C-F"][-1]])) + [float("nan")]
for (l, r), h in zip(rows.items(), hp):
    n, mb, mf, md, lo, hi, rb, p = r
    print(f"{l:22} plans {n} | k=0 template {mb:+.3f} | k-aware {mf:+.3f} | shift {md:+.3f} [{lo:.3f},{hi:.3f}] | "
          f"r_rb {rb:.2f} | p {p:.2g} Holm {h:.2g}")
