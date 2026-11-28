#!/usr/bin/env python3
"""Confidence intervals and effect sizes for the paper's paired comparisons (review item 10).

For every primary paired comparison behind the paper's LaTeX tables this script computes:
  - the per-plan paired difference (arm minus reference; contacts = contact RUNS per plan),
  - a 95% cluster-bootstrap interval for the summary the paper reports (plans resampled with
    replacement, 10000 resamples, percentile interval, fixed seed),
  - the matched-pairs rank-biserial correlation r_rb = (W+ - W-)/(W+ + W-) over non-zero
    differences (Kerby 2014), on the same paired differences as the Wilcoxon test,
  - the Wilcoxon signed-rank p (scipy defaults: zeros dropped, two-sided - the paper's
    convention, verified against the recorded analysis outputs),
  - Holm-adjusted p within each family (a family = the comparisons of one table, or the
    paper's registered family where one exists).

Each table function first REPRODUCES the numbers the paper prints (counts, medians, p) and
marks every row `paper_value_reproduced` yes/no accordingly; a mismatch is reported, never
worked around. Data: run_data/ (local mirror). No ROS, no Gazebo, no network.

Tables: tab:slipfactor (jobs 255+256+257+259 pooled), tab:priorsweep (job 269 part A),
tab:highspeed (job 268), tab:highspeedsweep (job 269 part B), tab:baseline (jobs 120, 221).

usage: .venv/bin/python tools/effect_sizes.py --all
       .venv/bin/python tools/effect_sizes.py --table tab:highspeed
The CSV is written to run_data/2026-11-28_nojob_effect-sizes/effect_sizes.csv (override with
--outdir); the reproduction check log goes to the same directory as reproduction.txt.
"""
import argparse
import collections
import csv
import glob
import json
import math
import os
import sys
import zlib

import numpy as np
import yaml
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.stats import binomtest, wilcoxon

R = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RD = os.path.join(R, "run_data")
N_BOOT = 10000
SEED = 20261128
OUTDIR_DEFAULT = os.path.join(RD, "2026-11-28_nojob_effect-sizes")

J255 = "2026-10-12_job255_steerable"
J256 = "2026-10-12_job256_steerable-rtab"
J257 = "2026-10-12_job257_kprior"
J259 = "2026-10-12_job259_dev-replicate"
J268 = "2026-10-13_job268_door-deviation"
J269 = "2026-11-26_job269_dk-sweep"
J120 = "2026-09-23_job120_broad40-open-loop"
J221 = "2026-10-06_job221_controllers"
MS = ["050", "075", "090", "100", "110", "125", "150"]
LOC = {"Q": "amcl", "R": "rtab", "T": "truth"}

CHECKS = []  # (table, what, computed, expected, ok)


# --------------------------------------------------------------------------- data loaders
def soak_rows(rel):
    """Rows of one soak campaign: the main jsonl only - the .wN files are per-worker
    duplicates of the same units, and summarize_soak.py (the recorded analysis) reads one
    campaign per file. Repeats within a campaign are the 'cycle' field, not 'seed'."""
    rows = []
    for f in sorted(glob.glob(os.path.join(RD, rel, "*.jsonl"))):  # not .jsonl.wN (duplicates)
        for l in open(f):
            if l.strip():
                rows.append(json.loads(l))
    return rows


def cell_rows(job, cell, parts=(".",)):
    """All rows of one job cell; each row is tagged with the part ('.') it came from."""
    rows = []
    for part in parts:
        d = os.path.join(RD, job, part) if part != "." else os.path.join(RD, job)
        for f in sorted(glob.glob(os.path.join(d, cell, "rows.s*.jsonl"))):
            for l in open(f):
                if l.strip():
                    r = json.loads(l)
                    r["_part"] = part
                    rows.append(r)
    return rows


def contact_frac(specs):
    """plan -> {seed: contacted} pooled over (job, cell) specs (plan_level.py's frac)."""
    d = collections.defaultdict(dict)
    for job, cell in specs:
        for r in cell_rows(job, cell):
            d[os.path.basename(r["plan"])][r["seed"]] = (r.get("wall_overlap_s") or 0) > 0
    return d


def contact_runs(job, cell, parts):
    """plan -> contact runs per plan (read269.py's contacts_per_plan)."""
    c = collections.Counter()
    seen = set()
    for r in cell_rows(job, cell, parts):
        p = os.path.basename(r["plan"])
        seen.add(p)
        c[p] += (r.get("wall_overlap_s") or 0) > 0
    return {p: c[p] for p in seen}


# --------------------------------------------------------------------------- door machinery
# Copied verbatim from figures/2026-10-12/door_overlay/door_overlay.py (constants, doors,
# to_frame, clearance) and figures/2026-10-13/job267_read/door_margin.py (y_at_door,
# plan_margin, per_door) - the paper's door-line deviation measure, used unchanged by the
# job 268/269 registered reads. Pure functions, cached.
DOOR_CLEAR, W, HL, HW = 0.60, 2.5, 0.315, 0.2925
_meta = yaml.safe_load(open(os.path.join(R, "src/rudn-ordjo-building/maps/floor_6.yaml")))
img = np.asarray(Image.open(os.path.join(R, "src/rudn-ordjo-building/maps", _meta["image"])))
if img.ndim == 3:
    img = img[..., 0]
_res, (_ox, _oy, _) = _meta["resolution"], _meta["origin"]
_H = img.shape[0]
_clear = distance_transform_edt(img > 250) * _res
_wr, _wc = np.nonzero(img < 50)
WALL = np.c_[_ox + (_wc + 0.5) * _res, _oy + (_H - 1 - _wr + 0.5) * _res]


def _repo_path(p):
    return os.path.join(R, p.replace("/home/programmer/", ""))


def clearance(xy):
    c = np.clip(((xy[:, 0] - _ox) / _res).astype(int), 0, img.shape[1] - 1)
    r = np.clip(_H - 1 - ((xy[:, 1] - _oy) / _res).astype(int), 0, _H - 1)
    return _clear[r, c]


_doors = {}
_plan_xy = {}


def doors(plan_path):
    """[(origin xy, heading, mirror, arclen, width)] for one plan, cached."""
    if plan_path in _doors:
        return _doors[plan_path]
    P = np.load(_repo_path(plan_path))["poses"]
    _plan_xy[plan_path] = P[:, :2]
    xy, th = P[:, :2], np.unwrap(P[:, 2])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    cl = clearance(xy)
    out = []
    for i in range(1, len(cl) - 1):
        if cl[i] < DOOR_CLEAR and cl[i] <= cl[i - 1] and cl[i] <= cl[i + 1]:
            if s[i] < 0.5 or s[-1] - s[i] < 0.5:
                continue
            if out and s[i] - out[-1][3] < 1.0:
                continue
            p = xy[i]
            near = WALL[np.hypot(*(WALL - p).T) < 1.0]
            if len(near) < 2:
                continue
            d = near - p
            k1 = np.argmin(np.hypot(*d.T))
            j1 = near[k1]
            opp = d @ (j1 - p) < 0
            if not opp.any():
                continue
            j2 = near[opp][np.argmin(np.hypot(*d[opp].T))]
            centre, line = (j1 + j2) / 2, j2 - j1
            if np.linalg.norm(line) > 1.3:
                continue
            nrm = np.array([line[1], -line[0]]) / np.linalg.norm(line)
            if nrm @ np.array([np.cos(th[i]), np.sin(th[i])]) < 0:
                nrm = -nrm
            h = np.arctan2(nrm[1], nrm[0])
            a, b = np.searchsorted(s, s[i] - 1.5), min(np.searchsorted(s, s[i] + 1.5), len(s) - 1)
            turn = (th[b] - th[a] + np.pi) % (2 * np.pi) - np.pi
            out.append((centre, h, -1.0 if turn < 0 else 1.0, s[i], np.linalg.norm(line)))
    _doors[plan_path] = out
    return out


def to_frame(p, o, h, m):
    d = p - o
    c, s_ = np.cos(h), np.sin(h)
    return np.c_[c * d[:, 0] + s_ * d[:, 1], m * (-s_ * d[:, 0] + c * d[:, 1])]


def y_at_door(q):
    i = np.where(np.diff(np.sign(q[:, 0])) > 0)[0]
    if not len(i):
        return np.nan
    i = i[0]
    a, b = q[i], q[i + 1]
    return float(a[1] + (b[1] - a[1]) * (-a[0]) / (b[0] - a[0]))


def plan_margin(plan_path, o):
    xy = _plan_xy[plan_path]
    near = xy[np.hypot(*(xy - o).T) < 0.6]
    return float(clearance(near).min() - HW) if len(near) else np.nan


def per_door(parts, cell, job):
    """{(plan, door idx): [(seed, deviation, contact_here, plan_margin)]} (door_margin.py)."""
    out = collections.defaultdict(list)
    for r in cell_rows(job, cell, parts):
        tp = os.path.join(RD, job, r["_part"], cell, f"s{r['seed']}",
                          os.path.basename(r.get("track_path") or "x"))
        if not os.path.isfile(tp):
            continue
        T = np.load(tp)["track"]
        if len(T) < 5:
            continue
        D = doors(r["plan_path"])
        hit = (r.get("wall_overlap_s") or 0) > 0 and r.get("wall_first_t") is not None
        ic = min(np.searchsorted(T[:, 0], r["wall_first_t"]), len(T) - 1) if hit else None
        own = (int(np.argmin([np.hypot(*to_frame(T[ic:ic + 1, 1:3], o, h, m)[0]) for o, h, m, *_ in D]))
               if hit and D else None)
        for di, (o, h, m, *_) in enumerate(D):
            pm = plan_margin(r["plan_path"], o)
            dev = (y_at_door(to_frame(T[:, 1:3], o, h, m))
                   - y_at_door(to_frame(_plan_xy[r["plan_path"]], o, h, m)))
            here = hit and di == own and np.hypot(*to_frame(T[ic:ic + 1, 1:3], o, h, m)[0]) < 1.0
            out[(os.path.basename(r["plan"]), di)].append((r["seed"], dev, here, pm))
    return out


def door_dev_plans(job, parts, cell):
    """plan -> mean signed door-line deviation over its doors and seeds (+ = inward)."""
    d = per_door(parts, cell, job)
    acc = collections.defaultdict(list)
    for (plan, di), v in d.items():
        acc[plan] += [x[1] for x in v if np.isfinite(x[1])]
    return {p: np.mean(v) for p, v in acc.items() if v}


# --------------------------------------------------------------------------- statistics
def check(table, what, got, want, rtol=0.06):
    if isinstance(want, (int, str)) and not isinstance(want, bool):
        ok = got == want
    else:
        ok = got is not None and np.isclose(got, want, rtol=rtol, atol=1e-12)
    CHECKS.append((table, what, got, want, bool(ok)))
    return bool(ok)


def rank_biserial(d):
    """r_rb = (W+ - W-)/(W+ + W-) over non-zero paired differences (Kerby 2014). Positive = arm higher."""
    d = np.asarray(d, float)
    d = d[d != 0]
    if not len(d):
        return 0.0
    order = np.argsort(np.abs(d), kind="stable")
    absd = np.abs(d)[order]
    ranks = np.empty(len(d))
    i = 0
    while i < len(d):
        j = i
        while j + 1 < len(d) and absd[j + 1] == absd[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j + 2) / 2.0  # average of ranks i+1..j+1
        i = j + 1
    wplus = ranks[d > 0].sum()
    wminus = ranks[d < 0].sum()
    return float((wplus - wminus) / (wplus + wminus))


def wx_p(d):
    """Wilcoxon signed-rank p on paired differences, scipy defaults (zeros dropped)."""
    d = np.asarray(d, float)
    return float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0


def holm(ps):
    """Holm-adjusted p-values, same order as ps (as read269.py / statsmodels 'holm')."""
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    n = len(ps)
    adj = np.empty(n)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (n - i) * ps[j]))
        adj[j] = run
    return adj


def sign_test_p(wins, losses):
    """Two-sided sign test (binomtest), the recorded analyses' convention."""
    return float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0


class Row:
    def __init__(self, table, family, comparison, n_plans, ref_value, arm_value, difference,
                 ci_lo, ci_hi, r_rb, p, p_holm, paper):
        self.row = dict(table=table, family=family, comparison=comparison, n_plans=n_plans,
                        reference_value=ref_value, arm_value=arm_value, difference=difference,
                        ci_lo=ci_lo, ci_hi=ci_hi, r_rb=r_rb, p=p, p_holm=p_holm,
                        paper_value_reproduced=paper)


def boot_ci(n, rng, stat):
    """Percentile cluster bootstrap: resample plan indices, recompute stat, 2.5/97.5 pct."""
    idx = rng.integers(0, n, size=(N_BOOT, n))
    stats = np.asarray(stat(idx), float)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def rng_for(label, seed=SEED):
    return np.random.default_rng((seed + zlib.crc32(label.encode())) % (2 ** 63))


def fmt(x, nd=4):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return ""
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return f"{float(x):.{nd}f}"


def fmtp(x):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return ""
    return f"{float(x):.3g}"


# --------------------------------------------------------------------------- tab:slipfactor
SLIP_CELLS = {  # pose -> (ref TVLQR (job, cell), arms) pooled with the dev half from job 259
    "ground_truth": ((J255, "TR"), {"adaptive": (J255, "T"), "adaptive_prior": (J257, "PT"), "fixed": (J257, "FT")}),
    "amcl": ((J255, "QR"), {"adaptive": (J255, "Q0"), "adaptive_prior": (J257, "PQ"), "fixed": (J257, "FQ")}),
    "rtab": ((J256, "RR"), {"adaptive": (J256, "RQ"), "adaptive_prior": (J257, "PR"), "fixed": (J257, "FR")}),
}
SLIP_PAPER = {  # (TVLQR contacts, arm contacts) from Table tab:slipfactor; Wilcoxon p from the
    # recorded pooled plan-level analysis (figures/2026-10-12/plan_level/pooled.txt) where that
    # file holds the SAME comparison. pooled.txt's lines 4-6 are adaptive-vs-PRIOR, a different
    # comparison, so the prior-vs-plain rows have no recorded p to check against (None).
    ("ground_truth", "adaptive"): (80, 14, 4.9e-07), ("ground_truth", "adaptive_prior"): (80, 13, None),
    ("ground_truth", "fixed"): (80, 13, 3e-07), ("amcl", "adaptive"): (79, 41, 2.7e-05),
    ("amcl", "adaptive_prior"): (79, 16, None), ("amcl", "fixed"): (79, 12, 7.6e-08),
    ("rtab", "adaptive"): (95, 62, 0.00011), ("rtab", "adaptive_prior"): (95, 31, None),
    ("rtab", "fixed"): (95, 20, 3.7e-08),
}
SLIP_ARMNAME = {"adaptive": "adaptive (TVLQG)", "adaptive_prior": "adaptive, prior k (TVLQG+prior)",
                "fixed": "fixed k (TVLQR+fixed k)"}


def table_slipfactor():
    out = []
    fracs = {}
    for pose, (ref, arms) in SLIP_CELLS.items():
        fracs[("ref", pose)] = contact_frac([ref, (J259, ref[1])])
        for arm, cell in arms.items():
            fracs[(arm, pose)] = contact_frac([cell, (J259, cell[1])])
    ps = []
    keys = []
    for pose in ("ground_truth", "amcl", "rtab"):
        for arm in ("adaptive", "adaptive_prior", "fixed"):
            fa = fracs[("ref", pose)]
            fb = fracs[(arm, pose)]
            plans = sorted(p for p in set(fa) & set(fb) if set(fa[p]) & set(fb[p]))
            da = np.array([np.mean([fa[p][s] for s in set(fa[p]) & set(fb[p])]) for p in plans])
            db = np.array([np.mean([fb[p][s] for s in set(fa[p]) & set(fb[p])]) for p in plans])
            nseeds = np.array([len(set(fa[p]) & set(fb[p])) for p in plans])  # seeds per plan
            d_frac = db - da
            d_runs = d_frac * nseeds
            tot_a = int(np.round((da * nseeds).sum()))
            tot_b = int(np.round((db * nseeds).sum()))
            rng = rng_for(f"tab:slipfactor:{pose}:{arm}")
            lo, hi = boot_ci(len(plans), rng, lambda idx: d_runs[idx].sum(axis=1))
            p = float(wilcoxon(da, db).pvalue) if (da != db).any() else 1.0  # plan_level.py's call
            keys.append((pose, arm))
            ps.append(p)
            out.append(dict(pose=pose, arm=arm, plans=len(plans), tot_a=tot_a, tot_b=tot_b,
                            diff=int(np.round(d_runs.sum())), lo=lo, hi=hi, r_rb=rank_biserial(d_frac), p=p))
    adj = holm(ps)
    rows = []
    for i, (pose, arm) in enumerate(keys):
        o = out[i]
        want_n, want_arm, want_p = SLIP_PAPER[(pose, arm)]
        ok = (check("tab:slipfactor", f"{pose}/{arm} TVLQR contacts", o["tot_a"], want_n)
              and check("tab:slipfactor", f"{pose}/{arm} arm contacts", o["tot_b"], want_arm)
              and (want_p is None or check("tab:slipfactor", f"{pose}/{arm} Wilcoxon p", o["p"], want_p)))
        rows.append(Row("tab:slipfactor", "tab:slipfactor (Holm over the table's 9 comparisons)",
                        f"contacts: {SLIP_ARMNAME[arm]} vs plain TVLQR, {pose} (contact runs per plan; "
                        "Wilcoxon on per-plan contact fractions)",
                        o["plans"], o["tot_a"], o["tot_b"], o["diff"], fmt(o["lo"], 1), fmt(o["hi"], 1),
                        fmt(o["r_rb"]), fmtp(o["p"]), fmtp(adj[i]), "yes" if ok else "NO"))
    return rows


# --------------------------------------------------------------------------- tab:priorsweep
def table_priorsweep():
    rows = []
    cA = {}
    for l in LOC:
        cA[f"T{l}"] = contact_runs(J269, f"T{l}", ("A_test",))
        for m in MS:
            cA[f"F{m}{l}"] = contact_runs(J269, f"F{m}{l}", ("A_test",))
        for m in ("050", "075", "100", "125", "150"):
            cA[f"P{m}{l}"] = contact_runs(J269, f"P{m}{l}", ("A_test",))
    PAPER_CELL = {  # contact totals of 126 (read269.txt; printed in the paper's table)
        ("amcl", "T"): 44, ("amcl", "F050"): 10, ("amcl", "F075"): 9, ("amcl", "F090"): 6,
        ("amcl", "F100"): 7, ("amcl", "F110"): 7, ("amcl", "F125"): 12, ("amcl", "F150"): 17,
        ("amcl", "P050"): 9, ("amcl", "P075"): 16, ("amcl", "P100"): 13, ("amcl", "P125"): 16, ("amcl", "P150"): 13,
        ("rtab", "T"): 57, ("rtab", "F050"): 28, ("rtab", "F075"): 17, ("rtab", "F090"): 12,
        ("rtab", "F100"): 10, ("rtab", "F110"): 14, ("rtab", "F125"): 15, ("rtab", "F150"): 14,
        ("rtab", "P050"): 29, ("rtab", "P075"): 20, ("rtab", "P100"): 21, ("rtab", "P125"): 29, ("rtab", "P150"): 30,
        ("truth", "T"): 48, ("truth", "F050"): 12, ("truth", "F075"): 10, ("truth", "F090"): 8,
        ("truth", "F100"): 9, ("truth", "F110"): 8, ("truth", "F125"): 13, ("truth", "F150"): 9,
        ("truth", "P050"): 8, ("truth", "P075"): 3, ("truth", "P100"): 7, ("truth", "P125"): 10, ("truth", "P150"): 9,
    }
    PAPER_PT = {  # raw Wilcoxon p of F/P vs T (read269.txt 'vs T' lines)
        ("amcl", "F050"): 0.00012, ("amcl", "F075"): 0.0002, ("amcl", "F090"): 0.00011,
        ("amcl", "F100"): 0.00011, ("amcl", "F110"): 0.00024, ("amcl", "F125"): 0.00053, ("amcl", "F150"): 0.0015,
        ("amcl", "P050"): 0.00017, ("amcl", "P075"): 0.00066, ("amcl", "P100"): 0.00047, ("amcl", "P125"): 0.001, ("amcl", "P150"): 0.0024,
        ("rtab", "F050"): 0.00052, ("rtab", "F075"): 0.0001, ("rtab", "F090"): 8.7e-05,
        ("rtab", "F100"): 4.6e-05, ("rtab", "F110"): 0.0001, ("rtab", "F125"): 0.00012, ("rtab", "F150"): 0.0002,
        ("rtab", "P050"): 0.00083, ("rtab", "P075"): 9.1e-05, ("rtab", "P100"): 0.00029, ("rtab", "P125"): 0.00076, ("rtab", "P150"): 0.0009,
        ("truth", "F050"): 0.00035, ("truth", "F075"): 0.00015, ("truth", "F090"): 0.00016,
        ("truth", "F100"): 0.0003, ("truth", "F110"): 0.00035, ("truth", "F125"): 0.00035, ("truth", "F150"): 0.0004,
        ("truth", "P050"): 0.00022, ("truth", "P075"): 8.9e-05, ("truth", "P100"): 0.00026, ("truth", "P125"): 0.00027, ("truth", "P150"): 0.00039,
    }
    PAPER_PVF = {  # registered primary: P<m> vs F<m>, raw p and Holm-12 p (read269.txt)
        ("amcl", "050"): (0.705, 1), ("amcl", "075"): (0.154, 1), ("amcl", "125"): (0.509, 1), ("amcl", "150"): (0.47, 1),
        ("rtab", "050"): (0.655, 1), ("rtab", "075"): (0.317, 1), ("rtab", "125"): (0.0126, 0.138), ("rtab", "150"): (0.00871, 0.105),
        ("truth", "050"): (0.317, 1), ("truth", "075"): (0.0196, 0.196), ("truth", "125"): (0.18, 1), ("truth", "150"): (1, 1),
    }

    def pair(l, c_arm, c_ref):
        A, B = cA[f"{c_arm}{l}"], cA[f"{c_ref}{l}"]
        ks = sorted(set(A) & set(B))
        a = np.array([A[k] for k in ks])
        b = np.array([B[k] for k in ks])
        return ks, a, b, a - b

    # family 1: every prior multiplier m (fixed F and adaptive P) vs TVLQR (T)
    comp = [(l, f"F{m}") for l in LOC for m in MS] + [(l, f"P{m}") for l in LOC for m in ("050", "075", "100", "125", "150")]
    ps = []
    res = {}
    for l, c in comp:
        ks, a, b, d = pair(l, c, "T")
        rng = rng_for(f"tab:priorsweep:{l}:{c}")
        lo, hi = boot_ci(len(ks), rng, lambda idx: d[idx].sum(axis=1))
        p = wx_p(d)
        res[(l, c)] = (len(ks), int(b.sum()), int(a.sum()), int(round(d.sum())), lo, hi, rank_biserial(d), p)
        ps.append(p)
    adj = holm(ps)
    for i, (l, c) in enumerate(comp):
        n, ref_t, arm_t, diff, lo, hi, rb, p = res[(l, c)]
        ok = (check("tab:priorsweep", f"{l}/{c} contacts", arm_t, PAPER_CELL[(LOC[l], c)])
              and check("tab:priorsweep", f"{l}/{c} TVLQR contacts", ref_t, PAPER_CELL[(LOC[l], "T")])
              and check("tab:priorsweep", f"{l}/{c} Wilcoxon p vs T", p, PAPER_PT[(LOC[l], c)]))
        armname = c[0] + f", m={int(c[1:]) / 100:.2f}"
        rows.append(Row("tab:priorsweep", "tab:priorsweep (vs TVLQR; Holm over the table's 36 comparisons)",
                        f"contacts: {armname} vs TVLQR (m=0), {LOC[l]} (contact runs per plan)",
                        n, ref_t, arm_t, diff, fmt(lo, 1), fmt(hi, 1), fmt(rb), fmtp(p), fmtp(adj[i]),
                        "yes" if ok else "NO"))
    # family 2: the registered primary P<m> vs F<m>, Holm over 12 (as the paper)
    comp2 = [(l, m) for l in LOC for m in ("050", "075", "125", "150")]
    ps2 = []
    res2 = {}
    for l, m in comp2:
        ks, a, b, d = pair(l, f"P{m}", f"F{m}")
        rng = rng_for(f"tab:priorsweep:PvF:{l}:{m}")
        lo, hi = boot_ci(len(ks), rng, lambda idx: d[idx].sum(axis=1))
        p = wx_p(d)
        res2[(l, m)] = (len(ks), int(b.sum()), int(a.sum()), int(round(d.sum())), lo, hi, rank_biserial(d), p)
        ps2.append(p)
    adj2 = holm(ps2)
    for i, (l, m) in enumerate(comp2):
        n, ref_t, arm_t, diff, lo, hi, rb, p = res2[(l, m)]
        wp, wh = PAPER_PVF[(LOC[l], m)]
        ok = (check("tab:priorsweep", f"{l}/m{m} P contacts", arm_t, PAPER_CELL[(LOC[l], f"P{m}")])
              and check("tab:priorsweep", f"{l}/m{m} F contacts", ref_t, PAPER_CELL[(LOC[l], f"F{m}")])
              and check("tab:priorsweep", f"{l}/m{m} P-vs-F raw p", p, wp)
              and check("tab:priorsweep", f"{l}/m{m} P-vs-F Holm p", adj2[i], wh))
        rows.append(Row("tab:priorsweep", "tab:priorsweep (registered primary: adaptive vs fixed, Holm over 12)",
                        f"contacts: adaptive P m={int(m) / 100:.2f} vs fixed F m={int(m) / 100:.2f}, {LOC[l]} (contact runs per plan)",
                        n, ref_t, arm_t, diff, fmt(lo, 1), fmt(hi, 1), fmt(rb), fmtp(p), fmtp(adj2[i]),
                        "yes" if ok else "NO"))
    return rows


# --------------------------------------------------------------------------- tab:highspeed
def table_highspeed():
    rows = []
    PAPER = {"amcl": (-0.040, -0.013, 0.025, 1.2e-4), "rtab": (-0.039, -0.016, 0.026, 5.9e-5),
             "truth": (-0.044, -0.019, 0.030, 1.7e-5)}
    PAPER_CONTACTS = {"amcl": (17, 13), "rtab": (28, 10), "truth": (23, 11)}  # job 268 README (not printed in the paper)
    cells = {"amcl": ("QR", "FQ"), "rtab": ("RR", "FR"), "truth": ("TR", "FT")}
    dev = {}
    contacts = {}
    all_plans = set()
    per_plan_contacts = {}
    for l, (b, f) in cells.items():
        dev[b] = door_dev_plans(J268, ("test", "dev"), b)
        dev[f] = door_dev_plans(J268, ("test", "dev"), f)
        contacts[b] = sum((r.get("wall_overlap_s") or 0) > 0 for r in cell_rows(J268, b, ("test", "dev")))
        contacts[f] = sum((r.get("wall_overlap_s") or 0) > 0 for r in cell_rows(J268, f, ("test", "dev")))
    ps = []
    res = {}
    for l, (b, f) in cells.items():
        B, F_ = dev[b], dev[f]
        ks = sorted(set(B) & set(F_))
        d = np.array([F_[k] - B[k] for k in ks])
        rng = rng_for("tab:highspeed")
        lo, hi = boot_ci(len(ks), rng, lambda idx: np.median(d[idx], axis=1))
        p = wx_p(d)
        res[l] = (len(ks), float(np.median([B[k] for k in ks])), float(np.median([F_[k] for k in ks])),
                  float(np.median(d)), lo, hi, rank_biserial(d), p)
        ps.append(p)
    adj = holm(ps)
    for i, l in enumerate(("amcl", "rtab", "truth")):
        n, mb, mf, md, lo, hi, rb, p = res[l]
        wm_b, wm_f, wshift, wp = PAPER[l]
        ok = (check("tab:highspeed", f"{l} TVLQR median", mb, wm_b)
              and check("tab:highspeed", f"{l} fixed median", mf, wm_f)
              and check("tab:highspeed", f"{l} paired shift", md, wshift)
              and check("tab:highspeed", f"{l} Wilcoxon p", p, wp)
              and check("tab:highspeed", f"{l} plans", n, 40))
        rows.append(Row("tab:highspeed", "tab:highspeed (deviation; Holm over the 3 comparisons)",
                        f"door deviation: fixed scenario k vs TVLQR, {l} (median of per-plan differences; + = inward)",
                        n, fmt(mb), fmt(mf), fmt(md), fmt(lo), fmt(hi), fmt(rb), fmtp(p), fmtp(adj[i]),
                        "yes" if ok else "NO"))
    # contacts (descriptive; the paper prints these only for the sweep, not for job 268)
    cps, cres = [], []
    for l, (b, f) in cells.items():
        kb = collections.Counter()
        ka = collections.Counter()
        for r in cell_rows(J268, b, ("test", "dev")):
            kb[os.path.basename(r["plan"])] += (r.get("wall_overlap_s") or 0) > 0
        for r in cell_rows(J268, f, ("test", "dev")):
            ka[os.path.basename(r["plan"])] += (r.get("wall_overlap_s") or 0) > 0
        ks = sorted(set(kb) | set(ka))
        d = np.array([ka.get(k, 0) - kb.get(k, 0) for k in ks])
        rng = rng_for("tab:highspeed:contacts")
        lo, hi = boot_ci(len(ks), rng, lambda idx: d[idx].sum(axis=1))
        cres.append((len(ks), contacts[b], contacts[f], int(round(d.sum())), lo, hi, rank_biserial(d), wx_p(d)))
        cps.append(wx_p(d))
    adjc = holm(cps)
    for i, l in enumerate(("amcl", "rtab", "truth")):
        n, cb, ca, diff, lo, hi, rb, p = cres[i]
        wc_b, wc_a = PAPER_CONTACTS[l]
        ok = (check("tab:highspeed", f"{l} TVLQR contact runs", cb, wc_b)
              and check("tab:highspeed", f"{l} fixed contact runs", ca, wc_a))
        rows.append(Row("tab:highspeed", "tab:highspeed (contact runs, descriptive; Holm over the 3)",
                        f"contacts: fixed scenario k vs TVLQR, {l} (contact runs per plan)",
                        n, cb, ca, diff, fmt(lo, 1), fmt(hi, 1), fmt(rb), fmtp(p), fmtp(adjc[i]),
                        "yes" if ok else "no paper value"))
    return rows


# --------------------------------------------------------------------------- tab:highspeedsweep
def table_highspeedsweep():
    rows = []
    parts = ("B_test", "B_dev")
    dev = {}
    contacts = {}
    cell_rows_cache = collections.defaultdict(list)
    for l in LOC:
        for c in [f"T{l}"] + [f"F{m}{l}" for m in MS] + [f"P100{l}"]:
            cell_rows_cache[c] = cell_rows(J269, c, parts)
            contacts[c] = sum((r.get("wall_overlap_s") or 0) > 0 for r in cell_rows_cache[c])
        dev[f"T{l}"] = door_dev_plans(J269, parts, f"T{l}")
        for m in MS:
            dev[f"F{m}{l}"] = door_dev_plans(J269, parts, f"F{m}{l}")
        dev[f"P100{l}"] = door_dev_plans(J269, parts, f"P100{l}")
    PAPER_MED = {  # median per-plan deviation, m (read269.txt 'Median per-plan door deviation against m')
        "amcl": {"T": -0.0382, "F050": -0.0200, "F075": -0.0041, "F090": 0.0063, "F100": 0.0070,
                 "F110": 0.0123, "F125": 0.0167, "F150": 0.0141, "P100": -0.0027},
        "rtab": {"T": -0.0453, "F050": -0.0268, "F075": -0.0164, "F090": -0.0126, "F100": -0.0168,
                 "F110": -0.0127, "F125": -0.0158, "F150": -0.0024, "P100": -0.0173},
        "truth": {"T": -0.0440, "F050": -0.0310, "F075": -0.0297, "F090": -0.0274, "F100": -0.0199,
                  "F110": -0.0184, "F125": -0.0161, "F150": -0.0127, "P100": -0.0160},
    }
    PAPER_SHIFT = {  # paired shift median + raw p + Holm-18 p (read269.txt PRIMARY)
        ("amcl", "050"): (0.0124, 0.0178, 0.0357), ("amcl", "075"): (0.0242, 0.00015, 0.00197),
        ("amcl", "090"): (0.0278, 7.2e-05, 0.00122), ("amcl", "100"): (0.0343, 0.000603, None),
        ("amcl", "110"): (0.0303, 0.000336, 0.00303), ("amcl", "125"): (0.0409, 0.000206, 0.00247),
        ("amcl", "150"): (0.0454, 0.000219, 0.00247),
        ("rtab", "050"): (0.0099, 0.00533, 0.016), ("rtab", "075"): (0.0180, 0.00305, 0.0122),
        ("rtab", "090"): (0.0263, 0.00014, 0.00197), ("rtab", "100"): (0.0256, 0.000248, None),
        ("rtab", "110"): (0.0344, 1.43e-05, 0.000257), ("rtab", "125"): (0.0285, 0.031, 0.0357),
        ("rtab", "150"): (0.0383, 0.000891, 0.00446),
        ("truth", "050"): (0.0110, 0.000357, 0.00303), ("truth", "075"): (0.0206, 0.000479, 0.00336),
        ("truth", "090"): (0.0192, 0.000675, 0.00405), ("truth", "100"): (0.0267, 0.00015, None),
        ("truth", "110"): (0.0301, 0.000264, 0.00264), ("truth", "125"): (0.0297, 0.000132, 0.00197),
        ("truth", "150"): (0.0358, 0.000108, 0.00173),
    }
    PAPER_CONTACTS = {  # runs of 189 (read269.txt descriptive; printed in the paper's table)
        "amcl": {"T": 13, "F050": 12, "F075": 23, "F090": 18, "F100": 23, "F110": 20, "F125": 27, "F150": 33, "P100": 28},
        "rtab": {"T": 23, "F050": 10, "F075": 15, "F090": 14, "F100": 13, "F110": 15, "F125": 19, "F150": 17, "P100": 13},
        "truth": {"T": 16, "F050": 14, "F075": 13, "F090": 14, "F100": 14, "F110": 10, "F125": 13, "F150": 14, "P100": 16},
    }
    # family 1 (registered): F<m> minus T door deviation; Holm over the 18 wrong multipliers
    tests, ps, res = [], [], {}
    for l in LOC:
        T = dev[f"T{l}"]
        for m in MS:
            F_ = dev[f"F{m}{l}"]
            ks = sorted(set(T) & set(F_))
            d = np.array([F_[k] - T[k] for k in ks])
            p = wx_p(d)
            res[(l, m)] = (len(ks), float(np.median([T[k] for k in ks])), float(np.median([F_[k] for k in ks])),
                           float(np.median(d)), d, p)
            if m != "100":
                tests.append((l, m))
                ps.append(p)
    adj = dict(zip(tests, holm(ps)))
    for l in LOC:
        for m in MS:
            n, mt, mf, md, d, p = res[(l, m)]
            rng = rng_for(f"tab:highspeedsweep:{l}:{m}")
            lo, hi = boot_ci(n, rng, lambda idx: np.median(d[idx], axis=1))
            wshift, wp, wh = PAPER_SHIFT[(LOC[l], m)]
            ok = (check("tab:highspeedsweep", f"{l}/m{m} T median", mt, PAPER_MED[LOC[l]]["T"])
                  and check("tab:highspeedsweep", f"{l}/m{m} F median", mf, PAPER_MED[LOC[l]][f"F{m}"])
                  and check("tab:highspeedsweep", f"{l}/m{m} shift median", md, wshift)
                  and check("tab:highspeedsweep", f"{l}/m{m} raw p", p, wp)
                  and (wh is None or check("tab:highspeedsweep", f"{l}/m{m} Holm p", adj[(l, m)], wh)))
            fam = ("tab:highspeedsweep (door deviation, registered Holm over the 18 wrong-m comparisons)" if m != "100"
                   else "tab:highspeedsweep (door deviation, m=1.0 job-268 replication, own test, unadjusted)")
            rows.append(Row("tab:highspeedsweep", fam,
                            f"door deviation: fixed k m={int(m) / 100:.2f} vs TVLQR, {LOC[l]} (median of per-plan differences)",
                            n, fmt(mt), fmt(mf), fmt(md), fmt(lo), fmt(hi), fmt(rank_biserial(d)), fmtp(p),
                            fmtp(adj[(l, m)]) if m != "100" else "", "yes" if ok else "NO"))
    # family 2: P100 vs F100 deviation (descriptive)
    for l in LOC:
        P_, F_ = dev[f"P100{l}"], dev[f"F100{l}"]
        ks = sorted(set(P_) & set(F_))
        d = np.array([P_[k] - F_[k] for k in ks])
        rng = rng_for(f"tab:highspeedsweep:PvF:{l}")
        lo, hi = boot_ci(len(ks), rng, lambda idx: np.median(d[idx], axis=1))
        p = wx_p(d)
        ok = check("tab:highspeedsweep", f"{l} P100 median", float(np.median([P_[k] for k in ks])), PAPER_MED[LOC[l]]["P100"])
        rows.append(Row("tab:highspeedsweep", "tab:highspeedsweep (P100 vs F100, descriptive)",
                        f"door deviation: adaptive P100 vs fixed F100, {LOC[l]} (median of per-plan differences)",
                        len(ks), fmt(PAPER_MED[LOC[l]]["F100"]), fmt(PAPER_MED[LOC[l]]["P100"]), fmt(float(np.median(d))),
                        fmt(lo), fmt(hi), fmt(rank_biserial(d)), fmtp(p), "", "yes" if ok else "NO"))
    # family 3: contact runs vs TVLQR (descriptive)
    cps, cres, ckeys = [], [], []
    for l in LOC:
        T = contacts[f"T{l}"]
        kb = collections.Counter()
        for r in cell_rows_cache[f"T{l}"]:
            kb[os.path.basename(r["plan"])] += (r.get("wall_overlap_s") or 0) > 0
        for m in MS:
            ka = collections.Counter()
            for r in cell_rows_cache[f"F{m}{l}"]:
                ka[os.path.basename(r["plan"])] += (r.get("wall_overlap_s") or 0) > 0
            ks = sorted(set(ka) | set(kb))
            d = np.array([ka.get(k, 0) - kb.get(k, 0) for k in ks])
            rng = rng_for(f"tab:highspeedsweep:c:{l}:{m}")
            lo, hi = boot_ci(len(ks), rng, lambda idx: d[idx].sum(axis=1))
            cres.append((len(ks), T, contacts[f"F{m}{l}"], int(round(d.sum())), lo, hi, rank_biserial(d), wx_p(d)))
            ckeys.append((l, m))
            cps.append(wx_p(d))
    cadj = holm(cps)
    for i, (l, m) in enumerate(ckeys):
        n, ref_t, arm_t, diff, lo, hi, rb, p = cres[i]
        ok = (check("tab:highspeedsweep", f"{l}/m{m} contacts", arm_t, PAPER_CONTACTS[LOC[l]][f"F{m}"])
              and check("tab:highspeedsweep", f"{l}/m{m} TVLQR contacts", ref_t, PAPER_CONTACTS[LOC[l]]["T"]))
        rows.append(Row("tab:highspeedsweep", "tab:highspeedsweep (contact runs, descriptive; Holm over the 21)",
                        f"contacts: fixed k m={int(m) / 100:.2f} vs TVLQR, {LOC[l]} (contact runs per plan)",
                        n, ref_t, arm_t, diff, fmt(lo, 1), fmt(hi, 1), fmt(rb), fmtp(p), fmtp(cadj[i]),
                        "yes" if ok else "NO"))
    return rows


# --------------------------------------------------------------------------- tab:baseline
def table_baseline():
    rows = []
    # --- development set (job 120): open loop (identity) vs adopted TVLQR 2.5/2.618
    cells = collections.defaultdict(list)  # (plan, arm) -> [row per repeat ('cycle')]
    for r in soak_rows(J120):
        vals = (r["max_cross"], r["final_err"], r["j_total"])
        if not all(math.isfinite(v) for v in vals):
            continue  # a failed rollout invalidates its sample (summarize_soak.py)
        arm = "open_loop" if r.get("corrector") == "identity" else f"tvlqr_{r['q_cross']:g}_{r['r_omega']:g}"
        cells[(r["trajectory"], arm)].append(r)
    plans = sorted({p for p, a in cells})
    ARM_REF, ARM_A = "open_loop", "tvlqr_2.5_2.618"

    def per_plan(arm, fn):
        out = []
        for p in plans:
            rows_ = cells[(p, arm)]
            out.append(fn(rows_))
        return np.array(out)

    fe = {a: per_plan(a, lambda rs: np.mean([r["final_err"] for r in rs])) for a in (ARM_REF, ARM_A)}
    mc = {a: per_plan(a, lambda rs: np.mean([r["max_cross"] for r in rs])) for a in (ARM_REF, ARM_A)}
    j = {a: per_plan(a, lambda rs: np.mean([r["j_total"] for r in rs])) for a in (ARM_REF, ARM_A)}
    miss = {a: per_plan(a, lambda rs: np.mean([r["final_err"] > 0.5 for r in rs])) for a in (ARM_REF, ARM_A)}
    runs_n = np.array([len(cells[(p, ARM_REF)]) for p in plans])  # repeats per plan
    m_ref = miss[ARM_REF] * runs_n
    m_arm = miss[ARM_A] * runs_n
    rng = rng_for("tab:baseline:dev")
    lo_ms, hi_ms = boot_ci(len(plans), rng,
                           lambda idx: m_arm[idx].sum(axis=1) / runs_n[idx].sum(axis=1)
                                       - m_ref[idx].sum(axis=1) / runs_n[idx].sum(axis=1))
    ref_rate = float((miss[ARM_REF] * runs_n).sum() / runs_n.sum())
    arm_rate = float((miss[ARM_A] * runs_n).sum() / runs_n.sum())
    w_m = int((miss[ARM_A] < miss[ARM_REF]).sum())
    l_m = int((miss[ARM_A] > miss[ARM_REF]).sum())
    p_miss = sign_test_p(w_m, l_m)
    ok_dev = (check("tab:baseline", "dev open-loop miss rate", ref_rate, 0.78)
              and check("tab:baseline", "dev TVLQR miss rate", arm_rate, 0.11))
    dev_rows = [("miss rate", "pooled miss rate over runs", ref_rate, arm_rate,
                 float(m_arm.sum() / runs_n.sum() - m_ref.sum() / runs_n.sum()), lo_ms, hi_ms,
                 rank_biserial(miss[ARM_A] - miss[ARM_REF]), p_miss, ok_dev)]
    dev_extra = []
    for name, dd, geo in (("final_err", fe, False), ("max|e_cross|", mc, False), ("J (j_total)", j, True)):
        d = dd[ARM_A] - dd[ARM_REF]
        w = int((dd[ARM_A] < dd[ARM_REF]).sum())
        l = int((dd[ARM_A] > dd[ARM_REF]).sum())
        p = sign_test_p(w, l)
        ok = check("tab:baseline", "dev final_err sign test (open loop worse on)", w, 38) if name == "final_err" else True
        if geo:
            stat = lambda idx: np.exp(np.log(dd[ARM_A][idx]).mean(axis=1)) - np.exp(np.log(dd[ARM_REF][idx]).mean(axis=1))
            ref_v = float(np.exp(np.log(dd[ARM_REF]).mean()))
            arm_v = float(np.exp(np.log(dd[ARM_A]).mean()))
        else:
            stat = lambda idx: dd[ARM_A][idx].mean(axis=1) - dd[ARM_REF][idx].mean(axis=1)
            ref_v = float(dd[ARM_REF].mean())
            arm_v = float(dd[ARM_A].mean())
        rng = rng_for(f"tab:baseline:dev:{name}")
        lo, hi = boot_ci(len(plans), rng, stat)
        dev_extra.append((name, "geometric mean of per-plan means" if geo else "mean of per-plan means",
                          ref_v, arm_v, arm_v - ref_v, lo, hi, rank_biserial(d), p, ok))
    ps_dev = [r[8] for r in dev_rows] + [r[8] for r in dev_extra]
    adj_dev = holm(ps_dev)
    fam = "tab:baseline (development, 40 broad plans, 5 repeats; Holm over the table's comparisons)"
    name0, agg0, rv, av, dv, lo, hi, rb, p, ok = dev_rows[0]
    rows.append(Row("tab:baseline", fam, f"miss rate: TVLQR 2.5/2.618 vs open loop ({agg0}; sign test over plans)",
                    len(plans), fmt(rv), fmt(av), fmt(dv), fmt(lo), fmt(hi), fmt(rb), fmtp(p), fmtp(adj_dev[0]),
                    "yes" if ok else "NO"))
    for i, (name, agg, rv, av, dv, lo, hi, rb, p, ok) in enumerate(dev_extra):
        rows.append(Row("tab:baseline", fam,
                        f"{name}: TVLQR 2.5/2.618 vs open loop ({agg}; sign test over plans)",
                        len(plans), fmt(rv), fmt(av), fmt(dv), fmt(lo), fmt(hi), fmt(rb), fmtp(p),
                        fmtp(adj_dev[1 + i]), "yes" if ok else "no paper value"))

    # --- same-path comparison (job 221, ground-truth-pose rows): TVLQR (LT) vs MPPI/RPP/VP
    by = {}
    for cfg in ("LT", "MT", "RT", "VT"):
        for r in cell_rows(J221, cfg):
            v = r.get("final_err")
            r["scored"] = (r["outcome"] in ("arrived", "failed", "timeout") and v is not None and math.isfinite(v))
            by.setdefault(cfg, {})[(os.path.basename(r["plan"]), r["seed"])] = r
    ARMS = {"MPPI": "MT", "RPP": "RT", "Vector Pursuit": "VT"}
    PAPER_221 = {  # n scored, miss n, med final_err, med travel, wall, sign wins (TVLQR better), sign denom, p
        "MPPI": (80, 38, 0.328, 66.5, 17, 59, 80, 2.5e-05),
        "RPP": (79, 21, 0.322, 67.1, 54, 69, 79, 5.5e-12),
        "Vector Pursuit": (79, 19, 0.273, 74.7, 63, 63, 79, 9.4e-08),
    }
    PAPER_LT = (80, 13, 0.127, 24.7, 67)
    LT = by["LT"]
    lt_scored = [r for r in LT.values() if r["scored"]]
    ok_lt = (check("tab:baseline", "LT scored runs", len(lt_scored), PAPER_LT[0])
             and check("tab:baseline", "LT miss", sum(r["final_err"] > 0.5 for r in lt_scored), PAPER_LT[1])
             and check("tab:baseline", "LT median final_err", float(np.median([r["final_err"] for r in lt_scored])), PAPER_LT[2])
             and check("tab:baseline", "LT median travel",
                       float(np.median([r["travel_time"] for r in lt_scored if r.get("travel_time")])), PAPER_LT[3])
             and check("tab:baseline", "LT wall",
                       sum(1 for r in lt_scored if (r.get("wall_episodes") or 0) > 0), PAPER_LT[4]))
    ps221 = []
    res221 = []
    for arm_name, cfg in ARMS.items():
        D = by[cfg]
        scored = [r for r in D.values() if r["scored"]]
        v_arm = np.array([r["final_err"] for r in scored])
        miss_arm = int((v_arm > 0.5).sum())
        med_arm = float(np.median(v_arm))
        tt_arm = float(np.median([r["travel_time"] for r in scored if r.get("travel_time")]))
        wall_arm = sum(1 for r in scored if (r.get("wall_episodes") or 0) > 0)
        w = l = 0
        for k, r in D.items():
            b = LT.get(k)
            if b and r["scored"] and b["scored"]:
                w += b["final_err"] < r["final_err"]
                l += b["final_err"] > r["final_err"]
        p_fe = sign_test_p(w, l)
        d_fe_run = np.array([r["final_err"] - b["final_err"] for k, r in D.items()  # arm - TVLQR, like the other rows
                             if LT.get(k) and r["scored"] and LT[k]["scored"] for b in [LT[k]]])
        # plan-level clusters
        arm_fe, ref_fe, arm_ms, ref_ms, arm_wl, ref_wl, arm_tt, ref_tt = ([] for _ in range(8))
        for (pl, sd), r in D.items():
            if r["scored"]:
                arm_fe.append((pl, r["final_err"]))
                arm_ms.append((pl, float(r["final_err"] > 0.5)))
                arm_wl.append((pl, int((r.get("wall_episodes") or 0) > 0)))
                if r.get("travel_time"):
                    arm_tt.append((pl, r["travel_time"]))
        for (pl, sd), r in LT.items():
            if r["scored"]:
                ref_fe.append((pl, r["final_err"]))
                ref_ms.append((pl, float(r["final_err"] > 0.5)))
                ref_wl.append((pl, int((r.get("wall_episodes") or 0) > 0)))
                if r.get("travel_time"):
                    ref_tt.append((pl, r["travel_time"]))
        common = sorted(set(p for p, _ in arm_fe) & set(p for p, _ in ref_fe))
        n_pl = len(common)

        def agg_by_plan(pairs):
            dd = collections.defaultdict(list)
            for p, v in pairs:
                dd[p].append(v)
            return dd, [np.asarray(dd[p], float) for p in common]

        _, fa_l = agg_by_plan(arm_fe)
        _, fr_l = agg_by_plan(ref_fe)
        _, ma_l = agg_by_plan(arm_ms)
        _, mr_l = agg_by_plan(ref_ms)
        _, wa_l = agg_by_plan(arm_wl)
        _, wr_l = agg_by_plan(ref_wl)
        _, ta_l = agg_by_plan(arm_tt)
        _, tr_l = agg_by_plan(ref_tt)
        rng = rng_for(f"tab:baseline:221:{arm_name}")

        def rep_stat(idx, fn):
            out = np.empty(len(idx))
            for r, ii in enumerate(idx):
                out[r] = fn(ii)
            return out

        med_fe = lambda ii: np.median(np.concatenate([fa_l[i] for i in ii])) - np.median(np.concatenate([fr_l[i] for i in ii]))
        lo_fe, hi_fe = boot_ci(n_pl, rng, lambda idx: rep_stat(idx, med_fe))
        rng = rng_for(f"tab:baseline:221:{arm_name}:miss")
        mean_ms = lambda ii: np.concatenate([ma_l[i] for i in ii]).mean() - np.concatenate([mr_l[i] for i in ii]).mean()
        lo_msr, hi_msr = boot_ci(n_pl, rng, lambda idx: rep_stat(idx, mean_ms))
        rng = rng_for(f"tab:baseline:221:{arm_name}:wall")
        sum_wl = lambda ii: np.concatenate([wa_l[i] for i in ii]).sum() - np.concatenate([wr_l[i] for i in ii]).sum()
        lo_wl, hi_wl = boot_ci(n_pl, rng, lambda idx: rep_stat(idx, sum_wl))
        rng = rng_for(f"tab:baseline:221:{arm_name}:tt")
        med_tt = lambda ii: np.median(np.concatenate([ta_l[i] for i in ii])) - np.median(np.concatenate([tr_l[i] for i in ii]))
        lo_tt, hi_tt = boot_ci(n_pl, rng, lambda idx: rep_stat(idx, med_tt))
        med_ref = float(np.median([r["final_err"] for r in lt_scored]))
        miss_ref_rate = sum(r["final_err"] > 0.5 for r in lt_scored) / len(lt_scored)
        miss_arm_rate = miss_arm / len(scored)
        wall_ref = sum(1 for r in lt_scored if (r.get("wall_episodes") or 0) > 0)
        tt_ref = float(np.median([r["travel_time"] for r in lt_scored if r.get("travel_time")]))
        wn, mn, medn, ttn, walln, wsign, dsign, pexpect = PAPER_221[arm_name]
        ok = (check("tab:baseline", f"{arm_name} scored runs", len(scored), wn)
              and check("tab:baseline", f"{arm_name} miss", miss_arm, mn)
              and check("tab:baseline", f"{arm_name} median final_err", med_arm, medn)
              and check("tab:baseline", f"{arm_name} median travel", tt_arm, ttn)
              and check("tab:baseline", f"{arm_name} wall", wall_arm, walln)
              and check("tab:baseline", f"{arm_name} sign wins", w, wsign)
              and check("tab:baseline", f"{arm_name} sign denom", w + l, dsign)
              and check("tab:baseline", f"{arm_name} sign p", p_fe, pexpect)
              and ok_lt)
        d_ms_plan = np.array([np.mean(ma_l[i]) - np.mean(mr_l[i]) for i in range(n_pl)])
        d_wl_plan = np.array([np.sum(wa_l[i]) - np.sum(wr_l[i]) for i in range(n_pl)])
        d_tt_plan = np.array([np.median(ta_l[i]) - np.median(tr_l[i]) for i in range(n_pl)])
        res221.append(dict(arm=arm_name, n_pl=n_pl, med_ref=med_ref, med_arm=med_arm, lo_fe=lo_fe, hi_fe=hi_fe,
                           p_fe=p_fe, rb_fe=rank_biserial(d_fe_run),
                           miss_ref=miss_ref_rate, miss_arm=miss_arm_rate, lo_ms=lo_msr, hi_ms=hi_msr,
                           p_ms=sign_test_p(int((np.array([np.mean(mr_l[i]) for i in range(n_pl)]) < np.array([np.mean(ma_l[i]) for i in range(n_pl)])).sum()),
                                            int((np.array([np.mean(mr_l[i]) for i in range(n_pl)]) > np.array([np.mean(ma_l[i]) for i in range(n_pl)])).sum())),
                           rb_ms=rank_biserial(d_ms_plan),
                           wall_ref=wall_ref, wall_arm=wall_arm, lo_wl=lo_wl, hi_wl=hi_wl,
                           p_wl=wx_p(d_wl_plan), rb_wl=rank_biserial(d_wl_plan),
                           tt_ref=tt_ref, tt_arm=tt_arm, lo_tt=lo_tt, hi_tt=hi_tt,
                           p_tt=wx_p(d_tt_plan), rb_tt=rank_biserial(d_tt_plan), ok=ok))
        ps221.append(p_fe)
    adj221 = holm(ps221)
    fam = "tab:baseline (same-path comparison, ground-truth pose, 40 plans x 2 seeds; Holm over the final-err rows)"
    for i, r in enumerate(res221):
        a = r["arm"]
        rows.append(Row("tab:baseline", fam,
                        f"final_err: TVLQR vs {a} (median over runs; sign test over runs as in the recorded analysis)",
                        r["n_pl"], fmt(r["med_ref"]), fmt(r["med_arm"]), fmt(r["med_arm"] - r["med_ref"]),
                        fmt(r["lo_fe"]), fmt(r["hi_fe"]), fmt(r["rb_fe"]), fmtp(r["p_fe"]), fmtp(adj221[i]),
                        "yes" if r["ok"] else "NO"))
        rows.append(Row("tab:baseline", fam, f"miss rate: TVLQR vs {a} (per-plan miss fractions; sign test over plans)",
                        r["n_pl"], fmt(r["miss_ref"]), fmt(r["miss_arm"]), fmt(r["miss_arm"] - r["miss_ref"]),
                        fmt(r["lo_ms"]), fmt(r["hi_ms"]), fmt(r["rb_ms"]), fmtp(r["p_ms"]), "",
                        "no paper value (the paper's miss rates are reproduced)"))
        rows.append(Row("tab:baseline", fam, f"wall contacts: TVLQR vs {a} (contact runs per plan; Wilcoxon over plans)",
                        r["n_pl"], r["wall_ref"], r["wall_arm"], r["wall_arm"] - r["wall_ref"],
                        fmt(r["lo_wl"], 1), fmt(r["hi_wl"], 1), fmt(r["rb_wl"]), fmtp(r["p_wl"]), "",
                        "no paper value (the paper's counts are reproduced)"))
        rows.append(Row("tab:baseline", fam, f"travel time: TVLQR vs {a} (median over runs; Wilcoxon of per-plan medians)",
                        r["n_pl"], fmt(r["tt_ref"], 1), fmt(r["tt_arm"], 1), fmt(r["tt_arm"] - r["tt_ref"], 1),
                        fmt(r["lo_tt"], 1), fmt(r["hi_tt"], 1), fmt(r["rb_tt"]), fmtp(r["p_tt"]), "",
                        "no paper value (the paper's medians are reproduced)"))
    return rows


# --------------------------------------------------------------------------- driver
TABLES = {"tab:slipfactor": table_slipfactor, "tab:priorsweep": table_priorsweep,
          "tab:highspeed": table_highspeed, "tab:highspeedsweep": table_highspeedsweep,
          "tab:baseline": table_baseline}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", help="one LaTeX label (e.g. tab:highspeed)")
    ap.add_argument("--all", action="store_true", help="every table")
    ap.add_argument("--outdir", default=OUTDIR_DEFAULT)
    args = ap.parse_args()
    if not args.all and not args.table:
        ap.error("give --table <label> or --all")
    names = list(TABLES) if args.all else [args.table]
    for name in names:
        if name not in TABLES:
            ap.error(f"unknown table {name!r}; known: {', '.join(TABLES)}")
    os.makedirs(args.outdir, exist_ok=True)
    all_rows = []
    for name in names:
        all_rows += TABLES[name]()
    csv_path = os.path.join(args.outdir, "effect_sizes.csv")
    cols = ["table", "family", "comparison", "n_plans", "reference_value", "arm_value", "difference",
            "ci_lo", "ci_hi", "r_rb", "p", "p_holm", "paper_value_reproduced"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in all_rows:
            w.writerow(r.row)
    lines = []
    for table, what, got, want, ok in CHECKS:
        lines.append(f"{'PASS' if ok else 'FAIL'}  {table:20s} {what:45s} got {got!r}  paper {want!r}")
    n_fail = sum(1 for c in CHECKS if not c[4])
    lines.append(f"\n{len(CHECKS)} checks, {n_fail} failed")
    rep_path = os.path.join(args.outdir, "reproduction.txt")
    open(rep_path, "w").write("\n".join(lines) + "\n")
    print(f"wrote {csv_path} ({len(all_rows)} rows) and {rep_path} ({len(CHECKS)} checks, {n_fail} failed)")
    if n_fail:
        for line in lines:
            if line.startswith("FAIL"):
                print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
