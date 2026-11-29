#!/usr/bin/env python3
"""Accuracy / wall-contact / travel-time trade-off of the path followers (review item 8).

Ground-truth-pose rows of job 221 (Table tab:baseline's same-path comparison: every
controller follows the SAME stored library PMP plan, 40 plans x 2 seeds, truth
localization, phantom walls, original tire, stock surface profiles). Graceful and GMPC
are excluded exactly as in the paper (broken integration, 95-98% miss).

(a) wall-contact rate vs median terminal error, (b) wall-contact rate vs median travel
time; one point per controller with 95% cluster-bootstrap percentile intervals (plans
resampled with replacement, 10000 resamples, fixed seed - the tab:baseline interval
convention), the non-dominated (Pareto) set of each panel marked.

The script first reproduces the printed tab:baseline numbers and refuses to render on a
mismatch. Also writes tradeoff_221_numbers.json (stats, intervals, Pareto sets, per-plan
dominance counts) beside the figure.

    .venv/bin/python figures/2026-11-29/tradeoff_221/render.py
"""
import glob
import json
import math
import os
import sys
import zlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
DATA = os.path.join(ROOT, "run_data", "2026-10-06_job221_controllers")
SCORED = ("arrived", "failed", "timeout")
MISS = 0.5          # terminal miss threshold, m (the paper's)
N_BOOT = 10000
SEED = 20261128     # same seed scheme as tools/effect_sizes.py

ARMS = [  # cell -> label, colour, marker (render_221.py's palette)
    ("LT", "TVLQR", "tab:blue", "o"),
    ("MT", "MPPI", "tab:orange", "s"),
    ("RT", "RPP", "tab:red", "^"),
    ("VT", "Vector Pursuit", "tab:brown", "D"),
]
# (n scored, miss n, median final_err, median travel time, wall runs) as printed in
# paper_mathematics.tex Table tab:baseline.
PAPER = {
    "LT": (80, 13, 0.127, 24.7, 67),
    "MT": (80, 38, 0.328, 66.5, 17),
    "RT": (79, 21, 0.322, 67.1, 54),
    "VT": (79, 19, 0.273, 74.7, 63),
}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8,
    "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.7,
})


def load(cfg):
    """Scored rows of one cell keyed by (plan basename, seed) - table_baseline's rule."""
    by = {}
    for f in sorted(glob.glob(os.path.join(DATA, cfg, "rows.s*.jsonl"))):
        for line in open(f):
            if not line.strip():
                continue
            r = json.loads(line)
            v = r.get("final_err")
            if r["outcome"] in SCORED and v is not None and math.isfinite(v):
                by[(os.path.basename(r["plan"]), r["seed"])] = r
    return by


def check_paper(by):
    """Reproduce tab:baseline's printed numbers; refuse to render on a mismatch."""
    bad = []
    for cfg, (n_w, miss_w, fe_w, tt_w, wall_w) in PAPER.items():
        rs = list(by[cfg].values())
        n = len(rs)
        miss = sum(r["final_err"] > MISS for r in rs)
        med_fe = float(np.median([r["final_err"] for r in rs]))
        med_tt = float(np.median([r["travel_time"] for r in rs if r.get("travel_time")]))
        wall = sum(1 for r in rs if (r.get("wall_episodes") or 0) > 0)
        for what, got, want in (("n scored", n, n_w), ("miss", miss, miss_w),
                                ("median final_err", med_fe, fe_w),
                                ("median travel", med_tt, tt_w), ("wall runs", wall, wall_w)):
            ok = (got == want) if isinstance(want, int) else round(got, 3 if what == "median final_err" else 1) == want  # printed precision
            if not ok:
                bad.append(f"{cfg} {what}: got {got}, paper {want}")
    if bad:
        print("tab:baseline reproduction FAILED - not rendering:")
        for b in bad:
            print("  " + b)
        sys.exit(1)
    print("tab:baseline reproduction: all 20 printed values reproduced.")


# ------------------------------------------------------------------- bootstrap machinery
def padded(per_plan):
    """list over plans of 1-D arrays -> (n_plans, m) NaN-padded matrix."""
    m = max(len(v) for v in per_plan)
    out = np.full((len(per_plan), m), np.nan)
    for i, v in enumerate(per_plan):
        out[i, :len(v)] = v
    return out


def boot_ci(mat, kind, rng):
    """95% percentile cluster-bootstrap interval of a pooled statistic over runs of
    resampled plans. kind: 'nanmedian' | 'nanmean' | 'rate' (mean of finite entries)."""
    n = mat.shape[0]
    idx = rng.integers(0, n, size=(N_BOOT, n))
    g = mat[idx].reshape(N_BOOT, -1)
    fin = np.isfinite(g)
    if kind == "nanmedian":
        s = np.nanmedian(g, axis=1)
    elif kind == "nanmean":
        s = np.nansum(g, axis=1) / fin.sum(axis=1)
    elif kind == "rate":
        s = np.nansum(g, axis=1) / fin.sum(axis=1)
    else:
        raise ValueError(kind)
    lo, hi = np.percentile(s, [2.5, 97.5])
    return float(lo), float(hi), s


def rng_for(label):
    return np.random.default_rng((SEED + zlib.crc32(label.encode())) % (2 ** 63))


def main():
    by = {cfg: load(cfg) for cfg, *_ in ARMS}
    check_paper(by)

    stats, mats = {}, {}
    for cfg, label, col, mk in ARMS:
        rs = list(by[cfg].values())
        plans = sorted({p for p, _ in by[cfg]})
        pp = {p: [r for (q, _), r in by[cfg].items() if q == p] for p in plans}
        m_fe = padded([[r["final_err"] for r in v] for v in pp.values()])
        m_ms = padded([[float(r["final_err"] > MISS) for r in v] for v in pp.values()])
        m_wl = padded([[float((r.get("wall_episodes") or 0) > 0) for r in v] for v in pp.values()])
        m_tt = padded([[r["travel_time"] for r in v if r.get("travel_time")] for v in pp.values()])
        m_pk = padded([[r["max_cross_track"] for r in v
                        if r.get("max_cross_track") is not None
                        and math.isfinite(r["max_cross_track"])] for v in pp.values()])
        mats[cfg] = dict(fe=m_fe, ms=m_ms, wl=m_wl, tt=m_tt, pk=m_pk)
        rngs = {k: rng_for(f"tradeoff_221:{cfg}:{k}") for k in ("fe", "ms", "wl", "tt", "pk")}
        ci = {}
        for key, mat, kind in (("fe", m_fe, "nanmedian"), ("ms", m_ms, "rate"),
                               ("wl", m_wl, "rate"), ("tt", m_tt, "nanmedian"),
                               ("pk", m_pk, "nanmedian")):
            lo, hi, _ = boot_ci(mat, kind, rngs[key])
            fin = np.isfinite(mat)
            pt = (float(np.nanmedian(mat)) if kind == "nanmedian"
                  else float(np.nansum(mat) / fin.sum()))
            ci[key] = (pt, lo, hi)
        stats[cfg] = dict(
            label=label, n_runs=len(rs), n_plans=len(plans),
            med_final_err=ci["fe"], miss_rate=ci["ms"], wall_rate=ci["wl"],
            med_travel_time=ci["tt"], med_peak_cross=ci["pk"],
            miss_n=int(round(ci["ms"][0] * len(rs))),
            wall_n=int(np.nansum(m_wl)),
            n_travel_runs=int(np.isfinite(m_tt).sum()),
            n_peak_runs=int(np.isfinite(m_pk).sum()))

    # Pareto (non-dominated) sets: minimise wall rate with (a) median final error,
    # (b) median travel time. Point estimates, as printed.
    def pareto(xs, ys):
        out = []
        for i, (x, y) in enumerate(zip(xs, ys)):
            dom = [j for j, (x2, y2) in enumerate(zip(xs, ys))
                   if j != i and x2 <= x and y2 <= y and (x2 < x or y2 < y)]
            if not dom:
                out.append(i)
        return out

    wr = [stats[c]["wall_rate"][0] for c, *_ in ARMS]
    fe = [stats[c]["med_final_err"][0] for c, *_ in ARMS]
    tt = [stats[c]["med_travel_time"][0] for c, *_ in ARMS]
    par_fe, par_tt = pareto(fe, wr), pareto(tt, wr)

    # ------------------------------------------------ per-plan dominance counts
    # One line per plan first: fe = mean over its scored runs, contact = fraction of its
    # scored runs with a contact (the paper's unit of inference is the plan). Categories
    # are disjoint: dominance (better on BOTH) vs conflict (closer but more contacts)
    # vs contact tie (same contact fraction, fe decides).
    def plan_lines(cfg):
        acc = {}
        for (p, _), r in by[cfg].items():
            acc.setdefault(p, []).append(r)
        return {p: (np.mean([r["final_err"] for r in v]),
                    np.mean([(r.get("wall_episodes") or 0) > 0 for r in v]))
                for p, v in acc.items()}

    lines = {c: plan_lines(c) for c, *_ in ARMS}
    dom = []
    for i in range(len(ARMS)):
        for j in range(i + 1, len(ARMS)):
            la, lb = lines[ARMS[i][0]], lines[ARMS[j][0]]
            shared = sorted(set(la) & set(lb))
            c = dict(a_both=0, b_both=0, conflict_a_fe=0, conflict_b_fe=0,
                     contact_tie_a_fe=0, contact_tie_b_fe=0, contact_tie_fe_tie=0,
                     fe_tie=0)
            for p in shared:
                fa, ca_ = la[p]
                fb, cb_ = lb[p]
                if fa == fb:
                    c["fe_tie" if ca_ != cb_ else "contact_tie_fe_tie"] += 1
                elif ca_ == cb_:
                    c["contact_tie_a_fe" if fa < fb else "contact_tie_b_fe"] += 1
                elif fa < fb and ca_ < cb_:
                    c["a_both"] += 1
                elif fb < fa and cb_ < ca_:
                    c["b_both"] += 1
                elif fa < fb:
                    c["conflict_a_fe"] += 1   # a closer, b fewer contacts
                else:
                    c["conflict_b_fe"] += 1   # b closer, a fewer contacts
            dom.append(dict(a=ARMS[i][1], b=ARMS[j][1], n_shared=len(shared), **c))

    # ------------------------------------------------------------------- the figure
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    XLIM = {0: (0.07, 0.40), 1: (10, 90)}
    panels = [(0, fe, "median terminal error (m)", par_fe, "a"),
              (1, tt, "median travel time (s)", par_tt, "b")]
    for ax_i, xs, xlab, par, letter in panels:
        ax = axes[ax_i]
        order = sorted(par, key=lambda k: xs[k])
        ax.plot([xs[k] for k in order], [wr[k] for k in order], ls="--", color="0.55",
                lw=0.8, zorder=1)
        for i, (cfg, label, col, mk) in enumerate(ARMS):
            s = stats[cfg]
            key = "med_final_err" if ax_i == 0 else "med_travel_time"
            x, xlo, xhi = s[key]
            xmax = XLIM[ax_i][1]
            ax.errorbar(x, s["wall_rate"][0],
                        xerr=[[x - xlo], [min(xhi, xmax) - x]],
                        yerr=[[s["wall_rate"][0] - s["wall_rate"][1]],
                              [s["wall_rate"][2] - s["wall_rate"][0]]],
                        fmt=mk, color=col, ms=5, mfc=col if i in par else "white",
                        mec=col, elinewidth=0.8, capsize=2, zorder=3)
            if xhi > xmax:  # off-scale CI end: mark it, never clip it silently
                ax.annotate("", xy=(xmax, s["wall_rate"][0]),
                            xytext=(x + 0.55 * (xmax - x), s["wall_rate"][0]),
                            arrowprops=dict(arrowstyle="->", color=col, lw=0.8))
                ax.annotate(f"CI hi {xhi:.2f}", xy=(xmax, s["wall_rate"][0]),
                            textcoords="offset points", xytext=(0, 4),
                            ha="right", fontsize=5.5, color=col)
        off = ({"TVLQR": (-4, -11), "MPPI": (-6, -12), "RPP": (-4, -12),
                "Vector Pursuit": (-12, 7)},
               {"TVLQR": (-4, -11), "MPPI": (-8, -12), "RPP": (-6, -12),
                "Vector Pursuit": (-12, 7)})[ax_i]
        for i, (cfg, label, col, mk) in enumerate(ARMS):
            s = stats[cfg]
            x = s["med_final_err"][0] if ax_i == 0 else s["med_travel_time"][0]
            ax.annotate(label, (x, s["wall_rate"][0]), textcoords="offset points",
                        xytext=off[label], fontsize=6.5, color=col, zorder=4)
        ax.set_xlabel(xlab)
        ax.set_ylabel("wall-contact rate (fraction of runs)")
        ax.set_ylim(-0.04, 1.04)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.text(0.02, 0.02, f"({letter})", transform=ax.transAxes,
                fontsize=9, fontweight="bold", va="bottom")
    axes[0].set_xlim(0.07, 0.40)
    axes[1].set_xlim(10, 90)
    axes[0].legend(handles=[
        Line2D([], [], ls="none", marker="o", ms=5, mfc="0.25", mec="0.25",
               label="non-dominated (Pareto)"),
        Line2D([], [], ls="none", marker="o", ms=5, mfc="white", mec="0.25",
               label="dominated"),
        Line2D([], [], ls="--", color="0.55", lw=0.8, label="Pareto frontier")],
        loc="lower left", bbox_to_anchor=(0.0, 0.08), frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"tradeoff_221.{ext}"), dpi=600)
    plt.close(fig)

    # --------------------------------------------------------------- numbers + dominance
    out = dict(
        data="run_data/2026-10-06_job221_controllers (job 221, same-path, ground-truth rows)",
        scored_rule="outcome in {arrived, failed, timeout} and final_err finite; "
                    "wall-contact run = wall_episodes > 0 among scored runs",
        bootstrap=f"cluster bootstrap over plans, {N_BOOT} resamples, percentile, "
                  f"seed scheme of tools/effect_sizes.py (SEED={SEED}, label-tagged)",
        stats=stats, pareto=dict(
            contact_vs_final_err=[ARMS[i][1] for i in par_fe],
            contact_vs_travel_time=[ARMS[i][1] for i in par_tt]),
        dominance=dom)
    with open(os.path.join(HERE, "tradeoff_221_numbers.json"), "w") as fh:
        json.dump(out, fh, indent=1)

    print(f"{'controller':16s} {'n':>3s} {'miss':>6s} {'rate':>6s}   "
          f"{'median final err [CI]':>22s}   {'wall rate [CI]':>18s}   "
          f"{'median travel [CI]':>18s}   {'median peak cross [CI]':>22s}")
    for cfg, label, *_ in ARMS:
        s = stats[cfg]

        def f3(t):
            return f"{t[0]:.3f} [{t[1]:.3f},{t[2]:.3f}]"

        def f1(t):
            return f"{t[0]:.1f} [{t[1]:.1f},{t[2]:.1f}]"

        print(f"{label:16s} {s['n_runs']:3d} {s['miss_n']}/{s['n_runs']:<3d} "
              f"{s['miss_rate'][0]:.2f}   {f3(s['med_final_err']):>22s}   "
              f"{f3(s['wall_rate']):>18s}   {f1(s['med_travel_time']):>18s}   "
              f"{f3(s['med_peak_cross']):>22s}")
    print(f"\nPareto (contacts vs final error): {[ARMS[i][1] for i in par_fe]}")
    print(f"Pareto (contacts vs travel time): {[ARMS[i][1] for i in par_tt]}")
    print("\nper-plan dominance (per plan over its seeds; contact = fraction of the "
          "plan's scored runs with a contact):")
    for d in dom:
        conf = d["conflict_a_fe"] + d["conflict_b_fe"]
        tie = d["contact_tie_a_fe"] + d["contact_tie_b_fe"] + d["fe_tie"] \
            + d["contact_tie_fe_tie"]
        print(f"  {d['a']:15s} vs {d['b']:15s}  plans={d['n_shared']:2d}  "
              f"{d['a']} both {d['a_both']:2d} | {d['b']} both {d['b_both']:2d} | "
              f"conflict {conf:2d} | tie {tie:2d}")


if __name__ == "__main__":
    main()
