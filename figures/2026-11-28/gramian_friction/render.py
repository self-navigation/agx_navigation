"""Gramian vs friction figure (paper Theorem 1, condition (iv); reviewer ask).

(a) lambda_min of the normalised finite-window Gramian D^-1 W D^-1
    (D = diag(0.1 m, 0.1 m, 0.1 rad), T_loc = 2.5 s) vs surface friction mu_s:
    median over the 42 v3f6 test plans (per-plan median over windows first),
    interquartile band across plans, one line per side-slip k; the measured
    steering knee at mu_s = 0.45 is marked.
(b) the same quantity along plan f6_medium_0077 (k = -0.105 s, T_loc = 2.5 s)
    for mu_s = 1.0 and 0.45, with omega_ref on a twin axis.
Renders from run_data/2026-11-28_nojob_gramian-friction/ (see its README).
    .venv/bin/python figures/2026-11-28/gramian_friction/render.py
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
RUN = os.path.join(ROOT, "run_data", "2026-11-28_nojob_gramian-friction")
T_LOC, SET, PLAN_B = "2.5", "v3f6_test", "f6_medium_0077"
MUS = ["1", "0.8", "0.6", "0.5", "0.45", "0.4", "0.3"]
KCOL = {"0": "tab:blue", "-0.105": "tab:orange", "-0.33": "tab:green"}
KLAB = {"0": "$k=0$", "-0.105": "$k=-0.105$ s", "-0.33": "$k=-0.33$ s"}

plt.rcParams.update({"font.size": 9, "mathtext.fontset": "cm",
                     "axes.titlesize": 9})


def panel_a(ax):
    per = {k: {m: [[], []] for m in MUS} for k in KCOL}
    with open(os.path.join(RUN, "gramian_friction_plans.csv")) as fh:
        for r in csv.DictReader(fh):
            if r["set"] == SET and r["T_loc"] == T_LOC:
                per[r["k_side"]][r["mu_s"]][0].append(float(r["lam_min_norm_median"]))
                per[r["k_side"]][r["mu_s"]][1].append(float(r["lam_min_norm_p10"]))
    for k, col in KCOL.items():
        x = [float(m) for m in MUS]
        med = [np.median(per[k][m][0]) for m in MUS]
        lo = [np.percentile(per[k][m][0], 25) for m in MUS]
        hi = [np.percentile(per[k][m][0], 75) for m in MUS]
        ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
        ax.plot(x, med, "o-", color=col, ms=3.5, lw=1.4, label=KLAB[k])
    ax.set_yscale("log")
    ax.set_ylim(0.1, 500)      # headroom: only the legend lives above ~0.8
    ax.axvline(0.45, color="0.4", ls="--", lw=0.9)
    ax.text(0.465, 0.13, "steering knee\n" + r"$\mu_s = 0.45$",
            fontsize=7.5, color="0.25", va="bottom")
    ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.8, 1.0])  # 0.45 is the labelled knee line
    ax.set_xlabel(r"surface friction $\mu_s$")
    ax.set_ylabel(r"median $\lambda_{\min}(D^{-1}WD^{-1})$")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.text(0.985, 0.97, f"$T_{{\\mathrm{{loc}}}}$ = {T_LOC} s, {len(per['0'][MUS[0]][0])} plans",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color="0.25")


def panel_b(ax):
    rows = {m: {"t": [], "lam": []} for m in ("1", "0.45")}
    omega = []
    with open(os.path.join(RUN, "gramian_friction_windows.csv")) as fh:
        rd = csv.reader(fh)
        hdr = next(rd)
        ci = {c: i for i, c in enumerate(hdr)}
        for row in rd:
            if row[ci["plan"]] != PLAN_B or row[ci["T_loc"]] != T_LOC \
                    or row[ci["k_side"]] != "-0.105":
                continue
            m = row[ci["mu_s"]]
            if m in rows:
                rows[m]["t"].append(float(row[ci["t0"]]))
                rows[m]["lam"].append(float(row[ci["lam_min_norm"]]))
                if m == "1":
                    omega.append(float(row[ci["omega_ref"]]))
    for m, col, lab in (("1", "tab:blue", r"$\mu_s = 1.0$"),
                       ("0.45", "tab:red", r"$\mu_s = 0.45$")):
        ax.plot(rows[m]["t"], rows[m]["lam"], color=col, lw=1.0, label=lab)
    ax.set_yscale("log")
    ax.set_ylim(0.1, 500)      # headroom strip for the legend (blue peaks at 114)
    ax.set_xlabel(r"$t_0$ along plan [s]")
    ax.set_ylabel(r"$\lambda_{\min}(D^{-1}WD^{-1})$")
    ax2 = ax.twinx()
    ax2.plot(rows["1"]["t"], omega, color="0.6", lw=0.8, zorder=0)
    ax2.set_ylim(-2.6, 2.6)    # keeps the grey curve out of the legend strip
    ax2.set_ylabel(r"$\omega_{\mathrm{ref}}$ [rad/s]", color="0.4")
    ax2.tick_params(axis="y", colors="0.4")
    ax2.set_zorder(ax.get_zorder() - 1)  # keep the log curve ticks on top
    ax.patch.set_visible(False)
    h, l = ax.get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="0.6", lw=0.8))
    l.append(r"$\omega_{\mathrm{ref}}$ (right)")
    ax.legend(h, l, loc="upper left", fontsize=8, frameon=False, ncol=3, columnspacing=1.0)
    ax.set_title(f"{PLAN_B}, $k=-0.105$ s, " + f"$T_{{\\mathrm{{loc}}}}$ = {T_LOC} s",
                 loc="right", fontsize=7.5, color="0.25")


def main():
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
    panel_a(axs[0])
    panel_b(axs[1])
    for ax, letter in zip(axs, "ab"):
        ax.text(-0.21 if letter == "a" else -0.13, 1.07, f"({letter})",
                transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"gramian_friction.{ext}"), dpi=300)
    print("wrote", os.path.join(HERE, "gramian_friction.{pdf,png}"))


if __name__ == "__main__":
    main()
