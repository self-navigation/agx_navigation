"""Robot figure for review round 1 (reviewer 2 point 4): (a) photo of the physical Scout Mini (optional, --photo),
(b) Blender render of the emulator model (scout_render.png from render_blender.py), (c) top-view kinematic schematic
with the paper's symbols (Eqs. 1-5 and 24). Writes robot_model.{pdf,png}.
.venv/bin/python figures/2026-11-26/robot_figure/render.py [--photo path.jpg]"""
import argparse, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Arc, Polygon
OUT = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--photo"); args = ap.parse_args()
plt.rcParams.update({"font.size": 10, "mathtext.fontset": "cm"})

panels = (["photo"] if args.photo else []) + ["render", "schema"]
widths = {"photo": 1.0, "render": 1.0, "schema": 1.25}
fig, axs = plt.subplots(1, len(panels), figsize=(7.0 if args.photo else 5.6, 2.9),
                        gridspec_kw={"width_ratios": [widths[p] for p in panels]})
letters = "abc"
for i, (p, ax) in enumerate(zip(panels, axs)):
    if p in ("photo", "render"):
        img = plt.imread(args.photo if p == "photo" else os.path.join(OUT, "scout_render.png"))
        if p == "render" and img.shape[-1] == 4:  # crop the transparent margin
            a = img[..., 3] > 0.02; ys, xs = np.where(a)
            img = img[max(ys.min() - 10, 0):ys.max() + 10, max(xs.min() - 10, 0):xs.max() + 10]
        ax.imshow(img); ax.axis("off")
        continue
    # (c) top view, robot heading theta from the world x axis.
    ax.set_aspect("equal"); ax.axis("off")
    th = np.radians(30); c, s = np.cos(th), np.sin(th)
    Rm = np.array([[c, -s], [s, c]]); P0 = np.array([0.0, 0.0])
    def w(xy): return P0 + Rm @ np.asarray(xy, float)
    L, W, b, wb, rw, ww = 0.62, 0.30, 0.4165, 0.464, 0.08, 0.084
    body = [w(q) for q in [(-L / 2, -W / 2), (L / 2, -W / 2), (L / 2, W / 2), (-L / 2, W / 2)]]
    ax.add_patch(Polygon(body, closed=True, fc="0.88", ec="k", lw=0.8))
    for sx in (1, -1):
        for sy in (1, -1):
            cx, cy = sx * wb / 2, sy * b / 2
            ax.add_patch(Polygon([w((cx + dx, cy + dy)) for dx, dy in
                                  [(-rw, -ww / 2), (rw, -ww / 2), (rw, ww / 2), (-rw, ww / 2)]],
                                 closed=True, fc="0.15", ec="k", lw=0.5))
    def arrow(a, b_, col="k", lw=1.0, ls="-"):
        ax.add_patch(FancyArrowPatch(a, b_, arrowstyle="-|>", mutation_scale=8, color=col, lw=lw, ls=ls))
    # world frame
    O = np.array([-0.75, -0.55])
    arrow(O, O + [0.25, 0]); arrow(O, O + [0, 0.25])
    ax.text(*(O + [0.27, -0.02]), "$x$"); ax.text(*(O + [-0.03, 0.27]), "$y$")
    ax.plot(*P0, "ko", ms=2.5)
    ax.annotate("$(p_x,p_y)$", P0, xytext=(-0.80, 0.42), arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3"))
    # heading and body velocities
    arrow(P0, w((0.55, 0)), col="tab:blue", lw=1.3); ax.text(*w((0.58, 0.02)), "$v$", color="tab:blue")
    ax.plot([0, 0.45], [0, 0], "k:", lw=0.6)
    ax.add_patch(Arc(P0, 0.5, 0.5, theta1=0, theta2=np.degrees(th), lw=0.6)); ax.text(0.27, 0.05, r"$\theta$")
    arrow(P0, w((0, -0.30)), col="tab:red", lw=1.3); ax.text(*(w((0, -0.30)) + [0.03, -0.10]), r"$v_\perp=k\,v\,\omega$", color="tab:red")
    ax.add_patch(Arc(P0, 0.24, 0.24, theta1=185, theta2=290, lw=0.9, color="tab:green"))
    arrow(0.12 * np.array([np.cos(np.radians(290)), np.sin(np.radians(290))]),
          0.12 * np.array([np.cos(np.radians(300)), np.sin(np.radians(300))]), col="tab:green", lw=0.9)
    ax.text(-0.19, -0.15, r"$\omega$", color="tab:green")
    # wheel labels
    ax.text(*w((-0.10, b / 2 + 0.15)), r"$w_l,\ a_l$", ha="center")
    ax.text(*w((-0.30, -b / 2 - 0.20)), r"$w_r,\ a_r$", ha="center")
    # track width and wheelbase dimension lines
    xa = -wb / 2 - 0.16
    ax.annotate("", w((xa, b / 2)), w((xa, -b / 2)), arrowprops=dict(arrowstyle="<->", lw=0.6))
    ax.text(*w((xa - 0.07, 0.0)), "$b$", ha="center", va="center")
    ax.set_xlim(-0.95, 0.85); ax.set_ylim(-0.70, 0.72)
fig.tight_layout()
fig.canvas.draw()  # one baseline for the panel letters, whatever each panel's aspect
top = max(ax.get_position().y1 for ax in axs)
for i, ax in enumerate(axs):
    fig.text(ax.get_position().x0, top + 0.01, f"({letters[i]})", fontweight="bold", fontsize=12)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"robot_model.{ext}"), dpi=250, bbox_inches="tight")
