#!/usr/bin/env python3
"""Map of the 40 new floor-6 routes chosen for the high-speed replication (review item 11).

Background: the installed floor-6 map. Grey: the 83 routes the registered high-speed
replication (job 268, paper tab:highspeed) already used. Colour: the 40 new plans of
tools/jobs/v3f6_new40.txt by band. Dark red dots: door passages detected by the paper's
machinery (tools/effect_sizes.py `doors`, DOOR_CLEAR 0.60) on the slow v3 twins.

    .venv/bin/python figures/2026-11-29/new40_select/render.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
SETDIR = "run_data/2026-10-10_nojob_plan-set-v3/plans"
SEL = json.load(open(os.path.join(os.path.dirname(__file__), "../../../tools/jobs/new40_selection.json")))
BANDS = ["corridor", "long", "medium", "short"]
COLOR = {"corridor": "tab:blue", "long": "tab:red", "medium": "tab:green", "short": "tab:orange"}

meta = yaml.safe_load(open(os.path.join(R, "src/rudn-ordjo-building/maps/floor_6.yaml")))
img = np.asarray(Image.open(os.path.join(R, "src/rudn-ordjo-building/maps", meta["image"])))
if img.ndim == 3:
    img = img[..., 0]
res, (ox, oy, _) = meta["resolution"], meta["origin"]
H = img.shape[0]

fig, ax = plt.subplots(figsize=(14, 9))
ax.imshow(img, cmap="gray_r", extent=(ox, ox + img.shape[1] * res, oy, oy + H * res), vmin=0, vmax=255)

# crop to the floor's bounding box (unknown = 205 is the vast empty margin)
cols = np.flatnonzero((img != 205).any(axis=0))
rows = np.flatnonzero((img != 205).any(axis=1))
x0, x1 = ox + cols[0] * res, ox + (cols[-1] + 1) * res
y0, y1 = oy + (H - 1 - rows[-1]) * res, oy + (H - rows[0]) * res  # image row 0 = y_max


def route(pid, color, alpha, lw, z):
    P = np.load(os.path.join(R, SETDIR, pid + ".npz"))["poses"]
    ax.plot(P[:, 0], P[:, 1], color=color, alpha=alpha, lw=lw, zorder=z)


used = []
for lst in ("v3f6_test.txt", "v3f6_dev.txt"):
    for l in open(os.path.join(R, "tools/jobs", lst)):
        l = l.strip()
        if l and not l.startswith("#"):
            used.append(os.path.basename(l).replace(".npz", ""))
for pid in used:
    route(pid, "0.55", 0.25, 0.5, 2)

for b in BANDS:
    for pid in SEL["chosen"][b]:
        route(pid, COLOR[b], 0.9, 1.1, 4)
for pid in [p for b in BANDS for p in SEL["chosen"][b]]:
    dp = SEL["door_points"][pid]
    if dp:
        d = np.array(dp)
        ax.plot(d[:, 0], d[:, 1], "o", ms=3.5, mfc="darkred", mec="none", alpha=0.9, zorder=5)

handles = [plt.Line2D([], [], color=COLOR[b], lw=1.5, label=f"{b} (10)") for b in BANDS]
handles += [plt.Line2D([], [], color="0.55", lw=1, alpha=0.5, label=f"used by job 268 (83)"),
            plt.Line2D([], [], color="darkred", marker="o", ls="none", ms=4, label="door passage (machinery)")]
ax.legend(handles=handles, loc="lower left", fontsize=9, framealpha=0.9)
m = 1.5
ax.set_xlim(x0 - m, x1 + m)
ax.set_ylim(y0 - m, y1 + m)
ax.set_aspect("equal")
ax.set_axis_off()
ax.set_title(f"40 new floor-6 routes (review item 11) vs the 83 used by the registered high-speed replication\n"
             f"door passages detected on the slow v3 twins with tools/effect_sizes.py doors()", fontsize=10)
fig.tight_layout()
out = os.path.join(os.path.dirname(__file__), "new40_map.png")
fig.savefig(out, dpi=160)
print("wrote", out)
