"""Three side-slip models fitted to emulator tracks (review round 1, reviewer 1 point 6, item 7).
M1 v_lat = k v w + c0 (the paper's model); M2 k by surface (floor / mu 0.5 patch); M3 (k0 + k1|v| + k2|w|) v w + c0.
Fit: calibrated tyre at nominal speed on mu 0.5 patches (job 265 TR, truth). Hold-out: calibrated tyre at v_max 0.9 (job 268 TR, truth).
Context: original tyre (job 263 L0 s0). CIs: bootstrap over tracks. Writes stats.txt and sideslip_models.{png,pdf}.
.venv/bin/python figures/2026-11-26/sideslip_models/fit.py"""
import glob, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [os.path.join(R, "src/agx_navigation/agx_planning"), os.path.join(R, "src/rudn-ordjo-building")]
from agx_planning.rl_corrector.terrain import along_path_terrain_sampler
OUT = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(R, "run_data")
EDGE = 0.4  # m: samples within this distance of a patch edge are dropped from the surface split

SETS = {
    "fit: calibrated, nominal (job 265 TR)": [f"{RD}/2026-10-12_job265_tyre-grid/test/TR",
                                              f"{RD}/2026-10-12_job265_tyre-grid/dev/TR"],
    "hold-out: calibrated, v_max 0.9 (job 268 TR)": [f"{RD}/2026-10-13_job268_door-deviation/test/TR",
                                                    f"{RD}/2026-10-13_job268_door-deviation/dev/TR"],
    "original tire (job 263 L0)": [f"{RD}/2026-10-12_job263_wheelslip-sweep/L0"],
}


def local(p):
    i = p.find("run_data/")
    return os.path.join(R, p[i:]) if i >= 0 else p


def rows_of(cell):
    rows = {}
    for f in glob.glob(os.path.join(cell, "parts/*.jsonl")) + glob.glob(os.path.join(cell, "rows.s*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            rows[(r["plan"], r["seed"])] = r
    return rows


def on_patch(patches, x, y):
    """+1 inside a patch by more than EDGE, 0 outside every patch by more than EDGE, nan in between."""
    lab = np.zeros(len(x))
    for p in patches:
        c, s = np.cos(p["yaw"]), np.sin(p["yaw"])
        dx, dy = x - p["x"], y - p["y"]
        lx, ly = np.abs(c * dx + s * dy), np.abs(-s * dx + c * dy)
        hw, hl = p["width"] / 2, p["length"] / 2
        inside = (lx <= hw - EDGE) & (ly <= hl - EDGE)
        near = (lx <= hw + EDGE) & (ly <= hl + EDGE)
        lab = np.where(inside, 1.0, np.where(near & (lab != 1.0), np.nan, lab))
    return lab


def samples(cell):
    rows = rows_of(cell)
    out = []
    for f in sorted(glob.glob(os.path.join(cell, "s*/**/track_*.npz"), recursive=True)):
        seed = int(f.split(os.sep + "s")[-1].split(os.sep)[0])
        plan = os.path.basename(f).split("ours-lib_")[-1][:-4]
        r = rows.get((plan, seed))
        if r is None or r.get("outcome") not in ("arrived", "missed", "stopped", "timeout"):
            continue
        z = np.load(f)
        tr = z["track"]
        if len(tr) < 10:
            continue
        t, x, y, th = tr.T
        dt = np.diff(t); ok = dt > 1e-4; dt = np.where(ok, dt, 1.0)
        th = np.unwrap(th); thm = 0.5 * (th[1:] + th[:-1])
        vx, vy = np.diff(x) / dt, np.diff(y) / dt
        v = vx * np.cos(thm) + vy * np.sin(thm)
        vl = -vx * np.sin(thm) + vy * np.cos(thm)
        w = np.diff(th) / dt
        xm, ym = 0.5 * (x[1:] + x[:-1]), 0.5 * (y[1:] + y[:-1])
        poses = np.load(local(r["plan_path"]))["poses"]
        rec = r.get("patches") or []
        if rec:  # geometry is regenerated from the seed; it must reproduce the recorded centres
            patches = along_path_terrain_sampler(poses[:, :3])(np.random.default_rng(seed))
            got = np.array([(p["x"], p["y"]) for p in patches])
            want = np.array([(p["x"], p["y"]) for p in rec])
            if len(got) != len(want) or max(np.hypot(*(got - q).T).min() for q in want) > 0.02:
                raise SystemExit(f"patch layout mismatch: {f}")
            lab = on_patch(patches, xm, ym)
        else:  # run without patches: every sample is on the floor
            lab = np.zeros(len(xm))
        m = ok & (np.abs(v) > 0.1) & np.isfinite(vl) & (np.abs(w) < 3)
        out.append(dict(v=v[m], w=w[m], vl=vl[m], p=lab[m]))
    return out


def design(name, S):
    v, w, p = S["v"], S["w"], S["p"]
    one = np.ones_like(v)
    if name == "M1":
        return np.c_[v * w, one]
    if name == "M2":
        return np.c_[(1 - p) * v * w, p * v * w, one]
    return np.c_[v * w, np.abs(v) * v * w, np.abs(w) * v * w, one]


COEF = {"M1": ["k", "c0"], "M2": ["k_floor", "k_patch", "c0"], "M3": ["k0", "k1", "k2", "c0"]}


def cat(tracks, model):
    keys = ("v", "w", "vl", "p")
    S = {k: np.concatenate([t[k] for t in tracks]) for k in keys}
    if model == "M2":
        S = {k: a[np.isfinite(S["p"])] for k, a in S.items()}
    return S


def fit(tracks, model):
    S = cat(tracks, model)
    c, *_ = np.linalg.lstsq(design(model, S), S["vl"], rcond=None)
    return c


def score(tracks, model, c, labelled=False):
    S = cat(tracks, "M2" if labelled else model)
    e = S["vl"] - design(model, S) @ c
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))),
                r2=float(1 - np.sum(e ** 2) / np.sum((S["vl"] - S["vl"].mean()) ** 2)), n=len(e))


def boot(tracks, model, B=500, seed=0):
    rng = np.random.default_rng(seed)
    cs = [fit([tracks[i] for i in rng.integers(0, len(tracks), len(tracks))], model) for _ in range(B)]
    return np.percentile(np.array(cs), [2.5, 97.5], axis=0)


data = {name: [s for cell in cells for s in samples(cell)] for name, cells in SETS.items()}
names = list(SETS)
lines = []
fits = {}
for name in names:
    T = data[name]
    lines.append(f"\n== {name}: {len(T)} tracks, {sum(len(t['v']) for t in T)} samples, "
                 f"patch samples {int(sum(np.nansum(t['p']) for t in T))}")
    for model in ("M1", "M2", "M3"):
        c = fit(T, model); lo, hi = boot(T, model); sc = score(T, model, c)
        fits[(name, model)] = c
        cs = ", ".join(f"{k} {v:+.4f} [{a:+.4f}, {b:+.4f}]" for k, v, a, b in zip(COEF[model], c, lo, hi))
        lines.append(f"  {model}: {cs}")
        lines.append(f"      in-sample RMSE {sc['rmse']:.4f} m/s, MAE {sc['mae']:.4f}, R2 {sc['r2']:.3f}, n {sc['n']}")
lines.append("\n== hold-out: models fitted on the nominal-speed set, scored on the v_max 0.9 set (no refit)")
lines.append("   (all three scored on the same samples: those clearly on or off a patch)")
for model in ("M1", "M2", "M3"):
    sc = score(data[names[1]], model, fits[(names[0], model)], labelled=True)
    lines.append(f"  {model}: RMSE {sc['rmse']:.4f} m/s, MAE {sc['mae']:.4f}, R2 {sc['r2']:.3f}, n {sc['n']}")
txt = "\n".join(lines)
print(txt)
open(os.path.join(OUT, "stats.txt"), "w").write(txt.lstrip() + "\n")

# Figure: median v_lat / w against speed (|w| > 0.3), with each model's prediction k_eff(v) * v for the fit set.
fig, ax = plt.subplots(1, 1, figsize=(4.2, 3.0))
for name, col in zip(names, ["tab:green", "tab:blue", "tab:red"]):
    S = cat(data[name], "M1")
    m = np.abs(S["w"]) > 0.3
    xc, yc = [], []
    for lo in np.arange(0.1, 1.2, 0.05):
        s = m & (S["v"] >= lo) & (S["v"] < lo + .05)
        if s.sum() > 20:
            xc.append(lo + .025); yc.append(np.median(S["vl"][s] / S["w"][s]))
    ax.plot(xc, yc, "o", color=col, ms=3.5, label=name.split(" (")[0])
vv = np.linspace(0.1, 1.15, 50)
c1, c3 = fits[(names[0], "M1")], fits[(names[0], "M3")]
ax.plot(vv, c1[0] * vv, "-", color="k", lw=1, label="M1 fitted on nominal speed")
ax.plot(vv, (c3[0] + c3[1] * vv + c3[2] * 0.6) * vv, "--", color="k", lw=1, label=r"M3, $|\omega|=0.6$")
ax.set_xlabel(r"forward speed [m s$^{-1}$]"); ax.set_ylabel(r"median $v_\perp/\omega$ [m]")
ax.legend(fontsize=6, frameon=False, loc="lower left")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"sideslip_models.{ext}"), dpi=200, bbox_inches="tight")
