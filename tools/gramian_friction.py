#!/usr/bin/env python3
"""Controllability Gramian of the tracking-error dynamics vs friction, side-slip and plan.

Reviewer ask for the paper (Theorem 1, condition (iv)): back "the platform
remains locally controllable" with the finite-window Gramian of the TVLQR
tracking-error linearisation, and show how its smallest eigenvalue depends on
the surface friction mu_s, the side-slip coefficient k and the plan.

A(t), B(t) come from tvlqr.error_dynamics (imported, never copied). Friction
enters as the measured yaw gain of paper Table 6 (actual omega / ideal omega
from wheel speeds): the relative yaw authority g(mu_s) = yaw_gain(mu_s) *
chi_plan scales the WHOLE second column of B -- heading row and side-slip row
alike, since the side slip is driven by the actual yaw rate. lambda_min mixes
m and rad, so per-window rows also carry lambda_min of the normalised Gramian
D^-1 W D^-1 with D = diag(0.1 m, 0.1 m, 0.1 rad), plus the cross-track weight
of the weakest eigenvector (is the bottleneck direction metres or radians?).

Writes a per-window and a per-plan CSV. --selftest checks the batched Gramian
against a naive double loop and the straight-segment analytic expectations.
Pure numpy/scipy, no ROS.

USAGE
  tools/gramian_friction.py --plans-root ../zenodo-minimal/tree
      --set v3f6_test=plans/v3f6/test.txt --set broad40=plans/broad40_v2/broad40.txt
      --out-dir run_data/2026-11-28_nojob_gramian-friction
"""

import argparse
import csv
import math
import os
import sys

import numpy as np
from scipy.linalg import expm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "src", "agx_navigation", "agx_planning"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agx_planning.rl_corrector.config import RLCorrectorConfig  # noqa: E402
from agx_planning.rl_corrector.nominal import load_recorded  # noqa: E402
from agx_planning.runtime_corrector import tvlqr  # noqa: E402
from controllability_gramian import SINGULAR_COND  # noqa: E402  (shared, 1e12)

# Paper Table 6: measured yaw gain vs surface friction mu_s, plus the planner's
# yaw-loss factor chi_plan (Table 1). RLCorrectorConfig().slip_chi carries the
# plan-builder value 1.373, 0.04% below Table 1's 1.3736 -- immaterial for g.
YAW_GAIN = {1.0: 0.74, 0.8: 0.73, 0.6: 0.71, 0.5: 0.64,
            0.45: 0.065, 0.4: 0.055, 0.3: 0.040}
CHI_PLAN = 1.3736
# Side-slip k [s]: classic no-slip model / calibrated tyre / original tyre.
K_VALUES = (0.0, -0.105, -0.33)
# Typical error scales for the normalised Gramian: 0.1 m, 0.1 m, 0.1 rad.
D_NORM = np.diag([0.1, 0.1, 0.1])


def plan_terms(v, w, dt):
    """Per-plan shared quantities: state-transition products Q_j = Phi(t_j, t_0)
    (shape (N+1, 3, 3); A carries no side-slip term, so Q serves every k and g)
    and B stacks per side-slip k, straight from tvlqr.error_dynamics."""
    n = len(v)
    Q = np.empty((n + 1, 3, 3))
    Q[0] = np.eye(3)
    Bk = {k: np.empty((n, 3, 2)) for k in K_VALUES}  # B is (N_X, N_U) = (3, 2)
    for j in range(n):
        A, _ = tvlqr.error_dynamics(v[j], w[j], 0.0)
        Q[j + 1] = expm(A * dt) @ Q[j]
        for k in K_VALUES:
            _, B = tvlqr.error_dynamics(v[j], w[j], k)
            Bk[k][j] = B
    return Q, Bk


def window_gramians(Q, Bstack, dt, n_win, g):
    """W(t0) for every window start, stacked (M, 3, 3).

    W(t0) = sum_{j=t0..t0+n-1} Phi(t0, t_j) B_j B_j^T Phi(t0, t_j)^T dt, with
    B_j = error_dynamics' B whose whole second column is scaled by g. Batched
    through Phi(t0, t_j) = Q_{t0} Q_j^{-1} (Q = Phi(t_j, t_0)), so each window
    is a difference of cumulative sums rather than a fresh inner loop.
    """
    n = len(Bstack)
    Bg = Bstack.copy()
    Bg[:, :, 1] *= g
    M = Bg @ np.transpose(Bg, (0, 2, 1))          # (N, 3, 3), per-step B B^T
    Qi = np.linalg.inv(Q)                        # Phi(t_0, t_j)
    R = Qi[:n] @ M @ np.transpose(Qi[:n], (0, 2, 1))
    C = np.cumsum(R * dt, axis=0)                 # C[j] = sum_{i<=j} R_i dt
    starts = np.arange(n - n_win + 1)
    Cext = np.concatenate([np.zeros((1, 3, 3)), C])   # Cext[j] = C[j-1]
    S = C[starts + n_win - 1] - Cext[starts]     # window sums of R
    W = Q[starts] @ S @ np.transpose(Q[starts], (0, 2, 1))
    return starts, 0.5 * (W + np.transpose(W, (0, 2, 1)))


def window_metrics(W):
    """Per window: (lam_min, lam_max, lam_min_norm, cond, energy_cross,
    vec_cross). energy_cross = [W^-1]_{22}, inf when cond(W) > SINGULAR_COND.
    vec_cross is |e_cross| of the unit eigenvector of lam_min (units check)."""
    Dinv = np.diag(1.0 / np.diag(D_NORM))
    Wn = np.einsum("ij,mjk,kl->mil", Dinv, W, Dinv)   # D^-1 W D^-1
    evals, evecs = np.linalg.eigh(W)                  # ascending
    lmin, lmax = evals[:, 0], evals[:, 2]
    with np.errstate(over="ignore", divide="ignore"):
        cond = np.where(lmin > 0, lmax / lmin, np.inf)
    ok = cond <= SINGULAR_COND
    energy = np.full(len(W), np.inf)
    try:
        if ok.any():
            energy[ok] = np.linalg.inv(W[ok])[:, 1, 1]
    except np.linalg.LinAlgError:
        for i in np.flatnonzero(ok):
            try:
                energy[i] = np.linalg.inv(W[i])[1, 1]
            except np.linalg.LinAlgError:
                pass
    return (lmin, lmax, np.linalg.eigvalsh(Wn)[:, 0], cond, energy,
            np.abs(evecs[:, 1, 0]))


def summarize(lmin, lmin_norm, cond, energy, vec_cross):
    finite = energy[np.isfinite(energy)]
    return {
        "n_windows": len(lmin),
        "lam_min_median": float(np.median(lmin)),
        "lam_min_p10": float(np.percentile(lmin, 10)),
        "lam_min_norm_median": float(np.median(lmin_norm)),
        "lam_min_norm_p10": float(np.percentile(lmin_norm, 10)),
        "vec_cross_median": float(np.median(vec_cross)),
        "singular_frac": float(np.mean(cond > SINGULAR_COND)),
        "energy_cross_median": (float(np.median(finite)) if finite.size
                                else math.inf),
    }


def f6(x):
    if math.isinf(x):
        return "inf"
    if math.isnan(x):
        return "nan"
    return f"{x:.6g}"


def load_twist(path, kin):
    nom = load_recorded(path)
    twist = [tvlqr.wheels_to_twist(float(a), float(b), kin)
             for a, b in nom.wheels]
    v = np.array([t[0] for t in twist])
    w = np.array([t[1] for t in twist])
    return nom, v, w


def selftest():
    dt = 0.1
    v = np.full(40, 0.5)          # straight segment, v_ref > 0
    w = np.zeros(40)
    n_win = 25
    print("selftest: batched vs naive Gramian, straight v=0.5 m/s, k=-0.105, g=0.089")
    Q, Bk = plan_terms(v, w, dt)
    starts, Wb = window_gramians(Q, Bk[-0.105], dt, n_win, 0.089)

    steps = [expm(tvlqr.error_dynamics(vj, wj, -0.105)[0] * dt)
             for vj, wj in zip(v, w)]
    Wn_list = []
    for k0 in range(len(v) - n_win + 1):
        W = np.zeros((3, 3))
        fwd = np.eye(3)
        for j in range(k0, k0 + n_win):
            B = tvlqr.error_dynamics(v[j], w[j], -0.105)[1]
            B = B * np.array([1.0, 0.089])        # yaw column scaled by g
            back = np.linalg.inv(fwd)
            W += back @ (B @ B.T) @ back.T * dt
            fwd = steps[j] @ fwd
        Wn_list.append(W)
    Wn = np.array(Wn_list)
    err = np.max(np.abs(Wb - Wn) / np.maximum(np.abs(Wn), 1e-12))
    print(f"  max rel diff vs naive double loop: {err:.3g} (want < 1e-9)")
    assert err < 1e-9

    def lmin_of(vv, ww, k, g):
        Q, Bk = plan_terms(vv, ww, dt)
        _, W = window_gramians(Q, Bk[k], dt, len(vv), g)
        return window_metrics(W)[0]

    print("selftest: analytic expectations")
    lam = lmin_of(v, w, 0.0, 0.089)
    assert np.all(lam > 0), "straight with g>0 must be controllable"
    print(f"  straight, k=0, g=0.089: lam_min median {np.median(lam):.4g} > 0 (controllable)")
    lam0 = lmin_of(np.zeros(40), np.zeros(40), 0.0, 0.089)
    print(f"  v_ref=0, omega_ref=0: lam_min {np.max(lam0):.3g} (uncontrollable, want ~0)")
    assert np.max(lam0) < 1e-12
    lam_turn = lmin_of(np.zeros(40), np.full(40, 0.5), 0.0, 0.089)
    print(f"  v_ref=0, omega_ref=0.5 rad/s (turning in place): lam_min median "
          f"{np.median(lam_turn):.4g} -- nonzero in the model: the ROTATING")
    print("    reference frame turns an along-track error into cross-track, so")
    print("    standing still is uncontrollable only on a non-turning segment")
    assert np.median(lam_turn) > 0
    # k = 0, straight: the (cross, heading) block of B B^T scales with g^2 and
    # dominates lam_min, so lam_min should track g^2 to two orders.
    r = np.median(lmin_of(v, w, 0.0, 0.089)) / np.median(lmin_of(v, w, 0.0, 1.016))
    want = (0.089 / 1.016) ** 2
    print(f"  g^2 scaling: lam_min(0.089)/lam_min(1.016) = {r:.4g}, want ~ {want:.4g}")
    assert abs(math.log10(r / want)) < 0.05
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plans-root",
                    help="root the plan paths in the list files are relative to")
    ap.add_argument("--set", dest="sets", action="append",
                    metavar="NAME=LISTFILE", help="plan list; repeatable")
    ap.add_argument("--windows", type=float, nargs="+", default=[1.25, 2.5],
                    help="T_loc values in s (default 1.25 2.5)")
    ap.add_argument("--out-dir", help="output directory for the two CSVs")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    if not (args.plans_root and args.sets and args.out_dir):
        ap.error("--plans-root, --set and --out-dir are required without --selftest")

    kin = RLCorrectorConfig()
    os.makedirs(args.out_dir, exist_ok=True)
    win_path = os.path.join(args.out_dir, "gramian_friction_windows.csv")
    plan_path = os.path.join(args.out_dir, "gramian_friction_plans.csv")

    win_cols = ["set", "plan", "T_loc", "n_win", "mu_s", "k_side", "g", "t0",
                "v_ref", "omega_ref", "lam_min", "lam_max", "lam_min_norm",
                "cond", "energy_cross", "vec_cross"]
    plan_cols = ["set", "plan", "steps", "dt", "T_loc", "n_win", "mu_s",
                 "k_side", "g", "frac_slow"] + list(summarize(
                     np.zeros(1), np.zeros(1), np.zeros(1),
                     np.zeros(1), np.zeros(1)).keys())
    with open(win_path, "w", newline="") as fwin, \
            open(plan_path, "w", newline="") as fplan:
        wwin = csv.writer(fwin)
        wplan = csv.writer(fplan)
        wwin.writerow(win_cols)
        wplan.writerow(plan_cols)
        for spec in args.sets:
            name, _, path = spec.partition("=")
            path = os.path.join(args.plans_root, path)
            # A list file, or a single .npz plan (e.g. the paper's showcase
            # plan f6_medium_0077, which is in the dev half, not test.txt).
            if path.endswith(".npz"):
                rels = [os.path.relpath(path, args.plans_root)]
            else:
                with open(path) as fh:
                    rels = [ln.strip() for ln in fh if ln.strip()]
            for rel in rels:
                nom, v, w = load_twist(os.path.join(args.plans_root, rel), kin)
                plan = os.path.basename(rel)[:-4]
                Q, Bk = plan_terms(v, w, nom.dt)
                for T in args.windows:
                    n_win = max(2, int(round(T / nom.dt)))
                    for mu, gain in YAW_GAIN.items():
                        g = gain * CHI_PLAN
                        for k in K_VALUES:
                            starts, W = window_gramians(Q, Bk[k], nom.dt,
                                                        n_win, g)
                            met = window_metrics(W)
                            for i, t0 in enumerate(starts * nom.dt):
                                wwin.writerow([
                                    name, plan, f"{T:g}", n_win, f"{mu:g}",
                                    f"{k:g}", f"{g:.4g}", f"{t0:.4g}",
                                    f6(v[starts[i]]), f6(w[starts[i]]),
                                    f6(met[0][i]), f6(met[1][i]),
                                    f6(met[2][i]), f6(met[3][i]),
                                    f6(met[4][i]), f6(met[5][i])])
                            s = summarize(met[0], met[2], met[3], met[4],
                                          met[5])
                            wplan.writerow(
                                [name, plan, len(v), f"{nom.dt:g}", f"{T:g}",
                                 n_win, f"{mu:g}", f"{k:g}", f"{g:.4g}",
                                 f"{float(np.mean(np.abs(v) < 0.05)):.4g}"]
                                + [f6(s[c]) for c in plan_cols[10:]])
                print(f"{name} {plan}: N={len(v)} frac_slow="
                      f"{float(np.mean(np.abs(v) < 0.05)):.2f} done", flush=True)
    print(f"wrote {win_path} and {plan_path}")


if __name__ == "__main__":
    main()
