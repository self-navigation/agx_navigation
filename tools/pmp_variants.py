#!/usr/bin/env python3
"""PMP costate variants vs a direct method, scored on one full-horizon objective.

pmp3 = stack planner (frozen field + alignment gate), pmp2 = no gate (costate_mode
"frozen"), pmp1 = exact position costates ("exact"), direct = CasADi + IPOPT on J_ref,
warm-started from pmp3 (direct_clear: plus EDT(p) >= 0.30 m, since L has no wall term). J_ref = sum_k L(x_k, a_k) dt + Phi(x_N) over the pmp3 plan's
horizon: the planner's running cost with a goal terminal cost, on a cubic B-spline of
the same FM2 arrival time, RK4 at dt = 0.1 s. Every variant is scored by the same code.

  .venv/bin/python tools/pmp_variants.py --plans P.npz ... --out DIR --jobs 4
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(R, "tools"), os.path.join(R, "src/agx_navigation/agx_planning"),
                os.path.join(R, "src/rudn-ordjo-building")]
DT = 0.1
CLEAR = 0.30   # [m] wall distance of the robot centre required of direct_clear
MODES = {"pmp3": "gated", "pmp2": "frozen", "pmp1": "exact"}


def setup(plan_path, margin=12.0):
    """Field, config, start and goal exactly as build_plan_set's solve stage."""
    import build_plan_set as bps
    from bench_pmp_rollout import STACK_PLANNER_PARAMS
    from agx_planning.pmp_planner import PlannerConfig
    from agx_planning.vector_field import VectorFieldConfig, compute_field
    from agx_planning.vector_field.field import field_result_to_grid
    z = np.load(plan_path)
    start, goal = z["poses"][0].copy(), np.array(z["goal_pose"], float)
    arr, meta = bps.load_map(int(z["floor"]))
    r, (ox, oy) = meta["resolution"], meta["origin"][:2]
    xs, ys = (start[0], goal[0]), (start[1], goal[1])
    c0 = max(0, int((min(xs) - margin - ox) / r)); c1 = min(arr.shape[1], int((max(xs) + margin - ox) / r))
    r0 = max(0, int((min(ys) - margin - oy) / r)); r1 = min(arr.shape[0], int((max(ys) + margin - oy) / r))
    sub, cox, coy = np.ascontiguousarray(arr[r0:r1, c0:c1]), ox + c0 * r, oy + r0 * r
    g = lambda p: (int((p[0] - cox) / r), int((p[1] - coy) / r))  # noqa: E731
    gc, sc = g(goal), g(start)
    res = compute_field(sub, gc[0], gc[1], r, cox, coy, VectorFieldConfig(**bps.FIELD),
                        sc[0], sc[1], 65, allow_unknown=True)
    cfg = PlannerConfig(mode="offline")
    for k, v in STACK_PLANNER_PARAMS.items():
        setattr(cfg, k, v)
    grid = field_result_to_grid(res[0], field_eps=cfg.field_eps, wall_sigma=cfg.fp_smooth_sigma)
    return dict(cfg=cfg, grid=grid, x0=np.array([*start, 0.0, 0.0]), goal=goal,
                edt=bps.free_edt(int(z["floor"])), meta=meta)


def solve_pmp(S, mode):
    from agx_planning.pmp_planner import PMPShootingSolver
    from agx_planning.pmp_planner import rollout as ro
    cfg = S["cfg"]; cfg.costate_mode = mode
    solver = PMPShootingSolver(cfg, S["grid"]); solver.reset_warm_start()
    cmds, status, t0 = [], "?", time.time()
    gen = ro.rollout_generator(solver, cfg, S["x0"].copy(), S["goal"])
    try:
        while True:
            cmds.append(next(gen).wheel_cmds)
    except StopIteration as stop:
        status = str(getattr(stop.value, "status", "?"))
    except Exception as e:  # noqa: BLE001 -- a crashed solve is a failed solve
        status = "exception:" + repr(e)[:120]
    cfg.costate_mode = "gated"
    w = np.concatenate(cmds) if cmds else np.zeros((0, 2))
    return w, status, time.time() - t0


def build_model(S, pts):
    """CasADi model: RK4 step, running cost L, terminal cost Phi, all on a B-spline T."""
    import casadi as ca
    cfg, gd, goal = S["cfg"], S["grid"], S["goal"]
    lo, hi = pts.min(0) - 2.0, pts.max(0) + 2.0          # crop the spline to the plans
    res = gd._res
    i0 = max(0, int((lo[0] - gd._origin_x) / res)); i1 = min(gd._tt.shape[1], int((hi[0] - gd._origin_x) / res) + 1)
    j0 = max(0, int((lo[1] - gd._origin_y) / res)); j1 = min(gd._tt.shape[0], int((hi[1] - gd._origin_y) / res) + 1)
    tt = gd._tt[j0:j1, i0:i1]
    xg = gd._origin_x + res * np.arange(i0, i1); yg = gd._origin_y + res * np.arange(j0, j1)
    Tsp = ca.interpolant("T", "bspline", [xg, yg], tt.T.ravel(order="F"))
    mr, (mox, moy) = S["meta"]["resolution"], S["meta"]["origin"][:2]     # wall distance, map grid
    a0 = max(0, int((lo[0] - mox) / mr)); a1 = min(S["edt"].shape[1], int((hi[0] - mox) / mr) + 1)
    b0 = max(0, int((lo[1] - moy) / mr)); b1 = min(S["edt"].shape[0], int((hi[1] - moy) / mr) + 1)
    Dsp = ca.interpolant("D", "bspline", [mox + mr * np.arange(a0, a1), moy + mr * np.arange(b0, b1)],
                         S["edt"][b0:b1, a0:a1].T.ravel(order="F"))
    p = ca.MX.sym("p", 2)
    Tf = ca.Function("Tf", [p], [Tsp(p), ca.gradient(Tsp(p), p)])
    x = ca.MX.sym("x", 5); a = ca.MX.sym("a", 2)
    cv, cw = cfg.c_v, cfg.c_w
    v = cv * (x[3] + x[4]); om = cw * (x[4] - x[3])
    f = ca.Function("f", [x, a], [ca.vertcat(v * ca.cos(x[2]), v * ca.sin(x[2]), om, a[0], a[1])])
    k1 = f(x, a); k2 = f(x + DT / 2 * k1, a); k3 = f(x + DT / 2 * k2, a); k4 = f(x + DT * k3, a)
    step = ca.Function("step", [x, a], [x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)])
    T, gT = Tf(x[0:2])
    Fx, Fy = -gT[0] / ca.sqrt(gT[0] ** 2 + gT[1] ** 2 + cfg.field_eps ** 2), -gT[1] / ca.sqrt(gT[0] ** 2 + gT[1] ** 2 + cfg.field_eps ** 2)
    Fh = Fx * ca.cos(x[2]) + Fy * ca.sin(x[2])
    d = ca.sqrt((x[0] - goal[0]) ** 2 + (x[1] - goal[1]) ** 2 + 1e-12)
    gt = max(cfg.goal_tolerance_xy, 1e-3)
    s = ca.fmin(ca.fmax((d - gt) / (3 * gt), 0), 1); wF = s * s * (3 - 2 * s)
    Th = cfg.T_horizon
    Lpos = ca.if_else(T <= Th, cfg.beta * T ** 2 / (2 * Th), cfg.beta * (T - Th / 2))
    gate = ca.fmin(ca.fmax(0.5 * (1 + Fh), 0), 1) ** cfg.align_gate_power
    vref = cfg.v_max * ca.tanh(d / cfg.L_brake) * gate
    sa = a / cfg.a_wheel_max
    Leff = cfg.gamma_wheel * cfg.a_wheel_max ** 2 * ca.sum1(sa * ca.atanh(sa) + 0.5 * ca.log(1 - sa ** 2))
    hinge = lambda z, m: ca.fmax(0, ca.fabs(z) - m) ** 2  # noqa: E731
    L = (cfg.alpha_t + Lpos + wF * cfg.w_h * (1 - Fh) + (1 - wF) * cfg.w_h / 2 * (x[2] - goal[2]) ** 2
         + cfg.w_v / 2 * (v - vref) ** 2 + cfg.w_brake / 2 * (1 - Fh) ** 2 * v ** 2
         + cfg.w_omega_run / 2 * om ** 2 + Leff
         + cfg.w_v_barrier / 2 * hinge(v, cfg.v_max) + cfg.w_omega_barrier / 2 * hinge(om, cfg.omega_max)
         + cfg.w_wheel_barrier / 2 * (hinge(x[3], cfg.w_wheel_max) + hinge(x[4], cfg.w_wheel_max)))
    Phi = (cfg.w_pp / 2 * ((x[0] - goal[0]) ** 2 + (x[1] - goal[1]) ** 2) + cfg.w_th / 2 * (x[2] - goal[2]) ** 2
           + cfg.w_v_terminal / 2 * v ** 2 + cfg.w_omega_terminal / 2 * om ** 2 + cfg.w_T_terminal / 2 * T ** 2)
    return dict(step=step, L=ca.Function("L", [x, a], [L]), Phi=ca.Function("Phi", [x], [Phi]),
                D=ca.Function("D", [p], [Dsp(p)]))


def accel_from_cmds(M, S, w, N):
    """Wheel-speed samples -> accelerations on N steps that track them within the bound
    (a clipped step is caught up on the next ones, as a velocity loop would); rest after the end."""
    w = np.vstack([w, np.repeat(w[-1:] * 0.0, max(0, N - len(w)), 0)])[:N]
    amax = 0.99 * S["cfg"].a_wheel_max
    x, A = S["x0"].copy(), np.zeros((N, 2))
    for k in range(N):
        A[k] = np.clip((w[k] - x[3:5]) / DT, -amax, amax)
        x = np.array(M["step"](x, A[k])).ravel()
    return A


def score(M, S, A):
    X = [S["x0"]]
    J = 0.0
    for k in range(len(A)):
        J += float(M["L"](X[-1], A[k])) * DT
        X.append(np.array(M["step"](X[-1], A[k])).ravel())
    X = np.array(X)
    J += float(M["Phi"](X[-1]))
    return J, X


def metrics(S, X, A, cfg):
    edt, meta = S["edt"], S["meta"]
    r, (ox, oy) = meta["resolution"], meta["origin"][:2]
    ci = np.clip(((X[:, 0] - ox) / r).astype(int), 0, edt.shape[1] - 1)
    ri = np.clip(((X[:, 1] - oy) / r).astype(int), 0, edt.shape[0] - 1)
    v = cfg.c_v * (X[:, 3] + X[:, 4]); om = cfg.c_w * (X[:, 4] - X[:, 3])
    dg = np.hypot(X[:, 0] - S["goal"][0], X[:, 1] - S["goal"][1])
    arr = np.flatnonzero(dg < 4 * cfg.goal_tolerance_xy)
    return dict(final_err=float(dg[-1]), arrive_t=float(arr[0] * DT) if arr.size else math.nan,
                min_clear=float(edt[ri, ci].min()),
                v_over=float(np.mean(np.abs(v) > cfg.v_max)), om_over=float(np.mean(np.abs(om) > cfg.omega_max)),
                w_over=float(np.mean(np.abs(X[:, 3:5]) > cfg.w_wheel_max)),
                a_max_used=float(np.abs(A).max() / cfg.a_wheel_max))


def direct(M, S, A0, max_iter, clear=None):
    import casadi as ca
    cfg, N = S["cfg"], len(A0)
    opti = ca.Opti()
    X = opti.variable(5, N + 1); A = opti.variable(2, N)
    opti.subject_to(X[:, 0] == S["x0"])
    Lm = M["L"].map(N); Sm = M["step"].map(N)
    opti.subject_to(X[:, 1:] == Sm(X[:, :-1], A))
    opti.subject_to(opti.bounded(-0.99 * cfg.a_wheel_max, ca.vec(A), 0.99 * cfg.a_wheel_max))
    if clear is not None:
        opti.subject_to(M["D"].map(N)(X[0:2, 1:]) >= clear)
    opti.minimize(ca.sum2(Lm(X[:, :-1], A)) * DT + M["Phi"](X[:, -1]))
    _, X0 = score(M, S, A0)
    opti.set_initial(A, A0.T); opti.set_initial(X, X0.T)
    opti.solver("ipopt", {"print_time": False}, {"max_iter": max_iter, "print_level": 0, "sb": "yes",
                                                  "tol": 1e-6})
    t0 = time.time()
    try:
        sol = opti.solve(); st = "success"; Aopt = np.array(sol.value(A)).T
    except RuntimeError as e:
        st = "fail:" + opti.stats().get("return_status", str(e)[:60])
        Aopt = np.array(opti.debug.value(A)).T
    return Aopt, st, time.time() - t0, int(opti.stats().get("iter_count", -1))


def run_plan(job):
    path, out_dir, max_iter = job
    name = os.path.basename(path)[:-4]
    out = os.path.join(out_dir, "rows", name + ".json")
    if os.path.exists(out):
        return json.load(open(out))
    S = setup(path); cfg = S["cfg"]
    sols = {k: solve_pmp(S, m) for k, m in MODES.items()}
    if sols["pmp3"][1] != "success":
        rows = [dict(plan=name, variant=k, status=st, solve_s=t) for k, (_, st, t) in sols.items()]
    else:
        N = len(sols["pmp3"][0])
        pts = np.vstack([np.load(path)["poses"][:, :2]])
        M = build_model(S, pts)
        rows, As = [], {}
        for k, (w, st, t) in sols.items():
            r = dict(plan=name, variant=k, status=st, solve_s=round(t, 1), n_samples=len(w), horizon_s=N * DT)
            if st == "success":
                A = accel_from_cmds(M, S, w, N); J, X = score(M, S, A); As[k] = A
                r.update(J_ref=J, **metrics(S, X, A, cfg))
                if len(w) > N:
                    r["truncated_s"] = round((len(w) - N) * DT, 1)
            rows.append(r)
        for var, clear in (("direct", None), ("direct_clear", CLEAR)):
            Ad, st, t, it = direct(M, S, As["pmp3"], max_iter, clear)
            J, X = score(M, S, Ad); As[var] = Ad
            rows.append(dict(plan=name, variant=var, status=st, solve_s=round(t, 1), ipopt_iter=it,
                             horizon_s=N * DT, J_ref=J, **metrics(S, X, Ad, cfg)))
        np.savez(os.path.join(out_dir, "traj", name + ".npz"), **{f"A_{k}": v for k, v in As.items()})
    json.dump(rows, open(out, "w"))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plans", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--max-iter", type=int, default=300)
    a = ap.parse_args()
    for d in ("rows", "traj"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    jobs = [(p, a.out, a.max_iter) for p in a.plans]
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        for rows in pool.imap_unordered(run_plan, jobs):
            for r in rows:
                print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
