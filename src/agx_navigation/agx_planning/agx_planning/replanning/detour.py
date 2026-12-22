"""Build one static-map detour between stored segment boundaries.

The candidate starts at departure A. The active parent supplies the prefix up
to A. Only the middle is solved, and the suffix from B retains its commands,
splines and source identities. The coordinator must still check clearance,
the braking reserve and the activation deadline before switching plans.
"""

import math
import operator
import time
from dataclasses import dataclass, replace

import numpy as np
from scipy.interpolate import PPoly

from agx_planning.pmp_planner import PMPShootingSolver
from agx_planning.pmp_planner.plan_store import PlanRecord, SegmentSolution
from agx_planning.pmp_planner.rejoin_service import plan_guess_effort, wall_field
from agx_planning.pmp_planner.rollout import goal_state_reached
from agx_planning.supervisor.walls import SignedWallDistance

from .replay import replay_plan


@dataclass(frozen=True)
class DetourAttempt:
    status: str
    message: str
    plan: PlanRecord | None = None
    bounds: np.ndarray | None = None
    solve_s: float = 0.0
    validation_s: float = 0.0
    peak_body_speed_m_s: float | None = None


def _offset_guess(plan, i, j, wall, cfg, footprint):
    """Try smooth lateral offsets on both sides of the old path.

    This local seed heuristic can miss routes around long obstacles or sharp
    bends. Its sampled centre clearance is only a ranking aid.
    """
    n = min(3 * cfg.N, cfg.bvp_max_nodes - 1)
    seed = plan_guess_effort(plan.raw_states, i, j - i, plan.raw_states[i],
                             1.0 / cfg.control_rate, n)
    path = seed[:2].T
    dx, dy = path[-1] - path[0]
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return None
    normal = np.array([-dy, dx]) / length
    # Offsets in metres. The squared sine keeps the endpoint tangents.
    u = np.linspace(0.0, 1.0, n + 1)
    magnitudes = np.arange(1, 16) * 0.1
    offsets = np.r_[magnitudes, -magnitudes]
    shape = np.sin(np.pi * u[:, None]) ** 2 * normal
    trials = path + offsets[:, None, None] * shape
    cells = np.floor((trials - (wall.origin_x, wall.origin_y)) / wall.resolution).astype(int)
    size = np.array(wall.dist.shape[::-1])
    inside = np.all((cells >= 0) & (cells < size), axis=(1, 2))
    col, row = np.moveaxis(np.clip(cells, 0, size - 1), -1, 0)
    clearance = np.min(wall.dist[row, col], axis=1)
    # Prefer smaller excursions once the body has 20 cm of extra room.
    score = np.minimum(clearance, footprint.radius + 0.20) - 0.04 * np.abs(offsets)
    score[~inside | (clearance <= 0)] = -np.inf
    if not np.any(np.isfinite(score)):
        return None
    xy = trials[np.argmax(score)]
    extra = (np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
             - np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    seed[:2] = xy.T
    dx, dy = np.gradient(xy, axis=0).T
    heading = np.unwrap(np.arctan2(dy, dx))
    # Keep the same heading branch and direction as the old motion.
    heading += np.pi * round((seed[2, 0] - heading[0]) / np.pi)
    seed[2] = heading
    seed[:5, [0, -1]] = plan.raw_states[[i, j]].T
    # Allow extra time for the longer path and land on a control tick.
    ticks = j - i + math.ceil(max(0.0, extra) * cfg.control_rate / cfg.v_max)
    return seed, ticks


def _peak(poly, duration):
    """Absolute maximum on the committed interval of a continuous spline."""
    roots = poly.derivative().roots(extrapolate=False)
    points = np.r_[poly.x[poly.x < duration], duration, roots[(roots >= 0) & (roots <= duration)]]
    value = float(np.max(np.abs(poly(points))))
    if not math.isfinite(value):
        raise ValueError("nonfinite spline extremum")
    return value


def _check_limits(candidate, cfg):
    """Check hard actuator bounds, including the retimed old suffix.

    v_max and omega_max are soft planner targets. A pinned endpoint can
    already exceed either target. Report the peak detour speed separately.
    """
    if (np.max(np.abs(candidate.commands)) > cfg.wheel_cmd_max
            or np.max(np.abs(candidate.accels)) > cfg.a_wheel_max):
        raise ValueError("stored command or acceleration exceeds its limit")
    for index, segment in enumerate(candidate.segments):
        end = (candidate.segments[index + 1].start_time
               if index + 1 < len(candidate.segments) else candidate.times[-1])
        duration = min(segment.duration, end - segment.start_time)
        for channel in (3, 4):
            wheel = PPoly(segment.coefficients[:, :, channel], segment.knots)
            if _peak(wheel, duration) > cfg.w_wheel_max:
                raise ValueError("wheel speed exceeds its limit")
            if _peak(wheel.derivative(), duration) > cfg.a_wheel_max:
                raise ValueError("wheel acceleration exceeds its limit")
    middle = candidate.segments[0]
    speed = PPoly(cfg.c_v * middle.coefficients[:, :, 3:5].sum(axis=2), middle.knots)
    return _peak(speed, middle.duration)


def _compose(plan, i, j, key, plan_id, solver, solution, ticks):
    """Sample the accepted solve using the production wheel command law."""
    cfg = solver.cfg
    segment = SegmentSolution.from_ppoly(solution, key)
    times = np.arange(ticks + 1) / cfg.control_rate
    y = segment.evaluate(times)
    commands = np.column_stack(solver._predistort(*y[[3, 4, 8, 9], :-1]))
    accels = cfg.a_wheel_max * np.tanh(-y[8:10, :-1] / (cfg.gamma_wheel * cfg.a_wheel_max))
    middle = PlanRecord(
        plan.session_id, plan_id + "-middle", plan.plan_id, key,
        float(plan.start_epoch + plan.times[i]), times, y[:5].T, commands,
        accels.T, y[5:10, :-1].T, (segment,),
        metadata={"cost": "effort", "w_fp": cfg.w_fp, "fp_margin": cfg.fp_margin},
    )
    return PlanRecord.compose_repair(plan, middle, departure_index=i, landing_index=j,
                                     plan_id=plan_id)


def solve_detour(plan, i, j, snapshot, goal, key, cfg, *, footprint, plan_id) -> DetourAttempt:
    """Attempt a full-state repair for one pair on a nominal stored rollout.

    The caller supplies the repair configuration, including a positive wall
    barrier, and the validation key for the updated map. solve_s includes
    wall preparation and seed construction. validation_s covers composition,
    actuator checks and one motion bound per command interval.
    """
    started = time.perf_counter()
    try:
        i, j = operator.index(i), operator.index(j)
        if (plan.status != "success" or not 0 <= i < j < len(plan.commands)
                or not all(any(abs(plan.times[k] - s.start_time) <= 1e-9
                               for s in plan.segments) for k in (i, j))):
            raise ValueError("repair needs two ordered segment starts and a nonempty suffix")
        if not all(math.isfinite(v) and v > 0 for v in (
            cfg.control_rate, cfg.v_max, cfg.w_fp, cfg.fp_sample_spacing, cfg.gamma_wheel,
            cfg.a_wheel_max, cfg.w_wheel_max, cfg.wheel_cmd_max, cfg.N, cfg.bvp_max_nodes - 1,
            cfg.wheel_radius, cfg.track, cfg.slip_chi, cfg.fp_half_length, cfg.fp_half_width,
        )):
            raise ValueError("invalid control, solver or footprint barrier settings")
        if not all(math.isfinite(v) and v >= 0 for v in (cfg.fp_margin, cfg.fp_smooth_sigma)):
            raise ValueError("footprint margin and smoothing must be finite and nonnegative")
        if not np.allclose(np.diff(plan.times), 1.0 / cfg.control_rate, rtol=0, atol=1e-9):
            raise ValueError("parent time grid differs from the planner control rate")
        goal = np.asarray(goal, float)
        geom = snapshot.geometry
        if (goal.shape != (3,) or not np.isfinite(goal).all()
                or not goal_state_reached(plan.raw_states[-1], goal, cfg)
                or key != replace(plan.field_key, map_revision=snapshot.revision)
                or key.domain != "complete" or key.map_session != snapshot.session
                or key.map_revision < plan.field_key.map_revision
                or key.geometry != geom or key.occupancy_policy_id != snapshot.policy.identity
                or key.goal_cell != geom.world_to_cell(*goal[:2])):
            raise ValueError("map, goal or field identity differs from the repair request")
        wall = SignedWallDistance.from_wall_mask(snapshot.obstacles, geom.resolution,
                                                *geom.origin[:2])
        guess = _offset_guess(plan, i, j, wall, cfg, footprint)
        if guess is None:
            return DetourAttempt("no_seed", "no clear offset seed",
                                 solve_s=time.perf_counter() - started)
        seed, ticks = guess
        solver = PMPShootingSolver(cfg, wall_field(wall, cfg.fp_smooth_sigma))
        result = solver.solve_rejoin(plan.raw_states[i], plan.raw_states[j],
                                     ticks / cfg.control_rate, goal, cost="effort", y_guess=seed)
    except (TypeError, ValueError, FloatingPointError, OverflowError) as error:
        return DetourAttempt("invalid_input", str(error), solve_s=time.perf_counter() - started)
    checked = time.perf_counter()
    solve_s = checked - started
    if not result["success"]:
        return DetourAttempt(result["status"], result["message"], solve_s=solve_s)
    try:
        candidate = _compose(plan, i, j, key, plan_id, solver, result["sol"], ticks)
        peak = _check_limits(candidate, cfg)
        replay = replay_plan(candidate, cfg.c_v, cfg.c_w, mode="nominal", footprint=footprint,
                             max_step=float(np.max(np.diff(candidate.times))))
    except (TypeError, ValueError, FloatingPointError, OverflowError) as error:
        return DetourAttempt("invalid_plan", str(error), solve_s=solve_s,
                             validation_s=time.perf_counter() - checked)
    return DetourAttempt("success", result["message"], candidate, replay.motion_bounds,
                         solve_s, time.perf_counter() - checked, peak)
