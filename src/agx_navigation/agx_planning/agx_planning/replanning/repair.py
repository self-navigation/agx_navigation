"""Automatic static-map repair for the nominal, ROS-free planner.

A search stages at most one complete replacement. The caller owns the
execution clock and must still observe the map, commit at A or brake at the
reserve. This synchronous function is not a live deadline scheduler.
"""

import math
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from agx_planning.pmp_planner.rollout import goal_state_reached
from agx_planning.vector_field.contracts import FieldKey

from .coordinator import Decision
from .detour import solve_detour
from .joins import propose_joins


@dataclass(frozen=True)
class RepairConfig:
    min_lead_s: float = 1.0
    w_fp: float = 0.2
    fp_margin: float = 0.4

    def __post_init__(self):
        if not all(math.isfinite(v) and v >= 0 for v in
                   (self.min_lead_s, self.w_fp, self.fp_margin)) or self.w_fp == 0:
            raise ValueError("repair needs finite nonnegative margins and a positive footprint weight")


@dataclass(frozen=True)
class RepairSearch:
    decision: Decision
    metrics: dict


def search_repair(planner, coordinator, snapshot, goal, *, now, current_index,
                  measured_state, interval_motion_bounds, config=RepairConfig(),
                  clock=perf_counter):
    """Assess, select, solve and stage against one immutable observation.

    now is the nominal observation epoch. Measure all work through staging.
    Expired results cannot activate, even if validation consumed the last
    available time. Record overruns so a replay can model the independent
    brake deadline without claiming a real-time worker was running.
    """
    start = clock()
    reserve = coordinator.assess(
        snapshot, now=now, current_index=current_index, measured_state=measured_state,
        interval_motion_bounds=interval_motion_bounds,
    )
    active = coordinator.store.active
    if reserve.action != "FAILED":
        goal = np.asarray(goal, float)
        cell = (snapshot.geometry.world_to_cell(*goal[:2])
                if goal.shape == (3,) and np.isfinite(goal).all() else None)
        key = (FieldKey.for_map(snapshot, cell, planner.recipe, planner.numerical_version)
               if cell is not None else None)
        if (snapshot.revision < active.field_key.map_revision
                or key != replace(active.field_key, map_revision=snapshot.revision)
                or not goal_state_reached(active.raw_states[-1], goal, planner.cfg)):
            coordinator.invalidate()
            reserve = Decision("FAILED", "request_mismatch", "map, recipe or goal differs from active request")
    assessed = clock()
    trials = []
    metrics = {
        "assess_s": assessed - start, "select_s": 0.0, "solve_s": 0.0, "validation_s": 0.0,
        "brake_at": reserve.execute_at, "departure_index": None, "landing_index": None,
        "parent_id": reserve.plan_id, "current_index": current_index, "trials": trials,
    }

    def finish(decision, elapsed):
        metrics.update(decision=decision.action, status=decision.status, attempts=len(trials),
                       elapsed_s=elapsed, execute_at=decision.execute_at,
                       overrun=bool(reserve.action == "STOP_REPLAN"
                                    and now + elapsed > reserve.execute_at))
        return RepairSearch(decision, metrics)

    if reserve.action != "STOP_REPLAN":
        return finish(reserve, assessed - start)
    if now + (assessed - start) > reserve.execute_at:
        coordinator.invalidate()
        failed = Decision("FAILED", "assessment_late", "braking deadline passed during assessment")
        return finish(failed, assessed - start)
    pairs = propose_joins(active, snapshot, current_index, reserve,
                          footprint=coordinator.footprint, interval_motion_bounds=interval_motion_bounds,
                          min_lead_s=config.min_lead_s)
    metrics["select_s"] = clock() - assessed
    metrics["pair_count"] = len(pairs)
    if not pairs:
        return finish(replace(reserve, status="no_join"), clock() - start)

    cfg = replace(planner.cfg, w_fp=config.w_fp, fp_margin=config.fp_margin)
    for i, j in pairs:
        departure = float(active.start_epoch + active.times[i])
        if now + (clock() - start) >= departure:
            continue
        attempt = solve_detour(active, i, j, snapshot, goal, key, cfg,
                               footprint=coordinator.footprint,
                               plan_id=f"repair-{snapshot.revision}-{i}-{j}")
        metrics["solve_s"] += attempt.solve_s
        metrics["validation_s"] += attempt.validation_s
        trial = {
            "departure_index": i, "landing_index": j, "status": attempt.status,
            "message": attempt.message, "solve_s": attempt.solve_s,
            "peak_body_speed_m_s": attempt.peak_body_speed_m_s,
        }
        trials.append(trial)
        if attempt.plan is None or attempt.status != "success":
            continue
        stage_start = clock()
        if now + (stage_start - start) > departure:
            trial.update(status="late", message="missed departure during solve or replay")
            continue
        staged = coordinator.stage_candidate(
            attempt.plan, action="REPAIR", anchor_index=i, now=now + (stage_start - start),
            interval_motion_bounds=attempt.bounds, limits_ok=True,
        )
        checked = clock()
        metrics["validation_s"] += checked - stage_start
        trial.update(status=staged.status, message=staged.message)
        if staged.status != "staged":
            continue
        if now + (checked - start) > departure:
            coordinator.store.discard_pending()
            trial.update(status="late", message="missed departure during coordinator checks")
            continue
        metrics.update(departure_index=i, landing_index=j,
                       rejoin_at=departure + attempt.plan.composition.join_time,
                       parent_landing_at=float(active.start_epoch + active.times[j]),
                       departure_x_m=float(active.raw_states[i, 0]), departure_y_m=float(active.raw_states[i, 1]),
                       landing_x_m=float(active.raw_states[j, 0]), landing_y_m=float(active.raw_states[j, 1]),
                       retained_commands=len(active.commands) - j)
        return finish(staged, checked - start)
    return finish(replace(reserve, status="no_accepted_detour"), clock() - start)
