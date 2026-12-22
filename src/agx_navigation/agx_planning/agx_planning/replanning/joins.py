"""Select departure and landing boundaries for a static-map repair."""

from __future__ import annotations

import math
import operator
from typing import TYPE_CHECKING

import numpy as np

from .validity import Footprint, GridCollisionChecker

if TYPE_CHECKING:
    from agx_planning.maps import MapSnapshot
    from agx_planning.pmp_planner.plan_store import PlanRecord

    from .coordinator import Decision


def _matching_reserve(plan, snapshot, current_index, decision):
    key = plan.field_key
    anchor, brake, prefix = decision.anchor_index, decision.brake, decision.validity
    return (
        decision.action == "STOP_REPLAN" and decision.status == "replacement_required"
        and decision.plan_id == plan.plan_id and plan.status == "success" and bool(plan.segments)
        and key.domain == "complete" and key.geometry == snapshot.geometry
        and key.map_session == snapshot.session and key.map_revision <= snapshot.revision
        and key.occupancy_policy_id == snapshot.policy.identity
        and anchor is not None and current_index < anchor < len(plan.times)
        and decision.execute_at == plan.start_epoch + plan.times[anchor]
        and prefix is not None and prefix.valid and prefix.map_revision == snapshot.identity
        and prefix.valid_until == decision.execute_at
        and brake is not None and brake.feasible and brake.trajectory is not None
        and brake.validity is not None and brake.validity.valid
        and brake.validity.map_revision == snapshot.identity
        and np.array_equal(brake.trajectory.states[0], plan.raw_states[anchor])
    )


def propose_joins(plan: PlanRecord, snapshot: MapSnapshot, current_index: int, decision: Decision,
                  *, footprint: Footprint, interval_motion_bounds, min_lead_s=0.5
                  ) -> tuple[tuple[int, int], ...]:
    """Return up to three (departure, landing) pairs of raw boundary indices.

    Supply the decision from assess() for this active plan and snapshot, with
    the same footprint and one motion bound per original command. Both retained
    parts use nominal motion. The coordinator must check the complete solved
    candidate, including uncertainty and timing, before activation.

    An empty tuple leaves the coordinator's decision unchanged. A retained
    suffix must contain at least one command. A new tail needs a different solve.
    """
    current_index = operator.index(current_index)
    times = plan.times
    if not 0 <= current_index < len(times):
        raise ValueError("current index is outside the active plan")
    if not math.isfinite(min_lead_s) or min_lead_s < 0:
        raise ValueError("min_lead_s must be finite and nonnegative")
    motion = np.asarray(interval_motion_bounds, dtype=float)
    if motion.shape != (len(plan.commands),) or not np.isfinite(motion).all() or np.any(motion < 0):
        raise ValueError("motion bounds must cover every interval with finite nonnegative values")
    if not _matching_reserve(plan, snapshot, current_index, decision):
        return ()

    # PlanRecord requires each segment start to coincide with exactly one
    # raw boundary within 1e-9 s. The terminal pose is not a segment start.
    starts = np.array([segment.start_time for segment in plan.segments])
    right = np.searchsorted(times, starts)
    boundaries = np.where(np.abs(times[right] - starts) <= 1e-9, right, right - 1)
    anchor = decision.anchor_index
    departures = boundaries[(boundaries > current_index) & (boundaries <= anchor)
                            & (times[boundaries] >= times[current_index] + min_lead_s)]
    if not len(departures):
        return ()

    checker = GridCollisionChecker(snapshot.obstacles, snapshot.geometry.resolution,
                                   snapshot.geometry.origin[:2], map_revision=snapshot.identity,
                                   footprint=footprint)
    poses = plan.raw_states[:, :3]
    prefix = checker.check_path(poses[current_index:anchor + 1], times[current_index:anchor + 1],
                                interval_motion_bounds=motion[current_index:anchor])
    if not prefix.valid:
        return ()
    # With motion bounds, both endpoints get the same inflated envelope.
    # Reversing poses and bounds finds the last blocked interval in one pass.
    # Negating the reversed times keeps the checker clock increasing.
    reverse = checker.check_path(poses[current_index:][::-1], -times[current_index:][::-1],
                                 interval_motion_bounds=motion[current_index:][::-1])
    if reverse.valid:
        return ()
    first_clear = len(times) - 1 - reverse.first_unsafe_interval
    landings = boundaries[boundaries >= first_clear]
    if not len(landings):
        return ()

    # Allow room to turn on both sides. Try two body lengths, then a tighter
    # and a wider detour. Clamp to the available segments and avoid retries
    # of identical pairs on coarse plans.
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1))]
    pairs = []
    for lengths in (2, 1, 3):
        margin = lengths * 2 * footprint.half_length
        before = np.searchsorted(distance[departures], distance[anchor] - margin, side="right")
        after = np.searchsorted(distance[landings], distance[first_clear] + margin)
        i = int(departures[max(0, before - 1)])
        j = int(landings[min(after, len(landings) - 1)])
        if i < j and (i, j) not in pairs:
            pairs.append((i, j))
    return tuple(pairs)
