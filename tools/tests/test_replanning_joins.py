"""Automatic repair boundaries must preserve two clear parts of the old plan."""

from dataclasses import replace

import numpy as np
import pytest
from test_replanning_coordinator import assess, motion_bounds, setup, snapshot

# The coordinator fixture adds the local ROS-free planner to the import path.
# isort: split
from agx_planning.replanning.joins import propose_joins
from agx_planning.replanning.validity import GridCollisionChecker


def scenario(*columns, current=0, **options):
    coordinator, _, active = setup()
    changed = snapshot(revision=1)
    occupancy = changed.occupancy.copy()
    occupancy[:, list(columns)] = 100
    changed = replace(changed, occupancy=occupancy)
    decision = assess(coordinator, active, changed, current_index=current,
                      measured_state=active.raw_states[current],
                      now=active.start_epoch + active.times[current], **options)
    return {"plan": active, "snapshot": changed, "current_index": current, "decision": decision,
            "footprint": coordinator.footprint, "interval_motion_bounds": motion_bounds(active)}


@pytest.mark.parametrize("walls, expected", [
    ((22,), (5, 10)),
    ((35,), (10, 15)),
    ((22, 35), (5, 15)),
])
def test_obstacles_determine_both_joins_and_every_retained_interval_is_clear(walls, expected):
    args = scenario(*walls)
    active, changed = args["plan"], args["snapshot"]
    checker = GridCollisionChecker(changed.obstacles, changed.geometry.resolution,
                                   map_revision=changed.identity, footprint=args["footprint"])
    pairs = propose_joins(**args)
    assert pairs[0] == expected
    assert len(set(pairs)) == len(pairs) <= 3
    for i, j in pairs:
        assert 0 < i < j < len(active.commands)
        assert i % 5 == j % 5 == 0  # One committed segment spans five raw commands.
        assert active.start_epoch + active.times[i] <= args["decision"].execute_at
        for first, last in ((0, i), (j, len(active.commands))):
            assert checker.check_path(
                active.raw_states[first:last + 1, :3], active.times[first:last + 1],
                interval_motion_bounds=args["interval_motion_bounds"][first:last],
            ).valid


def test_only_future_boundaries_with_enough_lead_remain_after_a_nonzero_start():
    # The obstacle behind the robot has no effect on the unexecuted path.
    args = scenario(12, 35, current=3)
    assert propose_joins(**args) == ((10, 15),)
    assert propose_joins(**args, min_lead_s=1.5) == ()
    assert propose_joins(**scenario(30, current=5), min_lead_s=0) == ()


@pytest.mark.parametrize("columns", [(), (10,), (20,), (45,), (50,)])
def test_no_repair_for_keep_failed_no_departure_empty_tail_or_blocked_goal(columns):
    assert propose_joins(**scenario(*columns)) == ()


def test_clear_path_with_quality_trigger_has_no_obstruction_to_bypass():
    assert propose_joins(**scenario(quality_trigger=True)) == ()


def test_assessment_must_match_snapshot_contents_parent_epoch_and_brake():
    args = scenario(30)
    assert propose_joins(**args) == ((5, 15),)
    other = scenario(31)
    assert propose_joins(**dict(args, snapshot=other["snapshot"])) == ()
    active, decision = args["plan"], args["decision"]
    for changed in (replace(active, start_epoch=0), replace(active, plan_id="new"),
                    replace(active, segments=())):
        assert propose_joins(**dict(args, plan=changed)) == ()
    for changed in (replace(decision, anchor_index=10), replace(decision, brake=None)):
        assert propose_joins(**dict(args, decision=changed)) == ()


@pytest.mark.parametrize("interval", [5, 17])
def test_motion_envelopes_can_exclude_an_otherwise_clear_prefix_or_suffix(interval):
    args = scenario(30)
    args["interval_motion_bounds"][interval] = 4.0
    assert propose_joins(**args) == ()


@pytest.mark.parametrize("change", [
    {"min_lead_s": -1}, {"min_lead_s": np.nan}, {"current_index": -1},
    {"interval_motion_bounds": np.zeros(19)}, {"interval_motion_bounds": np.full(20, np.inf)},
])
def test_invalid_request(change):
    with pytest.raises(ValueError):
        propose_joins(**dict(scenario(30), **change))
