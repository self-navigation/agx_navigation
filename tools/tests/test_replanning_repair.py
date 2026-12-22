"""Check search timing, fallback and activation using production plans."""

from dataclasses import replace
from functools import partial

import numpy as np
import pytest
import test_replanning_detour as fixtures
from agx_planning.pmp_planner.plan_store import PlanStore, load_plan, save_plan
from agx_planning.profiles import load_profile
from agx_planning.replanning import execution, repair
from agx_planning.replanning.braking import BrakeConfig
from agx_planning.replanning.coordinator import ReplanningCoordinator
from agx_planning.replanning.detour import DetourAttempt
from agx_planning.replanning.replay import replay_plan
from agx_planning.replanning.reveal import HiddenObject, ObjectRevealer

detour_case = fixtures.detour_case
BRAKE = BrakeConfig(17.6, delay_s=0.05)


def planner():
    profile = load_profile(fixtures.REPO / "config/replanning/baseline_profile.yaml")
    profile["field_path"] = "raw_float64"
    return execution.ProductionPlanner(profile, "test-build")


def setup_case(case):
    source = planner()
    plan, snapshot = case["plan"], case["snapshot"]
    store = PlanStore()
    store.install_initial(plan)
    co = ReplanningCoordinator(store, source.cfg.c_v, source.cfg.c_w, BRAKE)
    motion = replay_plan(plan, co.c_v, co.c_w, mode="nominal", max_step=0.11).motion_bounds
    return co, partial(repair.search_repair, source, co, snapshot, case["goal"],
                       now=plan.start_epoch + 2.5, current_index=25,
                       measured_state=plan.raw_states[25], interval_motion_bounds=motion)


def test_retry_then_commit_at_nonzero_epoch(monkeypatch, detour_case):
    co, search = setup_case(detour_case)
    parent = co.store.active
    calls = []
    solve = repair.solve_detour

    def retry(*args, **kwargs):
        calls.append(args[1:3])
        if len(calls) == 1:
            return DetourAttempt("fail", "first guess failed")
        return solve(*args, **kwargs)

    monkeypatch.setattr(repair, "solve_detour", retry)
    result = search(clock=lambda: 0.0)
    assert result.decision.status == "staged"
    assert result.metrics["attempts"] == 2 and calls[0] != calls[1]
    assert co.store.active is parent
    i, j = calls[1]
    assert result.metrics["retained_commands"] == len(parent.commands) - j
    committed = co.commit(now=parent.start_epoch + parent.times[i],
                          measured_state=parent.raw_states[i], snapshot=detour_case["snapshot"])
    assert committed.status == "committed"
    assert co.store.active.validate_repair_parent(parent)


def test_late_validation_discards_candidate_and_preserves_brake(monkeypatch, detour_case):
    co, search = setup_case(detour_case)
    stage = co.stage_candidate
    elapsed = [0.0]

    def slow_stage(*args, **kwargs):
        staged = stage(*args, **kwargs)
        assert staged.status == "staged"
        elapsed[0] = 10.0
        return staged

    monkeypatch.setattr(co, "stage_candidate", slow_stage)
    result = search(clock=lambda: elapsed[0])
    assert result.decision.action == "STOP_REPLAN"
    assert result.metrics["overrun"] and result.metrics["trials"][0]["status"] == "late"
    assert co.store.pending is None and co.store.active is detour_case["plan"]
    due = co.deadline_decision(now=result.decision.execute_at, snapshot=detour_case["snapshot"])
    assert due.status == "brake_due"


def test_new_plan_after_stop_keeps_parent_id_and_rejects_invalid_restart(detour_case):
    previous = detour_case["plan"]
    fresh = replace(previous, plan_id="fresh", parent_id=previous.plan_id, start_epoch=30.0)
    store = PlanStore()
    for bad in (replace(fresh, parent_id=None), replace(fresh, session_id="stale"),
                replace(fresh, start_epoch=0.0)):
        with pytest.raises(ValueError):
            store.install_after_stop(bad, previous)
    store.install_after_stop(fresh, previous)
    assert store.active is fresh
    with pytest.raises(ValueError):
        store.install_after_stop(fresh, previous)


@pytest.mark.parametrize("options", [{"mode": "command"}, {"mode": "nominal", "latency_override_s": 0}])
def test_moving_runner_rejects_unsupported_clocks(options):
    with pytest.raises(ValueError, match="measured nominal"):
        execution.MovingRepairRunner(None, planner(), brake=BRAKE,
                                     config=execution.ExecutionConfig(**options))


@pytest.mark.parametrize("options", [{"min_lead_s": -1}, {"w_fp": 0}, {"fp_margin": np.nan}])
def test_invalid_policy(options):
    with pytest.raises(ValueError):
        repair.RepairConfig(**options)


def playback(case, monkeypatch, *, second=False, budget=8, overrun=False):
    # Use a deterministic search clock in assertions. The benchmark uses
    # measured time and can independently report a late candidate.
    elapsed = [0.0]
    monkeypatch.setattr(execution, "search_repair",
                        partial(repair.search_repair, clock=lambda: elapsed[0]))
    if overrun:
        def slow_failure(*args, **kwargs):
            elapsed[0] += 20
            return DetourAttempt("fail", "overrun")

        monkeypatch.setattr(repair, "solve_detour", slow_failure)
    snap, parent = case["snapshot"], case["plan"]
    grid = snap.occupancy.copy()
    grid[1:33, 76:84] = 0
    old = replace(snap, occupancy=grid, revision=0)
    objects = [HiddenObject("block", [[76, 1, 84, 33, 100]])]
    schedule = [(2.5, ["block"])]
    if second:
        objects.append(HiddenObject("other", [[112, 1, 116, 5, 100]]))
        schedule.append((3.5, ["other"]))  # Exactly the first proposed departure.
    source = planner()

    class StoredStart:
        cfg, numerical_version, recipe = source.cfg, source.numerical_version, source.recipe

        def __call__(self, snapshot, state, goal, epoch, parent_id):
            if parent_id is not None:
                return execution.PlanAttempt("failed", "stopped replanning requested")
            assert snapshot.identity == old.identity
            return execution.PlanAttempt("success", "stored rollout", replace(parent, start_epoch=epoch))

    runner = execution.MovingRepairRunner(
        ObjectRevealer(old, objects, max_range=0.05), StoredStart(), brake=BRAKE,
        config=execution.ExecutionConfig(mode="nominal", collision_step=0.1, max_replans=budget),
    )
    return runner.run(parent.raw_states[0], case["goal"], scheduled_reveals=schedule)


@pytest.mark.parametrize("second", [False, True])
def test_repair_reaches_goal_and_refreshes_at_simultaneous_reveal(
        monkeypatch, detour_case, tmp_path, second):
    result = playback(detour_case, monkeypatch, second=second)
    assert result.status == "success", result.events
    assert result.metadata["repairs"] == 1 and result.metadata["fallbacks"] == 0
    assert np.all(np.diff(result.times) > 0)
    assert not any(e["kind"] == "compute_wait" for e in result.events)
    parent, candidate = result.plans
    assert candidate.field_key.map_revision == 1 + int(second)
    rejected = [e for e in result.events if e["kind"] == "candidate_rejected"]
    assert [e["reason"] for e in rejected] == (["stale_map"] if second else [])
    activation = next(e for e in result.events if e.get("action") == "REPAIR"
                      and e["kind"] == "plan_activated")
    joined = [e for e in result.events if e["kind"] == "plan_rejoined"]
    assert len(joined) == 1 and joined[0]["time"] == pytest.approx(activation["rejoin_at"])
    for epoch, idx in ((activation["time"], activation["departure_index"]),
                       (activation["rejoin_at"], activation["landing_index"])):
        tick = np.argmin(np.abs(result.times - epoch))
        assert result.times[tick] == pytest.approx(epoch)
        np.testing.assert_allclose(result.states[tick], parent.raw_states[idx], atol=1e-6, rtol=0)
    save_plan(candidate, tmp_path / "detour")
    assert load_plan(tmp_path / "detour").validate_repair_parent(parent)


def test_slow_search_cannot_delay_simulated_braking(monkeypatch, detour_case):
    result = playback(detour_case, monkeypatch, overrun=True)
    search = next(e for e in result.events if e["kind"] == "repair_search")
    due = next(e for e in result.events if e["kind"] == "brake_due")
    assert result.metadata["overruns"] == 1 and due["time"] == search["brake_at"]
    assert result.metadata["fallbacks"] == 1 and len(result.plans) == 1
    assert result.states[-1, 3:].tolist() == [0, 0]
    assert result.status == "failed"  # The stopped planner deliberately fails.


def test_zero_replan_budget_never_activates_a_repair(monkeypatch, detour_case):
    result = playback(detour_case, monkeypatch, budget=0)
    assert result.status == "replan_limit" and len(result.plans) == 1
    assert result.metadata["repairs"] == 0


def test_different_goal_or_map_session_cannot_keep_a_clear_path(detour_case):
    co, search = setup_case(detour_case)
    planner_obj, coord, snapshot, goal = search.args
    occ = snapshot.occupancy.copy()
    occ[1:33, 76:84] = 0
    clear = replace(snapshot, occupancy=occ)
    for value, target in ((replace(clear, session="other"), goal), (clear, goal + [0, 0, 1])):
        result = repair.search_repair(planner_obj, coord, value, target, **search.keywords)
        assert result.decision.status == "request_mismatch"
        assert co.reservation is None and co.store.pending is None


def test_late_assessment_cannot_schedule_braking_in_the_past(detour_case):
    co, search = setup_case(detour_case)
    result = search(clock=iter([0.0, 10.0]).__next__)
    assert result.decision.action == "FAILED" and result.decision.status == "assessment_late"
    assert result.metrics["overrun"]
    assert co.reservation is None


def test_nominal_runner_does_not_drop_uncertainty():
    with pytest.raises(ValueError, match="uncertainty"):
        execution.MovingRepairRunner(None, planner(), brake=replace(BRAKE, heading_uncertainty=0.1))
