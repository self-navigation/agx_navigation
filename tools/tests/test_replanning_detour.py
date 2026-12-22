"""Production detours must honor pins, actuator limits and suffix provenance."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import PPoly

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src/agx_navigation/agx_planning"))

_rclpy_mock = sys.modules.pop("rclpy", None)
try:
    from agx_planning.maps import GridGeometry, MapSnapshot
    from agx_planning.pmp_planner import PMPShootingSolver
    from agx_planning.profiles import load_profile
    from agx_planning.replanning.detour import _peak, solve_detour
    from agx_planning.replanning.execution import ProductionPlanner, checker_for
    from agx_planning.replanning.validity import Footprint
finally:
    if _rclpy_mock is not None:
        sys.modules["rclpy"] = _rclpy_mock


@pytest.fixture(scope="session")
def detour_case():
    # Neither the solver nor the wall distance lookup can assume a zero origin.
    geom = GridGeometry((84, 160), 0.05, (-2.0, -1.0, 0.0))
    occupancy = np.zeros(geom.shape, np.int8)
    occupancy[[0, -1], :] = 100
    occupancy[:, [0, -1]] = 100
    old = MapSnapshot("detour", 0, geom, occupancy)
    profile = load_profile(REPO / "config/replanning/baseline_profile.yaml")
    profile["field_path"] = "raw_float64"
    planner = ProductionPlanner(profile, "test-build")
    goal = np.array([5.5, 0.5, 0.0])
    result = planner(old, [-1.5, 0.5, 0.0, 0.0, 0.0], goal, 8.0)
    assert result.status == "success", result.message
    occupancy[1:33, 76:84] = 100
    return {"plan": result.plan, "i": 35, "j": 105, "snapshot": old.updated(occupancy), "goal": goal,
            "key": replace(result.plan.field_key, map_revision=1), "footprint": Footprint(),
            "cfg": replace(planner.cfg, w_fp=0.2, fp_margin=0.4), "plan_id": "repaired"}


def test_middle_and_retimed_suffix(detour_case):
    attempt = solve_detour(**detour_case)
    assert attempt.status == "success", attempt.message
    parent, child = detour_case["plan"], attempt.plan
    i, j = detour_case["i"], detour_case["j"]
    assert child.validate_repair_parent(parent)
    assert child.start_epoch == parent.start_epoch + parent.times[i]
    assert child.segments[0].field_key == detour_case["key"]
    assert all(s.field_key == parent.field_key for s in child.segments[1:])
    b = np.searchsorted(child.times, child.composition.join_time)
    assert child.times[b] > parent.times[j] - parent.times[i]
    np.testing.assert_allclose(child.raw_states[[0, b]], parent.raw_states[[i, j]], atol=1e-6)
    np.testing.assert_array_equal(child.commands[b:], parent.commands[j:])
    assert attempt.bounds.shape == (len(child.commands),)
    checker = checker_for(detour_case["snapshot"], detour_case["footprint"])
    assert checker.check_path(child.raw_states[:, :3], child.times,
                              interval_motion_bounds=attempt.bounds).valid
    assert attempt.validation_s >= 0 and attempt.solve_s >= 0
    # The pinned body speed already exceeds the soft target on this rollout.
    cfg = detour_case["cfg"]
    v_a = cfg.c_v * abs(parent.raw_states[i, 3:].sum())
    assert attempt.peak_body_speed_m_s + 1e-6 >= v_a > cfg.v_max


def test_invalid_requests_fail_before_solving(detour_case):
    key, cfg = detour_case["key"], detour_case["cfg"]
    for change in ({"i": 36}, {"j": len(detour_case["plan"].commands)},
                   {"key": replace(key, map_revision=0)}, {"key": replace(key, recipe_id="other")},
                   {"goal": [5.5, 0.5, 1]}, {"cfg": replace(cfg, w_fp=0.0)},
                   {"cfg": replace(cfg, control_rate=20)}, {"cfg": replace(cfg, fp_margin=np.nan)}):
        attempt = solve_detour(**(detour_case | change))
        assert attempt.status == "invalid_input"
        assert attempt.plan is None and attempt.bounds is None


def test_no_seed_across_solid_wall(detour_case):
    snapshot = detour_case["snapshot"]
    occ = snapshot.occupancy.copy()
    occ[:, 76:84] = 100
    result = solve_detour(**dict(detour_case, snapshot=replace(snapshot, occupancy=occ)))
    assert result.status == "no_seed"
    assert result.plan is None and result.bounds is None


def test_rejected_solver_iterate_is_never_composed(monkeypatch, detour_case):
    def fail(*args, **kwargs):
        return {"success": False, "status": "fail", "message": "no convergence", "sol_last": object()}

    monkeypatch.setattr(PMPShootingSolver, "solve_rejoin", fail)
    result = solve_detour(**detour_case)
    assert result.status == "fail"
    assert result.plan is None and result.bounds is None


def test_reject_over_limit_command_in_retained_suffix(detour_case):
    parent = detour_case["plan"]
    commands = parent.commands.copy()
    commands[-1, 0] = detour_case["cfg"].wheel_cmd_max + 1
    result = solve_detour(**dict(detour_case, plan=replace(parent, commands=commands)))
    assert result.status == "invalid_plan" and "limit" in result.message
    assert result.plan is None and result.bounds is None


def test_extrema_include_between_tick_peak_but_exclude_uncommitted_horizon():
    # A wheel speed of 21 rad/s halfway through a tick and 20 at either end.
    wheel = PPoly([[-400.0, 0.0], [40.0, 100.0], [20.0, 20.0]], [0, 0.1, 1])
    assert _peak(wheel, 0.1) == pytest.approx(21)
    assert _peak(wheel, 1.0) == pytest.approx(110)
