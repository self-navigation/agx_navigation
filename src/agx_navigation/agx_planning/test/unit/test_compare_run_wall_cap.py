"""Unit tests for compare_run's --wall-cap (#55): every wall-bounded wait of
the driver ends by the run's absolute deadline with ``wall_capped`` set, the
wait-order precedence holds, and the default resolves to
max(--cell-wall-cap, 6 x plan duration). Pure Python: the driver is built with
``__new__`` (no ROS) and the module's ``time`` is replaced by a fake clock
whose ``spin_once`` advances it, so waits run at arbitrary speed."""

import importlib.util
import time
from pathlib import Path

import pytest

_TOOL = (Path(__file__).resolve().parents[5] / "tools" / "compare_run.py")
if not _TOOL.exists():  # pragma: no cover - unusual checkout
    pytest.skip("tools/compare_run.py not found", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("compare_run_under_test", _TOOL)
compare_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare_run)


class FakeClock:
    """``time.monotonic`` driven by explicit ticks; anything else (strftime,
    gmtime for the clock-stall record) is delegated to the real module."""

    def __init__(self, start: float = 0.0):
        self.now = start

    def monotonic(self) -> float:
        return self.now

    def advance(self, dt: float) -> None:
        self.now += dt

    def __getattr__(self, name):
        return getattr(time, name)


class FakeRclpy:
    """Each spin_once costs its timeout_sec of fake wall time."""

    def __init__(self, clock: FakeClock):
        self.clock = clock

    def spin_once(self, node, timeout_sec: float = 0.0) -> None:
        self.clock.advance(timeout_sec or 0.0)


class FakePub:
    def publish(self, msg) -> None:
        pass


class FakeNode:
    def count_publishers(self, topic: str) -> int:
        return 2


def make_driver(wall_cap: float):
    """A CompareDriver without __init__ (no ROS, no gz): just the state the
    wall-cap paths read. The deadline is clock_start + wall_cap.

    The fake's sim time never advances (no /clock callback), so the driver's
    clock-stall bound is due at wall0 + 30 = 180; every cap scenario here
    must be due EARLIER than that, which is what the check order in
    _wait_terminal (backstop, cap, clock stall) resolves to.
    """
    drv = compare_run.CompareDriver.__new__(compare_run.CompareDriver)
    drv.run_deadline = None if wall_cap is None else 150.0 + wall_cap
    drv.idle_s = 0.0
    drv.worker = None
    drv.goal_tries = 3
    drv.goal_ack_wait = 5.0
    drv.plan_wall_cap = 600.0
    drv.state = {"sim_t": 1.0, "pose": (0.0, 0.0, 0.0), "track": [],
                 "sentinel": False, "wheel": [], "plan_goal_ids": set()}
    drv.clock = FakeClock(start=150.0)
    drv._rclpy = FakeRclpy(drv.clock)
    drv.node = FakeNode()
    drv._goal_pub = FakePub()
    drv._sim_stamp = lambda t: t  # builtin_interfaces needs a ROS install
    return drv


def test_wall_cap_default_and_off():
    assert compare_run.wall_cap_for(None, 40.0) == 1500.0
    assert compare_run.wall_cap_for(None, 300.0) == 6.0 * 300.0
    assert compare_run.wall_cap_for(600.0, 40.0) == 600.0
    assert compare_run.wall_cap_for(0.0, 40.0) is None  # 0 = off


def test_wait_terminal_ends_at_wall_cap(monkeypatch):
    # Backstop and sim deadline are effectively infinite; only the cap binds
    # (deadline 150 + 20 = 170, before the stall horizon at 180).
    drv = make_driver(wall_cap=20.0)
    monkeypatch.setattr(compare_run, "time", drv.clock)
    out = drv._wait_terminal(goal_t=1.0, timeout_s=1e9, backstop_s=1e9,
                             kind="sentinel")
    assert out["wall_capped"] is True
    assert out["terminal"] is False
    assert "wall_backstop" not in out
    assert "clock_stall" not in out


def test_wait_terminal_backstop_wins_when_due_first(monkeypatch):
    # Backstop due at 160, cap at 170: the earlier bound is the one recorded.
    drv = make_driver(wall_cap=20.0)
    monkeypatch.setattr(compare_run, "time", drv.clock)
    out = drv._wait_terminal(goal_t=1.0, timeout_s=1e9, backstop_s=10.0,
                             kind="sentinel")
    assert out["wall_backstop"] is True
    assert "wall_capped" not in out


def test_wait_terminal_terminal_wins(monkeypatch):
    drv = make_driver(wall_cap=20.0)
    monkeypatch.setattr(compare_run, "time", drv.clock)
    drv.state["sentinel"] = True
    out = drv._wait_terminal(goal_t=1.0, timeout_s=1e9, backstop_s=1e9,
                             kind="sentinel")
    assert out["terminal"] is True and out["terminal_kind"] == "sentinel"
    assert "wall_capped" not in out


def test_drive_vec_pmp_ack_loop_stops_at_cap(monkeypatch):
    # The goal is never taken; the cap must end the RETRY loop, not fall out
    # of it as a "goal never taken" stack-failure.
    drv = make_driver(wall_cap=20.0)
    monkeypatch.setattr(compare_run, "time", drv.clock)
    out = drv._drive_vec_pmp((1.0, 1.0), 0.0, goal_t=1.0, timeout_s=1e9,
                             backstop_s=1e9)
    assert out["wall_capped"] is True
    assert out["goal_taken"] is False
    assert out["goal_publish_tries"] == 1


def test_drive_vec_pmp_capped_during_drive(monkeypatch):
    # A wheel command = goal taken; the cap then ends the drive wait.
    drv = make_driver(wall_cap=20.0)
    monkeypatch.setattr(compare_run, "time", drv.clock)
    drv.state["wheel"] = [(0.5, [0.0, 0.0, 0.0, 0.0])]
    out = drv._drive_vec_pmp((1.0, 1.0), 0.0, goal_t=1.0, timeout_s=1e9,
                             backstop_s=1e9)
    assert out["wall_capped"] is True
    assert out["drive_t0"] == 0.5
