#!/usr/bin/env python3
"""Run one plan with one arm through the full stack, scored from Gazebo truth.

For each plan it brings up a fresh stack in the worker's partition
(tools/fixture_up.sh: baked map, no SLAM, localization:=amcl, robot spawned at
the plan start), spawns the along-path slip patches, sends the goal the way the
arm consumes it (/goal_pose for ours, NavigateToPose for the nav2 arms,
FollowPath with the plan's own path for the pmp-* arms, and for ours-lib the
same plan served over PlanToGoal by tools/library_plan_server.py), waits for a
terminal event or a sim-time deadline of 3x plan duration + 60 s, and writes
one JSONL row to --out. For ours the deadline starts at the first wheel
command; planning is capped by --plan-wall-cap and the whole cell by
--cell-wall-cap, both in wall time. On top of those --wall-cap bounds one
plan's whole cell (default max(--cell-wall-cap, 6 x plan duration), outcome wall-cap):
every drive-phase wait checks it and the bring-up/terrain subprocesses are
killed at it, so a hung unit writes its row instead of holding a shared-queue
worker (#55); the stack itself is still killed by the caller as before.
Scoring uses ground-truth pose from
/world/<w>/pose/info, never /odom or map->base_link; the map frame is the
Gazebo world frame.

Row fields: final_err, outcome (arrived within --tolerance, failed, timeout,
planner-timeout, planner-failed, stack-failed, wall-cap), stack_terminal, path_length,
travel_time, max_curvature (Menger, on a 0.1 m resampled track), control_energy
(sum of squared per-wheel accelerations of the published commands,
zero-order-hold resampled to ctrl_grid_dt) and max_cross_track to the plan
polyline. The track npz also holds the localizer streams amcl, odom,
odom_filtered and map_odom.

With --plans FILE the plans run in sequence and rows already in --skip-from
(default --out) are skipped, so rerunning the same command resumes a batch.

    tools/with-worker 1 python3 tools/compare_run.py --plans plans.txt --arm ours --worker 1 --out rows.jsonl
    tools/with-worker 1 python3 tools/compare_run.py --plan plan.npz --arm nav2-dwb --worker 1 --out /tmp/smoke.jsonl
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import re
import subprocess
import sys
import time

import numpy as np

# Idle early stop (CompareDriver._wait_terminal): arm after this much motion,
# call the robot still while it stays within this radius.
IDLE_ARM_M = 0.30
IDLE_RADIUS_M = 0.10
# Sim clock frozen this long (wall s) = the stack died (_wait_terminal).
CLOCK_STALL_WALL_S = 30.0

HERE = os.path.dirname(os.path.abspath(__file__))
WORKSPACE = os.path.dirname(HERE)

ARMS = ("ours", "ours-lib", "nav2-dwb", "nav2-mppi", "nav2-rpp", "pmp-mppi", "pmp-rpp",
        "nav2-graceful", "pmp-graceful", "nav2-vpp", "pmp-vpp", "pmp-gmpc")
ARM_TO_CONTROLLER = {"nav2-dwb": "dwb", "nav2-mppi": "mppi", "nav2-rpp": "rpp",
                     "pmp-mppi": "mppi", "pmp-rpp": "rpp",
                     "nav2-graceful": "graceful", "pmp-graceful": "graceful",
                     "nav2-vpp": "vpp", "pmp-vpp": "vpp"}
# Type-A arms (#10, 2026-10-05): the planner is held FIXED at our PMP plan and
# only the tracker differs. The plan npz's (x, y, yaw) path is densified and
# sent straight to Nav2's controller_server via the FollowPath action (no
# bt_navigator, no Smac call), with the same nav2 profile as the nav2-* arms.
PMP_PATH_ARMS = ("pmp-mppi", "pmp-rpp", "pmp-graceful", "pmp-vpp", "pmp-gmpc")
# Our corrector arms (vec-pmp + runtime_corrector). `ours-lib` (#39) is the
# controllers-only twin of the Type-A arms: pmp_planner is NOT launched
# (use_server:=true) and tools/library_plan_server.py serves the plan npz's
# stored trajectory (poses, wheel commands, costates) over PlanToGoal, so the
# unchanged TVLQR corrector plays back the SAME plan the pmp-* arms follow.
VEC_PMP_ARMS = ("ours", "ours-lib")
# pmp-gmpc (#33 rank 1): agx_baselines' GMPC follow_path server instead of
# controller_server. GMPC tracks a TRAJECTORY, so it gets the plan's own
# dt_sample grid as pose stamps (turn-in-place kept), not the arc-length path.
TIMED_PATH_ARMS = ("pmp-gmpc",)
ARM_TO_NAV_MODE = {"ours": "vec-pmp", "ours-lib": "vec-pmp", "pmp-gmpc": "gmpc"}


def plan_to_path(poses: np.ndarray, ds: float = 0.05) -> np.ndarray:
    """Resample a plan's (x, y, yaw) rows to ~ds arc-length spacing.

    Pure. Yaw is the PLAN'S heading (unwrapped, linearly interpolated, then
    wrapped), not the path tangent: a plan that reverses would otherwise get
    orientations 180 deg off. Zero-length steps (turn-in-place samples) are
    dropped -- a path carries no time, so they cannot be expressed -- except
    the final pose, which is always kept so the goal heading is the plan's.
    Returns an (N, 3) array, N >= 2 whenever the plan moves at all.
    """
    poses = np.asarray(poses, dtype=float)
    xy = poses[:, :2]
    yaw = np.unwrap(poses[:, 2])
    seg = np.hypot(*np.diff(xy, axis=0).T)
    keep = np.concatenate([[True], seg > 1e-6])
    xy, yaw = xy[keep], yaw[keep]
    yaw[-1] = np.unwrap(poses[:, 2])[-1]
    if len(xy) < 2:
        return np.array([[xy[0, 0], xy[0, 1], poses[-1, 2]]])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    n = max(2, int(math.ceil(s[-1] / ds)) + 1)
    q = np.linspace(0.0, s[-1], n)
    out = np.column_stack([np.interp(q, s, xy[:, 0]), np.interp(q, s, xy[:, 1]),
                           np.interp(q, s, yaw)])
    out[:, 2] = (out[:, 2] + math.pi) % (2 * math.pi) - math.pi
    return out


# ---------------------------------------------------------------------------
# metrics helpers (pure numpy)
# ---------------------------------------------------------------------------

def polyline_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    d = np.diff(pts, axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def nearest_dist_to_polyline(pt, poly: np.ndarray) -> float:
    """Distance from pt to the closest point ON any segment of the polyline."""
    pt = np.asarray(pt, dtype=float)
    a = poly[:-1]
    b = poly[1:]
    ab = b - a
    denom = (ab * ab).sum(axis=1)
    denom[denom == 0.0] = 1e-12
    t = np.clip(((pt - a) * ab).sum(axis=1) / denom, 0.0, 1.0)
    proj = a + t[:, None] * ab
    d = proj - pt
    return float(np.hypot(d[:, 0], d[:, 1]).min())


def max_menger_curvature(pts: np.ndarray, resample_m: float = 0.1) -> float:
    """Max discrete Menger curvature along the track, arc-length resampled."""
    if len(pts) < 3:
        return 0.0
    d = np.diff(pts, axis=0)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(d[:, 0], d[:, 1]))])
    total = s[-1]
    if total <= resample_m:
        return 0.0
    grid = np.arange(0.0, total, resample_m)
    rs = np.stack([np.interp(grid, s, pts[:, 0]),
                   np.interp(grid, s, pts[:, 1])], axis=1)
    a, b, c = rs[:-2], rs[1:-1], rs[2:]
    ab = np.hypot(*(b - a).T)
    bc = np.hypot(*(c - b).T)
    ca = np.hypot(*(a - c).T)
    area2 = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                   - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    ok = (ab > 1e-9) & (bc > 1e-9) & (ca > 1e-9)
    if not ok.any():
        return 0.0
    return float((2.0 * area2[ok] / (ab[ok] * bc[ok] * ca[ok])).max())


def control_energy(commands, t0: float, t1: float, grid_dt: float = 0.1) -> float:
    """sum_i ∫ (dw_i/dt)^2 dt, ZOH-resampled on a common grid (see docstring).

    `commands` is [(sim_t, [w0..w3]), ...]; only [t0, t1] counts.
    """
    if len(commands) < 2 or t1 - t0 < grid_dt:
        return 0.0
    ts = np.array([c[0] for c in commands], dtype=float)
    ws = np.array([c[1] for c in commands], dtype=float)
    grid = np.arange(t0, t1, grid_dt)
    idx = np.searchsorted(ts, grid, side="right") - 1
    valid = idx >= 0
    if not valid.any():
        return 0.0
    sampled = np.zeros((len(grid), ws.shape[1]))
    sampled[valid] = ws[idx[valid]]
    dw = np.diff(sampled, axis=0)
    return float(((dw / grid_dt) ** 2 * grid_dt).sum())


# ---------------------------------------------------------------------------
# the ROS-side driver/scorer
# ---------------------------------------------------------------------------

def _sim(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def _scan_arrays(st) -> dict:
    """--record-scan keys (empty dict otherwise): scan_t (n, 2) = sim time at
    reception, header stamp; scan_ranges (n, beams) float16; scan_meta =
    angle_min, angle_increment, range_min, range_max; scan_frame; tf_static
    edges as 'parent child' -> x y z yaw rows."""
    if not st.get("scan"):
        return {}
    edges = sorted(st["tf_static"].items())
    return dict(scan_t=np.array([r[:2] for r in st["scan"]], dtype=float),
                scan_ranges=np.stack([r[2] for r in st["scan"]]),
                scan_meta=np.array(st["scan_meta"], dtype=float),
                scan_frame=np.array(st.get("scan_frame", "")),
                tf_static_edges=np.array([f"{a} {b}" for (a, b), _ in edges]),
                tf_static=np.array([v for _, v in edges], dtype=float).reshape(-1, 4))


def _rows(rows, ncol: int) -> np.ndarray:
    """A list of equal-length tuples as an (N, ncol) float array; (0, ncol) when empty."""
    return np.array(rows, dtype=float).reshape(-1, ncol)


def _yaw_quat(yaw: float):
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


class CompareDriver:
    """rclpy node + gz subscription for one run's drive-and-score."""

    def __init__(self, world: str, model: str,
                 goal_tries: int = 3, goal_ack_wait: float = 15.0,
                 plan_wall_cap: float = 600.0, supervised: bool = False,
                 follow_action: str = "follow_path", record_scan: bool = False):
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                               ReliabilityPolicy)
        from geometry_msgs.msg import PoseStamped
        from nav_msgs.msg import Path
        from rosgraph_msgs.msg import Clock
        from std_msgs.msg import Float64MultiArray
        from action_msgs.msg import GoalStatusArray

        self.goal_tries = int(goal_tries)
        self.record_scan = bool(record_scan)
        self.goal_ack_wait = float(goal_ack_wait)
        self.plan_wall_cap = float(plan_wall_cap)
        # Idle early stop (sim s; 0 = off), set by run_one from --idle-stop.
        self.idle_s = 0.0
        # The run's wall cap (#55): absolute time.monotonic() deadline for THIS
        # run's waits, set by run_one from --wall-cap. None = off. Every
        # drive-phase wait checks it, because the per-wait wall bounds compose:
        # 3 goal retries x backstop + the planning cap + the drive backstop is
        # over an hour of legal waiting, far past any cap worth enforcing.
        self.run_deadline = None
        # Supervisory layer on a nav2/gmpc stack (#42/#43): publish the
        # FollowPath plan on /supervisor/plan and take the run's outcome from
        # the supervisor's own last goal once it has re-planned.
        self.supervised = bool(supervised)
        self.follow_action = follow_action
        self._rclpy = rclpy
        rclpy.init()

        # MUST match the stack's own /goal_pose profile (drive_goal.py's
        # warning: a TRANSIENT_LOCAL endpoint silently receives nothing).
        goal_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE)

        self.state = {
            "sim_t": None,
            "pose": None,   # latest ground truth (x, y, yaw)
            "track": [],    # (sim_t, x, y, yaw), downsampled to 20 Hz
            "wheel": [],    # (sim_t, [w0..w3])
            # ours only: the corrector's per-tick CorrectionDiagnostics (#34) and
            # the plan it is actually following (the LIVE solve, which is not
            # the library plan in plan["poses"]).
            "diag": [],     # (sim_t, [CorrectionDiagnostics.FIELDS...])
            "sup": [],      # (sim_t, ~/supervisor_state) -- supervisor arms (#41)
            "nsup": [],     # (sim_t, /supervisor/state) -- nav2/gmpc layer (#42)
            "nsup_retime": [],  # (sim_t, /supervisor/retime index)
            "nsup_term": None,  # latest /supervisor/terminal JSON (dict)
            "live_plan": None,  # (N, 3) x, y, yaw from the latest Path
            # The localizer, so a run can be read without reconstructing the
            # believed pose from diag.
            # t is sim time at reception/sampling; *_stamp the header stamp.
            "amcl": [],     # (t, x, y, yaw, cov_xx, cov_yy, cov_yawyaw, stamp)
            "odom": [],     # /odom wheel odometry, 20 Hz: (t, x, y, yaw, v, omega, stamp)
            "odom_f": [],   # /odom/filtered (EKF = odom->base_link), same layout
            "map_odom": [],  # map->odom sampled at 10 Hz: (t, x, y, yaw, stamp)
            "map_odom_latest": None,  # (x, y, yaw, stamp) from /tf or /tf_static
            # --record-scan only: /scan at 10 Hz of sim time, (t, stamp) + ranges
            # (float16), its geometry, and every /tf_static edge (the lidar mount).
            "scan": [], "scan_meta": None, "tf_static": {},
            "sentinel": False,
            "n_plan_paths": 0,
            "plan_goal_ids": set(),  # PlanToGoal goals the planner has seen
        }
        st = self.state

        self.node = Node("compare_run_driver")

        def _on_clock(m):
            t = _sim(m.clock)
            st["sim_t"] = t
            # map->odom at 10 Hz of SIM time, whichever source provides it
            # (amcl / truth_localization on /tf, the identity on /tf_static).
            lat, mo = st["map_odom_latest"], st["map_odom"]
            if lat is not None and (not mo or t - mo[-1][0] >= 0.1):
                mo.append((t,) + lat)
        self.node.create_subscription(Clock, "/clock", _on_clock, 10)
        self._subscribe_localizer(st)
        # The plan the stack is following: the corrector's ~/plan remap
        # (/optimal_trajectory) for `ours`, nav2 planner_server's /plan for the
        # nav2 arms. Either flowing after the goal means a plan EXISTED -- the
        # planner-failed discrimination.
        for topic in ("/optimal_trajectory", "/plan"):
            self.node.create_subscription(
                Path, topic,
                lambda m: st.__setitem__("n_plan_paths", st["n_plan_paths"] + 1), 5)
        def _on_live_plan(m):
            # Offline mode republishes the CUMULATIVE path per chunk, so the
            # latest is the whole plan; an empty Path is the planner's
            # end/failure clear and must not erase it.
            if not m.poses:
                return
            st["live_plan"] = np.array(
                [(p.pose.position.x, p.pose.position.y,
                  2.0 * math.atan2(p.pose.orientation.z, p.pose.orientation.w))
                 for p in m.poses], dtype=float).reshape(-1, 3)
        self.node.create_subscription(Path, "/optimal_trajectory", _on_live_plan, 5)
        self.node.create_subscription(
            Float64MultiArray, "/wheel_corrector/tvlqr_diagnostics",
            lambda m: st["diag"].append((st["sim_t"], list(m.data)))
            if st["sim_t"] is not None else None, 50)
        self.node.create_subscription(
            Float64MultiArray, "/wheel_corrector/supervisor_state",
            lambda m: st["sup"].append((st["sim_t"], list(m.data)))
            if st["sim_t"] is not None else None, 50)
        from std_msgs.msg import Int32, String
        latched = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                             reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.node.create_subscription(
            Float64MultiArray, "/supervisor/state",
            lambda m: st["nsup"].append((st["sim_t"], list(m.data)))
            if st["sim_t"] is not None else None, 50)
        self.node.create_subscription(
            Int32, "/supervisor/retime",
            lambda m: st["nsup_retime"].append((st["sim_t"], int(m.data))), 50)
        self.node.create_subscription(
            String, "/supervisor/terminal",
            lambda m: st.__setitem__("nsup_term", json.loads(m.data)), latched)
        self._sup_plan_pub = (self.node.create_publisher(Path, "/supervisor/plan", latched)
                              if self.supervised else None)
        # The timed PMP plan, one pose per sample: supervisor_node's
        # replan_source plan|pmp re-plans keep it (supervisor/rejoin_path.py).
        self._sup_ref_pub = (self.node.create_publisher(Path, "/supervisor/pmp_plan", latched)
                             if self.supervised else None)
        self.node.create_subscription(
            Float64MultiArray, "/wheel_velocity_controller/commands",
            lambda m: st["wheel"].append((st["sim_t"], list(m.data)))
            if st["sim_t"] is not None else None, 10)
        # The corrector's terminal sentinel: empty frame_id on /goal_pose =
        # "nobody is pursuing a goal" -- any terminal outcome, so
        # arrival is decided from ground truth, never from this alone.
        self.node.create_subscription(
            PoseStamped, "/goal_pose",
            lambda m: st.__setitem__("sentinel", st["sentinel"] or m.header.frame_id == ""),
            goal_qos)
        self._goal_pub = self.node.create_publisher(PoseStamped, "/goal_pose", goal_qos)
        # The planner's action status: a new goal id here means the corrector
        # received /goal_pose and the planner accepted the solve. That is the
        # vec-pmp ACK -- motion is not, because the corrector is silent for
        # the whole planning phase, and republishing into a slow solve
        # restarts it from chunk 0.
        self.node.create_subscription(
            GoalStatusArray, "/pmp_planner/plan_to_goal/_action/status",
            lambda m: st["plan_goal_ids"].update(
                bytes(s.goal_info.goal_id.uuid) for s in m.status_list), 10)

        import gz.transport13 as gz_transport
        from gz.msgs10.pose_v_pb2 import Pose_V

        def _on_truth(msg: Pose_V):
            for p in msg.pose:
                if p.name != model:
                    continue
                yaw = math.atan2(
                    2.0 * (p.orientation.w * p.orientation.z
                           + p.orientation.x * p.orientation.y),
                    1.0 - 2.0 * (p.orientation.y ** 2 + p.orientation.z ** 2))
                st["pose"] = (p.position.x, p.position.y, yaw)
                t = st["sim_t"]
                if t is not None:
                    tr = st["track"]
                    # 20 Hz is plenty: 2.5 cm of travel at the planner's v_max,
                    # far below the 0.1 m curvature resample.
                    if not tr or t - tr[-1][0] >= 0.05:
                        tr.append((t, p.position.x, p.position.y, yaw))
                return

        self._gz = gz_transport.Node()
        self.topic_pose = f"/world/{world}/pose/info"
        if not self._gz.subscribe(Pose_V, self.topic_pose, _on_truth):
            raise RuntimeError(f"could not subscribe to {self.topic_pose}")

    def _subscribe_localizer(self, st) -> None:
        """/amcl_pose, /odom, /odom/filtered and map->odom into ``st``.

        Every source is optional: a topic nobody publishes (no amcl under
        truth) just leaves its list empty. map->odom is filtered out of /tf
        and /tf_static directly rather than through a tf2 Buffer: the driver
        only needs this one edge, and the latest value is sampled in the
        /clock callback.
        """
        from geometry_msgs.msg import PoseWithCovarianceStamped
        from nav_msgs.msg import Odometry
        from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                               ReliabilityPolicy)
        from tf2_msgs.msg import TFMessage

        def _yaw(q) -> float:
            return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y ** 2 + q.z ** 2))

        def _on_amcl(m):
            if st["sim_t"] is None:
                return
            p, c = m.pose.pose, m.pose.covariance
            st["amcl"].append((st["sim_t"], p.position.x, p.position.y, _yaw(p.orientation),
                               c[0], c[7], c[35], _sim(m.header.stamp)))

        def _odom_cb(key):
            def cb(m):
                t, rows = st["sim_t"], st[key]
                if t is None or (rows and t - rows[-1][0] < 0.05):
                    return
                p = m.pose.pose
                rows.append((t, p.position.x, p.position.y, _yaw(p.orientation),
                             m.twist.twist.linear.x, m.twist.twist.angular.z,
                             _sim(m.header.stamp)))
            return cb

        # localization:=rtab has no single map->odom edge but a chain
        # map -> rtab_map -> icp_odom -> odom (rtabmap_lidar_params.yaml);
        # keep every edge's latest value and record the composition. The
        # stamp is the newest along the chain.
        parent_of = st.setdefault("tf_parent", {})

        def _on_tf(m):
            touched = False
            for tf in m.transforms:
                parent, child = tf.header.frame_id.lstrip("/"), tf.child_frame_id.lstrip("/")
                if child in ("base_link",) or parent == "odom":
                    continue
                tr = tf.transform.translation
                parent_of[child] = (parent, tr.x, tr.y, _yaw(tf.transform.rotation),
                                    _sim(tf.header.stamp))
                touched = touched or child in ("odom", "icp_odom", "rtab_map")
            if not touched:
                return
            x = y = yaw = 0.0
            stamp, frame = 0.0, "odom"
            for _ in range(5):
                if frame not in parent_of:
                    return
                p, ex, ey, eyaw, es = parent_of[frame]
                c, s = math.cos(eyaw), math.sin(eyaw)
                x, y, yaw = ex + c * x - s * y, ey + s * x + c * y, eyaw + yaw
                stamp, frame = max(stamp, es), p
                if frame == "map":
                    st["map_odom_latest"] = (x, y, math.atan2(math.sin(yaw), math.cos(yaw)), stamp)
                    return

        self.node.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", _on_amcl, 10)
        self.node.create_subscription(Odometry, "/odom", _odom_cb("odom"), 10)
        self.node.create_subscription(Odometry, "/odom/filtered", _odom_cb("odom_f"), 10)
        self.node.create_subscription(TFMessage, "/tf", _on_tf, 50)
        if self.record_scan:
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import LaserScan

            def _on_scan(m):
                t, rows = st["sim_t"], st["scan"]
                if t is None or (rows and t - rows[-1][0] < 0.1):
                    return
                if st["scan_meta"] is None:
                    st["scan_meta"] = (m.angle_min, m.angle_increment, m.range_min, m.range_max)
                    st["scan_frame"] = m.header.frame_id
                rows.append((t, _sim(m.header.stamp), np.asarray(m.ranges, dtype=np.float16)))

            def _on_static(m):
                _on_tf(m)
                for tf in m.transforms:
                    tr, q = tf.transform.translation, tf.transform.rotation
                    st["tf_static"][(tf.header.frame_id.lstrip("/"), tf.child_frame_id.lstrip("/"))] = (
                        tr.x, tr.y, tr.z, _yaw(q))
            self.node.create_subscription(LaserScan, "/scan", _on_scan, qos_profile_sensor_data)
        self.node.create_subscription(
            TFMessage, "/tf_static", _on_static if self.record_scan else _on_tf,
            QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10,
                       reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))

    # -- spinning -----------------------------------------------------------
    def spin(self, dur: float) -> None:
        end = time.monotonic() + dur
        while time.monotonic() < end:
            self._rclpy.spin_once(self.node, timeout_sec=0.02)

    def _wall_capped(self, out: dict) -> bool:
        """The run's wall cap (--wall-cap, ``self.run_deadline``) has expired.

        Stamps ``out["wall_capped"]`` (scored as outcome wall-cap) and reports
        it. Checked by every wall-bounded wait: the per-wait backstops reset
        and compose, so only an absolute deadline bounds the run (#55).
        """
        if self.run_deadline is None or time.monotonic() <= self.run_deadline:
            return False
        out["wall_capped"] = True
        return True

    def spin_until(self, pred, wall_timeout: float) -> bool:
        end = time.monotonic() + wall_timeout
        while time.monotonic() < end:
            if pred():
                return True
            self._rclpy.spin_once(self.node, timeout_sec=0.05)
        return pred()

    def close(self) -> None:
        self.node.destroy_node()
        if self._rclpy.ok():
            self._rclpy.shutdown()

    # -- goal dispatch ------------------------------------------------------
    def send_goal(self, arm: str, goal_xy, goal_yaw: float,
                  timeout_s: float, backstop_s: float, path=None, times=None,
                  ref=None) -> dict:
        """Send the goal the arm's way; block until terminal or deadline.

        The returned dict carries terminal/travel_time/drive_wall; metrics are
        computed by `run()` from the state the subscriptions kept filling
        WHILE this spun.
        """
        st = self.state
        if not self.spin_until(lambda: st["sim_t"] is not None, 15.0):
            return {"error": "no /clock", "terminal": False,
                    "stack_terminal": "none", "nav2_error_code": None}
        self.spin(0.3)  # a settle beat so the goal isn't raced by the sub match
        goal_t = st["sim_t"]
        if arm in VEC_PMP_ARMS:
            out = self._drive_vec_pmp(goal_xy, goal_yaw, goal_t, timeout_s, backstop_s)
        elif arm in PMP_PATH_ARMS:
            out = self._drive_follow_path(path, goal_t, timeout_s, backstop_s, times, ref)
        else:
            out = self._drive_nav2(goal_xy, goal_yaw, goal_t, timeout_s, backstop_s)
        out["goal_t"] = goal_t
        return out

    def _drive_follow_path(self, path, goal_t, timeout_s, backstop_s, times=None,
                           ref=None) -> dict:
        """Type-A arms: our PMP plan's path straight to the follow_path server.

        `times` (seconds from the first pose) stamps each pose; Nav2 ignores
        pose stamps, the GMPC arm reads them as the reference time law.
        """
        from geometry_msgs.msg import PoseStamped
        from nav2_msgs.action import FollowPath
        from nav_msgs.msg import Path

        goal = FollowPath.Goal()
        goal.path.header.frame_id = "map"
        goal.path.header.stamp = self._sim_stamp(goal_t)
        for i, (x, y, yaw) in enumerate(path):
            ps = PoseStamped()
            ps.header.frame_id = goal.path.header.frame_id
            ps.header.stamp = self._sim_stamp(
                goal_t + (float(times[i]) if times is not None else 0.0))
            ps.pose.position.x = float(x)
            ps.pose.position.y = float(y)
            _, _, qz, qw = _yaw_quat(float(yaw))
            ps.pose.orientation.z = qz
            ps.pose.orientation.w = qw
            goal.path.poses.append(ps)
        goal.controller_id = "FollowPath"
        goal.goal_checker_id = "general_goal_checker"
        if hasattr(goal, "progress_checker_id"):
            goal.progress_checker_id = "progress_checker"
        if self._sup_plan_pub is not None:
            # follow_path mode: the supervisor's plan is the EXACT path sent
            # (same poses and stamps), latched, before the goal goes out.
            if ref is not None:  # (poses, dt): published first, used on re-plan only
                rp = Path()
                rp.header = goal.path.header
                for i, (x, y, yaw) in enumerate(ref[0]):
                    ps = PoseStamped()
                    ps.header.frame_id = rp.header.frame_id
                    ps.header.stamp = self._sim_stamp(goal_t + i * float(ref[1]))
                    ps.pose.position.x = float(x)
                    ps.pose.position.y = float(y)
                    _, _, qz, qw = _yaw_quat(float(yaw))
                    ps.pose.orientation.z = qz
                    ps.pose.orientation.w = qw
                    rp.poses.append(ps)
                self._sup_ref_pub.publish(rp)
            self._sup_plan_pub.publish(goal.path)
            self.spin(0.5)
        return self._drive_nav2(None, None, goal_t, timeout_s, backstop_s,
                                action=(FollowPath, self.follow_action, goal))

    def _drive_nav2(self, goal_xy, gyaw, goal_t, timeout_s, backstop_s,
                    action=None) -> dict:
        from nav2_msgs.action import NavigateToPose
        from rclpy.action import ActionClient

        atype, aname, prebuilt = action or (NavigateToPose, "navigate_to_pose", None)
        client = ActionClient(self.node, atype, aname)
        try:
            if not client.wait_for_server(timeout_sec=30.0):
                return {"terminal": False,
                        "error": f"{aname} action server never appeared",
                        "stack_terminal": "none", "nav2_error_code": None}
            if prebuilt is not None:
                goal = prebuilt
            else:
                goal = NavigateToPose.Goal()
                goal.pose.header.frame_id = "map"
                # Stamped with SIM time: the node's own clock is system time, and a
                # system-time stamp is minutes away from sim time -- a TF lookup at
                # it would extrapolate or fail.
                goal.pose.header.stamp = self._sim_stamp(goal_t)
                goal.pose.pose.position.x = float(goal_xy[0])
                goal.pose.pose.position.y = float(goal_xy[1])
                _, _, qz, qw = _yaw_quat(gyaw)
                goal.pose.pose.orientation.z = qz
                goal.pose.pose.orientation.w = qw

            send_fut = client.send_goal_async(goal)
            if not self.spin_until(lambda: send_fut.done(), 30.0):
                return {"terminal": False, "error": "goal response never arrived",
                        "stack_terminal": "none", "nav2_error_code": None}
            handle = send_fut.result()
            if not handle.accepted:
                return {"terminal": True, "terminal_kind": "rejected",
                        "stack_terminal": "nav2-rejected", "nav2_error_code": None}
            # get_result() BLOCKS waiting for the future -- and the thread
            # that would service that future is this one (spin_once), so it
            # deadlocks (rclpy's own docstring: "do not call this method in a
            # callback"). The async variant is the one that works with an
            # externally-spun executor.
            result_fut = handle.get_result_async()
            out = self._wait_terminal(goal_t, timeout_s, backstop_s, kind="action",
                                      extra_pred=result_fut.done)
            if out.get("terminal") and out.get("terminal_kind") == "action":
                from action_msgs.msg import GoalStatus

                res = result_fut.result()
                out["stack_terminal"] = (
                    "nav2-succeeded" if res.status == GoalStatus.STATUS_SUCCEEDED
                    else f"nav2-status-{res.status}")
                code = getattr(res.result, "error_code", None)
                try:
                    out["nav2_error_code"] = int(code)
                    out["nav2_error_name"] = _nav2_error_name(int(code), atype)
                except (TypeError, ValueError):
                    out["nav2_error_code"] = None
            elif not out.get("terminal"):
                # Deadline: cancel so the stack stops driving into the next
                # run's teardown. A failed cancel must not mask the timeout.
                try:
                    cancel_fut = handle.cancel_goal_async()
                    self.spin_until(lambda: cancel_fut.done(), 5.0)
                    out["cancelled"] = True
                except Exception:  # noqa: BLE001
                    pass
            return self._supervisor_outcome(out, goal_t, timeout_s, backstop_s)
        finally:
            client.destroy()

    def _supervisor_outcome(self, out, goal_t, timeout_s, backstop_s) -> dict:
        """After a re-plan the harness's own goal ends (cancelled/pre-empted);
        the run's outcome is the supervisor's last goal. Wait for it to leave
        `active`, bounded by the same sim timeout (#43)."""
        st = self.state
        term = st.get("nsup_term") or {}
        if not self.supervised or int(term.get("goals_sent") or 0) <= 0:
            return out
        out["harness_terminal"] = out.get("stack_terminal")
        if not out.get("timed_out") and not out.get("wall_backstop"):
            o2 = self._wait_terminal(
                goal_t, timeout_s, max(1.0, backstop_s - out.get("drive_wall", 0.0)),
                kind="supervisor",
                extra_pred=lambda: (st.get("nsup_term") or {}).get("goal_status") != "active")
            for k in ("terminal", "terminal_kind", "travel_time", "timed_out",
                      "wall_backstop", "wall_capped", "idle_stop", "idle_at",
                      "clock_stall", "clock_stall_at"):
                if k in o2:
                    out[k] = o2[k]
            out["drive_wall"] = out.get("drive_wall", 0.0) + o2.get("drive_wall", 0.0)
        term = st.get("nsup_term") or {}
        status = term.get("goal_status")
        out["stack_terminal"] = f"sup-{status}"
        if status == "succeeded":
            out["stack_terminal"] = "nav2-succeeded"
        out["nav2_error_code"] = term.get("goal_error_code")
        out["nav2_error_name"] = None
        return out

    def _wait_terminal(self, goal_t, timeout_s, backstop_s, kind, extra_pred=None,
                       idle=True) -> dict:
        """Spin until terminal, sim deadline or wall backstop.

        IDLE EARLY STOP (``self.idle_s`` > 0, ``idle``): once the robot has
        moved IDLE_ARM_M from where it stood at ``goal_t`` (so the planning
        standstill never counts), a run whose ground-truth position stays
        within IDLE_RADIUS_M for ``idle_s`` sim seconds is cut short. It sets
        ``timed_out`` (scored like a timeout, so summaries need no change)
        plus ``idle_stop`` and ``idle_at`` (sim s after ``goal_t``), which go
        into the row so truncated runs can be studied as a group.

        RUN WALL CAP (``self.run_deadline``, #55): when the run's absolute
        wall deadline passes, the wait ends with ``wall_capped`` (outcome
        wall-cap). Checked after the backstop and before the clock stall so
        whichever bound is due first is the one recorded.
        """
        st = self.state
        wall0 = time.monotonic()
        armed, anchor = False, None   # anchor = (t, x, y) of the current still spell
        p0 = st["pose"]
        # CLOCK STALL: sim time frozen for CLOCK_STALL_WALL_S wall seconds.
        # Job 231: 135/816 runs sat at the 900 s wall backstop with RTF ~0,
        # most of the stack's processes gone (pids 440 -> 160), i.e. part of
        # the stack died mid-run. Recorded as clock_stall, scored as
        # stack-failed, never as a controller timeout.
        last_sim, last_sim_wall = st["sim_t"], wall0
        out: dict = {"terminal": False, "terminal_kind": None,
                     "stack_terminal": "none", "nav2_error_code": None}

        def done() -> bool:
            if kind == "sentinel" and st["sentinel"]:
                return True
            return extra_pred is not None and extra_pred()

        while True:
            if done():
                out["terminal"] = True
                out["terminal_kind"] = kind
                break
            sim_t = st["sim_t"]
            if sim_t is not None and sim_t - goal_t > timeout_s:
                out["timed_out"] = True
                break
            if time.monotonic() - wall0 > backstop_s:
                out["wall_backstop"] = True
                break
            if self._wall_capped(out):
                break
            if sim_t != last_sim:
                last_sim, last_sim_wall = sim_t, time.monotonic()
            elif time.monotonic() - last_sim_wall > CLOCK_STALL_WALL_S:
                out["clock_stall"] = True
                out["clock_stall_at"] = (None if sim_t is None else round(sim_t - goal_t, 1))
                # When the clock stopped (wall, UTC; align with other workers'
                # scope stops in the journal) and what is left of the stack.
                out["clock_stall_utc"] = time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - CLOCK_STALL_WALL_S))
                out["clock_stall_ps"] = _scope_ps(getattr(self, "worker", None))
                break
            if idle and self.idle_s > 0 and st["track"] and sim_t is not None:
                t, x, y, _ = st["track"][-1]
                if p0 is None:
                    p0 = (x, y)
                if not armed and math.hypot(x - p0[0], y - p0[1]) >= IDLE_ARM_M:
                    armed = True
                if armed:
                    if anchor is None or math.hypot(x - anchor[1], y - anchor[2]) > IDLE_RADIUS_M:
                        anchor = (t, x, y)
                    elif t - anchor[0] >= self.idle_s:
                        out["timed_out"] = True
                        out["idle_stop"] = True
                        out["idle_at"] = round(sim_t - goal_t, 1)
                        break
            self._rclpy.spin_once(self.node, timeout_sec=0.1)
        out["travel_time"] = ((st["sim_t"] - goal_t)
                              if st["sim_t"] is not None else None)
        out["drive_wall"] = time.monotonic() - wall0
        return out

    def _sim_stamp(self, sim_t: float):
        from builtin_interfaces.msg import Time

        sec = int(sim_t)
        return Time(sec=sec, nanosec=int(round((sim_t - sec) * 1e9)))

    # -- the vec-pmp goal path ---------------------------------------------
    def _goal_taken(self, since_t: float, spawn_xy) -> bool:
        """True once the stack demonstrably reacted to the goal.

        "Taken" = the robot moved >=2 cm from where it stood at publish time,
        OR any wheel command was emitted. Wheel commands only flow during
        playback (vec-pmp) or while the nav2 chain drives, so either is a
        reaction to THIS goal, never an idle artifact.
        """
        st = self.state
        moved = any(math.hypot(x - spawn_xy[0], y - spawn_xy[1]) >= 0.02
                    for (t, x, y, _yaw) in st["track"] if t >= since_t)
        return moved or len(st["wheel"]) > 0

    def _drive_vec_pmp(self, goal_xy, gyaw, goal_t, timeout_s, backstop_s) -> dict:
        from geometry_msgs.msg import PoseStamped

        gx, gy = float(goal_xy[0]), float(goal_xy[1])
        msg = PoseStamped()
        msg.header.frame_id = "map"
        msg.pose.position.x = gx
        msg.pose.position.y = gy
        _, _, qz, qw = _yaw_quat(gyaw)
        msg.pose.orientation.z = qz
        msg.pose.orientation.w = qw

        # /goal_pose is a one-shot publish into a live DDS graph, and the first
        # smoke cell failed exactly there: the publish matched 3 endpoints and
        # was nevertheless never received by the corrector -- the robot sat
        # still for the whole 101 s sim deadline, and the same QoS delivered
        # fine minutes later from a fresh publisher. So: count from the
        # PUBLISHER side (count_publishers = subscriptions matched to my
        # publisher; count_subscribers would count publishers matched to my
        # own subscription, which the corrector's sentinel publisher satisfies
        # trivially), then verify the goal was TAKEN instead of trusting the
        # publish -- republishing ONLY while nothing reacted, because a second
        # New goal mid-playback restarts the corrector from chunk 0 (the
        # corrector re-sends its action on every /goal_pose, and vector_field
        # republishes goals too, so duplicates are normal stack behaviour).
        subs = 0
        end = time.monotonic() + 30.0
        while time.monotonic() < end:
            subs = self.node.count_publishers("/goal_pose")
            if subs >= 2:
                break
            self._rclpy.spin_once(self.node, timeout_sec=0.5)
        self.spin(1.5)  # matched is not ready -- random_goals' settle
        if subs < 2:
            return {"terminal": False, "goal_taken": False,
                    "error": f"only {subs} /goal_pose subscriptions matched (want 2)",
                    "stack_terminal": "none", "nav2_error_code": None}

        spawn_xy = (self.state["pose"][0], self.state["pose"][1])
        ids_before = set(self.state["plan_goal_ids"])

        def taken_now() -> bool:
            return (bool(self.state["plan_goal_ids"] - ids_before)
                    or self._goal_taken(goal_t, spawn_xy))
        taken = False
        tries = 0
        for tries in range(1, self.goal_tries + 1):
            msg.header.stamp = self._sim_stamp(self.state["sim_t"])
            self._goal_pub.publish(msg)
            # The ack window is anchored at NOW, not at goal_t: goal_t goes
            # stale after the first window (sim time kept advancing), and an
            # anchored-at-goal_t window exits instantly, turning tries 2..N
            # into immediate republishes.
            ack_t = self.state["sim_t"]
            ack = self._wait_terminal(ack_t, self.goal_ack_wait, backstop_s,
                                      kind="sentinel", extra_pred=taken_now,
                                      idle=False)
            # Re-check taken DIRECTLY instead of trusting the wait's exit
            # reason: the ack window can also end on its own sim-time deadline
            # (timed_out=True) a step before the solve completes and motion
            # starts -- republishing then would restart a playback that was
            # already healthy.
            if taken_now():
                taken = True
                break
            if ack.get("wall_capped"):
                # The run's wall cap expired inside the ack window (#55):
                # stop retrying -- each retry would only consume more of a
                # budget that is already gone.
                return {"terminal": False, "goal_taken": False,
                        "wall_capped": True,
                        "error": f"wall cap during goal-ack retry {tries}",
                        "stack_terminal": "none", "nav2_error_code": None,
                        "goal_publish_tries": tries}
            # Genuinely not taken inside the ack window: republish. The real
            # deadline has not started -- the world kept running, nothing was
            # consumed.
        if not taken:
            return {"terminal": False, "goal_taken": False,
                    "error": f"goal never taken after {tries} publish(es) "
                             f"(no planner goal, no motion, no wheel commands)",
                    "stack_terminal": "none", "nav2_error_code": None}
        # Planning phase: silent until the whole rollout is buffered. Wait in
        # WALL time for the first wheel command (or a terminal sentinel =
        # the planner gave up). Sim time is the wrong clock here: the solve
        # is CPU-bound, so a sim deadline would measure the RTF.
        st = self.state
        wall0 = time.monotonic()
        plan_cap = min(self.plan_wall_cap, backstop_s)
        plan_capped: dict = {}
        while not st["wheel"] and not st["sentinel"]:
            if time.monotonic() - wall0 > plan_cap or self._wall_capped(plan_capped):
                break
            self._rclpy.spin_once(self.node, timeout_sec=0.1)
        plan_wall = time.monotonic() - wall0
        if not st["wheel"]:
            out = {"terminal": bool(st["sentinel"]),
                   "terminal_kind": "sentinel" if st["sentinel"] else None,
                   "planner_timeout": not st["sentinel"],
                   "wall_capped": bool(plan_capped.get("wall_capped")),
                   "stack_terminal": "none", "nav2_error_code": None,
                   "travel_time": ((st["sim_t"] - goal_t)
                                   if st["sim_t"] is not None else None),
                   "drive_wall": 0.0, "drive_t0": None}
        else:
            # The drive deadline starts at the first wheel command.
            drive_t0 = st["wheel"][0][0]
            out = self._wait_terminal(drive_t0, timeout_s,
                                      max(1.0, backstop_s - plan_wall),
                                      kind="sentinel")
            out["drive_t0"] = drive_t0
        out["plan_wall_s"] = plan_wall
        out["goal_publish_tries"] = tries
        return out


def _nav2_error_name(code: int, atype=None) -> str:
    if atype is None:
        from nav2_msgs.action import NavigateToPose as atype
    R = atype.Result
    names = [k for k in dir(R)
             if not k.startswith("_") and isinstance(getattr(R, k), int)
             and getattr(R, k) == code]
    return ",".join(names) or f"code-{code}"


# ---------------------------------------------------------------------------
# orchestration: teardown / bring-up / terrain / one row
# ---------------------------------------------------------------------------

# Scout Mini body (PlannerConfig.fp_half_length / fp_half_width) and the
# perimeter sampling used for the wall-contact score.
FP_HALF_LENGTH, FP_HALF_WIDTH, FP_SPACING = 0.315, 0.2925, 0.02
_SIGNED_DIST = {}


def _signed_wall_dist(floor):
    """Signed distance to the baked map's walls [m] (+ free, - inside), cached.
    `floor` is a floor number or a map YAML path (a per-plan map with door leaves)."""
    if floor not in _SIGNED_DIST:
        import yaml
        from PIL import Image
        from scipy.ndimage import distance_transform_edt
        path = floor if isinstance(floor, str) else os.path.join(
            WORKSPACE, "src", "rudn-ordjo-building", "maps", f"floor_{floor}.yaml")
        maps = os.path.dirname(path)
        meta = yaml.safe_load(open(path))
        img = np.asarray(Image.open(os.path.join(maps, meta["image"])))[::-1]  # row 0 = origin y
        wall = img == 0
        r = meta["resolution"]
        d = (distance_transform_edt(~wall) - distance_transform_edt(wall)) * r
        _SIGNED_DIST[floor] = (d, r, meta["origin"][0], meta["origin"][1])
    return _SIGNED_DIST[floor]


def wall_contact(track, floor) -> dict:
    """Where the ground-truth BODY met the baked map's walls (#34).

    Scores the rectangle's perimeter, not the centre, against the map the
    stack planned on. Under phantom_walls the robot drives through walls, and
    this is the record of it; with solid walls it shows contact (one-cell,
    5 cm, raster resolution: a grazing touch can read either way).
    """
    if len(track) < 2:
        return dict(wall_min_clear=None, wall_overlap_s=None, wall_first_t=None,
                    wall_episodes=None)
    d, r, ox, oy = _signed_wall_dist(floor)
    T = np.asarray(track, dtype=float)
    nl, nw = int(2 * FP_HALF_LENGTH / FP_SPACING) + 1, int(2 * FP_HALF_WIDTH / FP_SPACING) + 1
    lx, wy = np.linspace(-FP_HALF_LENGTH, FP_HALF_LENGTH, nl), np.linspace(-FP_HALF_WIDTH, FP_HALF_WIDTH, nw)
    body = np.vstack([np.c_[lx, np.full(nl, FP_HALF_WIDTH)], np.c_[lx, np.full(nl, -FP_HALF_WIDTH)],
                      np.c_[np.full(nw, FP_HALF_LENGTH), wy], np.c_[np.full(nw, -FP_HALF_LENGTH), wy]])
    c, s = np.cos(T[:, 3])[:, None], np.sin(T[:, 3])[:, None]
    qx = T[:, 1:2] + body[None, :, 0] * c - body[None, :, 1] * s
    qy = T[:, 2:3] + body[None, :, 0] * s + body[None, :, 1] * c
    col = np.clip(((qx - ox) / r).astype(int), 0, d.shape[1] - 1)
    row = np.clip(((qy - oy) / r).astype(int), 0, d.shape[0] - 1)
    clear = d[row, col].min(axis=1)
    # A body point on a wall PIXEL. The baked walls are often one cell thick,
    # so the signed distance bottoms out at -r and cannot rank depth.
    inside = clear < 0
    dt = np.diff(T[:, 0], append=T[-1, 0])
    return dict(wall_min_clear=round(float(clear.min()), 3),
                wall_overlap_s=round(float(dt[inside].sum()), 2),
                wall_first_t=(round(float(T[inside, 0][0]), 2) if inside.any() else None),
                wall_episodes=int(np.count_nonzero(np.diff(inside.astype(int)) == 1) + inside[0]))


def gmpc_on_nav2(args) -> bool:
    """pmp-gmpc inside the nav2 bring-up: under the layer, or its no-layer
    twin (--gmpc-nav2) -- the like-for-like 'without' cell for C1."""
    return bool(args.supervisor or getattr(args, "gmpc_nav2", False))


def bring_up_stack(args, arm: str, spawn, log_path: str, map_yaml: str = "",
                   wall_left: float | None = None):
    """Fresh stack via fixture_up.sh. Returns (ok, attempts, detail, capped)."""
    nav_mode = ARM_TO_NAV_MODE.get(arm, "nav2")
    cmd = [
        "bash", os.path.join(HERE, "fixture_up.sh"),
        "--worker", str(args.worker or ""),
        "--nav-mode", nav_mode,
        "--nav2-controller", ARM_TO_CONTROLLER.get(arm, "mppi"),
        "--nav2-profile", args.nav2_profile,
        "--corrector", args.corrector,
        *(["--wheel-bias", args.wheel_bias] if args.wheel_bias else []),
        *(["--wheel-mu2", str(args.wheel_mu2)] if args.wheel_mu2 is not None else []),
        *(["--wheel-slip-lat", str(args.wheel_slip_lat)] if args.wheel_slip_lat is not None else []),
        *(["--phantom-walls"] if args.phantom_walls else []),
        *(["--map-yaml", map_yaml] if map_yaml else []),
        *(["--supervisor"] if args.supervisor else []),
        *(["--supervisor-params", args.supervisor_params]
          if args.supervisor and args.supervisor_params else []),
        *(["--tvlqr-params", args.tvlqr_params] if args.tvlqr_params else []),
        # Same-plan Nav2 arms: the layer follows OUR plan (published on
        # /supervisor/plan), not bt_navigator's. gmpc.launch.py sets its own.
        *(["--supervisor-mode", "follow_path"]
          if args.supervisor and arm in PMP_PATH_ARMS and arm not in TIMED_PATH_ARMS else []),
        *(["--gmpc-nav2"] if arm == "pmp-gmpc" and gmpc_on_nav2(args) else []),
        *(["--no-planner"] if arm == "ours-lib" else []),
        *(["--no-ekf-wheel-yaw"] if args.no_ekf_wheel_yaw else []),
        *(["--lidar-odom"] if args.lidar_odom else []),
        *(["--amcl-params", args.amcl_params] if args.amcl_params else []),
        *(["--ekf-params", args.ekf_params] if args.ekf_params else []),
        *(["--wheel-skid-cov", str(args.wheel_skid_cov)] if args.wheel_skid_cov else []),
        # The comparison's slip comes from tools/spawn_patches.py (seed 0,
        # along-path). The fixture's own near-origin patches must be OFF, or a
        # wall strike has two candidate causes.
        "--patches", "false",
        "--localization", args.localization,
        "--floor", str(args.floor),
        "--frontier", "false",
        "--spawn", f"{spawn[0]:.6f}", f"{spawn[1]:.6f}", f"{spawn[2]:.6f}",
        "--tries", str(args.tries),
        "--timeout", str(args.stack_timeout),
    ]
    # fixture_up.sh bounds itself per attempt (--tries/--timeout) but had no
    # total bound; a hung bring-up blocked the worker forever (#55). The
    # timeout kills only the script, not its stack children -- they stay in
    # the worker's scope for the caller's kill_stack sweep, as on every
    # other failure path.
    up_cap = None if wall_left is None else max(1.0, wall_left)
    up_capped = False
    with open(log_path, "w") as fh:
        try:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                 cwd=WORKSPACE, timeout=up_cap)
        except subprocess.TimeoutExpired:
            rc, up_capped = -1, True
    text = open(log_path).read() if os.path.exists(log_path) else ""
    if up_capped:
        text += f"\n[compare-run] fixture_up.sh killed at its wall budget ({up_cap:.0f} s)"
    # Only the real attempt banners (column 0); the "last 20 lines" echo of
    # the fixture log re-prints earlier banners indented.
    attempts = len(re.findall(r"^\[fixture-up\] attempt ", text, flags=re.M))
    ok = rc == 0 and "READY on attempt" in text
    return ok, attempts, text, up_capped


def _scope_cgroup_dir(worker) -> str | None:
    """/sys/fs/cgroup path of the stack's systemd --user scope (#28), or None.

    fixture_up.sh launches the stack as agx-w<N>.scope (agx-w0 = default
    partition). None when the scope does not exist -- no linger, no user bus,
    or a stack launched by hand -- and the row's cgroup fields are then null.
    """
    unit = f"agx-w{worker or 0}.scope"
    try:
        out = subprocess.run(["systemctl", "--user", "show", "-P", "ControlGroup", unit],
                             capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        return None
    if not out:
        return None
    path = "/sys/fs/cgroup" + out
    return path if os.path.isdir(path) else None


def _scope_ps(worker) -> list | None:
    """Command names (with state) of every process left in the stack's scope."""
    d = _scope_cgroup_dir(worker)
    if d is None:
        return None
    out = []
    try:
        for pid in open(os.path.join(d, "cgroup.procs")).read().split():
            try:
                comm = open(f"/proc/{pid}/comm").read().strip()
                state = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0]
                out.append(f"{comm}:{state}")
            except OSError:
                pass
    except OSError:
        return None
    return sorted(out)


def cgroup_snapshot(worker) -> dict | None:
    """cpu.stat counters + memory.peak + pids.current of the stack scope."""
    d = _scope_cgroup_dir(worker)
    if d is None:
        return None
    snap = {"t": time.monotonic(), "dir": d}
    try:
        with open(os.path.join(d, "cpu.stat")) as fh:
            for ln in fh:
                k, _, v = ln.partition(" ")
                if k in ("usage_usec", "nr_throttled", "throttled_usec"):
                    snap[k] = int(v)
        for f in ("memory.peak", "memory.current", "pids.current"):
            p = os.path.join(d, f)
            if os.path.isfile(p):
                snap[f] = int(open(p).read().strip())
    except (OSError, ValueError):
        return None
    return snap


def cgroup_fields(a: dict | None, b: dict | None) -> dict:
    """Row fields for the window a->b; all null if either snapshot is missing.

    The window is stack-ready -> end of drive (terrain + planning + driving).
    Bring-up is excluded on purpose: it is launch noise, not the measured cell.
    `cg_cpu_cores` = usage / wall, i.e. mean cores the stack burned. memory.peak
    is the scope's lifetime high-water mark (scope lifetime == one cell).
    """
    keys = ("cg_usage_usec", "cg_nr_throttled", "cg_throttled_usec", "cg_wall_s",
            "cg_cpu_cores", "cg_memory_peak", "cg_pids_start", "cg_pids_end")
    if not a or not b or a.get("dir") != b.get("dir"):
        return {k: None for k in keys}
    wall = b["t"] - a["t"]
    du = b.get("usage_usec", 0) - a.get("usage_usec", 0)
    return {
        "cg_usage_usec": du,
        "cg_nr_throttled": b.get("nr_throttled", 0) - a.get("nr_throttled", 0),
        "cg_throttled_usec": b.get("throttled_usec", 0) - a.get("throttled_usec", 0),
        "cg_wall_s": round(wall, 1),
        "cg_cpu_cores": round(du / 1e6 / wall, 3) if wall > 0 else None,
        "cg_memory_peak": b.get("memory.peak"),
        "cg_pids_start": a.get("pids.current"),
        "cg_pids_end": b.get("pids.current"),
    }


def spawn_patches(args, plan_path: str, patches: bool = True,
                  wall_left: float | None = None):
    """tools/spawn_patches.py (slip patches + the plan's door leaves, if any), in the
    worker's partition. Returns its JSON."""
    cmd = [os.path.join(HERE, "with-worker"), str(args.worker or ""), "python3",
           os.path.join(HERE, "spawn_patches.py"),
           "--plan", plan_path, "--seed", str(args.seed), "--json",
           *(["--phantom"] if args.phantom_walls else []),
           *([] if patches else ["--no-patches"]),
           *(["--patch-mu", str(args.patch_mu)] if args.patch_mu is not None else []),
           *(["--patch-mu2", str(args.patch_mu2)] if args.patch_mu2 is not None else [])]
    # The subprocess call had no timeout at all: a gz service call that never
    # answered blocked the run for good (#55). The caller's kill_stack sweep
    # reaps what the timeout leaves behind, as on every other failure path.
    terr_cap = None if wall_left is None else max(1.0, wall_left)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=WORKSPACE,
                              timeout=terr_cap)
    except subprocess.TimeoutExpired:
        return {"ok": False,
                "error": f"spawn_patches exceeded its wall budget ({terr_cap:.0f} s)"}
    for line in reversed((proc.stdout or "").strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                break
    return {"ok": False, "error": (proc.stderr or proc.stdout or "no output")[-400:]}


def load_plan(path: str) -> dict:
    with np.load(path) as f:
        poses = np.asarray(f["poses"], dtype=float)
        start = np.asarray(f["start_xy"], dtype=float) if "start_xy" in f else poses[0, :2]
        goal = np.asarray(f["goal_xy"], dtype=float) if "goal_xy" in f else poses[-1, :2]
        dt = float(f["dt_sample"]) if "dt_sample" in f else 0.1
        # Door-leaf plans (tools/door_leaves.py) carry their own map copy; the stack
        # serves it as /map and contact is scored against it. Others: the floor's map.
        leaves = json.loads(str(f["leaves"])) if "leaves" in f else []
        map_yaml = str(f["map_yaml"]) if leaves else ""
    goal_yaw = float(poses[-1, 2])
    duration = poses.shape[0] * dt
    return {"poses": poses, "start": start, "goal": goal,
            "goal_yaw": goal_yaw, "dt": dt, "duration": duration,
            "leaves": leaves, "map_yaml": map_yaml}


def slide_zones_for_plan(plan: dict, thr: float, radius: float) -> list:
    """Review item 5: discs of `radius` at the peaks of |v omega| > thr along the
    plan (where side slip v_lat = k v omega acts), merged when closer than radius."""
    p, th, dt = plan["poses"][:, :2], np.unwrap(plan["poses"][:, 2]), plan["dt"]
    a = np.abs(np.r_[np.linalg.norm(np.diff(p, axis=0), axis=1) / dt, 0.0]
               * np.r_[np.diff(th) / dt, 0.0])
    out, i = [], 0
    while i < len(a):
        if a[i] <= thr:
            i += 1
            continue
        j = i
        while j < len(a) and a[j] > thr:
            j += 1
        c = p[i + int(np.argmax(a[i:j]))]
        if not any(np.hypot(c[0] - x, c[1] - y) < radius for x, y, _ in out):
            out.append((round(float(c[0]), 3), round(float(c[1]), 3), radius))
        i = j
    return out


def wall_cap_for(args_cap, plan_duration: float, cell_cap: float = 1500.0) -> float | None:
    """The run's wall cap in s (#55): the --wall-cap value, or its default
    max(--cell-wall-cap, 6 x plan duration) when unset; 0 = off (the --idle-stop convention)."""
    if args_cap is None:
        return max(cell_cap, 6.0 * plan_duration)
    return args_cap or None


def run_one(args, plan_path: str) -> dict:
    """One cell, end to end. Always returns a row (never raises)."""
    name = os.path.basename(plan_path)
    plan_name = name[:-4] if name.endswith(".npz") else name
    tag = f"w{args.worker or '0'}_{args.arm}_{plan_name}"
    up_log = os.path.join(args.log_dir, f"up_{tag}.log")
    t_start = time.monotonic()
    plan = load_plan(plan_path)
    # The run's wall cap (#55): an absolute deadline every wait below checks,
    # because the per-wait bounds reset (3 goal retries x backstop ...) and
    # the bring-up/terrain subprocess calls had none. One hung unit must not
    # hold a shared-queue worker past it (job 266: 4.4 h, no row written).
    wall_cap = wall_cap_for(args.wall_cap, plan["duration"], args.cell_wall_cap)
    wall_deadline = None if wall_cap is None else t_start + wall_cap

    row = {
        "plan": plan_name,
        "plan_path": plan_path,
        "arm": args.arm,
        "seed": args.seed,
        "corrector": args.corrector,
        "wheel_bias": args.wheel_bias or None,
        "localization": args.localization,
        "phantom_walls": args.phantom_walls,
        "supervisor": args.supervisor,
        "supervisor_params": args.supervisor_params,
        "tvlqr_params": args.tvlqr_params,
        "gmpc_nav2": gmpc_on_nav2(args) if args.arm == "pmp-gmpc" else None,
        "ekf_wheel_yaw": not args.no_ekf_wheel_yaw,
        "lidar_odom": args.lidar_odom,
        "amcl_params": args.amcl_params,
        "ekf_params": args.ekf_params,
        "wheel_skid_cov": args.wheel_skid_cov,
        "patch_mu": args.patch_mu,
        "patch_mu2": args.patch_mu2,
        "wheel_mu2": args.wheel_mu2 if args.wheel_mu2 is not None else 0.45,
        "wheel_slip_lat": args.wheel_slip_lat or 0.0,
        "nav2_controller": ARM_TO_CONTROLLER.get(args.arm),
        "nav2_profile": args.nav2_profile if args.arm not in VEC_PMP_ARMS else None,
        "floor": args.floor,
        "world": args.world,
        "start_xy": [float(v) for v in plan["start"]],
        "goal_xy": [float(v) for v in plan["goal"]],
        "goal_yaw": plan["goal_yaw"],
        "plan_duration_s": round(plan["duration"], 2),
        "sim_timeout_s": round(3.0 * plan["duration"] + 60.0, 1),
        "wall_cap_s": None if wall_cap is None else round(wall_cap, 1),
    }

    # Slide zones (review item 5): the plant switches tyre compliance inside
    # them; with --scenario-delay the corrector is told the zones too.
    zones, zspec = [], ""
    if args.slide_zones:
        zones = slide_zones_for_plan(plan, args.zone_thr, args.zone_radius)
        zspec = "/".join(f"{x}@{y}@{r}" for x, y, r in zones)
        row.update(slide_zones=zones, zone_inside=args.zone_inside,
                   scenario_delay=args.scenario_delay)
        if args.scenario_delay is not None:
            args = copy.copy(args)
            extra = (f"scenario.enabled=true,scenario.delay_s={args.scenario_delay}"
                     + (f",scenario.zones={zspec}" if zspec else ""))
            args.tvlqr_params = ",".join(filter(None, [args.tvlqr_params, extra]))
            row["tvlqr_params"] = args.tvlqr_params

    # 1. fresh stack --------------------------------------------------------
    # Spawn yaw: the plan's own start heading, poses[0,2] (the npz start_xy key
    # carries no heading). --spawn-yaw-zero pins 0.0 for a flat-ground debug.
    spawn_yaw = 0.0 if args.spawn_yaw_zero else float(plan["poses"][0, 2])
    spawn = (float(plan["start"][0]), float(plan["start"][1]), spawn_yaw)
    wall_left = None if wall_deadline is None else wall_deadline - time.monotonic()
    up_ok, attempts, up_text, up_capped = bring_up_stack(
        args, args.arm, spawn, up_log, plan["map_yaml"], wall_left=wall_left)
    row["n_leaves"] = len(plan["leaves"])
    row["map_yaml"] = plan["map_yaml"] or None
    row["stack_up_attempts"] = attempts
    # fixture_up.sh's stage stamps, [[t_wall_s, stage], ...] in order.
    row["up_stages"] = [[float(t), stage.strip()] for t, stage in
                        re.findall(r"^\[fixture-up\] t\+([0-9.]+)s (.+)$", up_text, flags=re.M)]
    row["stack_up_s"] = round(time.monotonic() - t_start, 1)
    if not up_ok:
        row.update(outcome="stack-failed", stack_up_ok=False,
                   error=(f"fixture_up exceeded its wall budget (log {up_log})"
                          if up_capped else
                          f"fixture_up failed after {attempts} attempts (log {up_log})"),
                   wall_time=round(time.monotonic() - t_start, 1))
        return row
    # Per-stack cgroup counters (#28): snapshot now, diff at the end of run_one.
    cg_start = cgroup_snapshot(args.worker)
    row["cg_scope"] = cg_start["dir"] if cg_start else None
    row.update(cgroup_fields(None, None))

    # 2. terrain ------------------------------------------------------------
    t_terr = time.monotonic()
    wall_left = None if wall_deadline is None else wall_deadline - time.monotonic()
    terr = (spawn_patches(args, plan_path, patches=not args.no_terrain,
                          wall_left=wall_left)
            if not args.no_terrain or plan["leaves"] else {"ok": True, "patches": []})
    row["patches"] = terr.get("patches", [])
    row["terrain_s"] = round(time.monotonic() - t_terr, 1)
    if not terr.get("ok"):
        row.update(outcome="stack-failed", stack_up_ok=True,
                   error=f"terrain failed: {terr.get('error')}",
                   wall_time=round(time.monotonic() - t_start, 1))
        return row

    # 3. drive + score --------------------------------------------------------
    zone_emu = None
    if zspec:
        zone_log = os.path.join(args.log_dir, f"zones_{tag}.csv")
        row["zone_log"] = zone_log
        zone_emu = subprocess.Popen(
            [sys.executable, os.path.join(HERE, "slide_zones.py"), f"--zones={zspec}",
             "--inside", str(args.zone_inside), "--outside", str(args.wheel_slip_lat),
             "--world", args.world, "--model", args.model, "--log", zone_log],
            stdout=subprocess.DEVNULL, stderr=open(zone_log + ".err", "w"))
    lib_srv = None
    if args.arm == "ours-lib":
        lib_status = os.path.join(args.log_dir, f"libsrv_{tag}.json")
        lib_log = open(os.path.join(args.log_dir, f"libsrv_{tag}.log"), "w")
        lib_srv = subprocess.Popen(
            [sys.executable, os.path.join(HERE, "library_plan_server.py"),
             "--plan", plan_path, "--status", lib_status],
            stdout=lib_log, stderr=subprocess.STDOUT)
    sim_timeout = 3.0 * plan["duration"] + 60.0
    # The vec-pmp ack window must cover the PIPELINE'S PLANNING LATENCY, not
    # just reaction time: with wait_for_complete (default) the corrector
    # buffers the whole rollout before the first wheel command,
    # and that buffering takes ~(duration/0.5 s segment) x ~0.7 s wall per
    # chunk -- ~19 s of dead silence even for this 13.8 s plan. A fixed
    # 15 s window expired just before motion began, and every "retry"
    # restarted the solve-and-buffer cycle (smoke attempts 4-5). Tie the
    # window to the plan; the retry then only fires on a genuinely lost
    # publish.
    # (The ack is now the planner's action status, which arrives within a
    # second; the planning phase has its own wall cap in _drive_vec_pmp.)
    plan_scaled_ack = args.goal_ack_wait
    drv = None
    try:
        drv = CompareDriver(args.world, args.model,
                            goal_tries=args.goal_tries,
                            goal_ack_wait=plan_scaled_ack,
                            plan_wall_cap=args.plan_wall_cap,
                            record_scan=args.record_scan,
                            supervised=args.supervisor and args.arm not in VEC_PMP_ARMS,
                            follow_action=("follow_path_gmpc"
                                           if args.arm == "pmp-gmpc" and gmpc_on_nav2(args)
                                           else "follow_path"))
        drv.idle_s = args.idle_stop
        drv.worker = args.worker
        drv.run_deadline = wall_deadline
        if not drv.spin_until(lambda: drv.state["pose"] is not None, 30.0):
            row.update(outcome="stack-failed", stack_up_ok=True,
                       error=f"no ground-truth pose on {drv.topic_pose}",
                       wall_time=round(time.monotonic() - t_start, 1))
            return row
        start_gt = drv.state["pose"]
        row["start_gt"] = [round(v, 4) for v in start_gt]
        row["spawn_err"] = round(math.hypot(start_gt[0] - plan["start"][0],
                                            start_gt[1] - plan["start"][1]), 4)

        # Whatever bring-up and terrain left of the cell's wall budget bounds
        # the goal phase (planning + driving) as a whole.
        cell_left = args.cell_wall_cap - (time.monotonic() - t_start)
        follow, follow_t = None, None
        if args.arm in TIMED_PATH_ARMS:
            follow = plan["poses"]
            follow_t = np.arange(len(follow)) * plan["dt"]
        elif args.arm in PMP_PATH_ARMS:
            follow = plan_to_path(plan["poses"])
        if follow is not None:
            row["follow_path_n"] = int(len(follow))
        res = drv.send_goal(args.arm, plan["goal"], plan["goal_yaw"],
                            timeout_s=sim_timeout, path=follow, times=follow_t,
                            ref=((plan["poses"], plan["dt"]) if args.arm in PMP_PATH_ARMS
                                 and args.arm not in TIMED_PATH_ARMS else None),
                            backstop_s=max(1.0, min(args.wall_backstop, cell_left)))
        if res.get("goal_t") is None:
            # The goal never left the tool (no /clock, no action server...):
            # there is nothing to score, and the metrics below would divide by
            # or compare against None.
            row.update(outcome="stack-failed", stack_up_ok=True,
                       error=res.get("error") or "goal not sent",
                       wall_time=round(time.monotonic() - t_start, 1))
            return row
        row["stack_terminal"] = res.get("stack_terminal")
        if res.get("nav2_error_code") is not None:
            row["nav2_error_code"] = res.get("nav2_error_code")
            row["nav2_error_name"] = res.get("nav2_error_name")
        if res.get("error"):
            row["error"] = res["error"]

        st = drv.state
        goal_t = res.get("goal_t")
        drive_t0 = res.get("drive_t0", goal_t)
        end_pose = st["pose"]
        # Geometric track: XY only (the timestamp column must NOT enter the
        # length/curvature integrals -- the first smoke run "travelled" 101 m
        # standing still because t was in the polyline).
        track = [(x, y) for (t, x, y, _yaw) in st["track"] if t >= goal_t]
        travelled = polyline_length(np.array(track)) if len(track) >= 2 else 0.0
        # The full timed track, for tools/plot_compare_run.py (the row keeps
        # only scalars, and a scalar cannot show *how* an arm got stuck).
        track_path = os.path.join(args.log_dir, f"track_{tag}.npz")
        wheel = st["wheel"]
        diag = st["diag"]
        # Compressed: the per-tick diagnostics are the bulk of the file.
        # plan_poses is the LIBRARY plan the goal came from; live_plan is what
        # the stack solved and followed (empty for nav2 arms / no plan).
        np.savez_compressed(
                 track_path, track=np.array(st["track"], dtype=float),
                 wheel_t=np.array([c[0] for c in wheel], dtype=float),
                 wheel_cmd=np.array([c[1] for c in wheel], dtype=float).reshape(-1, 4),
                 diag_t=np.array([c[0] for c in diag], dtype=float),
                 diag=(np.array([c[1] for c in diag], dtype=float) if diag
                       else np.zeros((0, 16))),
                 live_plan=(st["live_plan"] if st["live_plan"] is not None
                            else np.zeros((0, 3))),
                 sup_t=np.array([c[0] for c in st["sup"]], dtype=float),
                 # nav2/gmpc layer (#42): /supervisor/state and /supervisor/retime.
                 nsup_t=np.array([c[0] for c in st["nsup"]], dtype=float),
                 nsup=(np.array([c[1] for c in st["nsup"]], dtype=float)
                       if st["nsup"] else np.zeros((0, 15))),
                 nsup_retime=np.array(st["nsup_retime"], dtype=float).reshape(-1, 2),
                 # Decision.as_array() + the node's _SUP_EXTRA counters.
                 sup=(np.array([c[1] for c in st["sup"]], dtype=float)
                      if st["sup"] else np.zeros((0, 19))),
                 # The localizer (CompareDriver._subscribe_localizer); empty
                 # when its source was absent. Column 0 is sim time.
                 amcl=_rows(st["amcl"], 8), odom=_rows(st["odom"], 7),
                 odom_filtered=_rows(st["odom_f"], 7),
                 map_odom=_rows(st["map_odom"], 5),
                 **_scan_arrays(st),
                 goal_t=goal_t, plan_poses=plan["poses"],
                 goal_xy=np.asarray(plan["goal"], dtype=float))
        row["track_path"] = track_path
        if st["sup"]:
            # Last supervisor_state: Decision fields then the node counters.
            last = st["sup"][-1][1]
            row["sup_waypoints"] = [int(last[1]), int(last[2])]
            row["sup_counts"] = dict(zip(
                ("rejoin_ok", "rejoin_fail", "rejoin_blocked", "rejoin_stale",
                 "full_replans"), [int(x) for x in last[13:18]]))
            if len(last) >= 22:
                # 2026-10-10: held off-plan episodes (SupervisorConfig
                # offplan_max_heading / offplan_hold_tail_frac).
                row["sup_counts"]["offplan_held"] = int(last[21])
            row["sup_triggers"] = int(sum(1 for _, d in st["sup"] if d[10] > 0.5))
            row["sup_stop_ticks"] = int(sum(1 for _, d in st["sup"] if d[9] > 0.5))
            if len(last) >= 21:
                # trigger_reason (node._SUP_REASONS) per tick; latched triggers
                # fire on one tick, "wall" on every stopped tick.
                names = ("", "wall", "lag", "near_wall", "offplan")
                codes = [int(d[19]) for _, d in st["sup"]]
                row["sup_reason_ticks"] = {names[c]: codes.count(c) for c in range(1, 5)
                                           if codes.count(c)}
                t0 = st["sup"][0][0]
                row["sup_offplan_t"] = [round(t - t0, 2) for t, d in st["sup"] if int(d[19]) == 4]
                row["sup_offplan_at_med"] = float(np.median([d[20] for _, d in st["sup"]]))
        if st["nsup"] or st["nsup_term"]:
            # nav2/gmpc layer (#42). /supervisor/state = Decision.as_array()
            # (same first 11 fields as the vec-pmp one) + [replans, stops,
            # replan_in_flight, applied_scale]; /supervisor/terminal = JSON.
            ns = st["nsup"]
            term = st["nsup_term"] or {}
            if ns:
                last = ns[-1][1]
                if np.isfinite(last[1]) and np.isfinite(last[2]):
                    row["sup_waypoints"] = [int(last[1]), int(last[2])]
                row["sup_triggers"] = int(sum(1 for _, d in ns if d[10] > 0.5))
                row["sup_stop_ticks"] = int(sum(1 for _, d in ns if d[9] > 0.5))
                clr = [d[7] for _, d in ns if np.isfinite(d[7])]
                row["sup_min_clearance"] = round(float(min(clr)), 4) if clr else None
            row["sup_counts"] = {k: term.get(k) for k in
                                 ("replans", "stops", "goals_sent", "retimes")}
            if term.get("ref_replans"):
                row["sup_ref_replans"] = term["ref_replans"]  # replan_source plan|pmp
            row["sup_goal_status"] = term.get("goal_status")
            row["sup_last_reason"] = term.get("last_reason")
            row["sup_n_retime"] = len(st["nsup_retime"])
            if res.get("harness_terminal") is not None:
                row["harness_terminal"] = res["harness_terminal"]
        final_err = (math.hypot(end_pose[0] - plan["goal"][0],
                                end_pose[1] - plan["goal"][1])
                     if end_pose is not None else None)
        travel_time = res.get("travel_time")

        # planner-failed is inferred from TERMINAL + NO MOTION, not from a plan
        # topic: /optimal_trajectory is silent even during solves in this
        # stack, and vector_field republishes /plan (~4 Hz) while idle, so
        # neither discriminates. A stack that reached ANY terminal state
        # (sentinel or nav2 result) without moving a metre of wheel command is
        # one whose planner never delivered a followable plan.
        if res.get("clock_stall"):
            # Not the controller's failure: the sim stopped under it.
            outcome = "stack-failed"
        elif final_err is not None and final_err <= args.tolerance:
            outcome = "arrived"
        elif res.get("wall_capped"):
            # The run's wall cap (#55), the same teardown path as a timeout:
            # the wait ended, the row is scored from what was recorded, and
            # the stack itself is still the caller's to kill.
            outcome = "wall-cap"
        elif res.get("planner_timeout"):
            outcome = "planner-timeout"
        elif res.get("timed_out") or res.get("wall_backstop"):
            outcome = "timeout"
        elif (res.get("terminal") and travelled < 0.05
              and args.arm not in PMP_PATH_ARMS and args.arm != "ours-lib"):
            # Arms fed the stored library plan have no planner to fail: a
            # terminal without motion is the controller refusing to drive
            # (job 221's first launch: collision_monitor with no scan), a
            # real failure that must be scored, so it falls through.
            outcome = "planner-failed"
        elif res.get("terminal"):
            outcome = "failed"
        else:
            # No terminal and no deadline flag: the goal never left the tool.
            outcome = "stack-failed"

        row.update(
            outcome=outcome,
            stack_up_ok=True,
            final_err=None if final_err is None else round(final_err, 4),
            end_gt=None if end_pose is None else [round(v, 4) for v in end_pose],
            path_length=round(travelled, 3),
            travel_time=None if travel_time is None else round(travel_time, 2),
            max_curvature=round(max_menger_curvature(np.array(track)), 3) if len(track) >= 3 else 0.0,
            control_energy=round(control_energy(st["wheel"], goal_t,
                                                (goal_t or 0) + (travel_time or 0.0),
                                                grid_dt=args.ctrl_grid_dt), 2),
            n_wheel_cmds=len(st["wheel"]),
            n_plan_topic_msgs=st["n_plan_paths"],
            goal_publish_tries=res.get("goal_publish_tries", 1),
            max_cross_track=(round(max(nearest_dist_to_polyline((x, y), plan["poses"][:, :2])
                                       for (x, y) in track), 4)
                             if track else None),
            **wall_contact([s for s in st["track"] if s[0] >= goal_t], plan["map_yaml"] or args.floor),
            # Over the drive phase only: sim seconds since drive_t0 per wall
            # second of that same wait.
            rtf=(round((st["sim_t"] - drive_t0) / res["drive_wall"], 3)
                 if drive_t0 is not None and st["sim_t"] is not None
                 and res.get("drive_wall") else None),
            drive_wall_s=round(res.get("drive_wall", 0.0), 1),
            drive_t0=None if drive_t0 is None else round(drive_t0, 2),
            idle_stop=bool(res.get("idle_stop")),
            clock_stall=bool(res.get("clock_stall")),
            clock_stall_utc=res.get("clock_stall_utc"),
            clock_stall_ps=res.get("clock_stall_ps"),
            clock_stall_at=res.get("clock_stall_at"),
            idle_at=res.get("idle_at"),
            idle_stop_s=args.idle_stop,
            plan_wall_s=(round(res["plan_wall_s"], 1)
                         if res.get("plan_wall_s") is not None else None),
        )
    except Exception as exc:  # noqa: BLE001 -- a crashed run is a row, not a lost one
        row.update(outcome="stack-failed", stack_up_ok=True,
                   error=f"{exc.__class__.__name__}: {exc}",
                   wall_time=round(time.monotonic() - t_start, 1))
    finally:
        if drv is not None:
            drv.close()
        if zone_emu is not None:
            zone_emu.terminate()
            try:
                zone_emu.wait(10)
            except subprocess.TimeoutExpired:
                zone_emu.kill()
            try:
                zl = np.genfromtxt(row["zone_log"], delimiter=",", names=True, ndmin=1)
                row["zone_switches"] = int(zl.size)
                row["zone_switch_fail"] = int((zl["ok"] == 0).sum()) if zl.size else 0
            except Exception:  # noqa: BLE001
                row["zone_switches"] = None
        if lib_srv is not None:
            lib_srv.terminate()
            try:
                lib_srv.wait(10)
            except subprocess.TimeoutExpired:
                lib_srv.kill()
            try:
                with open(lib_status) as fh:
                    row["libsrv"] = json.load(fh)
            except (OSError, ValueError):
                row["libsrv"] = None
        row.update(cgroup_fields(cg_start, cgroup_snapshot(args.worker)))

    row["wall_time"] = round(time.monotonic() - t_start, 1)
    # Keep the stack's own log for any run that did not arrive: fixture_up.sh
    # writes /tmp/fixture<W>.log and the next run overwrites it, which left
    # job 231's 135 mid-run stack deaths with no log at all.
    if row.get("outcome") != "arrived":
        src = f"/tmp/fixture{args.worker or ''}.log"
        if os.path.exists(src):
            import gzip
            dst = os.path.join(args.log_dir, f"fixture_{tag}.log.gz")
            try:
                with open(src, "rb") as fi, gzip.open(dst, "wb") as fo:
                    shutil.copyfileobj(fi, fo)
                row["fixture_log"] = dst
            except OSError:
                pass
    return row


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def resolve_plans(args):
    paths = []
    if args.plan:
        paths = [args.plan]
    elif args.plans:
        with open(args.plans) as fh:
            paths = [ln.strip() for ln in fh if ln.strip()]
    paths = [p.replace("__HOME__", os.path.expanduser("~")) for p in paths]
    if args.plan_dir:  # same plan ids, another template set (e.g. solved with sideslip_k)
        d = os.path.expanduser(args.plan_dir)
        paths = [os.path.join(d, os.path.basename(p)) for p in paths]
    if not paths:
        raise SystemExit("compare_run: no plans given")
    return paths


def existing_keys(path: str):
    """(plan, arm, seed) already recorded -- the resume guard."""
    keys = set()
    if not os.path.isfile(path):
        return keys
    with open(path) as fh:
        for ln in fh:
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue  # a torn last line must not un-resume the batch
            keys.add((r.get("plan"), r.get("arm"), r.get("seed")))
    return keys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", help="single plan .npz")
    ap.add_argument("--plans", help="file of plan .npz paths, one per line "
                                    "(__HOME__ is substituted)")
    ap.add_argument("--plan-dir", default="",
                    help="take each plan's file name from this directory instead "
                         "(~ is expanded): a cell-level template swap")
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--seed", type=int, default=0,
                    help="terrain seed; MUST match the campaign (soak used 0)")
    ap.add_argument("--out", required=True, help="JSONL row sink, appended to")
    ap.add_argument("--skip-from", default=None,
                    help="also skip (plan,arm,seed) present here (default: --out)")
    ap.add_argument("--worker", type=int, default=0, help="worker id; 0 = default partition")
    ap.add_argument("--tolerance", type=float, default=0.5,
                    help="arrival tolerance on ground-truth final_err [m]")
    ap.add_argument("--tries", type=int, default=3, help="stack bring-up attempts per run")
    ap.add_argument("--stack-timeout", type=float, default=120.0,
                    help="per-attempt readiness wait [wall s]")
    ap.add_argument("--idle-stop", type=float, default=30.0,
                    help="end a run whose robot has stayed within "
                         f"{IDLE_RADIUS_M} m for this many sim seconds after first "
                         "moving; recorded as idle_stop in the row (0 = off)")
    ap.add_argument("--wall-backstop", type=float, default=900.0,
                    help="wall-clock backstop on the drive phase [s], for a "
                         "sim whose /clock died")
    ap.add_argument("--plan-wall-cap", type=float, default=600.0,
                    help="`ours`: wall seconds from goal to first wheel "
                         "command before the cell is planner-timeout")
    ap.add_argument("--cell-wall-cap", type=float, default=1500.0,
                    help="wall-clock cap on a whole cell (bring-up + terrain "
                         "+ planning + driving) [s]")
    ap.add_argument("--wall-cap", type=float, default=None,
                    help="hard wall-clock cap on one plan's whole cell (#55): "
                         "every drive-phase wait ends at it with outcome "
                         "wall-cap and the bring-up/terrain subprocesses are "
                         "killed at it, so one hung unit writes its row "
                         "instead of holding a shared-queue worker. Default: "
                         "max(--cell-wall-cap, 6 x plan duration); 0 = off. The stack "
                         "itself is still killed by the caller")
    ap.add_argument("--ctrl-grid-dt", type=float, default=0.1)
    ap.add_argument("--corrector", default="tvlqr", help="vec-pmp arm's corrector")
    ap.add_argument("--wheel-bias", default="",
                    help="sim-only actuator fault for the vec-pmp arm (#27): "
                         "'fl,rl,fr,rr' command scale, e.g. 0.9,0.9,0.9,0.9")
    ap.add_argument("--localization", default="amcl")
    ap.add_argument("--record-scan", action="store_true",
                    help="also store /scan (10 Hz, float16 ranges) and the /tf_static edges in "
                         "the track npz, for scan-vs-map diagnosis of the localizer (2026-10-11)")
    ap.add_argument("--supervisor", action="store_true",
                    help="enable the supervisory layer on any arm (#41 vec-pmp, #42 nav2/gmpc)")
    ap.add_argument("--supervisor-params", default="",
                    help="SupervisorConfig overrides 'key=value,...' for the layer, e.g. "
                         "'lag_trigger=false,near_wall_trigger=false' or 'rejoin_wall_w_fp=1000'")
    ap.add_argument("--tvlqr-params", default="",
                    help="TVLQRConfig overrides 'key=value,...' for the vec-pmp arms' corrector, "
                         "e.g. 'sideslip_k=-0.33' (track D, 2026-10-08)")
    ap.add_argument("--gmpc-nav2", action="store_true",
                    help="pmp-gmpc without the layer but inside the same nav2 bring-up "
                         "the layer needs (gmpc_nav2:=true) -- C1's like-for-like 'off' cell. "
                         "Default off keeps job 221's nav_mode:=none GMPC stack.")
    ap.add_argument("--phantom-walls", action="store_true",
                    help="walls visible to the lidar but without collision "
                         "(#34); contact is then scored by wall_* row fields")
    ap.add_argument("--no-ekf-wheel-yaw", action="store_true",
                    help="EKF ignores the chi-biased wheel yaw rate (#34)")
    ap.add_argument("--lidar-odom", action="store_true",
                    help="fuse rf2o laser odometry in the EKF and drop the "
                         "wheels' yaw rate and vy=0 (#34: observe turn skid)")
    ap.add_argument("--amcl-params", default=None,
                    help="params file layered over nav2_params.yaml's amcl (#34)")
    ap.add_argument("--ekf-params", default=None,
                    help="params file layered over ekf_params.yaml (job 250)")
    ap.add_argument("--wheel-skid-cov", type=float, default=0.0,
                    help="wheel_odometry skid_cov_gain; 0 = constant covariance (job 250)")
    ap.add_argument("--nav2-profile", default="compare_static",
                    help="agx_baselines/config/nav2_profile_<name>.yaml for the nav2 arms "
                         "(costmap inflation, collision monitor); '' = stock")
    ap.add_argument("--floor", type=int, default=6, help="baked map / gz floor number")
    ap.add_argument("--world", default="ordjo_world")
    ap.add_argument("--model", default="scout_mini")
    ap.add_argument("--no-terrain", action="store_true",
                    help="skip along-path patches (flat-ground debugging)")
    ap.add_argument("--patch-mu", type=lambda v: None if v == "stock" else float(v), default=0.5,
                    help="every along-path patch is an isotropic mu=X surface, same layout "
                         "(tools/spawn_patches.py --patch-mu). DEFAULT 0.5 (~wet pavement), the lowest "
                         "swept value that still steers -- the default evaluation plant since 2026-10-12 "
                         "(user). 'stock' = the stock profiles, all at or below the wheel's mu2=0.45 "
                         "steering knee: the no-steer stress case")
    ap.add_argument("--patch-mu2", type=float, default=None,
                    help="the patches' LATERAL mu (default: = --patch-mu, isotropic). Gazebo takes the "
                         "smaller of wheel and ground per direction, so with a grippier tyre "
                         "(--wheel-mu2 above 0.5) isotropic mu 0.5 patches fall at or below the steering "
                         "knee again. 'The same tyre on a slicker floor' keeps the ratio: "
                         "--patch-mu2 = patch_mu * wheel_mu2 / 1.0 (ground mu 1.0)")
    ap.add_argument("--wheel-mu2", type=float, default=None,
                    help="tyre lateral friction (Gazebo mu2; scout_mini.launch.py wheel_mu2). Unset = "
                         "0.45, the plant of every run before 2026-10-12. The sim slides sideways ~10x "
                         "more than the real robot (k -0.33 vs -0.03 s), hence the calibration sweep")
    ap.add_argument("--wheel-slip-lat", type=float, default=None,
                    help="tyre lateral slip compliance (gz WheelSlip plugin; scout_mini.launch.py wheel_slip_lat). "
                         "Unset/0 = plugin off, pure Coulomb lateral friction: the plant of every run before "
                         "job 263, where one axle sticks and the body slides by half the wheelbase x omega. "
                         "(The URDF slip2 never reached Gazebo; job 262.)")
    ap.add_argument("--slide-zones", action="store_true",
                    help="review item 5: tyre compliance --zone-inside in discs at the plan's "
                         "|v omega| peaks (needs --wheel-slip-lat > 0, the compliance outside)")
    ap.add_argument("--zone-thr", type=float, default=0.3, help="|v omega| threshold [m/s^2]")
    ap.add_argument("--zone-radius", type=float, default=1.5, help="[m]")
    ap.add_argument("--zone-inside", type=float, default=0.02, help="compliance in a zone")
    ap.add_argument("--scenario-delay", type=float, default=None,
                    help="tell the corrector the zones; k switches this many s after a zone "
                         "change (tvlqg.ScenarioConfig). Unset: the corrector is not told")
    ap.add_argument("--goal-tries", type=int, default=3,
                    help="republish attempts if the goal is never taken "
                         "(only while nothing has reacted -- see "
                         "_drive_vec_pmp)")
    ap.add_argument("--goal-ack-wait", type=float, default=15.0,
                    help="sim seconds to wait for the goal to be taken (the "
                         "planner's action status shows a new goal) before "
                         "republishing")
    ap.add_argument("--log-dir", default="/tmp/compare_runs",
                    help="per-run stack bring-up logs")
    ap.add_argument("--spawn-yaw-zero", action="store_true",
                    help="spawn with yaw 0 instead of the plan's poses[0,2] "
                         "(flat-ground debugging only -- measured runs must "
                         "spawn as the plan assumed)")
    args = ap.parse_args()
    if args.slide_zones and not args.wheel_slip_lat:
        ap.error("--slide-zones needs --wheel-slip-lat > 0 (the WheelSlip plugin)")
    if args.scenario_delay is not None and not args.slide_zones:
        ap.error("--scenario-delay needs --slide-zones")

    os.makedirs(args.log_dir, exist_ok=True)
    plans = resolve_plans(args)
    skip = existing_keys(args.out)
    if args.skip_from and os.path.abspath(args.skip_from) != os.path.abspath(args.out):
        skip |= existing_keys(args.skip_from)

    n_made = 0
    for plan_path in plans:
        name = os.path.basename(plan_path)[:-4]
        if (name, args.arm, args.seed) in skip:
            print(f"[compare] skip {name} {args.arm} (row exists)", flush=True)
            continue
        print(f"[compare] run {name} {args.arm} worker={args.worker or 'default'}",
              flush=True)
        try:
            row = run_one(args, plan_path)
        except Exception as exc:  # noqa: BLE001 -- keep the batch alive
            row = {"plan": name, "arm": args.arm, "seed": args.seed,
                   "outcome": "stack-failed", "error": f"{exc.__class__.__name__}: {exc}"}
        # Keep the whole stack log: fixture_up.sh reuses /tmp/fixtureN.log, so
        # the next cell would overwrite the only evidence of why this one failed.
        stack_log = f"/tmp/fixture{args.worker or ''}.log"
        if os.path.isfile(stack_log):
            kept = os.path.join(args.log_dir, f"stack_w{args.worker or '0'}_{args.arm}_{name}.log")
            shutil.copyfile(stack_log, kept)
            row["stack_log"] = kept
        with open(args.out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        n_made += 1
        print(f"[compare]   -> {row.get('outcome')} final_err={row.get('final_err')} "
              f"wall={row.get('wall_time')}", flush=True)
    print(f"[compare] done: {n_made} new rows -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
