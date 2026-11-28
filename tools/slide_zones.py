#!/usr/bin/env python3
"""Emulator-side slide zones: switch the tyres' lateral slip compliance at runtime.

Sim only (review item 5). Inside any zone the WheelSlip plugin gets --inside, outside
--outside (job 263 calibration: 0.02 -> k = -0.344 s, 1.0 -> k = -0.105 s). Ground truth
from /world/<world>/pose/info; the switch goes through the UserCommands wheel_slip service.
Requires the fixture launched with wheel_slip_lat > 0 (plugin loaded). Writes a CSV of
switches: sim time, inside, compliance, service ok.

    tools/with-worker 13 python3 tools/slide_zones.py --zones "x,y,r;x,y,r" --log z.csv
"""
import argparse
import threading
import time

import gz.transport13 as gz_transport
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.entity_pb2 import Entity
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.msgs10.wheel_slip_parameters_cmd_pb2 import WheelSlipParametersCmd


def parse_zones(s):
    s = s.replace("@", ",").replace("/", ";")  # also the corrector's x@y@r/... form
    return [tuple(float(v) for v in z.split(",")) for z in s.split(";") if z.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zones", required=True, help="'x,y,r;...' or 'x@y@r/...' discs in the world frame [m]; pass as --zones=... (values may start with -)")
    ap.add_argument("--inside", type=float, default=0.02)
    ap.add_argument("--outside", type=float, default=1.0)
    ap.add_argument("--world", default="ordjo_world")
    ap.add_argument("--model", default="scout_mini")
    ap.add_argument("--log", required=True)
    ap.add_argument("--duration", type=float, default=3600.0, help="wall-clock lifetime [s]")
    a = ap.parse_args()
    zones = parse_zones(a.zones)

    node = gz_transport.Node()
    svc = f"/world/{a.world}/wheel_slip"
    state = {"inside": None}
    lock = threading.Lock()
    log = open(a.log, "w", buffering=1)
    log.write("t_sim,inside,compliance,ok,x,y\n")

    def send(c):
        req = WheelSlipParametersCmd()
        req.entity.name = a.model
        req.entity.type = Entity.MODEL
        req.slip_compliance_lateral = c
        req.slip_compliance_longitudinal = 0.0
        ok, rep = node.request(svc, req, WheelSlipParametersCmd, Boolean, 1000)
        return bool(ok and rep.data)

    def on_pose(msg):  # records the wanted state only; the service call is made in the main loop
        for p in msg.pose:
            if p.name == a.model:
                x, y = p.position.x, p.position.y
                inside = any((x - zx) ** 2 + (y - zy) ** 2 <= r * r for zx, zy, r in zones)
                with lock:
                    state["want"] = (inside, msg.header.stamp.sec + 1e-9 * msg.header.stamp.nsec, x, y)
                return

    if not node.subscribe(Pose_V, f"/world/{a.world}/pose/info", on_pose):
        raise SystemExit("could not subscribe to pose/info")
    t_end = time.time() + a.duration
    while time.time() < t_end:
        with lock:
            want = state.get("want")
        if want is not None and want[0] != state["inside"]:
            inside, t, x, y = want
            c = a.inside if inside else a.outside
            ok = send(c)
            log.write(f"{t:.3f},{int(inside)},{c},{int(ok)},{x:.3f},{y:.3f}\n")
            if ok:
                state["inside"] = inside
        time.sleep(0.01)

if __name__ == "__main__":
    main()
