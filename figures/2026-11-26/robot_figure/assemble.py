"""Assemble the Scout Mini visual meshes with the scout_mini.xacro transforms into one GLB for Blender.
.venv/bin/python figures/2026-11-26/robot_figure/assemble.py  (needs trimesh + pycollada)"""
import os
import numpy as np
import trimesh
from trimesh.transformations import euler_matrix, translation_matrix
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
M = os.path.join(R, "src/scout_ros2/scout_description/meshes")
OUT = os.path.dirname(os.path.abspath(__file__))
PI = np.pi
WB, TR, WZ = 0.463951, 0.416503, -0.100998


def T(xyz, rpy):
    return translation_matrix(xyz) @ euler_matrix(*rpy, axes="sxyz")


def load(f):
    m = trimesh.load(os.path.join(M, f), force="mesh")
    return m


parts = []
base = load("scout_mini_base_link2.dae"); base.apply_transform(T([0, 0, 0], [PI / 2, 0, -PI / 2]))
parts.append(("base", base, [40, 40, 45, 255]))
box_T = T([0, 0, 0.055], [0, 0, 0])
box = load("box-parts/box.stl"); box.apply_transform(box_T); parts.append(("box", box, [225, 225, 225, 255]))
lid = load("box-parts/lidar.stl"); lid.apply_transform(box_T @ T([0.015732, -0.001804, 0.200816], [0, 0, 0]))
parts.append(("lidar", lid, [30, 110, 200, 255]))
mon = load("box-parts/monitor.stl"); mon.apply_transform(box_T @ T([-0.088892, -0.001255, 0.101303], [0, 0, 0]))
parts.append(("monitor", mon, [70, 70, 75, 255]))
for name, x, y, r in [("fl", WB / 2, TR / 2, -PI / 2), ("rl", -WB / 2, TR / 2, -PI / 2),
                      ("fr", WB / 2, -TR / 2, PI / 2), ("rr", -WB / 2, -TR / 2, PI / 2)]:
    w = load("wheel.dae"); w.apply_transform(T([x, y, WZ], [r, 0, 0])); parts.append(("wheel_" + name, w, [25, 25, 25, 255]))
sc = trimesh.Scene()
for name, m, col in parts:
    m.visual = trimesh.visual.ColorVisuals(m, face_colors=col)
    sc.add_geometry(m, node_name=name)
    print(name, m.bounds.round(3).tolist())
# glTF is Y-up: store (x, z, -y) so that Blender's import (x, y, z) -> (x, -z, y) gives back the URDF axes.
sc.apply_transform(euler_matrix(-PI / 2, 0, 0, axes="sxyz"))
sc.export(os.path.join(OUT, "scout_mini.glb"))
print("all", sc.bounds.round(3).tolist())
