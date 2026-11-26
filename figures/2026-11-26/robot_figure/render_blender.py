"""Headless Blender render of scout_mini.glb (from assemble.py).
blender -b --python figures/2026-11-26/robot_figure/render_blender.py"""
import math, os
import bpy
from mathutils import Vector
OUT = os.path.dirname(os.path.abspath(__file__))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=os.path.join(OUT, "scout_mini.glb"))
COL = {"base": (0.16, 0.16, 0.18), "box": (0.85, 0.85, 0.85), "lidar": (0.12, 0.43, 0.78),
       "monitor": (0.27, 0.27, 0.29), "wheel": (0.06, 0.06, 0.06)}
for ob in bpy.context.scene.objects:
    if ob.type != "MESH":
        continue
    key = next(k for k in COL if ob.name.startswith(k))
    mat = bpy.data.materials.new(key + "_mat"); mat.use_nodes = True
    b = mat.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*COL[key], 1); b.inputs["Roughness"].default_value = 0.55
    ob.data.materials.clear(); ob.data.materials.append(mat)
# glTF is Y-up; the importer converts to Blender Z-up, so URDF x/y/z are Blender x/y/z.
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); bpy.context.scene.collection.objects.link(cam)
cam.data.lens = 70
pos = Vector((1.55, -1.25, 0.95)); cam.location = pos
cam.rotation_euler = (Vector((0, 0, 0.05)) - pos).to_track_quat("-Z", "Y").to_euler()
bpy.context.scene.camera = cam
for rot, energy in [((math.radians(50), 0, math.radians(30)), 2.2), ((math.radians(70), 0, math.radians(200)), 0.8)]:
    l = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")); l.data.energy = energy
    l.rotation_euler = rot; bpy.context.scene.collection.objects.link(l)
w = bpy.data.worlds.new("w"); w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.35
bpy.context.scene.world = w
s = bpy.context.scene
s.render.engine = "CYCLES"; s.cycles.device = "CPU"; s.cycles.samples = 96
s.render.resolution_x, s.render.resolution_y = 1400, 1050
s.render.film_transparent = True
s.view_settings.view_transform = "Standard"
s.render.filepath = os.path.join(OUT, "scout_render.png")
bpy.ops.render.render(write_still=True)
