"""Render the input data for the notebooks from a 3D model, in Blender (headless).

    blender -b --factory-startup -P tools/render_turntable.py -- MODEL.gltf OUT_DIR [check|photos|video|all]

- photos: four views (front, back, left, right) as RGBA PNG with a transparent background,
  the "photos of the figurine" for notebooks 1 and 3 and the input for TripoSplat.
- video:  an orbit video (two turns in a spiral, low to high) on a plain grey background,
  the input for the structure-from-motion step (COLMAP) and 3DGS training.
- check:  four small views, to see which way the model faces.

The object is centred and scaled to a height of 1 m; the front looks towards -Y.
"""

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
MODEL, OUT = Path(argv[0]), Path(argv[1])
MODE = argv[2] if len(argv) > 2 else "all"
YAW = float(argv[3]) if len(argv) > 3 else 0.0  # extra rotation (degrees) if the model's front is not -Y
OUT.mkdir(parents=True, exist_ok=True)

GREY = (0.16, 0.16, 0.16)
FPS, SECONDS, VIDEO_SIZE = 30, 10, 1080


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Base Contrast"
    world = bpy.data.worlds.new("world")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (*GREY, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.5
    return scene


def load_model():
    bpy.ops.import_scene.gltf(filepath=str(MODEL))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    root = bpy.data.objects.new("root", None)
    bpy.context.scene.collection.objects.link(root)
    for o in bpy.context.scene.objects:
        if o.parent is None and o is not root:
            o.parent = root
    bpy.context.view_layer.update()
    pts = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
    lo = Vector([min(p[i] for p in pts) for i in range(3)])
    hi = Vector([max(p[i] for p in pts) for i in range(3)])
    s = 1.0 / (hi.z - lo.z)
    centre = (lo + hi) / 2
    # Scale to 1 m high, centre in x/y, base on z = 0, then turn the front towards -Y.
    root.scale = (s, s, s)
    root.location = (-centre.x * s, -centre.y * s, -lo.z * s)
    bpy.context.view_layer.update()
    pivot = bpy.data.objects.new("pivot", None)
    bpy.context.scene.collection.objects.link(pivot)
    root.parent = pivot
    pivot.rotation_euler.z = math.radians(YAW)
    return max(hi.x - lo.x, hi.y - lo.y) * s  # footprint, for the camera distance


def lights():
    def area(name, loc, energy, size):
        data = bpy.data.lights.new(name, "AREA")
        data.energy, data.size = energy, size
        obj = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(obj)
        obj.location = loc
        direction = Vector((0, 0, 0.45)) - Vector(loc)
        obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    area("key", (-2.2, -2.6, 2.6), 420, 2.0)
    area("fill", (2.6, -1.8, 1.4), 120, 3.0)
    area("rim", (0.5, 2.8, 2.4), 300, 2.0)
    area("top", (0, 0, 3.5), 80, 3.0)


def camera(lens=50):
    data = bpy.data.cameras.new("cam")
    data.lens = lens
    cam = bpy.data.objects.new("cam", data)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    target = bpy.data.objects.new("target", None)
    bpy.context.scene.collection.objects.link(target)
    target.location = (0, 0, 0.5)
    track = cam.constraints.new("TRACK_TO")
    track.target, track.track_axis, track.up_axis = target, "TRACK_NEGATIVE_Z", "UP_Y"
    return cam


def place(cam, azimuth_deg, elevation_deg, dist):
    """azimuth 0 = in front of the object (on -Y), 90 = on its left side (+X seen from the front)."""
    a, e = math.radians(azimuth_deg), math.radians(elevation_deg)
    cam.location = (dist * math.cos(e) * math.sin(a), -dist * math.cos(e) * math.cos(a), 0.5 + dist * math.sin(e))


def render_still(scene, path, w, h, transparent):
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.render.film_transparent = transparent
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA" if transparent else "RGB"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


scene = reset()
footprint = load_model()
lights()
cam = camera()
dist = 1.7 + footprint

if MODE in ("check",):
    for name, az in (("front", 0), ("left", 90), ("back", 180), ("right", 270)):
        place(cam, az, 10, dist)
        render_still(scene, OUT / f"check_{name}.png", 384, 512, False)

if MODE in ("photos", "all"):
    for name, az in (("front", 0), ("left", 90), ("back", 180), ("right", 270)):
        place(cam, az, 8, dist)
        render_still(scene, OUT / f"{name}.png", 1536, 2048, True)

if MODE in ("video", "all"):
    frames = FPS * SECONDS
    scene.render.resolution_x = scene.render.resolution_y = VIDEO_SIZE
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.frame_start, scene.frame_end = 1, frames
    scene.render.fps = FPS
    for f in range(frames):
        t = f / frames
        place(cam, 720 * t, 5 + 40 * t, dist)  # two turns, from 5° to 45° above the horizon
        cam.keyframe_insert("location", frame=f + 1)
    frames_dir = OUT / "frames"
    frames_dir.mkdir(exist_ok=True)
    scene.render.filepath = str(frames_dir / "f_####")
    bpy.ops.render.render(animation=True)
    print("FRAMES_DONE", frames_dir)
