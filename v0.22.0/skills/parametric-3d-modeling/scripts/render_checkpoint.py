"""Render an STL or GLB checkpoint using Blender, optionally with a fixed frame."""

import argparse
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector


DIRECTIONS = {
    "iso": (2.5, -3.2, 2.3),
    "front": (0, -1, 0),
    "side": (1, 0, 0),
    "top": (0, 0, 1),
}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path, help="Destination PNG")
    parser.add_argument("--view", choices=DIRECTIONS, default="iso")
    parser.add_argument("--size", type=int, default=720)
    parser.add_argument("--bounds", type=float, nargs=6, metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"),
                        help="Shared framing bounds in STL coordinates")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if not args.model.is_file():
        parser.error("Input model does not exist")
    if args.output.suffix.lower() != ".png":
        parser.error("Output must have a .png extension")
    if not 128 <= args.size <= 2048:
        parser.error("--size must be between 128 and 2048 pixels")
    if args.bounds and (not all(math.isfinite(value) for value in args.bounds)
                        or any(lo > hi for lo, hi in zip(args.bounds[:3], args.bounds[3:]))
                        or args.bounds[:3] == args.bounds[3:]):
        parser.error("--bounds must be finite, ordered, and have a nonzero span")
    return args


def import_model(path):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    suffix = path.suffix.lower()
    if suffix == ".glb":
        bpy.ops.import_scene.gltf(filepath=str(path.resolve()))
    elif suffix == ".stl":
        bpy.ops.wm.stl_import(filepath=str(path.resolve()), use_mesh_validate=True)
    else:
        raise ValueError("Input model must be STL or GLB")
    objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH" and obj.data.polygons]
    if not objects:
        raise ValueError("Input model contains no renderable mesh")
    corners = [obj.matrix_world @ Vector(corner) for obj in objects for corner in obj.bound_box]
    lower = Vector(min(point[axis] for point in corners) for axis in range(3))
    upper = Vector(max(point[axis] for point in corners) for axis in range(3))
    if not all(math.isfinite(value) for value in (*lower, *upper)) or (upper - lower).length == 0:
        raise ValueError("Model bounds are invalid or degenerate")
    return lower, upper


def render(args):
    lower, upper = import_model(args.model)
    if args.bounds:
        frame_min, frame_max = Vector(args.bounds[:3]), Vector(args.bounds[3:])
        epsilon = (frame_max - frame_min).length * 1e-6
        if any(lo < left - epsilon or hi > right + epsilon
               for lo, hi, left, right in zip(lower, upper, frame_min, frame_max)):
            raise ValueError("Checkpoint extends outside the shared frame; supply bounds that contain all stages")
        lower, upper = frame_min, frame_max

    center = (lower + upper) / 2
    span = (upper - lower).length
    direction = Vector(DIRECTIONS[args.view]).normalized()
    camera_data = bpy.data.cameras.new("Checkpoint Camera")
    camera = bpy.data.objects.new("Checkpoint Camera", camera_data)
    scene = bpy.context.scene
    scene.collection.objects.link(camera)
    camera.location = center + direction * span * 2
    camera.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = span * 1.06
    camera_data.clip_start = max(span * 0.001, 1e-5)
    camera_data.clip_end = max(span * 8, camera_data.clip_start * 2)
    scene.camera = camera

    scene.render.engine = "BLENDER_WORKBENCH"
    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.color_type = "MATERIAL" if args.model.suffix.lower() == ".glb" else "SINGLE"
    shading.single_color = (0.25, 0.65, 0.72)
    shading.background_type = "WORLD"
    scene.world.color = (0.035, 0.045, 0.065)
    shading.show_cavity = True
    shading.cavity_type = "BOTH"
    scene.render.resolution_x = args.size
    scene.render.resolution_y = args.size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(args.output.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.render.render(write_still=True)
    if not args.output.is_file() or args.output.stat().st_size == 0:
        raise RuntimeError("Blender did not write the preview")


if __name__ == "__main__":
    render(arguments())
