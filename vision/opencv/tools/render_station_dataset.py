"""Render deterministic RoboMaster station fixtures using Blender's Python."""

import argparse
import json
import math
from pathlib import Path
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector


PROJECT = Path(__file__).resolve().parents[1]
MODEL = PROJECT / "model/official/stations/mining_station_blue_local.glb"
LANDMARKS = PROJECT / "model/visual_landmarks.json"
WIDTH, HEIGHT = 720, 540
REFERENCES = [
    (-29, -4, 1.03, 1.00),
    (-15, 5, 1.06, 1.00),
    (0, 0, 1.08, 1.00),
    (15, -3, 1.01, 1.00),
    (29, 5, 1.12, 1.00),
]
HOLDOUT = [
    (-25, 3, .84, .78),
    (-10, -7, 1.24, 1.08),
    (4, 8, .92, .85),
    (18, -4, 1.32, 1.18),
    (31, 5, .97, .73),
]
ALL_UNITS = tuple(range(1, 7))


def setup(model: Path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(model))
    units = {int(obj.name.rsplit("_", 1)[1]): obj for obj in bpy.context.scene.objects
             if obj.name.startswith("energy_unit_")}
    if sorted(units) != list(ALL_UNITS):
        raise ValueError("Expected separate energy_unit_01 through energy_unit_06 nodes")
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = WIDTH
    scene.render.resolution_y = HEIGHT
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.display.render_aa = "8"
    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.studio_light = "paint.sl"
    shading.color_type = "MATERIAL"
    shading.show_cavity = True
    shading.cavity_type = "BOTH"
    shading.background_type = "WORLD"
    scene.world = bpy.data.worlds.new("Background")
    scene.world.color = (.18, .19, .20)
    scene.view_settings.view_transform = "Standard"

    camera_data = bpy.data.cameras.new("Fixture camera")
    camera_data.lens = 41
    camera_data.sensor_width = 36
    camera = bpy.data.objects.new("Fixture camera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    return scene, camera, units


def project(scene, camera, xyz_mm):
    x, y, z = xyz_mm
    point = world_to_camera_view(scene, camera, Vector((x, -z, y)) / 1000)
    return [round(point.x * WIDTH, 3), round((1 - point.y) * HEIGHT, 3)]


def camera_geometry(camera):
    # Horizontal sensor fit, square pixels, no distortion in the renderer.
    focal = camera.data.lens * WIDTH / camera.data.sensor_width
    intrinsic = [[focal, 0., WIDTH / 2], [0., focal, HEIGHT / 2], [0., 0., 1.]]
    world_to_camera = camera.matrix_world.inverted()
    camera_transform = [
        [sign * world_to_camera[row][0], sign * world_to_camera[row][2],
         -sign * world_to_camera[row][1], sign * world_to_camera[row][3] * 1000]
        for row, sign in enumerate((1, -1, -1))
    ]
    return {"camera_matrix": intrinsic, "landmark_to_camera_mm": camera_transform}


def render(scene, camera, units, landmarks, output, name, view, installed, state, split):
    yaw, elevation, radius, brightness = view
    y, p = math.radians(yaw), math.radians(elevation)
    target = Vector((.015 if yaw > 0 else -.02, 0., -.035))
    camera.location = target + radius * Vector((math.sin(y) * math.cos(p),
                                               -math.cos(y) * math.cos(p), math.sin(p)))
    camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
    for number, obj in units.items():
        obj.hide_render = number not in installed
    bpy.data.objects["hub_and_mount"].hide_render = state == "background"
    scene.view_settings.exposure = math.log2(brightness)
    bpy.context.view_layer.update()
    image = output / (name + ".png")
    scene.render.filepath = str(image)
    bpy.ops.render.render(write_still=True)

    keypoints = {}
    if state != "background":
        for key in ("front_hex_corners", "rib_display_tips", "front_fastener_holes"):
            keypoints[key] = [project(scene, camera, point) for point in landmarks[key]]
        keypoints["rib_junction"] = project(scene, camera, landmarks["rib_junction"])
    return {"image": image.name, "split": split, "state": state, "installed": list(installed),
            "yaw_deg": yaw, "elevation_deg": elevation, "distance_m": radius,
            "exposure_multiplier": brightness, **camera_geometry(camera), **keypoints}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    landmarks = json.loads(LANDMARKS.read_text(encoding="utf-8"))
    scene, camera, units = setup(args.model.resolve())
    records = []
    for index, view in enumerate(REFERENCES):
        records.append(render(scene, camera, units, landmarks, output, f"reference_{index}",
                              view, (), "empty", "reference"))
    for index, view in enumerate(HOLDOUT):
        partial = (1, 3, 5) if index % 2 == 0 else (2, 4, 6)
        for state, installed in (("full", ALL_UNITS), ("partial", partial), ("empty", ())):
            records.append(render(scene, camera, units, landmarks, output, f"holdout_{index}_{state}",
                                  view, installed, state, "holdout"))
    for index in (0, 2, 4):
        records.append(render(scene, camera, units, landmarks, output, f"background_{index}",
                              HOLDOUT[index], (), "background", "holdout"))
    (output / "annotations.json").write_text(
        json.dumps({"image_size": [WIDTH, HEIGHT], "images": records}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
