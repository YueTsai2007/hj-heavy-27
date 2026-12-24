"""Render a repeatable tracking sequence with dim exposure and physical occluders."""

import argparse
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_station_dataset import HEIGHT, LANDMARKS, MODEL, WIDTH, camera_geometry, project, setup


FPS = 20
FRAME_COUNT = 100


def blocker():
    bpy.ops.mesh.primitive_plane_add(size=2)
    plane = bpy.context.object
    plane.name = "Foreground obstruction"
    material = bpy.data.materials.new("Dark matte obstruction")
    material.diffuse_color = (.026, .031, .039, 1.)
    plane.data.materials.append(material)
    return plane


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    output = args.output.resolve()
    frames = output / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    landmarks = json.loads(LANDMARKS.read_text(encoding="utf-8"))
    scene, camera, _ = setup(MODEL)
    scene.display.render_aa = "5"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 3
    scene.render.fps = FPS
    scene.world.color = (.035, .044, .055)
    occluder = blocker()
    records = []

    for index in range(FRAME_COUNT):
        t = max(0., (index - 17) / (FRAME_COUNT - 18))
        travel = (1 - math.cos(math.pi * t)) / 2
        yaw = math.radians(-13 + 38 * travel)
        target = Vector((-.016 + .034 * travel, 0., -.034))
        camera.location = target + (1.14 - .22 * travel) * Vector((math.sin(yaw), -math.cos(yaw), .065))
        camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()

        exposure = -1.45 - .83 * travel - .22 * math.sin(math.pi * 3 * t) ** 2
        scene.view_settings.exposure = exposure
        scene.frame_set(index)
        bpy.context.view_layer.update()
        junction = project(scene, camera, landmarks["rib_junction"])
        cx, cy = junction
        mode, rect = "visible", None
        if 28 <= index < 53:
            mode = "partial"
            border = cx - 48 + 53 * math.sin(math.pi * (index - 28) / 48)
            rect = (42, cy - 112, border, cy + 136)
        elif 53 <= index < 58 or 75 <= index < 87:
            mode, rect = "full", (0, 0, WIDTH, HEIGHT)
        occluder.hide_render = rect is None
        if rect is not None:
            left, top, right, bottom = rect
            focal = camera.data.lens * WIDTH / camera.data.sensor_width
            depth = .43
            local = Vector((((left + right) / 2 - WIDTH / 2) * depth / focal,
                            (HEIGHT / 2 - (top + bottom) / 2) * depth / focal, -depth))
            occluder.location = camera.matrix_world @ local
            occluder.rotation_euler = camera.rotation_euler
            occluder.scale = ((right - left + 2) * depth / (2 * focal),
                              (bottom - top + 2) * depth / (2 * focal), 1.)
        image = frames / f"{index:04}.png"
        if not image.exists():
            scene.render.filepath = str(image)
            bpy.ops.render.render(write_still=True)
        records.append({
            "frame": index, "time_s": index / FPS, "exposure_ev": exposure,
            "occlusion": mode, "occluder_rect_px": rect, "rib_junction": junction,
            **camera_geometry(camera),
        })
    (output / "ground_truth.json").write_text(
        json.dumps({"fps": FPS, "image_size": [WIDTH, HEIGHT], "frames": records}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
