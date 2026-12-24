"""Export the Blender arena and independent, visibility-checked seven-point camera views."""

import json
import random
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_station_arena_pose import (
    MODEL,
    WIDTH,
    HEIGHT,
    PREVIEW,
    setup,
    apply_station_materials,
    arena,
    add_face_inserts,
    face_landmarks,
    set_view,
    keypoints,
)


def export_mesh(obj, slot, graph):
    evaluated = obj.evaluated_get(graph)
    mesh = evaluated.to_mesh()
    mesh.calc_loop_triangles()
    idx = np.empty(len(mesh.loop_triangles) * 3, np.int32)
    mesh.loop_triangles.foreach_get("vertices", idx)
    positions = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", positions)
    matrix = np.asarray(obj.matrix_world)
    world = positions.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    normals = np.empty(len(mesh.loop_triangles) * 3, np.float32)
    mesh.loop_triangles.foreach_get("normal", normals)
    normals = normals.reshape(-1, 3) @ np.linalg.inv(matrix[:3, :3])
    normals /= np.maximum(1e-9, np.linalg.norm(normals, axis=1, keepdims=True))
    if slot:
        attribute = np.empty_like(positions)
        mesh.attributes["shaft_radial"].data.foreach_get("vector", attribute)
        colors = attribute.reshape(-1, 3)[idx]
    else:
        palette = []
        for material in mesh.materials:
            shader = material.node_tree.nodes.get("Principled BSDF")
            color = list(shader.inputs["Base Color"].default_value[:3])
            if obj.name.startswith("Distant fixture"):
                color = [3.0, 4.0, 5.0]
            palette.append(color)
        indices = np.empty(len(mesh.loop_triangles), np.int32)
        mesh.loop_triangles.foreach_get("material_index", indices)
        colors = np.repeat(np.array(palette)[indices], 3, axis=0)
    result = np.column_stack((world[idx], np.repeat(normals, 3, axis=0), colors))
    evaluated.to_mesh_clear()
    return result.astype("f4")


def main():
    base, out = map(Path, sys.argv[sys.argv.index("--") + 1 :])
    scene, camera, units = setup(MODEL)
    apply_station_materials(units, base)
    lights = arena()
    bpy.context.view_layer.update()
    add_face_inserts()
    bpy.context.view_layer.update()
    scene.render.resolution_x, scene.render.resolution_y = WIDTH, HEIGHT
    graph = bpy.context.evaluated_depsgraph_get()
    meshes = {str(i): export_mesh(obj, i, graph) for i, obj in units.items()}
    meshes["0"] = np.vstack(
        [export_mesh(o, 0, graph) for o in scene.objects if o.type == "MESH" and o not in units.values()]
    )
    np.savez(out / "scene.npz", **meshes)
    lamps = [
        dict(
            position=list(l.location),
            power=l.data.energy,
            color=list(l.data.color),
            direction=list(l.rotation_euler.to_matrix() @ __import__("mathutils").Vector((0, 0, -1))),
        )
        for l in lights
    ]
    (out / "lights.json").write_text(json.dumps(lamps))
    landmarks = face_landmarks()
    (out / "keypoints.json").write_text(json.dumps(landmarks, indent=2))
    views = []
    for i in range(2000, 2300):
        rng = random.Random(645011 + i)
        count = (6, 6, 5, 4, 3, 2, 1, 0)[i % 8]
        installed = sorted(rng.sample(range(1, 7), count))
        for slot, obj in units.items():
            obj.hide_viewport = slot not in installed
        near = i % 10 < 7
        for attempt in range(60):
            yaw = rng.choice([-1, 1]) * rng.uniform(30, 46) if i % 2 else rng.uniform(-28, 28)
            pitch = rng.uniform(-21, 24)
            distance = rng.uniform(0.445, 0.735) if near else rng.uniform(0.83, 1.48)
            lens, roll = rng.uniform(29, 39), rng.uniform(-10, 10)
            target = (rng.uniform(-0.13, 0.13) * distance, 0.0, rng.uniform(-0.09, 0.09) * distance)
            set_view(camera, yaw, pitch, distance, lens, roll, target)
            points = keypoints(scene, camera, landmarks)
            if all(
                p["status"] == "visible"
                and 16 < p["pixel"][1] < HEIGHT - 16
                and 16 < p["pixel"][0] < WIDTH - 16
                for p in points
            ):
                break
        else:
            raise RuntimeError(f"Cannot frame view {i}")
        views.append(
            dict(
                index=i,
                split="train" if i < 2270 else "val",
                installed=installed,
                yaw=yaw,
                pitch=pitch,
                distance=distance,
                roll=roll,
                focal=lens * WIDTH / 36.0,
                world_to_camera=np.asarray(camera.matrix_world.inverted()).tolist(),
                powers=[rng.uniform(0.82, 1.18) for _ in lights],
                exposure=rng.uniform(-0.73, -0.05),
                points=points,
            )
        )
        if i % 100 == 0:
            print("Checked", i, flush=True)
    (out / "views.json").write_text(json.dumps(views))


if __name__ == "__main__":
    main()
