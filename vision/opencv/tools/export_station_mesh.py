"""Export a compact, component-labelled raster mesh from the official station GLB."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import bpy
import bmesh
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]


def vertices_and_faces(obj, target):
    mesh = obj.data
    welded = bmesh.new()
    welded.from_mesh(mesh)
    bmesh.ops.remove_doubles(welded, verts=list(welded.verts), dist=1e-6)
    welded.to_mesh(mesh)
    welded.free()
    mesh.update()
    if len(mesh.polygons) > target:
        decimate = obj.modifiers.new("Raster mesh", "DECIMATE")
        decimate.ratio = target / len(mesh.polygons)
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    evaluated.calc_loop_triangles()
    position = np.empty(len(evaluated.vertices) * 3, np.float32)
    evaluated.vertices.foreach_get("co", position)
    world = np.asarray(obj.matrix_world, dtype=np.float32)
    position = position.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
    station = position[:, (0, 2, 1)] * np.float32([1000, 1000, -1000])
    indices = np.empty(len(evaluated.loop_triangles) * 3, np.int32)
    evaluated.loop_triangles.foreach_get("vertices", indices)
    return station, indices.reshape(-1, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROJECT / "model/official/stations/mining_station_blue_local.glb")
    parser.add_argument("--output", type=Path, default=PROJECT / "model/station_raster_mesh.npz")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.input.resolve()))
    parts = [(f"energy_unit_{slot:02}", slot, 2300) for slot in range(1, 7)]
    parts += [("hub_and_mount", 7, 15000), ("base_and_support", 8, 700)]
    arrays = {}
    for name, slot, target in parts:
        vertices, triangles = vertices_and_faces(bpy.data.objects[name], target)
        arrays[f"vertices_{slot}"] = vertices
        arrays[f"faces_{slot}"] = triangles
        print(f"{name}: {len(vertices)} vertices, {len(triangles)} triangles", flush=True)
    np.savez_compressed(args.output, **arrays)


if __name__ == "__main__":
    main()
