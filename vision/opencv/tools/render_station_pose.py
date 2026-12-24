"""Render seven station front-face keypoints and camera truth in headless Blender."""
import argparse
import json
import math
from pathlib import Path
import random
import sys
import tempfile

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_station_dataset import HEIGHT, LANDMARKS, MODEL, WIDTH, camera_geometry, project, setup
from station_pose_labels import FACE_NAMES, dataset_yaml, face_box, yolo_label

SPLITS = ("train", "val", "test")
W, H = WIDTH, HEIGHT


def world(mm):
    return Vector((mm[0], -mm[2], mm[1])) / 1000


def face_landmarks():
    data = json.loads(LANDMARKS.read_text())
    xyz = [*data["front_hex_corners"], data["rib_junction"]]
    names = [f"face_{name}" for name in data["front_hex_order"]] + ["rib_junction"]
    if tuple(names) != FACE_NAMES:
        raise ValueError("Unexpected CAD face landmark order")
    return [{"name": name, "xyz_mm": point} for name, point in zip(names, xyz)]


def block():
    bpy.ops.mesh.primitive_cube_add(size=2)
    obj = bpy.context.object
    obj.name = "Foreground occluder"
    material = bpy.data.materials.new("Occluder")
    obj.data.materials.append(material)
    return obj


def render(scene, path):
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def visible_box(scene, mask_path):
    shading = scene.display.shading
    world_color = tuple(scene.world.color)
    exposure = scene.view_settings.exposure
    shading.color_type = "OBJECT"
    shading.light = "FLAT"
    shading.show_cavity = False
    scene.world.color = (0., 0., 0.)
    scene.view_settings.exposure = 0
    scene.render.image_settings.file_format = "PNG"
    scene.display.render_aa = "OFF"
    render(scene, mask_path)
    image = bpy.data.images.load(str(mask_path), check_existing=False)
    pixels = np.empty(W * H * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    mask = pixels.reshape(H, W, 4)[::-1, :, 0] > .55
    yy, xx = np.where(mask)
    scene.display.render_aa = "5"
    scene.render.image_settings.file_format = "JPEG"
    scene.world.color = world_color
    scene.view_settings.exposure = exposure
    shading.color_type = "MATERIAL"
    shading.light = "STUDIO"
    shading.show_cavity = True
    if len(xx) < 600:
        return None
    box = [int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1)]
    return box if min(box[2]-box[0], box[3]-box[1]) >= 25 else None


def sample_points(scene, camera, landmarks, installed, geometry, blocker, absent):
    origin = camera.matrix_world.translation
    result = []
    active = [row for slot, row in geometry.items()
              if slot in installed or slot == -1 or (slot == 0 and not absent)]
    if not blocker.hide_render:
        active.append((blocker, None))
    for item in landmarks:
        pos = world(item["xyz_mm"])
        px = project(scene, camera, item["xyz_mm"])
        if absent:
            status = "absent"
        elif (camera.matrix_world.inverted() @ pos).z >= 0 or not (0 <= px[0] < W and 0 <= px[1] < H):
            status = "outside"
        else:
            direction = (pos-origin).normalized()
            distance = (pos-origin).length
            status = "visible"
            for obj, tree in active:
                inverse = obj.matrix_world.inverted()
                local = inverse.to_3x3() @ direction
                if tree is None:
                    ok, hit, _, _ = obj.ray_cast(inverse @ origin, local)
                    if not ok:
                        continue
                else:
                    hit, _, _, _ = tree.ray_cast(inverse @ origin, local, distance+.03)
                    if hit is None:
                        continue
                if (obj.matrix_world @ hit-origin).length < distance-.004:
                    status = "occluded"
                    break
        result.append({"pixel": px, "status": status})
    return result


def configure(scene, camera, units, occluder, rng, index):
    yaw = rng.uniform(-42, 42)
    pitch = rng.uniform(-13, 15)
    near = index % 5 in (2, 3)
    distance = rng.uniform(.64, .99) if near else rng.uniform(1.0, 2.25)
    target = Vector((rng.uniform(-.11, .11) if near else rng.uniform(-.045,.045), 0.,
                     rng.uniform(-.22, .12) if near else rng.uniform(-.10, .04)))
    y, p = math.radians(yaw), math.radians(pitch)
    camera.location = target + distance * Vector((math.sin(y)*math.cos(p), -math.cos(y)*math.cos(p), math.sin(p)))
    rotation = (target-camera.location).to_track_quat("-Z", "Y").to_euler()
    rotation.rotate_axis("Z", math.radians(rng.uniform(-10., 10.)))
    camera.rotation_euler = rotation
    camera.data.lens = rng.uniform(34, 47)
    exposure = rng.uniform(-2.7, .35)
    scene.view_settings.exposure = exposure
    scene.world.color = tuple(rng.uniform(.025, .23) for _ in range(3))
    scene.display.shading.studio_light = rng.choice(("paint.sl", "basic.sl", "outdoor.sl"))
    # The GLB provides individual geometry for all six removable units.
    absent = index % 10 == 0
    partial = index % 5 == 1
    if absent or index % 10 == 6:
        installed = set()
    elif partial:
        installed = set(rng.sample(list(units), rng.randint(2, 5)))
    else:
        installed = set(units)
    bpy.data.objects["hub_and_mount"].hide_render = absent
    for slot, obj in units.items():
        obj.hide_render = slot not in installed
    for name, obj in [("hub_and_mount", bpy.data.objects["hub_and_mount"]), *[(f"unit_{s}", u) for s,u in units.items()]]:
        # Separate diffuse colors from the object colors used in the mask pass.
        intensity = rng.uniform(.055, .23) if name == "hub_and_mount" else rng.uniform(.15, .5)
        obj.data.materials[0].diffuse_color = (intensity * rng.uniform(.72,1.1), intensity, intensity*rng.uniform(.8,1.36), 1.)
    occluder.hide_render = index % 4 not in (2, 3) or absent
    bpy.context.view_layer.update()
    if not occluder.hide_render:
        depth = distance * rng.uniform(.31,.56)
        size = (rng.uniform(.09,.22),rng.uniform(.07,.21))
        occluder.location = camera.matrix_world @ Vector((rng.choice((-1,1))*rng.uniform(.04,size[0]*1.35),
                                                         rng.uniform(-size[1], .06),-depth))
        occluder.rotation_euler = rotation
        occluder.scale = (*size, .015)
        gray = rng.uniform(.024,.34)
        occluder.data.materials[0].diffuse_color = (gray*.92,gray,gray*1.08,1.)
    bpy.context.view_layer.update()
    return installed, absent, dict(yaw=yaw, pitch=pitch, distance_m=distance, exposure_ev=exposure,
                                  near=near, occlusion=not occluder.hide_render, installed=sorted(installed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--counts", type=int, nargs=3, default=(320,40,40))
    parser.add_argument("--seed", type=int, default=4107)
    parser.add_argument("--shard", type=int, nargs=2, metavar=("INDEX","TOTAL"), default=(0,1))
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    if any(c < 1 for c in args.counts) or not 0 <= args.shard[0] < args.shard[1]:
        parser.error("positive counts and a valid shard index are required")
    out = args.out.resolve()
    scene, camera, units = setup(MODEL)
    occluder = block()
    geometry = {**units, 0:bpy.data.objects["hub_and_mount"], -1:bpy.data.objects["base_and_support"]}
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    trees = {slot:BVHTree.FromObject(obj,depsgraph) for slot,obj in geometry.items()}
    geometry = {slot:(obj, trees[slot]) for slot,obj in geometry.items()}
    landmarks = face_landmarks()
    for slot,(obj,_) in geometry.items():
        obj.color = (1.,0.,0.,1.) if slot >= 0 else (0.,0.,0.,1.)
    for obj in units.values():
        obj.data.materials[0] = obj.data.materials[0].copy()
    occluder.color=(0.,0.,0.,1.)
    scene.render.image_settings.quality=90
    scene.display.render_aa="5"
    scene.render.threads_mode="FIXED"
    scene.render.threads=2
    out.mkdir(parents=True,exist_ok=True)
    if args.shard[0] == 0:
        (out/"keypoints.json").write_text(json.dumps(landmarks,indent=2))
        (out/"data.yaml").write_text(dataset_yaml())
    with tempfile.TemporaryDirectory() as tmp:
        for split_i,(split,count) in enumerate(zip(SPLITS,args.counts)):
            for folder in ("images","labels","meta"):
                (out/folder/split).mkdir(parents=True, exist_ok=True)
            for i in range(args.shard[0], count, args.shard[1]):
                name=f"{split}_{i:04}"
                meta=out/"meta"/split/f"{name}.json"
                if meta.exists():
                    continue
                seed=args.seed+split_i*1000003+i
                installed, absent, params=configure(scene,camera,units,occluder,random.Random(seed),i)
                anns=sample_points(scene,camera,landmarks,installed,geometry,occluder,absent)
                silhouette = visible_box(scene, Path(tmp) / "mask.png")
                if silhouette is not None:
                    for item in anns:
                        x, y = item["pixel"]
                        if item["status"] == "visible" and not (silhouette[0]-3 <= x <= silhouette[2]+3
                                                                and silhouette[1]-3 <= y <= silhouette[3]+3):
                            item["status"] = "occluded"
                box = face_box(anns, W, H, target_visible=silhouette is not None)
                image=out/"images"/split/f"{name}.jpg"
                render(scene,image)
                (out/"labels"/split/f"{name}.txt").write_text(yolo_label(box, anns, W, H))
                metadata = dict(seed=seed, image=image.relative_to(out).as_posix(), bbox_px=box,
                                points=anns, target="front_face", **params, **camera_geometry(camera))
                temporary = meta.with_suffix(".new")
                temporary.write_text(json.dumps(metadata))
                temporary.replace(meta)
if __name__=="__main__":
    main()
