"""Render arena-style station images and the seven CAD face landmarks."""
import argparse
import json
import math
from pathlib import Path
import random
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_station_dataset import LANDMARKS, MODEL, setup
from render_station_pose import face_landmarks, world
from station_pose_labels import dataset_yaml, face_box, yolo_label

WIDTH, HEIGHT = 960, 444
PREVIEW = (
    (-6, 4, 1.24, 6), (-6, 6, 1.04, 6), (-7, 11, .66, 6),
    (-23, 7, .86, 4), (29, -9, .78, 2), (-10, 3, .56, 0),
)


def surface(name, color, roughness, metal=0., texture=False):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    shader = nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1.)
    shader.inputs["Metallic"].default_value = metal
    shader.inputs["Roughness"].default_value = roughness
    if texture:
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 58.
        noise.inputs["Detail"].default_value = 2.
        texcoord = nodes.new("ShaderNodeTexCoord")
        links = material.node_tree.links
        links.new(texcoord.outputs["Object"], noise.inputs["Vector"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = .18
        bump.inputs["Distance"].default_value = .004
        links.new(noise.outputs["Fac"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], shader.inputs["Normal"])
    return material


def matte_plastic(name, color, roughness=.64):
    material = surface(name, color, roughness)
    shader = material.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Specular IOR Level"].default_value = .06
    return material


def load_materialled_base(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    base = [obj for obj in set(bpy.data.objects) - before if obj.type == "MESH"]
    if len(base) != 1:
        raise ValueError("Expected the supplied materialled station base GLB")
    coord = json.loads(LANDMARKS.read_text())["coordinate_system"]
    x, y, z = coord["glb_scene_origin_m"]
    to_station = Matrix(((0, 0, 1, -y), (-1, 0, 0, x), (0, -1, 0, -z), (0, 0, 0, 1)))
    base[0].matrix_world = to_station @ base[0].matrix_world
    for name in ("hub_and_mount", "base_and_support"):
        bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)
    # Keep the authored material assignments. Fit the painted support's finish
    # to the darker arena installation visible in the match footage.
    for material in set(base[0].data.materials):
        shader = material.node_tree.nodes.get("Principled BSDF") if material.use_nodes else None
        if shader is None:
            continue
        color = shader.inputs["Base Color"]
        if not color.is_linked and min(color.default_value[:3]) > .32:
            color.default_value = (*[v * .012 for v in color.default_value[:3]], 1.)
        shader.inputs["Metallic"].default_value = 0.
        shader.inputs["Roughness"].default_value = .62
        shader.inputs["Specular IOR Level"].default_value = .07
    base_mesh = base[0]
    panel = matte_plastic("Front plate black polymer", (.0020, .0022, .0026), .68)
    housing = matte_plastic("Dark molded shell around front plate", (.008, .009, .012))
    top = matte_plastic("Gray molded top shoulder", (.10, .107, .126), .52)
    authored_slots = len(base_mesh.data.materials)
    for material in (panel, housing, top):
        base_mesh.data.materials.append(material)
    for face in base_mesh.data.polygons:
        u, depth, height = base_mesh.matrix_world @ face.center
        if depth < .016 and abs(height) <= .067 and abs(u) <= .077 - .57*abs(height):
            face.material_index = authored_slots
        elif -.018 < depth < .102 and .075 < height < .117 and abs(u) < .082:
            face.material_index = authored_slots + 2
        elif -.025 < depth < .112 and abs(height) < .112 and abs(u) < .128:
            face.material_index = authored_slots + 1
        elif depth > .13 and height > .13:
            face.material_index = authored_slots + 1
    return authored_slots


def apply_station_materials(units, base_glb):
    # This CAD export has one flat material per assembly. Use part coordinates
    # to separate the silver-gray plastic body from its black collar and cap.
    material = matte_plastic("Energy unit two-tone molded plastic", (.012, .014, .016), .68)
    nodes, links = material.node_tree.nodes, material.node_tree.links
    shader = nodes.get("Principled BSDF")
    shader.inputs["Specular IOR Level"].default_value = 0.
    axial_position = nodes.new("ShaderNodeAttribute")
    axial_position.attribute_name = "unit_axial_fraction"
    colors = nodes.new("ShaderNodeValToRGB")
    ramp = colors.color_ramp
    black = (.009, .010, .013, 1.)
    gray = (.20, .21, .235, 1.)
    ramp.elements[0].position, ramp.elements[0].color = 33. / 150., black
    ramp.elements[1].position, ramp.elements[1].color = 112. / 150., black
    ramp.elements.new(35. / 150.).color = gray
    ramp.elements.new(109. / 150.).color = gray
    links.new(axial_position.outputs["Fac"], colors.inputs["Fac"])
    # Black molded ribs run lengthwise between six light gray panels.
    direction = nodes.new("ShaderNodeAttribute")
    direction.attribute_name = "shaft_radial"
    split = nodes.new("ShaderNodeSeparateXYZ")
    links.new(direction.outputs["Vector"], split.inputs[0])
    angle = nodes.new("ShaderNodeMath")
    angle.operation = "ARCTAN2"
    links.new(split.outputs["X"], angle.inputs[0])
    links.new(split.outputs["Z"], angle.inputs[1])
    previous = angle
    for operation, value in (("MULTIPLY", 6.), ("COSINE", 0.), ("GREATER_THAN", .77)):
        node = nodes.new("ShaderNodeMath")
        node.operation = operation
        links.new(previous.outputs[0], node.inputs[0])
        node.inputs[1].default_value = value
        previous = node
    mix = nodes.new("ShaderNodeMixRGB")
    links.new(previous.outputs[0], mix.inputs[0])
    links.new(colors.outputs["Color"], mix.inputs[1])
    mix.inputs[2].default_value = black
    links.new(mix.outputs[0], shader.inputs["Base Color"])
    # The black cap catches a soft overhead highlight. Keep the pale body diffuse.
    cap = nodes.new("ShaderNodeMath")
    cap.operation = "GREATER_THAN"
    cap.inputs[1].default_value = .77
    links.new(axial_position.outputs["Fac"], cap.inputs[0])
    sheen = nodes.new("ShaderNodeMath")
    sheen.operation = "MULTIPLY"
    sheen.inputs[1].default_value = .29
    links.new(cap.outputs[0], sheen.inputs[0])
    links.new(sheen.outputs[0], shader.inputs["Specular IOR Level"])
    shader.inputs["Roughness"].default_value = .39
    if base_glb is not None:
        print(f"Loaded {load_materialled_base(base_glb)} original base material slots", flush=True)
    else:
        hub = matte_plastic("Station dark molded housing", (.012, .014, .016))
        plated = matte_plastic("Station gray plastic upper bevel", (.24, .247, .256))
        support = surface("Station painted steel support", (.10, .111, .115), .57, .12, texture=True)
        housing = bpy.data.objects["hub_and_mount"]
        housing.data.materials.clear()
        for material in (hub, plated):
            housing.data.materials.append(material)
        for face in housing.data.polygons:
            cx, cy, cz = face.center
            if abs(cx) < .095 and .067 < cz < .113 and cy < .075 and face.normal.z > .25:
                face.material_index = 1
        base = bpy.data.objects["base_and_support"]
        base.data.materials.clear()
        base.data.materials.append(support)
    placement = json.loads((MODEL.parent / "placements.json").read_text())
    for item in placement["teams"]["blue"]["units"]:
        obj = units[item["slot"]]
        transform = np.array(item["unit_part_to_station_landmark"])
        xyz = np.array([tuple(obj.matrix_world @ v.co) for v in obj.data.vertices])
        xyz = 1000 * xyz[:, [0, 2, 1]] * [1, 1, -1]
        local = (xyz - transform[:3, 3]) @ transform[:3, :3]
        radial = obj.data.attributes.new("shaft_radial", "FLOAT_VECTOR", "POINT")
        radial.data.foreach_set("vector", np.ascontiguousarray(local, dtype=np.float32).ravel())
        axial = local[:, 1]
        coordinate = obj.data.attributes.new("unit_axial_fraction", "FLOAT", "POINT")
        coordinate.data.foreach_set("value", np.ascontiguousarray(axial / 150., dtype=np.float32))
        obj.data.materials.clear()
        obj.data.materials.append(material)
        if item["slot"] == 1:
            # The upper unit sits under the dark overhead hood.
            upper = material.copy()
            upper.name = "Upper shaft under hood"
            stops = upper.node_tree.nodes.get(colors.name).color_ramp.elements
            for stop in stops:
                if stop.color[0] > .10:
                    stop.color = (.038, .041, .048, 1.)
            obj.data.materials[0] = upper


def box(name, location, dimensions, material):
    bpy.ops.mesh.primitive_cube_add(size=1., location=location)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = dimensions
    obj.data.materials.append(material)
    return obj


def area(name, location, target, power, color, width, height):
    data = bpy.data.lights.new(name, "AREA")
    data.shape = "RECTANGLE"
    data.size, data.size_y = width, height
    data.energy, data.color = power, color
    light = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(light)
    light.location = location
    light.rotation_euler = (Vector(target) - light.location).to_track_quat("-Z", "Y").to_euler()
    return light


def arena():
    wall = surface("Arena dark guard panels", (.025, .027, .030), .5, .12, texture=True)
    frame = surface("Arena upright rails", (.083, .098, .104), .34, .44)
    floor = surface("Arena gray floor", (.20, .207, .21), .72, .02, texture=True)
    rubber = surface("Board seams", (.015, .021, .022), .71)
    box("Arena floor", (0., 0., -.768), (14., 12., .08), floor)
    for x in (-1.24, -.62, 0., .62, 1.24):
        box("Panel bay", (x, 1.12, .27), (.613, .055, 2.00), wall)
        box("Vertical rail", (x-.31, 1.078, .27), (.025, .047, 2.00), frame)
    for z in (-.68, -.36, .51):
        box("Wall channel", (0., 1.07, z), (3.28, .06, .026), rubber)
    for x in (-1.18, 1.18):
        box("Side barrier", (x, .66, -.54), (.34, .84, .33), wall)
        box("Side barrier lip", (x, .66, -.365), (.35, .84, .024), frame)
    emitter = surface("Cool distant arena light", (.55, .68, .80), .34)
    shader = emitter.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Emission Color"].default_value = (.55, .77, 1., 1.)
    shader.inputs["Emission Strength"].default_value = 3.
    for z in (.13, .159, .188):
        box("Distant fixture", (.25, 1.075, z+.04), (.061, .014, .012), emitter)
    # Set back the surrounding low arena walls to leave the station visible.
    box("Far barrier", (0., .84, -.41), (3.4, .12, .57), wall)
    box("Barrier trim", (0., .84, -.121), (3.4, .135, .009), frame)
    return (
        area("Side wall wash", (.59, .13, .28), (.65, .89, -.08), 5., (.94, .93, 1.), .5, .48),
        area("White bank above hub", (.015, -.117, .45), (0, .06, .055), 14., (.96, .95, 1.), .50, .115),
        area("Right side fill", (.60, -.29, .23), (0, .05, .05), 2.2, (.82, .85, 1.), .27, .44),
        area("Local green spill", (-.19, -.22, -.28), (0, .07, -.13), 1.65, (.015, 1., .70), .30, .13),
        area("Camera fill", (-.2, -.95, .21), (0, .04, 0), 1.4, (.94, .92, 1.), .75, .56),
        area("Wall illumination", (-.78, .46, .24), (-.4, 1.12, -.02), 2., (.68, .78, .87), .64, .26),
    )


def add_face_inserts():
    # The reference has pale rectangular inlays on the six inclined shoulders.
    material = matte_plastic("Light gray plastic inlays", (.38, .39, .42))
    for slot in range(6):
        a = math.radians(60*slot - 1.5)
        normal = Vector((math.sin(a)*.66, -.75, math.cos(a)*.66)).normalized()
        origin = Vector((.085*math.sin(a), .018, .085*math.cos(a)))
        hit, position, _, _, _, _ = bpy.context.scene.ray_cast(
            bpy.context.evaluated_depsgraph_get(), origin + normal*.10, -normal, distance=.16)
        if not hit:
            continue
        obj = box("Inset", position + normal*.0007, (.047, .0015, .016), material)
        obj.rotation_euler = (Matrix.Rotation(a, 4, 'Y') @ Matrix.Rotation(-.72, 4, 'X')).to_euler()
        bevel = obj.modifiers.new("Rounded edges", "BEVEL")
        bevel.width = .035
        bevel.segments = 3


def set_view(camera, yaw, pitch, distance, lens, roll, target):
    y, p = map(math.radians, (yaw, pitch))
    target = Vector(target)
    camera.location = target + distance * Vector((math.sin(y)*math.cos(p), -math.cos(y)*math.cos(p), math.sin(p)))
    pose = (target-camera.location).to_track_quat("-Z", "Y").to_euler()
    pose.rotate_axis("Z", math.radians(roll))
    camera.rotation_euler = pose
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.lens = lens
    bpy.context.view_layer.update()


def keypoints(scene, camera, landmarks):
    result = []
    for item in landmarks:
        pos = world(item["xyz_mm"])
        q = world_to_camera_view(scene, camera, pos)
        pixel = [round(q.x * WIDTH, 4), round((1.-q.y)*HEIGHT, 4)]
        status = "visible" if q.z > 0 and 0 <= q.x < 1 and 0 < q.y <= 1 else "outside"
        # Test natural self-occlusion against the imported geometry's depth.
        if status == "visible":
            origin = camera.matrix_world.translation
            vector = pos-origin
            if scene.ray_cast(bpy.context.evaluated_depsgraph_get(), origin, vector.normalized(),
                              distance=max(0., vector.length-.005))[0]:
                status = "occluded"
        result.append(dict(pixel=pixel, status=status))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--counts", type=int, nargs=3, default=(1700, 200, 200))
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--base-glb", type=Path, help="Supplied visual.glb with the original base material slots")
    parser.add_argument("--seed", type=int, default=34124)
    parser.add_argument("--samples", type=int, default=16)
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    if min(*args.counts, args.samples) < 1:
        parser.error("counts and samples must be positive")
    scene, camera, units = setup(MODEL)
    apply_station_materials(units, args.base_glb)
    lights = arena()
    bpy.context.view_layer.update()
    add_face_inserts()
    powers = [light.data.energy for light in lights]
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (.16, .21, .24, 1.)
    background.inputs["Strength"].default_value = .085
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 1
    scene.cycles.diffuse_bounces = 1
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.resolution_x = WIDTH
    scene.render.resolution_y = HEIGHT
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 91
    landmarks = face_landmarks()
    out = args.out.resolve()
    splits = (("preview", len(PREVIEW)),) if args.preview else tuple(zip(("train", "val", "test"), args.counts))
    for split_i, (split, count) in enumerate(splits):
        for folder in ("images", "labels", "meta"):
            (out/folder/split).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            seed = args.seed + 1000003 * split_i + i
            rng = random.Random(seed)
            name = f"{split}_{i:04}"
            image = out/"images"/split/(name+".jpg")
            meta = out/"meta"/split/(name+".json")
            if meta.is_file() and image.is_file():
                continue
            if args.preview:
                yaw, pitch, distance, number = PREVIEW[i]
                lens, roll, target = 34., (2, 4, 4, -3, 3, 0)[i], (0., 0., -.008)
            else:
                yaw, pitch = rng.uniform(-44, 44), rng.uniform(-16, 20)
                distance = rng.uniform(.48, .82) if i % 5 < 3 else rng.uniform(.83, 1.48)
                number = (6, 6, 5, 4, 3, 2, 1, 0)[i % 8]
                lens, roll = rng.uniform(29, 39), rng.uniform(-7, 7)
                target = (rng.uniform(-.07,.07), 0., rng.uniform(-.08,.05))
            installed = sorted(rng.sample(list(units), number))
            for slot, obj in units.items():
                obj.hide_render = slot not in installed
                obj.hide_viewport = slot not in installed
            set_view(camera, yaw, pitch, distance, lens, roll, target)
            for light, power in zip(lights, powers):
                light.data.energy = power * rng.uniform(.82, 1.18)
            scene.view_settings.exposure = -.35 if args.preview else rng.uniform(-.73, -.05)
            points = keypoints(scene, camera, landmarks)
            if sum(p["status"] == "visible" for p in points) < 5:
                # Keep sufficient face detail after natural self-occlusion or cropping.
                yaw, pitch = .72*yaw, .72*pitch
                set_view(camera, yaw, pitch, distance, lens, roll, (0., 0., 0.))
                points = keypoints(scene, camera, landmarks)
            bounds = face_box(points, WIDTH, HEIGHT, target_visible=True)
            if bounds is None or sum(p["status"] == "visible" for p in points) < 5:
                raise RuntimeError(f"Insufficient face visibility for {name}")
            scene.render.filepath = str(image)
            bpy.ops.render.render(write_still=True)
            (out/"labels"/split/(name+".txt")).write_text(yolo_label(bounds, points, WIDTH, HEIGHT))
            f = lens * WIDTH / camera.data.sensor_width
            inv = camera.matrix_world.inverted()
            extrinsic = [[s*inv[r][0], s*inv[r][2], -s*inv[r][1], s*inv[r][3]*1000.]
                         for r, s in enumerate((1, -1, -1))]
            data = dict(image=image.relative_to(out).as_posix(), seed=seed, points=points, bbox_px=bounds,
                        yaw_deg=yaw, pitch_deg=pitch, distance_m=distance, installed=installed,
                        materialled_base=args.base_glb is not None,
                        camera_matrix=[[f,0.,WIDTH/2], [0.,f,HEIGHT/2], [0.,0.,1.]],
                        landmark_to_camera_mm=extrinsic)
            tmp = meta.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2))
            tmp.replace(meta)
    (out/"keypoints.json").write_text(json.dumps(landmarks, indent=2))
    if not args.preview:
        (out/"data.yaml").write_text(dataset_yaml())


if __name__ == "__main__":
    main()
