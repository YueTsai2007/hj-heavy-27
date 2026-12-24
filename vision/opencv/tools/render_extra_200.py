"""Additional arena lighting and camera exposure sampling for station_face7."""

import sys, json
from pathlib import Path
import numpy as np
import cv2
import render_arena_batch as base
from finish_arena_pose import camera_response
from station_pose_labels import face_box, yolo_label

src = Path(sys.argv[1]).resolve()
out = src / "extra"
cv2.setNumThreads(1)
base.FRAGMENT = base.FRAGMENT.replace(
    "uniform int slot;",
    """uniform int slot;
uniform vec4 beam;""",
).replace(
    "light += flux*cosine;",
    """if (i==1 || i==2){
    float band=dot(position.xz,beam.xy)+beam.z;
    flux *= mix(beam.w,1.,smoothstep(-.065,.055,band));
}
light += flux*cosine;""",
)
renderer = base.Renderer(src)
lights = json.loads((src / "lights.json").read_text())
lamps = np.array([l["position"] for l in lights])
dirs = np.array([l["direction"] for l in lights])
energy = renderer.energy.copy()
profiles = ["rim_cool", "led_teal", "rim_warm", "dim_side", "led_split"]
powers = [
    [1, 0.95, 1.7, 0.48, 0.85, 1],
    [1, 0.63, 0.86, 1.65, 0.88, 1],
    [1, 0.68, 2.45, 0.46, 1.35, 1],
    [0.7, 0.45, 0.6, 0.6, 0.64, 0.9],
    [1.3, 1.75, 1.4, 0.58, 1, 1],
]
views = json.loads((src / "views.json").read_text())
for j, v in enumerate(views):
    seed = 70400 + j
    rng = np.random.default_rng(seed)
    k = j % 5
    lamp = lamps.copy()
    power = energy * np.array(powers[k])[:, None] * np.array(v["powers"])[:, None]
    lamp[1, 0] += rng.uniform(-0.22, 0.22)
    lamp[2, 0] *= rng.choice([-1, 1])
    lamp[2, 2] = rng.uniform(-0.10, 0.38)
    lamp[3, 0] += rng.uniform(-0.12, 0.14)
    lamp[4, 0] += rng.uniform(-0.38, 0.38)
    power[1] *= [
        [0.68, 0.87, 1.28],
        [0.84, 0.96, 1.07],
        [1.2, 1, 0.82],
        [0.8, 0.94, 1.2],
        [1.08, 1, 0.94],
    ][k]
    power[2] *= [
        [0.52, 0.85, 1.5],
        [0.62, 1.18, 1.26],
        [1.56, 0.81, 0.42],
        [0.84, 0.88, 1.2],
        [0.59, 0.86, 1.4],
    ][k]
    ang = rng.uniform(0, 2 * np.pi)
    beam = [
        np.cos(ang),
        np.sin(ang),
        rng.uniform(-0.12, 0.12),
        rng.uniform(0.16, 0.5) if k in (0, 4) else rng.uniform(0.58, 0.95),
    ]
    # Reposition a bank of arena spotlights behind the shoulder line.
    lamp[0] = [
        rng.choice([-1, 1]) * rng.uniform(0.36, 0.65),
        rng.uniform(0.055, 0.15),
        rng.uniform(0.08, 0.34),
    ]
    power[0] = np.array(
        [[0.32, 0.55, 1.0], [0.18, 0.72, 0.68], [1.0, 0.48, 0.20], [0.32, 0.32, 0.55], [0.6, 0.7, 1.0]][
            k
        ]
    ) * rng.uniform(1.9, 3.4)
    power[1] *= 0.56
    power[2] *= 0.78
    power[4] *= 1.22
    directions = dirs.copy()
    directions[0] = -lamp[0] / np.linalg.norm(lamp[0])
    directions[1:5] = -lamp[1:5] / np.linalg.norm(lamp[1:5], axis=1)[:, None]
    meta = dict(
        profile=profiles[k],
        seed=seed,
        positions=lamp.tolist(),
        directions=directions.tolist(),
        beam=beam,
        lamp_rgb=power.tolist(),
    )
    moving = (j // 10 + j % 10) % 5 < 3
    travel = rng.uniform(3.5, 11.5) if moving else 0.0
    a = rng.uniform(0, 2 * np.pi)
    motion = (
        travel * np.array([np.cos(a), np.sin(a), rng.uniform(-0.9, 0.9)]) * v["distance"] / v["focal"]
    )
    rot = (
        travel
        * np.array([rng.uniform(-0.18, 0.18), rng.uniform(-0.18, 0.18), rng.uniform(-0.8, 0.8)])
        / v["focal"]
    )
    n = 1 if not moving else (5 if travel < 7 else 7)
    meta.update(
        shutter_samples=n,
        translation_m=motion.tolist(),
        rotation_rad=rot.tolist(),
        nominal_travel_px=travel,
        quality=int(rng.integers(74, 94)),
        noise_sigma=rng.uniform(2, 6),
    )
    v["augmentation"] = meta
    folder = out / "images" / v["split"]
    labels = out / "labels" / v["split"]
    folder.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    name = f"station_{v['index']:04d}"
    if (labels / (name + ".txt")).exists():
        continue
    prog = renderer.program
    prog["lamps"].value = meta["positions"]
    prog["directions"].value = meta["directions"]
    prog["beam"].value = beam
    prog["emission"].value = (power * 0.115 * 2 ** v["exposure"]).tolist()
    prog["focal"].value = v["focal"]
    mid = np.array(v["world_to_camera"])
    accum = np.zeros((444, 960, 3), np.float32)
    meta["light_drift"] = rng.uniform(0.32, 0.85) * rng.choice([-1, 1])
    for tau in (np.arange(n) + 0.5) / n - 0.5:
        drift = meta["light_drift"] * tau
        factor = np.array([1 - drift, 1 + drift, 1 + drift, 1 - 0.5 * drift, 1, 1])
        prog["emission"].value = (power * factor[:, None] * 0.115 * 2 ** v["exposure"]).tolist()
        prog["beam"].value = [beam[0], beam[1], beam[2] + drift * 0.08, beam[3]]
        M = mid.copy()
        M[:3, :3] = cv2.Rodrigues(rot * tau)[0] @ mid[:3, :3]
        M[:3, 3] = cv2.Rodrigues(rot * tau)[0] @ (mid[:3, 3] + motion * tau)
        renderer.frame.clear(0.027, 0.034, 0.043)
        prog["camera"].write(M.T.astype("f4").tobytes())
        prog["eye"].value = tuple(np.linalg.inv(M)[:3, 3])
        for slot in [0, *v["installed"]]:
            prog["slot"].value = slot
            renderer.objects[slot].render()
        pixels = renderer.frame.read(components=3, alignment=1)
        frame = np.frombuffer(pixels, dtype=np.uint8).reshape(444, 960, 3)[::-1, :, ::-1]
        accum += np.square(frame, dtype=np.float32)
    frame = camera_response(np.sqrt(accum / n).astype(np.uint8))
    noise = rng.normal(0, meta["noise_sigma"], (444, 960, 1)).astype(np.float32)
    frame = np.clip(frame + noise, 0, 255).astype("uint8")
    assert cv2.imwrite(str(folder / (name + ".jpg")), frame, [cv2.IMWRITE_JPEG_QUALITY, meta["quality"]])
    box = face_box(v["points"], 960, 444, target_visible=True)
    (labels / (name + ".txt")).write_text(yolo_label(box, v["points"], 960, 444))
    if j % 10 == 0:
        print(j, flush=True)
(out / "views.json").write_text(json.dumps(views))
