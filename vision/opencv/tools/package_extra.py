"""Merge the extra exposures without changing any original image or label."""

import json, sys, zipfile, hashlib, shutil
import numpy as np
from collections import Counter
import cv2
from pathlib import Path

cv2.setNumThreads(1)
root = Path(sys.argv[1]).resolve()
dl = root / "station_yolo/downloads"
extra = root / "arena2300/extra"
second = root / "arena2500/extra"
new = root / "arena2500/station_face7"
new.mkdir(exist_ok=True)
original = dl / "station_face7_2000_yolo26n.zip"
with zipfile.ZipFile(original) as z:
    z.extractall(new.parent)
base = json.loads((new / "views.json").read_text())
addon = json.loads((extra / "views.json").read_text()) + json.loads((second / "views.json").read_text())
assert len(base) == 2000 and len(addon) == 500
views = base + addon
landmarks = json.loads((new / "keypoints.json").read_text())
world = np.array([p["xyz_mm"] for p in landmarks])[:, [0, 2, 1]] * [0.001, -0.001, 0.001]
sizes = np.array([960, 444])
hashes = set()
cameras = set()
errors = []
blur = []
mids = []
aug_files = []
counts = Counter()
groups = Counter()
units = Counter()
for i, v in enumerate(views):
    assert v["index"] == i
    sub = v["split"]
    assert sub == ("train" if i < 1800 or 2000 <= i < 2270 or 2300 <= i < 2480 else "val")
    counts[sub] += 1
    name = f"station_{i:04d}"
    jpg = Path("images") / sub / (name + ".jpg")
    txt = Path("labels") / sub / (name + ".txt")
    if i >= 2000:
        for f in (jpg, txt):
            shutil.copyfile((extra if i < 2300 else second) / f, new / f)
            aug_files.append(f)
    data = (new / jpg).read_bytes()
    assert cv2.imdecode(np.frombuffer(data, np.uint8), 1).shape == (444, 960, 3)
    hashes.add(hashlib.sha256(data).digest())
    label = np.loadtxt(new / txt)
    assert label.shape == (26,) and label[0] == 0
    pts = label[5:].reshape(7, 3)
    assert (pts[:, 2] == 2).all() and all(p["status"] == "visible" for p in v["points"])
    coords = pts[:, :2]
    assert (coords > 0).all() and (coords < 1).all()
    lo, hi = coords[:6].min(0), coords[:6].max(0)
    assert np.allclose(label[1:5], np.r_[(lo + hi) / 2, hi - lo], atol=3e-7, rtol=0)
    polygon = np.float32(coords[:6])
    assert cv2.isContourConvex(polygon) and cv2.pointPolygonTest(polygon, tuple(coords[6]), False) > 0
    M = np.array(v["world_to_camera"])
    cameras.add(M.tobytes())
    q = world @ M[:3, :3].T + M[:3, 3]

    def project(q):
        return sizes / 2 + q[:, :2] * [v["focal"], -v["focal"]] / (-q[:, 2:])

    points = project(q)
    err = np.linalg.norm(points - coords * sizes, axis=1)
    assert err.max() < 0.01, (i, err)
    errors.extend(err)
    if i >= 2000:
        meta = v["augmentation"]
        groups[meta["profile"]] += 1
        units[len(v["installed"])] += 1
        if meta["shutter_samples"] == 1:
            continue

        def pose_at(t):
            return project(
                (q + t * np.array(meta["translation_m"]))
                @ cv2.Rodrigues(t * np.array(meta["rotation_rad"]))[0].T
            )

        a, b = pose_at(-0.5), pose_at(0.5)
        assert (np.minimum(a, b) > 0).all() and (np.maximum(a, b) < sizes).all()
        blur.append(float(np.linalg.norm(a[-1] - b[-1])))
        mids.append(float(np.linalg.norm((a + b) / 2 - points, axis=1).max()))
assert len(hashes) == len(cameras) == 2500 and len(blur) == 300 and counts == {"train": 2250, "val": 250}
assert all(
    len(list((new / folder).glob("*/*." + ext))) == 2500
    for folder, ext in [("images", "jpg"), ("labels", "txt")]
)
stats = dict(
    images=2500,
    unique_images=len(hashes),
    unique_camera_transforms=len(cameras),
    visible_points=len(errors),
    max_label_reprojection_difference_px=max(errors),
    splits=counts,
    installed_counts=Counter(len(v["installed"]) for v in views),
    extra=dict(
        images=500,
        splits=Counter(v["split"] for v in addon),
        installed_counts=units,
        light=groups,
        near=sum(v["distance"] < 0.82 for v in addon),
        oblique=sum(abs(v["yaw"]) >= 30 for v in addon),
        motion=len(blur),
        sharp=500 - len(blur),
        junction_travel_min_median_max_px=np.percentile(blur, [0, 50, 100]).tolist(),
        max_shutter_endpoints_midpoint_error_px=max(mids),
    ),
)
print(stats, flush=True)
(new / "validation.json").write_text(json.dumps(stats, indent=2))
(new / "views.json").write_text(json.dumps(views))
readme = (
    (new / "README.txt")
    .read_text()
    .replace("2000 张", "2500 张")
    .replace("1800 张", "2250 张")
    .replace("验证 200 张", "验证 250 张")
)
(new / "README.txt").write_text(readme + """
新增批次 station_2000 至 station_2499 含 450 张训练图、50 张验证图。原始 2000 张仍保持原划分。
增量包仅添加新图和标签，并更新合并后的 views.json、validation.json、README.txt。解压到原 station_face7 文件夹的上一级，合并同名目录。训练前建议运行 python train.py --check。
前五种灯光各 60 张。split_cool 冷色分区、teal_bounce 青绿补光、warm_side 暖色侧光、low_key 低照度、cross_spot 交叉照明。后五种各 40 张，包含冷暖侧逆光、青绿 LED、低照度侧光和分区变化灯光。局部亮暗变化来自模拟灯光衰减，后 200 张中的运动样本还会在曝光过程中变化灯光强度。
augmentation.shutter_samples 为 1 表示清晰图，5 或 7 表示曝光内多次渲染，姿态使用曝光中点，标签仅指中点。相机沿运动轨迹平移及旋转，nominal_travel_px 是名义位移，真实像素位移依赖深度和姿态。
增强图仍为单帧合成样本，不能据此判断真实视频跟踪效果。新增 50 张验证图可通过 views.json 中的 augmentation 字段单独筛选。
""")
for kind, files in [
    ("extra500", aug_files + [Path(f) for f in ["validation.json", "views.json", "README.txt"]]),
    ("2500_yolo26n", sorted(p.relative_to(new) for p in new.rglob("*") if p.is_file())),
]:
    path = dl / f"station_face7_{kind}.zip"
    tmp = path.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for f in files:
            z.write(
                new / f,
                "station_face7/" + f.as_posix(),
                compress_type=zipfile.ZIP_STORED if f.suffix == ".jpg" else zipfile.ZIP_DEFLATED,
            )
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == (1003 if kind == "extra500" else 5008)
        if kind != "extra500":
            with zipfile.ZipFile(original) as old:
                assert all(
                    old.read(f) == z.read(f)
                    for f in old.namelist()
                    if "/images/" in f or "/labels/" in f
                )
    tmp.replace(path)
    print(path, path.stat().st_size)
