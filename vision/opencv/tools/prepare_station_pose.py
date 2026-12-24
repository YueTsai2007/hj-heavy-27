"""Validate Blender camera truth and apply deterministic image-domain augmentation."""
import argparse
from collections import Counter
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from station_pose_labels import FACE_NAMES, dataset_yaml, face_box, yolo_label


def prepare(root):
    counts = Counter()
    landmarks = json.loads((root / "keypoints.json").read_text())
    if tuple(point["name"] for point in landmarks) != FACE_NAMES:
        raise ValueError("Expected exactly seven front-face landmarks in the schema")
    xyz = np.array([point["xyz_mm"] for point in landmarks])
    for path in sorted((root / "meta").glob("*/*.json")):
        data = json.loads(path.read_text())
        image_path = root / data["image"]
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Unreadable image: {image_path}")
        height, width = image.shape[:2]
        matrix = np.array(data["camera_matrix"])
        extrinsic = np.array(data["landmark_to_camera_mm"])
        camera_xyz = xyz @ extrinsic[:, :3].T + extrinsic[:, 3]
        projected = camera_xyz @ matrix.T
        projected = projected[:, :2] / projected[:, 2:]
        pixels = np.array([point["pixel"] for point in data["points"]])
        if np.max(np.abs(projected - pixels)) > .02:
            raise ValueError(f"Camera projection mismatch: {path}")
        box = data["bbox_px"]
        targets = np.fromstring(
            (root / "labels" / path.parent.name / path.with_suffix(".txt").name).read_text(), sep=" "
        )
        visible = np.array([p["status"] == "visible" for p in data["points"]])
        if box is None:
            if targets.size:
                raise ValueError(f"Unexpected label on a negative image: {path}")
        else:
            if (targets.size != 5 + 3 * len(FACE_NAMES) or not np.isfinite(targets).all()
                    or np.any((targets[:5] < 0) | (targets[:5] > 1)) or targets[0] != 0):
                raise ValueError(f"Malformed pose label: {path}")
            x0, y0, x1, y1 = box
            expected_box = [(x0+x1)/(2*width), (y0+y1)/(2*height), (x1-x0)/width, (y1-y0)/height]
            if not np.allclose(targets[1:5], expected_box, atol=1e-7):
                raise ValueError(f"Target box mismatch: {path}")
            labels = targets[5:].reshape(-1, 3)
            if (not np.array_equal(labels[:, 2], 2 * visible)
                    or np.any(labels[~visible, :2])
                    or np.any((labels[:, :2] < 0) | (labels[:, :2] > 1))
                    or not np.allclose(labels[visible, :2] * (width, height), pixels[visible], atol=.002)):
                raise ValueError(f"Visibility or projected label mismatch: {path}")
        counts[path.parent.name] += 1
        counts["positive" if box is not None else "negative"] += 1
        counts["foreground_blocker"] += int(data["occlusion"])
        counts["exposure_below_minus_1_5_ev"] += int(data["exposure_ev"] < -1.5)
        counts["hub_without_units"] += int(box is not None and not data["installed"])
        counts.update(p["status"] for p in data["points"])
        if "image_effects" in data:
            continue
        rng = np.random.default_rng(data["seed"])
        effects = []
        if rng.random() < .55:
            yy, xx = np.ogrid[-1.:1.:height*1j, -1.:1.:width*1j]
            gain = 1. - rng.uniform(.07, .21) * (xx * xx + yy * yy) / 2.
            image = (image * gain[..., None]).astype(np.uint8)
            effects.append("vignetting")
        if rng.random() < .35:
            # Add defocused arena lights outside the foreground target.
            layer = np.zeros_like(image)
            placed = False
            for _ in range(8):
                x, y = int(rng.integers(width)), int(rng.integers(height))
                radius = int(rng.integers(2, 7))
                margin = 3 * radius
                if box and box[0]-margin < x < box[2]+margin and box[1]-margin < y < box[3]+margin:
                    continue
                cv2.circle(layer, (x, y), radius, (105, 132, 65), -1, cv2.LINE_AA)
                placed = True
            if placed:
                image = cv2.add(image, cv2.GaussianBlur(layer, (0, 0), 4.))
                effects.append("background_lights")
        if rng.random() < .45:
            kernel = np.zeros((5, 5), np.float32)
            middle = int(rng.integers(1, 4))
            cv2.line(kernel, (0, middle), (4, 4 - middle), 1., 1)
            image = cv2.filter2D(image, -1, kernel / kernel.sum())
            effects.append("motion_blur")
        if rng.random() < .72:
            noise = rng.normal(0, rng.uniform(.6, 4.2), image.shape[:2])
            image = np.clip(image.astype(np.float32) + noise[..., None], 0, 255).astype(np.uint8)
            effects.append("sensor_noise")
        if rng.random() < .52:
            # Reserve an image band above the silhouette for the synthetic broadcast overlay.
            top = height // 14 if box is None else min(height // 14, box[1] - 4)
            if top >= 16:
                overlay = image.copy()
                for x in range(width // 14, 3 * width // 4, width // 5):
                    color = (133, 108, 61) if rng.random() < .6 else (66, 76, 155)
                    cv2.rectangle(overlay, (x, 3), (x + width // 7, top - 2), color, -1)
                    cv2.putText(overlay, str(rng.integers(10, 999)), (x + 7, top - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, .42, (215, 218, 220), 1, cv2.LINE_AA)
                image = cv2.addWeighted(image, .37, overlay, .63, 0.)
                effects.append("broadcast_overlay")
        quality = int(rng.integers(68, 94))
        temporary = image_path.with_suffix(".new.jpg")
        if not cv2.imwrite(str(temporary), image, [cv2.IMWRITE_JPEG_QUALITY, quality]):
            raise OSError(f"Cannot write {temporary}")
        temporary.replace(image_path)
        data["image_effects"] = effects
        data["jpeg_quality"] = quality
        temporary_meta = path.with_suffix(".new")
        temporary_meta.write_text(json.dumps(data))
        temporary_meta.replace(path)
    if not counts:
        raise ValueError(f"No metadata under {root}")
    return dict(counts)


def reuse_renders(source, destination):
    """Build face-only labels from a preceding render with the same CAD face geometry."""
    if source.resolve() == destination.resolve() or (destination / "data.yaml").exists():
        raise ValueError("Choose a new destination for converted renders")
    landmarks = json.loads((source / "keypoints.json").read_text())
    if tuple(point["name"] for point in landmarks[:7]) != FACE_NAMES:
        raise ValueError("Source renders use a different face landmark order")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "keypoints.json").write_text(json.dumps(
        [{"name": p["name"], "xyz_mm": p["xyz_mm"]} for p in landmarks[:7]], indent=2,
    ))
    for path in sorted((source / "meta").glob("*/*.json")):
        data = json.loads(path.read_text())
        points = data["points"][:7]
        frame = cv2.imread(str(source / data["image"]))
        if frame is None:
            raise OSError(f"Missing image for {path}")
        h, w = frame.shape[:2]
        box = face_box(points, w, h, target_visible=data["bbox_px"] is not None)
        data.update(points=points, bbox_px=box, target="front_face")
        image = destination / data["image"]
        metadata = destination / path.relative_to(source)
        label = destination / "labels" / path.parent.name / path.with_suffix(".txt").name
        for output in (image, metadata, label):
            output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / data["image"], image)
        label.write_text(yolo_label(box, points, w, h))
        metadata.write_text(json.dumps(data))
    (destination / "data.yaml").write_text(dataset_yaml())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--reuse-renders", type=Path, help="Convert an existing render set into a new face-only dataset")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.reuse_renders is not None:
        reuse_renders(args.reuse_renders, args.dataset)
    print(json.dumps(prepare(args.dataset), indent=2))
