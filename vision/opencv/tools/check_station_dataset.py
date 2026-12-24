"""Build a face-only atlas from the reference split and evaluate the holdout split."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detect_station import TemplateDetector, draw_detection


def build_atlas(root, references):
    atlas = root / "atlas"
    atlas.mkdir(exist_ok=True)
    templates = []
    for record in references:
        image = cv2.imread(str(root / record["image"]))
        face = np.asarray(record["front_hex_corners"])
        lo = np.maximum(0, np.floor(face.min(axis=0) - 13).astype(int))
        hi = np.minimum(image.shape[1::-1], np.ceil(face.max(axis=0) + 14).astype(int))
        patch = image[lo[1]:hi[1], lo[0]:hi[0]]
        if not cv2.imwrite(str(atlas / record["image"]), patch):
            raise OSError("Could not write the atlas patch")
        templates.append({
            "image": record["image"],
            "anchor": (np.asarray(record["rib_junction"]) - lo).tolist(),
            "face": (face - lo).tolist(),
            "face_patch": {"image": record["image"], "origin": [0, 0]},
            "face_only": True,
            "scales": [.63, 1.64],
        })
    manifest = atlas / "templates.json"
    manifest.write_text(json.dumps({"min_score": .65, "templates": templates}, indent=2) + "\n")
    return manifest


def check(detector, root, holdout):
    results = []
    previews = {}
    for record in holdout:
        path = root / record["image"]
        image = cv2.imread(str(path))
        result = detector.detect(image, debug=True)
        center_error, tip_error = None, None
        expected = record.get("rib_junction")
        if expected is not None and result.found:
            center_error = float(np.linalg.norm(np.asarray(result.center) - expected))
            tip_error = float(np.mean(np.linalg.norm(np.asarray(result.marker) - record["rib_display_tips"], axis=1)))
        results.append({"image": path.name, "state": record["state"], "found": result.found,
                        "center_error_px": center_error, "mean_tip_error_px": tip_error, **asdict(result)})
        if path.stem.startswith(("holdout_2_", "holdout_4_")):
            overlay = draw_detection(image, result, None)
            x, y = map(round, expected)
            cv2.circle(overlay, (x, y), 4, (36, 180, 255), 1, cv2.LINE_AA)
            h, w = image.shape[:2]
            left = max(0, min(x - 158, w - 316))
            top = max(0, min(y - 106, h - 212))
            tile = overlay[top:top + 212, left:left + 316].copy()
            cv2.rectangle(tile, (0, 0), (316, 25), (35, 35, 35), -1)
            score = "missing" if center_error is None else f"error {center_error:.1f} px"
            cv2.putText(tile, f"{record['state']} | {record['yaw_deg']:+} deg | {score}", (8, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, .50, (247, 247, 247), 1, cv2.LINE_AA)
            previews[path.stem] = tile

    groups = defaultdict(list)
    for result in results:
        groups[result["state"]].append(result)
    summary = {}
    for name, rows in groups.items():
        errors = [r["center_error_px"] for r in rows if r["center_error_px"] is not None]
        tip_errors = [r["mean_tip_error_px"] for r in rows if r["mean_tip_error_px"] is not None]
        summary[name] = {"images": len(rows), "detections": sum(r["found"] for r in rows),
                         "median_center_error_px": round(float(np.median(errors)), 2) if errors else None,
                         "max_center_error_px": round(max(errors), 2) if errors else None,
                         "mean_tip_error_px": round(float(np.mean(tip_errors)), 2) if tip_errors else None}
    states = ("full", "partial", "empty")
    if len(previews) == 6:
        montage = np.vstack([np.hstack([previews[f"holdout_{i}_{state}"] for state in states]) for i in (2, 4)])
        cv2.imwrite(str(root / "comparison.jpg"), montage)
    (root / "results.json").write_text(json.dumps({"summary": summary, "images": results}, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    root = args.dataset.resolve()
    annotations = json.loads((root / "annotations.json").read_text())["images"]
    references = [record for record in annotations if record["split"] == "reference"]
    holdout = [record for record in annotations if record["split"] == "holdout"]
    manifest = build_atlas(root, references)
    summary = check(TemplateDetector(manifest), root, holdout)
    print(json.dumps(summary, indent=2))
    with zipfile.ZipFile(root / "station_samples.zip", "w", zipfile.ZIP_DEFLATED) as package:
        for path in [root / "annotations.json", root / "results.json", *root.glob("*.png"),
                     *manifest.parent.iterdir()]:
            package.write(path, path.relative_to(root))


if __name__ == "__main__":
    main()
