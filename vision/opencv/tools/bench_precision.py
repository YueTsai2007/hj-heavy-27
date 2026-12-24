"""Evaluate independent full-frame detections."""

import sys, json, argparse
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from station_precision import ShoulderLocator, verified_face


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--limit", type=int, default=2000)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    views = json.loads((args.root / "views.json").read_text())
    detector = ShoulderLocator()
    rows = []
    for v in [v for v in views if v["split"] == args.split][: args.limit]:
        idx = v["index"]
        gray = cv2.imread(str(args.root / "images" / args.split / f"station_{idx:04d}.jpg"), 0)
        row = dict(index=idx, yaw=v["yaw"], distance=v["distance"], units=len(v["installed"]))
        rows.append(row)
        match = detector.locate(gray)
        if match is None:
            continue
        xy, cc = match
        fine, sides = verified_face(gray, xy)
        row.update(score=cc, sides=sides)
        truth = np.float64([p["pixel"] for p in v["points"]])
        for key, pts in [("coarse", xy), ("fine", fine)]:
            row[key] = np.linalg.norm(pts - truth, axis=1).tolist()
    args.out.write_text(json.dumps(rows))
    for key in ["coarse", "fine"]:
        errors = np.array([r[key] for r in rows if key in r])
        if len(errors):
            print(
                key,
                len(errors),
                len(rows),
                np.percentile(errors[:, 6], [50, 95]),
                np.percentile(errors[:, :6], [50, 95]),
            )


if __name__ == "__main__":
    main()
