"""Apply the arena camera response to Blender renders without moving keypoints."""
import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np


def camera_response(frame):
    # Smooth Monte Carlo noise at broadcast resolution and set the sensor black level.
    image = cv2.GaussianBlur(frame, (5, 5), .95)
    image = cv2.bilateralFilter(image, 7, 22, 2)
    curve = np.interp(np.arange(256), [0, 14, 30, 62, 115, 175, 220, 255],
                      [3, 10, 22, 49, 99, 171, 229, 250]).astype(np.uint8)
    return cv2.add(cv2.LUT(image, curve), (6, 4, 1, 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renders", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.renders.resolve() == args.output.resolve():
        parser.error("Choose a separate output directory to preserve the source renders")
    cv2.setNumThreads(1)
    for path in sorted((args.renders / "meta").glob("*/*.json")):
        data = json.loads(path.read_text())
        source = args.renders / data["image"]
        frame = cv2.imread(str(source))
        if frame is None:
            raise OSError(source)
        label = Path("labels") / path.parent.name / path.with_suffix(".txt").name
        coords = np.array([point["pixel"] for point in data["points"]])
        labels = np.loadtxt(args.renders / label)[5:].reshape(7, 3)
        visible = labels[:, 2] == 2
        if not np.allclose(labels[visible, :2] * frame.shape[1::-1], coords[visible], atol=.001):
            raise ValueError(f"Coordinates disagree for {path}")
        image = args.output / data["image"]
        meta = args.output / path.relative_to(args.renders)
        for target in (image, meta, args.output / label):
            target.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(image), camera_response(frame), [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise OSError(image)
        shutil.copyfile(args.renders / label, args.output / label)
        shutil.copyfile(path, meta)
    for name in ("keypoints.json", "data.yaml"):
        if (args.renders / name).is_file():
            shutil.copyfile(args.renders / name, args.output / name)


if __name__ == "__main__":
    main()
