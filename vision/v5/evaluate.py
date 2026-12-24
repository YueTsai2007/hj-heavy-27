"""Paired Guided / V5 arena regression, loading labels only after tracking."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from vision.v4.arena.render import W, H, K, SCENES
from .tracker import StationTrackerV5


def evaluate(directory, scene, length):
    source = "crossing" if scene == "occluded" else scene
    cap = cv.VideoCapture(str(directory / f"{source}.mp4"))
    tracker = StationTrackerV5((W, H), dict(size=[W, H], K=K), length=length, mask_hud=True)
    rows = []
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            i = len(rows)
            if scene == "occluded" and 16 <= i < 58:
                image[:, 600:642] = 38
            result = tracker.step(image, i / 30)
            rows.append(result)
    finally:
        tracker.close()
        cap.release()
    labels = (directory / f"{source}.jsonl").read_text().splitlines()
    for method in ("guided", "v5"):
        errors = []
        offsets = []
        for row, line in zip(rows, labels, strict=True):
            output = row["guided"] if method == "guided" else row
            ref = json.loads(line)
            pose = output["pose"]
            if pose is None or row["pose"] is None:
                offsets.append([np.nan, np.nan])
                continue
            offsets.append(output["points"][6] - ref["points"][6])
            rotation = cv.Rodrigues(np.array(pose[3:6]))[0] @ np.array(ref["R"]).T
            angle = np.rad2deg(np.arccos(np.clip((rotation.trace()-1)/2, -1, 1)))
            errors.append([np.linalg.norm(output["points"][6] - ref["points"][6]),
                           np.linalg.norm(pose[:3] - np.ravel(ref["t_mm"])), angle, output["ms"]])
        if not errors:
            raise RuntimeError(f"No pose for {scene}")
        print(scene, method, len(errors), np.round(np.median(errors, axis=0), 3),
              "center_p95", round(np.percentile(np.array(errors)[:, 0], 95), 3),
              "jitter_p95", round(np.nanpercentile(np.linalg.norm(np.diff(offsets, n=2, axis=0), axis=1), 95), 3),
              "full_windows", sum(r["window"] == length for r in rows) if method == "v5" else 0, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--length", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv.setNumThreads(1)
    for name in (*SCENES, "occluded"):
        evaluate(args.directory, name, args.length)
