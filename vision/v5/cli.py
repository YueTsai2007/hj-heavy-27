"""Track an offline video and serialize independent Guided and V5 observations."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .tracker import StationTrackerV5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--camera", type=Path)
    parser.add_argument("--save-jsonl", required=True, type=Path)
    parser.add_argument("--installed", nargs="*", type=int, choices=range(1, 7), default=[])
    parser.add_argument("--length", type=int, default=5)
    parser.add_argument("--mask-hud", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(4)
    camera = json.loads(args.camera.read_text()) if args.camera else None
    cap = cv.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise FileNotFoundError(args.video)
    size = (int(cap.get(cv.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv.CAP_PROP_FRAME_HEIGHT)))
    fps = float(cap.get(cv.CAP_PROP_FPS) or 30.0)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    tracker = StationTrackerV5(size, camera, fps, args.installed, args.length, args.mask_hud)
    try:
        with args.save_jsonl.open("w") as output:
            index = 0
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                result = tracker.step(image, index / fps)
                guided = result["guided"]
                points = result["points"]
                row = dict(frame=index, state=guided["state"], confirmed=guided["confirmed"],
                           inlays=guided["inlays"], contours=guided["contours"],
                           points=None if points is None else points.tolist(),
                           pose=result["pose"], guided_pose=guided["pose"], window=result["window"],
                           flow_count=result["flow_count"], ms=result["ms"],
                           provisional=bool(camera and camera.get("provisional")))
                print(json.dumps(row, allow_nan=False), file=output)
                index += 1
    finally:
        tracker.close()
        cap.release()


if __name__ == "__main__":
    main()
