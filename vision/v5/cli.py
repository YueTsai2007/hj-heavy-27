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
    parser.add_argument("--guarded", action="store_true", help="Require slot evidence and adapt window length")
    parser.add_argument("--stabilize", action="store_true", help="Enable guarded camera-frame motion compensation")
    parser.add_argument("--subpixel", action="store_true", help="Refine stabilized pose with CAD inlay profiles")
    parser.add_argument("--joint", action="store_true", help="Use signed edges inside the pose window")
    parser.add_argument("--plus", action="store_true", help="Joint fit with bounded translation correction")
    args = parser.parse_args()
    args.joint |= args.plus
    if args.joint and args.subpixel:
        parser.error("Choose --joint or --subpixel")
    args.stabilize |= args.subpixel or args.joint
    if args.stabilize and not args.camera:
        parser.error("--stabilize requires --camera")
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
    tracker = StationTrackerV5(size, camera, fps, args.installed, args.length, args.mask_hud, guarded=args.guarded, stabilize=args.stabilize, subpixel=args.subpixel, joint=args.joint, plus=args.plus)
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
                           evidence=result["evidence"], slots=result["slots"], window_limit=result["window_limit"],
                           inlays=guided["inlays"], contours=guided["contours"],
                           points=None if points is None else points.tolist(),
                           pose=result["pose"], guided_pose=guided["pose"], window=result["window"],
                           flow_count=result["flow_count"], ms=result["ms"],
                           provisional=bool(camera and camera.get("provisional")))
                if args.stabilize:
                    row.update({k:result[k] for k in ("support","prediction","stabilized")})
                if args.subpixel or args.joint:
                    row.update(edge_used=result["edge_used"],edge_slots=result["edge_slots"])
                if args.plus:
                    row["translation_used"] = result["translation_used"]
                print(json.dumps(row, allow_nan=False), file=output)
                index += 1
    finally:
        tracker.close()
        cap.release()


if __name__ == "__main__":
    main()
