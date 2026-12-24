"""CLI entrypoint for vision.v4 station tracking and dry-run planar docking."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from vision.v4.detector import DEFAULT_STAGE1_WEIGHTS
from vision.v4.docking import DockV4, teach_goal
from vision.v4.roi_net import DEFAULT_ROI_WEIGHTS
from vision.v4.stream import track_stream
from vision.v4.tracker import StationTrackerV4


def draw_overlay(frame: np.ndarray, res: dict) -> np.ndarray:
    vis = frame.copy()
    pts = res.get("points")
    if pts is not None:
        q = np.rint(pts).astype(np.int32)
        color = (0, 235, 255) if res["confirmed"] else (0, 150, 255)
        cv.polylines(vis, [q[:6]], True, color, 2, cv.LINE_AA)
        for i in range(6):
            cv.circle(vis, tuple(q[i]), 3, color, -1, cv.LINE_AA)
        cv.circle(vis, tuple(q[6]), 4, (0, 255, 80) if res["confirmed"] else (0, 150, 255), -1, cv.LINE_AA)
    for poly in res.get("contours", {}).values():
        cv.polylines(vis, [np.int32(poly)], True, (255, 180, 40), 2, cv.LINE_AA)
    for sid, val in res.get("inlays", {}).items():
        u, v, conf = val
        cv.circle(vis, (int(round(u)), int(round(v))), 4, (255, 160, 40), -1, cv.LINE_AA)
        cv.putText(vis, str(sid), (int(round(u)) + 5, int(round(v)) - 3), 0, 0.4, (255, 210, 120), 1, cv.LINE_AA)
    for e in res.get("edges", []):
        p0 = tuple(np.rint(e.p0_img).astype(int))
        p1 = tuple(np.rint(e.p1_img).astype(int))
        cv.line(vis, p0, p1, (80, 255, 120), 2, cv.LINE_AA)

    bar = np.full((36, vis.shape[1], 3), 24, dtype=np.uint8)
    txt = (
        f"V4 {res['state']} ({res['tracking_state']}) | conf={int(res['confirmed'])} "
        f"| edges={res['edge_count']} inlays={res['inlay_count']} | {res['ms']:.1f}ms"
    )
    cv.putText(bar, txt, (10, 24), 0, 0.55, (235, 245, 245), 1, cv.LINE_AA)
    return np.vstack([bar, vis])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", type=Path, help="Input video file (omit to use live camera index)")
    ap.add_argument("--index", type=int, default=0, help="Camera device index")
    ap.add_argument("--camera", type=Path, help="Camera calibration JSON (size, K, distortion, optional T_base_camera)")
    ap.add_argument("--goal", type=Path, help="Goal reference JSON for teach or dry-run docking")
    ap.add_argument("--teach", action="store_true", help="Record 30 stationary frames as docking goal")
    ap.add_argument("--mode", choices=["hybrid", "geometric"], default="hybrid")
    ap.add_argument("--mask-hud", action="store_true", help="Enable cyan broadcast HUD overlay masking")
    ap.add_argument("--fusion", choices=["off", "adaptive", "legacy", "guided"], default="off")
    ap.add_argument("--protect-seed", action="store_true", help="Experimental seven-point guard")
    ap.add_argument("--smooth-2d", action="store_true", help="Enable mild 2D display smoothing")
    ap.add_argument("--weights", type=Path, default=DEFAULT_STAGE1_WEIGHTS)
    ap.add_argument("--roi-weights", type=Path, default=DEFAULT_ROI_WEIGHTS)
    ap.add_argument("--save-video", type=Path)
    ap.add_argument("--save-csv", type=Path)
    ap.add_argument("--save-jsonl", type=Path)
    args = ap.parse_args()

    cam_cfg = json.loads(args.camera.read_text(encoding="utf-8")) if args.camera else None
    controller = None
    teach_samples = []
    if args.teach:
        if args.goal is None or cam_cfg is None or "T_base_camera" not in cam_cfg:
            ap.error("--teach requires --goal and --camera with T_base_camera")
        if args.goal.exists():
            ap.error(f"Goal file already exists: {args.goal}")
    elif args.goal is not None:
        if cam_cfg is None:
            ap.error("--goal docking requires --camera")
        spec = json.loads(args.goal.read_text(encoding="utf-8"))
        controller = DockV4(cam_cfg, np.asarray(spec["T_goal_station"], dtype=np.float64))

    csv_f = csv_w = jsonl_f = writer = None
    try:
        if args.save_csv:
            args.save_csv.parent.mkdir(parents=True, exist_ok=True)
            csv_f = args.save_csv.open("w", newline="", encoding="utf-8")
            csv_w = csv.writer(csv_f)
            csv_w.writerow(
                ["frame", "time_s", "state", "confirmed", "score", "edge_count", "inlay_count", "geom_rmse_px", "ms"]
                + [f"{ax}{i}" for i in range(7) for ax in ("x", "y")]
            )
        if args.save_jsonl:
            args.save_jsonl.parent.mkdir(parents=True, exist_ok=True)
            jsonl_f = args.save_jsonl.open("w", encoding="utf-8")

        if args.video is not None:
            cap = cv.VideoCapture(str(args.video))
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {args.video}")
            w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv.CAP_PROP_FPS) or 30.0)
            tracker = StationTrackerV4(
                (w, h),
                fps=fps,
                stage1_weights=args.weights,
                roi_weights=args.roi_weights,
                camera=cam_cfg,
                mode=args.mode,
                mask_hud=args.mask_hud,
                smooth_2d=args.smooth_2d,
                fusion=args.fusion, protect_seed=args.protect_seed,
            )
            if args.save_video:
                args.save_video.parent.mkdir(parents=True, exist_ok=True)
                writer = cv.VideoWriter(str(args.save_video), cv.VideoWriter_fourcc(*"mp4v"), fps, (w, h + 36))
            try:
                idx = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    stamp = idx / fps
                    res = tracker.step(frame, timestamp=stamp)
                    if writer is not None:
                        writer.write(draw_overlay(frame, res))
                    if csv_w is not None:
                        pts = res["points"]
                        flat = pts.ravel().tolist() if pts is not None else [""] * 14
                        csv_w.writerow(
                            [idx, round(stamp, 4), res["state"], int(res["confirmed"]), round(res["score"], 4),
                             res["edge_count"], res["inlay_count"], res["geom_rmse_px"], res["ms"], *flat]
                        )
                    if jsonl_f is not None:
                        rec = {
                            "frame": idx,
                            "stamp": stamp,
                            "state": res["state"],
                            "confirmed": res["confirmed"],
                            "edge_count": res["edge_count"],
                            "inlay_count": res["inlay_count"],
                            "geom_rmse_px": res["geom_rmse_px"],
                            "points": res["points"].tolist() if res["points"] is not None else None,
                            "inlays": res["inlays"],
                            "contours": res["contours"],
                            "scale_factor": res["scale_factor"],
                            "pose": res["pose"],
                            "ms": res["ms"],
                            "stage_ms": res["stage_ms"],
                        }
                        if controller is not None:
                            rec["dock"] = controller.step(res, stamp, stamp)
                        jsonl_f.write(json.dumps(rec, allow_nan=False) + "\n")
                    if args.teach:
                        if res["observed"] and res["confirmed"] and res["T_base_station"] is not None:
                            teach_samples.append(res["T_base_station"])
                        else:
                            teach_samples.clear()
                        if len(teach_samples) == 30:
                            goal = teach_goal(teach_samples)
                            with args.goal.open("x", encoding="utf-8") as gf:
                                json.dump({"camera": cam_cfg, "T_goal_station": goal.tolist()}, gf, indent=2)
                            print(f"Saved goal reference to {args.goal}")
                            return
                    elif controller is not None and jsonl_f is None:
                        print(json.dumps({"stamp": stamp, **controller.step(res, stamp, stamp)}, allow_nan=False), flush=True)
                    idx += 1
            finally:
                cap.release()
        else:
            for res in track_stream(
                args.index,
                mode=args.mode,
                calibration=cam_cfg,
                fusion=args.fusion, protect_seed=args.protect_seed,
                mask_hud=args.mask_hud,
                stage1_weights=args.weights,
                roi_weights=args.roi_weights,
            ):
                stamp = res["captured_at"]
                now = time.monotonic()
                if args.teach:
                    if res["observed"] and res["confirmed"] and res["T_base_station"] is not None and now - stamp <= 0.15:
                        teach_samples.append(res["T_base_station"])
                    else:
                        teach_samples.clear()
                    if len(teach_samples) == 30:
                        goal = teach_goal(teach_samples)
                        with args.goal.open("x", encoding="utf-8") as gf:
                            json.dump({"camera": cam_cfg, "T_goal_station": goal.tolist()}, gf, indent=2)
                        print(f"Saved goal reference to {args.goal}")
                        return
                elif controller is not None:
                    print(json.dumps({"stamp": stamp, **controller.step(res, stamp, now)}, allow_nan=False), flush=True)
                else:
                    print(json.dumps({"stamp": stamp, "state": res["state"], "confirmed": res["confirmed"], "ms": res["ms"]}), flush=True)
        if args.teach:
            raise ValueError("Not enough consecutive valid stationary frames to teach goal")
    finally:
        if writer is not None:
            writer.release()
        if csv_f is not None:
            csv_f.close()
        if jsonl_f is not None:
            jsonl_f.close()


if __name__ == "__main__":
    main()
