"""Evaluate fixed trackers, using references only for scoring after inference."""

import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from vision.v4.tracker import StationTrackerV4
from vision.v4.roi_net import compute_roi_transform, ROI_SIZE, OUT_SIZE


def contour_scores(r, ref, geom):
    """Compare slot masks on the same projected CAD face. Count missing as zero."""
    probs = r["inlay_probs_48"]
    if probs is None:
        return [0.0] * 4
    _, A, _ = compute_roi_transform(r["raw_coarse_points"])
    step = ROI_SIZE / OUT_SIZE
    A[:, 2] += A[:, :2] @ np.full(2, (step - 1) * 0.5)
    A[:, :2] *= step
    pairs = []
    for k, lamp in geom.inlays.items():
        rv = cv.Rodrigues(np.array(ref["R"]))[0]
        poly = cv.projectPoints(lamp.polygon_mm, rv, np.array(ref["t_mm"]), np.array(ref["K"]), None)[0][:, 0]
        offset = np.rint(poly.mean(0) - 96).astype(int)
        gt = np.zeros((192, 192), np.uint8)
        cv.fillConvexPoly(gt, np.rint(poly - offset).astype(np.int32), 1)
        grid = A.copy()
        grid[:, 2] -= offset
        raw = cv.warpAffine(probs[k - 1], grid, (192, 192)) >= 0.5
        edge = np.zeros_like(gt)
        if k in r["contours"]:
            cv.fillPoly(edge, [np.int32(r["contours"][k]) - offset.astype(np.int32)], 1)

        def iou(pred):
            return (pred & gt).sum() / max(1, (pred | gt).sum())

        pairs.append([iou(raw), iou(edge), iou(edge if edge.any() else raw), int(edge.any())])
    return np.mean(pairs, 0)


ROOT = Path(__file__).resolve().parents[2]
CAM = dict(size=[1280, 592], K=[[930.0, 0, 639.5], [0, 930.0, 295.5], [0, 0, 1.0]])
FIELDS = "scene mode frame observed confirmed center outer width translation rotation contours scale ms raw_iou contour_iou fallback_iou coverage x y span state".split()


def evaluate(scene, arena, mode, writer, calibrated):
    synthetic = scene not in ("benchmark", "empty", "covered")
    source = "crossing" if scene == "occluded" else scene
    path = (
        arena / (source + ".mp4")
        if synthetic
        else ROOT / ("cad/empty.mp4" if scene == "empty" else "fusion/benchmark.mp4")
    )
    cap = cv.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    size = (int(cap.get(3)), int(cap.get(4)))
    tr = StationTrackerV4(
        size, fps=30, camera=CAM if calibrated else None, mask_hud=True, device="cpu", fusion=mode
    )
    outputs = []
    for i in range(int(cap.get(7))):
        ok, im = cap.read()
        assert ok
        if scene == "covered" and 30 <= i < 96:
            # Fixed moving vertical obstacle, independent of annotations.
            x = 570 + (i - 30) * 5
            im[:, x : x + 48] = 38
        if scene == "occluded" and 16 <= i < 58:
            im[:, 600:642] = 38
        r = tr.step(im, i / 30)
        outputs.append(r)
    cap.release()
    if synthetic:
        refs = [json.loads(line) for line in (arena / (source + ".jsonl")).read_text().splitlines()]
    else:
        # Real labels are disputed. Report availability and temporal data only.
        refs = [None] * len(outputs)
    rows = []
    for i, (r, ref) in enumerate(zip(outputs, refs, strict=True)):
        p, pose = r["points"], r["pose"]
        vals = [np.nan] * 5
        if ref and r["observed"] and p is not None:
            gt = np.array(ref["points"])
            e = np.linalg.norm(p - gt, axis=1)
            vals[:3] = [e[6], np.median(e[:6]), np.ptp(p[:6, 0]) - np.ptp(gt[:6, 0])]
            if pose is not None:
                rel = cv.Rodrigues(np.array(pose[3:6]))[0] @ np.array(ref["R"]).T
                vals[3:] = [
                    np.linalg.norm(pose[:3] - np.array(ref["t_mm"]).ravel()),
                    np.degrees(np.arccos(np.clip((rel.trace() - 1) / 2, -1, 1))),
                ]
        row = [
            int(r["observed"]),
            int(r["confirmed"]),
            *vals,
            len(r.get("contours", {})),
            r.get("scale_factor", 1),
            r["ms"],
        ]
        ious = contour_scores(r, ref, tr.geom) if synthetic else [np.nan] * 4
        pos = [*p[6], np.ptp(p[:6, 0])] if p is not None else [np.nan] * 3
        writer.writerow([scene, mode, i, *row, *ious, *pos, r["state"]])
        rows.append(row)
    a = np.array(rows)
    print(mode, scene, len(rows), a[:, :2].sum(0), np.isfinite(a[:, 5]).sum(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arena", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode")
    parser.add_argument("scenes", nargs="+")
    parser.add_argument("--calibrated", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for scene in args.scenes:
            if args.calibrated and scene not in ("crossing", "approach", "glare", "occluded"):
                parser.error("Only rendered sequences have known intrinsics.")
            evaluate(scene, args.arena, args.mode, writer, args.calibrated)
            f.flush()
