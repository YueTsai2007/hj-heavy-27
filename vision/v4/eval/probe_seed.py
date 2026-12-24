"""Isolate seven-point seed drift on the real held7 split (evaluation only).

Run from the repository root with python -m vision.v4.eval.probe_seed.
No detector, temporal prior, calibration or training. All distances are pixels.
"""
import cv2 as cv
import numpy as np
import torch

from vision.v4.eval.eval_real import BENCH_MP4, _load_gt_7, load_station_geometry
from vision.v4.refiner import GeometricRefiner
from vision.v4.roi_net import compute_roi_transform, map_points


def main():
    cv.setNumThreads(1)
    torch.set_num_threads(4)
    geom = load_station_geometry()
    references = _load_gt_7(geom)
    hybrid = GeometricRefiner(geom, mode="hybrid", mask_hud=True)
    geometric = GeometricRefiner(geom, mode="geometric", mask_hud=True)
    cap = cv.VideoCapture(str(BENCH_MP4))
    rows = []
    print("frame,roundtrip_max,decoded_center,planar_center,geometric_center,hybrid_center,hybrid_outer")
    try:
        for index in range(max(references) + 1):
            ok, image = cap.read()
            if not ok:
                raise RuntimeError(f"Cannot read frame {index}")
            if index not in references or index in (0, 96):
                continue
            points = references[index]
            forward, inverse, _ = compute_roi_transform(points)
            restored = map_points(map_points(points, forward), inverse)
            decoded = hybrid.roi_net.predict_roi(image, points, mask_hud=True)["keypoints_img"]
            result = hybrid.refine(image, points)
            control = geometric.refine(image, points)

            def center_error(pred):
                return np.linalg.norm(pred[6] - points[6]) if pred is not None else np.nan

            row = [
                np.linalg.norm(restored - points, axis=1).max(),
                center_error(decoded),
                center_error(result.roi_net_points),
                center_error(control.points),
                center_error(result.points),
                np.median(np.linalg.norm(result.points[:6] - points[:6], axis=1)),
            ]
            rows.append(row)
            print(index, *row, sep=",")
    finally:
        cap.release()
    print("median", *np.nanmedian(rows, axis=0), sep=",")


if __name__ == "__main__":
    main()
