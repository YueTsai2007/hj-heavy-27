"""Stage-1 coarse 7-point station detector with adaptive contrast verification and bounded search."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2 as cv
import numpy as np
import torch
from ultralytics import YOLO

from vision.v4.cad_model import REPO_ROOT, load_station_geometry

DEFAULT_STAGE1_WEIGHTS = REPO_ROOT / "vision" / "fusion" / "best.pt"


def clamp_window(shape: Tuple[int, ...], center: np.ndarray, width: float) -> Tuple[int, int, int, int]:
    """Compute a square ROI clipped cleanly within image bounds."""
    h, w = shape[:2]
    side = int(np.clip(round(width), min(76, h, w), min(h, w)))
    cx = float(np.clip(center[0] - side * 0.5, 0.0, w - side))
    cy = float(np.clip(center[1] - side * 0.5, 0.0, h - side))
    return int(round(cx)), int(round(cy)), side, side


def fit_planar_hex7(pts: np.ndarray | None, hex_xy_mm: np.ndarray) -> np.ndarray | None:
    """Validate 7-keypoint ordering/convexity and project onto best-fit planar homography."""
    if pts is None:
        return None
    p = np.asarray(pts, dtype=np.float64)[:, :2]
    if p.shape != (7, 2) or not np.isfinite(p).all():
        return None
    if not cv.isContourConvex(p[:6].astype(np.float32)):
        return None
    w = float(np.ptp(p[:6, 0]))
    if w < 20.0:
        return None
    if cv.pointPolygonTest(p[:6].astype(np.float32), (float(p[6, 0]), float(p[6, 1])), False) < 0:
        return None
    H, _ = cv.findHomography(hex_xy_mm, p)
    if H is None or not np.isfinite(H).all():
        return None
    q = cv.perspectiveTransform(hex_xy_mm[None, :, :], H)[0]
    if float(np.linalg.norm(q - p, axis=1).max()) > 0.16 * w:
        return None
    return q


def verify_station_patch(bgr: np.ndarray, pts7: np.ndarray) -> bool:
    """Exposure-invariant relative-contrast check: dark interior hex vs brighter bevel/inlay ring.

    Works on both dark broadcast arenas and bright onboard auto-exposure cameras (no inside < 87).
    """
    w = float(np.ptp(pts7[:6, 0]))
    side = max(24, int(round(2.0 * w)))
    cx, cy = float(pts7[6, 0]), float(pts7[6, 1])
    patch = cv.getRectSubPix(bgr, (side, side), (cx, cy))
    if patch is None or patch.size == 0:
        return False
    # Max RGB channel keeps cyan/blue team-lit inlays bright while keeping dark front plate low.
    val = np.max(cv.resize(patch, (100, 100), interpolation=cv.INTER_LINEAR), axis=2).astype(np.float32)
    inside = float(np.percentile(val[37:63, 36:64], 45))
    if inside > 205.0:
        return False
    top = float(np.percentile(val[7:29, 30:70], 88))
    flank_vals = np.concatenate([val[18:45, 10:32].ravel(), val[18:45, 68:90].ravel()])
    flank = float(np.percentile(flank_vals, 90))
    min_top_delta = max(18.0, 0.25 * inside)
    min_flank_delta = max(14.0, 0.18 * inside)
    return (top - inside >= min_top_delta) and (flank - inside >= min_flank_delta)


class CoarseDetector:
    """Stage-1 YOLO 7-keypoint coarse detector with bounded search budget."""

    def __init__(
        self,
        weights: Path = DEFAULT_STAGE1_WEIGHTS,
        device: str | None = None,
        max_lost_searches: int = 2,
    ):
        self.weights = Path(weights)
        if not self.weights.is_file():
            raise FileNotFoundError(f"Stage-1 weights not found: {self.weights}")
        self.net = YOLO(str(self.weights))
        if device is None:
            device = "0" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.max_lost_searches = max(1, int(max_lost_searches))
        geom = load_station_geometry()
        self.hex_xy_mm = geom.keypoints7_mm[:, :2].copy()
        self.search_idx = 0

    def _run_yolo(
        self, bgr: np.ndarray, box: Tuple[int, int, int, int], imgsz: int, conf_thr: float
    ) -> List[Tuple[float, np.ndarray]]:
        x, y, w, h = box
        crop = bgr[y : y + h, x : x + w]
        if crop.size == 0:
            return []
        res = self.net.predict(
            crop, imgsz=imgsz, device=self.device, conf=conf_thr, max_det=5, verbose=False
        )[0]
        if not len(res) or res.keypoints is None:
            return []
        out: List[Tuple[float, np.ndarray]] = []
        confs = res.boxes.conf.cpu().numpy()
        kpts = res.keypoints.xy.cpu().numpy()
        for s, kp in zip(confs, kpts):
            out.append((float(s), kp.astype(np.float64) + np.array([x, y])))
        out.sort(key=lambda item: item[0], reverse=True)
        return out

    def retry_partial(self, bgr: np.ndarray, flow: np.ndarray):
        """One alternative crop with strict motion association after a local miss."""
        span = max(24., float(np.ptp(flow[:6, 0])))
        box = clamp_window(bgr.shape, flow[6], 2.1 * span)
        for score, obs in self._run_yolo(bgr, box, 384, .28):
            q = fit_planar_hex7(obs, self.hex_xy_mm)
            if q is None or not verify_station_patch(bgr, q):
                continue
            if np.linalg.norm(q[6] - flow[6]) < .10*span and .65 < np.ptp(q[:6,0])/span < 1.30:
                return obs, score, box, 1
        return None, 0., box, 1

    def detect_frame(
        self,
        bgr: np.ndarray,
        prior_pts: np.ndarray | None = None,
        miss_age: int = 0,
    ) -> Tuple[Optional[np.ndarray], float, Optional[Tuple[int, int, int, int]], int]:
        """Run coarse detection with bounded budget.

        Returns (raw_pts7_or_None, score, last_roi_box, num_inferences).
        """
        h, w = bgr.shape[:2]
        active = prior_pts is not None
        jobs: List[Tuple[Tuple[int, int, int, int], int, float]] = []

        if active:
            span = max(24.0, float(np.ptp(prior_pts[:6, 0])))
            mult = [2.9, 3.6, 4.2][min(miss_age, 2)]
            jobs.append((clamp_window(bgr.shape, prior_pts[6], span * mult), 320, 0.28))
            if miss_age >= 2 and self.max_lost_searches >= 2:
                jobs.append(((0, 0, w, h), 768, 0.40))
        else:
            # Bounded search: alternate full-frame + rotating spatial tiles (<= max_lost_searches/frame).
            tiles = [
                (0.50, 0.45),
                (0.26, 0.48),
                (0.74, 0.48),
                (0.50, 0.56),
                (0.50, 0.28),
                (0.50, 0.72),
            ]
            if self.search_idx % 2 == 0:
                jobs.append(((0, 0, w, h), 768, 0.48))
                if self.max_lost_searches >= 2:
                    tx, ty = tiles[(self.search_idx // 2) % len(tiles)]
                    jobs.append((clamp_window(bgr.shape, np.array([tx * w, ty * h]), 0.46 * h), 384, 0.52))
            else:
                for k in range(self.max_lost_searches):
                    tx, ty = tiles[(self.search_idx + k) % len(tiles)]
                    jobs.append((clamp_window(bgr.shape, np.array([tx * w, ty * h]), 0.46 * h), 384, 0.52))
            self.search_idx += 1

        cost = 0
        last_roi = None
        for box, imgsz, conf_thr in jobs:
            last_roi = box
            cost += 1
            cands = self._run_yolo(bgr, box, imgsz, conf_thr)
            for s, obs in cands:
                q = fit_planar_hex7(obs, self.hex_xy_mm)
                if q is None:
                    continue
                if not verify_station_patch(bgr, q):
                    continue
                if active:
                    prev_span = max(24.0, float(np.ptp(prior_pts[:6, 0])))
                    if float(np.linalg.norm(q[6] - prior_pts[6])) > prev_span * 0.65:
                        continue
                    if not (0.58 < float(np.ptp(q[:6, 0])) / prev_span < 1.65):
                        continue
                return obs, s, box, cost
        return None, 0.0, last_roi, cost
