"""Optional YOLO front-face measurements for the rigid mining-station CAD model."""
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from station_wireframe import _Pose, _project
from tools.station_pose_labels import FACE_NAMES


@dataclass(frozen=True)
class PoseLandmarks:
    xyz: np.ndarray

    @classmethod
    def load(cls, path: Path):
        data = json.loads(path.read_text())
        xyz = np.asarray([item["xyz_mm"] for item in data], dtype=np.float64)
        if (tuple(item["name"] for item in data) != FACE_NAMES or xyz.shape != (7, 3)
                or not np.isfinite(xyz).all() or not np.allclose(xyz[:, 2], 0.)):
            raise ValueError("Expected six coplanar face corners and the central rib junction")
        return cls(xyz)


@dataclass(frozen=True)
class PoseMeasurement:
    pose: _Pose
    inliers: tuple[int, ...]
    rms_px: float
    solver: str = "planar"


def _enough_corners(indices):
    return len(indices) >= 5 and np.count_nonzero(indices < 6) >= 4


def solve_station_pose(landmarks, pixels, confidence, camera, *, max_error=6., min_confidence=.50):
    """Fit one rigid pose from seven coplanar landmarks with outlier rejection."""
    pixels = np.asarray(pixels, dtype=np.float64)
    confidence = np.asarray(confidence)
    if pixels.shape != (7, 2) or confidence.shape != (7,):
        raise ValueError("Pose needs seven pixel coordinates and confidence values")
    selected = np.flatnonzero(np.isfinite(pixels).all(axis=1) & (confidence >= min_confidence))
    if not _enough_corners(selected):
        return None
    xyz = landmarks.xyz
    if cv2.contourArea(cv2.convexHull(pixels[selected].astype(np.float32))) < 24.:
        return None

    _, inliers = cv2.findHomography(xyz[selected, :2], pixels[selected], cv2.RANSAC, max_error)
    subsets = [selected]
    if inliers is not None:
        robust = selected[inliers.ravel() != 0]
        if len(robust) < len(selected) and _enough_corners(robust):
            subsets.append(robust)
    valid = []
    for subset in subsets:
        _, rotations, translations, _ = cv2.solvePnPGeneric(
            xyz[subset], pixels[subset], camera, None, flags=cv2.SOLVEPNP_IPPE,
        )
        candidates = list(zip(rotations, translations))
        # A homography-initialized iterative seed also handles near-pi rotations.
        ok, rotation, translation = cv2.solvePnP(
            xyz[subset], pixels[subset], camera, None, flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if ok:
            candidates.append((rotation, translation))
        for rotation, translation in candidates:
            if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
                continue
            seed = _Pose(rotation.ravel(), translation.ravel())
            error = np.linalg.norm(_project(xyz[subset], seed, camera)[0] - pixels[subset], axis=1)
            support = subset[error <= max_error]
            if not _enough_corners(support):
                continue
            r, t = cv2.solvePnPRefineLM(xyz[support], pixels[support], camera, None,
                                        rotation.copy(), translation.copy())
            pose = _Pose(r.ravel(), t.ravel())
            depths = (xyz @ cv2.Rodrigues(pose.rotation)[0].T + pose.translation)[:, 2]
            if not np.all(depths > 180.) or pose.viewpoint()[2] <= 85.:
                continue
            error = np.linalg.norm(_project(xyz[selected], pose, camera)[0] - pixels[selected], axis=1)
            mask = error <= max_error
            support = selected[mask]
            if not _enough_corners(support):
                continue
            rms = float(np.sqrt(np.mean(error[mask] ** 2)))
            if rms <= .8 * max_error:
                valid.append(PoseMeasurement(pose, tuple(int(i) for i in support), rms))
    return min(valid, key=lambda m: (-len(m.inliers), m.rms_px), default=None)


class YoloPoseDetector:
    def __init__(self, weights: Path, landmarks: Path, threads=3):
        try:
            import torch
            from ultralytics import YOLO
        except ImportError as error:
            raise ValueError("Install the optional CPU YOLO dependencies to use --pose-model") from error
        torch.set_num_threads(threads)
        self.landmarks = PoseLandmarks.load(landmarks)
        self.model = YOLO(str(weights), task="pose")
        if tuple(self.model.model.model[-1].kpt_shape) != (7, 3):
            raise ValueError("Expected a YOLO Pose checkpoint with seven front-face keypoints")

    def predict(self, frame, region=None):
        x, y, w, h = region or (0, 0, frame.shape[1], frame.shape[0])
        result = self.model.predict(
            frame[y:y+h, x:x+w], device="cpu", imgsz=416, conf=.25, max_det=1, verbose=False,
        )[0]
        if result.keypoints is None or not len(result.keypoints):
            return None
        points = result.keypoints.xy[0].cpu().numpy() + (x, y)
        scores = result.keypoints.conf[0].cpu().numpy().copy()
        return points, scores

    def measure(self, frame, camera, *, region=None, ignored=()):
        result = self.predict(frame, region)
        if result is None:
            return None
        points, scores = result
        for x, y, w, h in ignored:
            hidden = ((x <= points[:, 0]) & (points[:, 0] < x+w)
                      & (y <= points[:, 1]) & (points[:, 1] < y+h))
            scores[hidden] = 0.
        return solve_station_pose(self.landmarks, points, scores, camera,
                                  max_error=max(4., .005 * frame.shape[1]))
