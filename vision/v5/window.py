"""Joint robust least squares on a short window of camera-to-station observations."""
from collections import deque
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .joint import EdgeFactor, measure
from .subpixel import InlayFit
from .contours import Chamfer, DepthBuffer, project, station_curves
from vision.v4.cad_model import load_station_geometry


@dataclass
class Frame:
    pose: np.ndarray
    anchor: np.ndarray
    depth_mm: float
    field: Chamfer
    flow: tuple | None
    edge: EdgeFactor | None = None


def track_motion(previous, gray, field, pose):
    """Forward/backward LK displacements of the same fixed CAD samples."""
    xyz = field.xyz[::6].copy()
    uv = project(xyz, pose, field.K)[0].astype("f")
    target, ok, err = cv.calcOpticalFlowPyrLK(previous, gray, uv, None)
    back, reverse, _ = cv.calcOpticalFlowPyrLK(gray, previous, target, None)
    keep = (ok[:, 0] & reverse[:, 0]).astype(bool)
    keep &= (err[:, 0] < 15) & (np.linalg.norm(back-uv, axis=1) < 0.8)
    keep &= (target >= 0).all(1) & (target < gray.shape[::-1]).all(1)
    if keep.sum() < 8:
        return None
    return xyz[keep], (target-uv)[keep]


def accumulate(H, g, residual, jacobian, weight):
    """Cauchy IRLS with a two-pixel scale."""
    r = residual.ravel()
    J = jacobian.reshape(len(r), -1)
    weighted = J.T * (weight / (1 + (r / 2)**2))
    H += weighted @ J
    g += weighted @ r


class PoseWindow:
    def __init__(self, size, K, installed=(), length=5, joint=False):
        if length < 1:
            raise ValueError("Window length must be positive")
        self.K = np.asarray(K, dtype=float)
        self.curves = station_curves()
        geom = load_station_geometry()
        self.fit = InlayFit(geom, self.K, np.zeros(5)) if joint else None
        self.exclude = 0
        self.landmarks = np.vstack((geom.keypoints7_mm, geom.inlay_centers_mm))
        self.depth = DepthBuffer(size, self.K, installed)
        self.frames = deque(maxlen=length)
        self.previous = None

    def reset(self):
        self.frames.clear()
        self.previous = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.depth.close()

    def optimize(self):
        n = len(self.frames)
        poses = np.stack([f.pose for f in self.frames])
        for _ in range(4):
            H = np.zeros((6*n, 6*n))
            g = np.zeros(6*n)
            for i, frame in enumerate(self.frames):
                block = slice(6*i, 6*i+6)
                dist, jac = frame.field.linearize(poses[i])
                accumulate(H[block, block], g[block], dist, jac, frame.field.confidence)
                if frame.edge is not None:
                    residual, normal_jac = frame.edge.linearize(poses[i], self.K)
                    accumulate(H[block, block], g[block], residual, normal_jac, 5.)
                uv, jac = project(self.landmarks, poses[i], self.K)
                accumulate(H[block, block], g[block], uv-frame.anchor, jac, 4)
                # A blurred bright edge can move outward along its whole perimeter.
                # Anchor scale to the Guided EKF depth while allowing lateral motion.
                depth_jac = np.zeros(6)
                depth_jac[5] = 1000 / frame.depth_mm
                depth_error = np.array([(poses[i, 5] - frame.depth_mm) * depth_jac[5]])
                accumulate(H[block, block], g[block], depth_error, depth_jac, 16)
                if i and frame.flow is not None:
                    xyz, displacement = frame.flow
                    prev_uv, prev_j = project(xyz, poses[i-1], self.K)
                    curr_uv, curr_j = project(xyz, poses[i], self.K)
                    pair = slice(6*i-6, 6*i+6)
                    accumulate(H[pair, pair], g[pair], curr_uv-prev_uv-displacement,
                               np.concatenate((-prev_j, curr_j), axis=2), 2)
            H += np.diag(0.001 * H.diagonal() + 1e-8)
            try:
                step = np.linalg.solve(H, -g).reshape(n, 6)
            except np.linalg.LinAlgError:
                return False
            if not np.isfinite(step).all():
                return False
            poses += step * min(1., 0.06 / max(1e-9, np.linalg.norm(step[:, :3], axis=1).max()))
            if np.max(np.abs(step)) < 1e-3:
                break
        for frame, pose in zip(self.frames, poses):
            shift = project(self.landmarks, pose, self.K)[0] - frame.anchor
            if pose[5] <= 50 or np.linalg.norm(shift, axis=1).max() > 8:
                return False
        for frame, pose in zip(self.frames, poses):
            frame.pose = pose
        return True

    def step(self, gray, seed, hud_mask=None):
        field = Chamfer(gray, seed, self.K, self.curves, self.depth.render(seed), hud_mask=hud_mask)
        support = field.linearize(seed)[0] < 4
        if len(field.xyz) < 40 or field.confidence[support].sum() < 30:
            self.reset()
            return seed
        motion = None
        if self.frames and self.frames.maxlen > 1:
            last = self.frames[-1]
            motion = track_motion(self.previous, gray, last.field, last.pose)
            if motion is None:
                self.reset()
        anchor = project(self.landmarks, seed, self.K)[0]
        edge = measure(self.fit, gray, seed, hud_mask, self.exclude) if self.fit else None
        self.frames.append(Frame(seed, anchor, seed[5], field, motion, edge))
        self.previous = gray
        if not self.optimize():
            self.reset()
            return seed
        return self.frames[-1].pose
