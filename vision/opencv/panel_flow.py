"""Short-lived face-only tracking. Re-anchor on fresh detections."""

import cv2
import numpy as np


class PanelFlow:
    def __init__(self):
        self.gray = None
        self.age = 0

    def track(self, gray, dt):
        if self.gray is None or self.age + dt > 0.61:
            return None
        mask = np.zeros_like(gray)
        polygon = self.xy[:6]
        inner = 0.91 * polygon + 0.09 * self.xy[6]
        cv2.fillConvexPoly(mask, np.int32(inner), 255)
        p = cv2.goodFeaturesToTrack(self.gray, 90, 0.01, 6, mask=mask)
        if p is None or len(p) < 8:
            return None
        q, st, err = cv2.calcOpticalFlowPyrLK(self.gray, gray, p, None)
        back, ok, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, q, None)
        valid = (
            (st.ravel() > 0)
            & (ok.ravel() > 0)
            & (err.ravel() < 22)
            & (np.linalg.norm((back - p)[:, 0], axis=1) < 0.9)
        )
        if valid.sum() < 8:
            return None
        A, keep = cv2.estimateAffinePartial2D(
            p[valid], q[valid], ransacReprojThreshold=1.6
        )
        if A is None or keep.sum() < max(8, 0.65 * valid.sum()):
            return None
        cloud = q[valid][keep.ravel() > 0]
        if cv2.contourArea(cv2.convexHull(cloud)) < 0.09 * cv2.contourArea(
            np.float32(polygon)
        ):
            return None
        moved = cv2.transform(self.xy[None], A)[0]
        if (
            not 0.90 < np.linalg.norm(A[:, 0]) < 1.11
            or np.linalg.norm(moved[6] - self.xy[6]) > 55
        ):
            return None
        return moved

    def update(self, gray, pts, dt, absolute):
        self.gray = gray if pts is not None else None
        self.xy = pts
        self.age = 0 if absolute else self.age + dt


def recover(gray, flow, dock):
    """Use flow to associate surviving inlays, then independently check absolute pose."""
    from station_precision import INSERTS, strips

    if flow is None or dock.prev is None:
        return None
    c = np.linalg.inv(dock.mount) @ np.linalg.inv(dock.motion) @ dock.prev
    uv = cv2.projectPoints(
        INSERTS, cv2.Rodrigues(c[:3, :3])[0], c[:3, 3], dock.K, dock.dist
    )[0][:, 0]
    samples = strips(gray)
    if len(samples) < 4:
        return None
    distances = np.linalg.norm(uv[:, None] - samples[None, :, :2], axis=2)
    ids = distances.argmin(1)
    good = distances.min(1) < min(10.0, 0.05 * np.linalg.norm(flow[0] - flow[3]))
    if good.sum() < 4 or len(set(ids[good])) != good.sum():
        return None
    return INSERTS[good], samples[ids[good], :2]
