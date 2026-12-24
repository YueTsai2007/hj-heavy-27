"""V5 outputs an experimental camera-frame pose alongside the original Guided result."""
import time

import cv2 as cv
import numpy as np

from vision.v4.roi_net import hud_cyan_mask
from vision.v4.tracker import StationTrackerV4
from .window import PoseWindow


class StationTrackerV5:
    def __init__(self, size, camera, fps=30., installed=(), length=5, mask_hud=False):
        self.guided = StationTrackerV4(size, fps=fps, camera=camera, mask_hud=mask_hud, fusion="guided")
        self.window = None
        self.maps = None
        self.gap = 0
        if camera is not None:
            K, D = self.guided.pose_est.K, self.guided.pose_est.D
            if np.any(D):
                self.maps = cv.initUndistortRectifyMap(K, D, None, K, size, cv.CV_32FC1)
            self.window = PoseWindow(size, K, installed, length)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.window is not None:
            self.window.close()

    def reset(self):
        self.guided.reset()
        self.gap = 0
        if self.window is not None:
            self.window.reset()

    def step(self, image, timestamp=None):
        start = time.perf_counter()
        if timestamp is not None and self.guided.prev_ts is not None and timestamp - self.guided.prev_ts > 0.25:
            self.reset()
        result = self.guided.step(image, timestamp)
        output = dict(guided=result, pose=None, points=result["points"], window=0, flow_count=0)
        if self.window is not None:
            if result["pose"] is None or not result["confirmed"] or not result["observed"]:
                # Guided retains a bounded LK-only 2D coast. Connect the next
                # confirmed view to the last measured frame across short gaps.
                self.gap += 1
                if self.gap > 3 or result["state"] not in ("COAST", "RECOVER", "INIT"):
                    self.window.reset()
            else:
                self.gap = 0
                gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
                hud_mask = hud_cyan_mask(image) if self.guided.mask_hud else None
                if self.maps is not None:
                    gray = cv.remap(gray, *self.maps, cv.INTER_LINEAR)
                    if hud_mask is not None:
                        hud_mask = cv.remap(hud_mask.astype(np.uint8), *self.maps, cv.INTER_NEAREST) > 0
                pose = result["pose"]
                seed = np.array(pose[3:6] + pose[:3])
                refined = self.window.step(gray, seed, hud_mask=hud_mask)
                output["pose"] = np.r_[refined[3:], refined[:3]].tolist()
                output["points"] = cv.projectPoints(
                    self.guided.geom.keypoints7_mm, refined[:3], refined[3:],
                    self.window.K, self.guided.pose_est.D,
                )[0][:, 0]
                output["window"] = len(self.window.frames)
                if self.window.frames and self.window.frames[-1].flow is not None:
                    output["flow_count"] = len(self.window.frames[-1].flow[0])
        output["ms"] = (time.perf_counter() - start) * 1000
        return output
