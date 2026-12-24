"""V5 outputs an experimental camera-frame pose alongside the original Guided result."""
import time

import cv2 as cv
import numpy as np

from vision.v4.roi_net import hud_cyan_mask
from vision.v4.tracker import StationTrackerV4
from .window import PoseWindow
from .guard import EvidenceGate
from .stabilizer import Stabilizer
from .subpixel import InlayFit
from .translation import TranslationFit


class StationTrackerV5:
    def __init__(self, size, camera, fps=30., installed=(), length=5, mask_hud=False, guarded=False, stabilize=False, subpixel=False, joint=False, plus=False):
        joint = joint or plus
        self.translation = None
        if subpixel and joint:
            raise ValueError("Choose either joint or serial edge fitting")
        self.joint = joint
        stabilize = stabilize or joint
        stabilize = stabilize or subpixel
        self.edge = None
        if stabilize and camera is None:
            raise ValueError("Stabilization requires camera intrinsics")
        self.stabilizer = None
        self.gate = EvidenceGate() if guarded or stabilize else None
        self.guided = StationTrackerV4(size, fps=fps, camera=camera, mask_hud=mask_hud, fusion="guided")
        self.window = None
        self.maps = None
        self.gap = 0
        if camera is not None:
            K, D = self.guided.pose_est.K, self.guided.pose_est.D
            if np.any(D):
                self.maps = cv.initUndistortRectifyMap(K, D, None, K, size, cv.CV_32FC1)
            if plus:
                self.translation = TranslationFit(self.guided.geom,K,D)
            if subpixel:
                self.edge = InlayFit(self.guided.geom,K,D)
            if stabilize:
                self.stabilizer = Stabilizer(self.guided.geom.keypoints7_mm, K, D)
            self.window = PoseWindow(size, K, installed, length, joint=joint)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.window is not None:
            self.window.close()

    def reset(self):
        self.guided.reset()
        if self.translation is not None:
            self.translation.reset()
        if self.edge is not None:
            self.edge.reset()
        if self.stabilizer is not None:
            self.stabilizer.reset()
        if self.gate is not None:
            self.gate.reset()
        self.gap = 0
        if self.window is not None:
            self.window.reset()

    def step(self, image, timestamp=None):
        start = time.perf_counter()
        if timestamp is not None and self.guided.prev_ts is not None and timestamp - self.guided.prev_ts > 0.25:
            self.reset()
        result = self.guided.step(image, timestamp)
        output = self.refine_observation(image, result)
        output["ms"] = (time.perf_counter() - start) * 1000
        return output

    def refine_observation(self, image, result):
        """Apply V5 to one sequential Guided observation, live or recorded."""
        confirmed = result["confirmed"]
        reason, slots, limit = "disabled", 0, None
        if self.gate is not None:
            confirmed, reason, slots, limit = self.gate.check(result, self.guided.geom)
            if not confirmed and result["confirmed"]:
                result = dict(result, confirmed=False, pose=None, state="REJECTED",
                              T_base_station=None, pose_covariance=None, points=None)
            if self.window is not None and limit:
                while len(self.window.frames) >= limit:
                    self.window.frames.popleft()
        output = dict(guided=result, confirmed=confirmed, evidence=reason, slots=slots,
                      window_limit=limit, pose=None, points=result["points"], window=0, flow_count=0)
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
        if getattr(self, 'stabilizer', None) is not None:
            output['state'] = result['state']
            self.stabilizer.update(image, output)
            if self.edge is not None:
                self.edge.update(image, output)
            if self.joint:
                edge = self.window.frames[-1].edge if output["window"] else None
                output.update(edge_used=edge is not None, edge_slots=edge.slots if edge else [])
                if self.translation is not None:
                    self.translation.update(image,output)
        return output
