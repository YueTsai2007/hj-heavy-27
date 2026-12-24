"""Unified low-lag StationTrackerV4 (zero static templates, no 4-layer 2D lag)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2 as cv
import numpy as np

from vision.v4.cad_model import estimate_approx_K, load_station_geometry
from vision.v4.detector import DEFAULT_STAGE1_WEIGHTS, CoarseDetector, fit_planar_hex7
from vision.v4.support import fit_contour_pose, guide_panel, trace_inlay, update_translation
from vision.v4.pose3d import PoseEstimatorV4
from vision.v4.refiner import DEFAULT_ROI_WEIGHTS, GeometricRefiner, hud_cyan_mask


def _lk_coast_step(
    prev_gray: np.ndarray,
    cur_gray: np.ndarray,
    prev_pts: np.ndarray,
    hud_mask: np.ndarray | None,
    hex_xy_mm: np.ndarray,
) -> Optional[np.ndarray]:
    """Short-term bidirectional LK optical flow propagation around the station bevel ring."""
    w = max(24.0, float(np.ptp(prev_pts[:6, 0])))
    mask = np.zeros_like(prev_gray)
    for k, val in ((1.65, 255), (0.85, 0)):
        poly = np.rint(prev_pts[6] + k * (prev_pts[:6] - prev_pts[6])).astype(np.int32)
        cv.fillConvexPoly(mask, poly, val)
    if hud_mask is not None:
        mask[hud_mask > 0] = 0

    x0, y0 = np.maximum(0, np.floor(prev_pts[:6].min(axis=0) * 1.65 - 0.65 * prev_pts[6] - 9).astype(int))
    x1, y1 = np.ceil(prev_pts[:6].max(axis=0) * 1.65 - 0.65 * prev_pts[6] + 9).astype(int)
    x1 = min(prev_gray.shape[1], int(x1))
    y1 = min(prev_gray.shape[0], int(y1))
    if x0 >= x1 or y0 >= y1:
        return None
    region = np.s_[y0:y1, x0:x1]
    p0 = cv.goodFeaturesToTrack(
        prev_gray[region], 90, 0.008, max(4, int(round(w * 0.035))), mask=mask[region], blockSize=5
    )
    if p0 is None or len(p0) < 8:
        return None
    p0 += np.float32([x0, y0])
    opts = dict(winSize=(21, 21), maxLevel=3)
    p1, s1, e1 = cv.calcOpticalFlowPyrLK(prev_gray, cur_gray, p0, None, **opts)
    pb, sb, _ = cv.calcOpticalFlowPyrLK(cur_gray, prev_gray, p1, None, **opts)
    good = (s1[:, 0] > 0) & (sb[:, 0] > 0) & (e1[:, 0] < 24.0) & (np.linalg.norm((pb - p0)[:, 0], axis=1) < 1.4)
    if int(good.sum()) < 7:
        return None
    A, inl = cv.estimateAffinePartial2D(
        p0[good], p1[good], ransacReprojThreshold=max(1.5, 0.014 * w)
    )
    if A is None or int(inl.sum()) < max(6, int(0.5 * good.sum())):
        return None
    scale = float(np.linalg.norm(A[:, 0]))
    if not (0.85 < scale < 1.18):
        return None
    inlier_pts = p0[good][inl.ravel() > 0]
    if float(cv.contourArea(cv.convexHull(inlier_pts))) < 0.08 * w * w:
        return None
    cand = cv.transform(prev_pts[None, :, :].astype(np.float32), A)[0].astype(np.float64)
    return fit_planar_hex7(cand, hex_xy_mm)


def _center_consensus(measurement: np.ndarray, coarse: np.ndarray, flow: np.ndarray | None):
    """Fuse image-plane translations only. Preserve the refined projective shape."""
    span = max(24., float(np.ptp(measurement[:6], axis=0).max()))
    tolerance = max(2., .03 * span)
    offset = coarse[6] - measurement[6]
    ratio = np.ptp(coarse[:6], axis=0).max() / span
    # Truncation can bias all YOLO keypoints. Do not inherit its scale.
    distance = float(np.linalg.norm(offset))
    coarse_weight = .4 if .75 <= ratio <= 1.25 and distance <= 2*tolerance else 0.
    if flow is not None and distance > 2*tolerance:
        # A jump of the refiner alone can be much larger than normal jitter.
        # Require the independent image motion to corroborate the coarse center.
        agreement = np.linalg.norm(flow[6] - coarse[6])
        if agreement < min(2.5*tolerance, .6*distance) and .55 <= ratio <= 1.6:
            coarse_weight = 1. - tolerance / distance
    center = measurement[6] + coarse_weight * offset
    flow_weight = 0.
    if flow is not None:
        innovation = flow[6] - center
        # Differential motion on the rear bevel biases a single similarity fit.
        # Downweight even a high-inlier fit when the shape changes rapidly.
        shape = (flow[:6] - flow[6]) - (measurement[:6] - measurement[6])
        rms = np.sqrt(np.mean(np.sum(shape**2, axis=1)))
        flow_weight = .35 / (1. + (np.linalg.norm(innovation)**2 + rms**2) / tolerance**2)
        center += flow_weight * innovation
    return measurement + (center - measurement[6]), float(flow_weight)


class StationTrackerV4:
    """Unified V4 tracker producing V3-compatible outputs with zero template overfitting."""

    def __init__(
        self,
        size: Tuple[int, int],
        fps: float = 30.0,
        stage1_weights: Path = DEFAULT_STAGE1_WEIGHTS,
        roi_weights: Path = DEFAULT_ROI_WEIGHTS,
        camera: dict | None = None,
        mode: str = "hybrid",
        mask_hud: bool = False,
        smooth_2d: bool = False,
        device: str | None = None,
        max_lost_searches: int = 2,
        protect_seed: bool = False,
        fusion: str = "off",
    ):
        if not (0.0 < fps < 1000.0):
            raise ValueError(f"Invalid frame rate: {fps}")
        self.size = (int(size[0]), int(size[1]))
        self.fps = float(fps)
        if fusion == "guided" and mode != "hybrid":
            raise ValueError("guided fusion requires hybrid mode")
        if fusion not in ("off", "legacy", "adaptive", "guided"):
            raise ValueError(f"Unknown fusion mode: {fusion}")
        self.fusion = fusion
        self.mode = mode
        self.mask_hud = mask_hud
        self.smooth_2d = smooth_2d

        self.geom = load_station_geometry()
        self.hex_xy_mm = self.geom.keypoints7_mm[:, :2].copy()
        self.detector = CoarseDetector(stage1_weights, device=device, max_lost_searches=max_lost_searches)
        self.refiner = GeometricRefiner(
            geom=self.geom,
            protect_seed=protect_seed,
            mode=mode,
            roi_weights=roi_weights,
            mask_hud=mask_hud,
            device=device if device is not None else "cpu",
        )
        self.pose_est: Optional[PoseEstimatorV4] = (
            PoseEstimatorV4(camera, self.size) if camera is not None else None
        )

        self.prev_ts: Optional[float] = None
        self.reset()

    def reset(self) -> None:
        self.panel_observation = None
        self.prev_gray: Optional[np.ndarray] = None
        self.last_pts: Optional[np.ndarray] = None
        self.last_smooth_pts: Optional[np.ndarray] = None
        self.miss_age = 0
        self.coast_time = 0.0
        self.obs_streak = 0
        self.ever_confirmed = False
        self.last_rvec: Optional[np.ndarray] = None
        self.last_tvec: Optional[np.ndarray] = None
        if self.pose_est is not None:
            self.pose_est.reset()

    def step(
        self,
        im: np.ndarray,
        timestamp: float | None = None,
        odom_twist: Tuple[float, float, float] | None = None,
    ) -> dict:
        if im.ndim != 3 or im.shape[2] != 3 or (im.shape[1], im.shape[0]) != self.size:
            raise ValueError(f"Expected BGR frame of size {self.size}, got {im.shape}")

        t_start = time.perf_counter()
        dt = 1.0 / self.fps
        if timestamp is not None:
            if not np.isfinite(timestamp):
                raise ValueError("Non-finite timestamp")
            if self.prev_ts is not None:
                dt = float(timestamp - self.prev_ts)
                if dt <= 0.0:
                    raise ValueError("Expected strictly increasing timestamps in seconds")
            self.prev_ts = float(timestamp)

        if dt > 0.30:
            self.reset()

        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)

        # Optical-flow prior prediction for Stage-1 ROI placement when already tracking.
        hud_m = None
        flow_pts = None
        prior_pts = None
        max_gap = 6 if self.fusion == "guided" else 3
        if self.last_pts is not None and self.prev_gray is not None and self.miss_age <= max_gap:
            hud_m = hud_cyan_mask(im) if self.mask_hud else None
            flow_pts = _lk_coast_step(self.prev_gray, gray, self.last_pts, hud_m, self.hex_xy_mm)
            prior_pts = flow_pts if flow_pts is not None else self.last_pts

        # 1. Stage-1 coarse detection.
        t0 = time.perf_counter()
        coarse_pts, score, roi_box, searches = self.detector.detect_frame(
            im, prior_pts=prior_pts, miss_age=self.miss_age
        )
        # Retry a smaller crop only on an active track with reliable LK.
        # Keep normal confidence and photometric gates for confirmation.
        if (self.fusion == "guided" and coarse_pts is None and flow_pts is not None
                and self.ever_confirmed and searches < 2 and dt <= 2./self.fps):
            candidate, confidence, box, count = self.detector.retry_partial(im, flow_pts)
            searches += count
            if candidate is not None:
                coarse_pts, score, roi_box = candidate, confidence, box
        ms_det = (time.perf_counter() - t0) * 1000.0

        # A short YOLO gap may still have independently verifiable lamp contours.
        # A flow seed is never a new observation or a control confirmation.
        partial = (self.fusion == "guided" and coarse_pts is None and flow_pts is not None
                   and self.ever_confirmed and self.coast_time + dt <= .25
                   and self.miss_age < 6 and dt <= 2./self.fps)
        # 2. Stage-2 exposure-adaptive 3D geometric refinement (or non-confirming short COAST).
        ms_ref = 0.0
        ms_pose = 0.0
        out_pts = None
        measurement = None
        flow_weight = 0.0
        raw_coarse = coarse_pts
        inlay_dict: Dict[int, list] = {}
        edge_count = 0
        inlay_count = 0
        geom_rmse = float("inf")
        roi_net_pts = None
        pose_out = None
        observed = False
        confirmed = False
        state = "LOST"
        edges_out = []
        hex_prob_48 = None
        inlay_probs_48 = None
        ambiguity = 1.0

        guided = self.fusion == "guided"
        contours = {}
        factor = 1.
        if partial:
            # Only recenter a coast with independent edges on separated slots.
            span = np.ptp(flow_pts[:6,0])
            offsets = []
            for slot, lamp in self.geom.inlays.items():
                j = lamp.edge_idx
                a, b = flow_pts[j], flow_pts[(j+1)%6]
                seed = flow_pts[6] + 1.35*((a+b)/2 - flow_pts[6])
                poly = trace_inlay(im, seed, b-a, span, hud_m)
                if poly is not None:
                    contours[slot] = poly.tolist()
                    offsets.append(cv.minAreaRect(poly.astype(np.float32))[0]-seed)
            if len(offsets) >= 3:
                delta = np.median(offsets, axis=0)
                if np.linalg.norm(delta) < .04*span:
                    prior_pts = flow_pts + .25*delta
        if coarse_pts is not None:
            t1 = time.perf_counter()
            prior_pose = (
                (self.pose_est.state.rvec, self.pose_est.state.tvec_mm)
                if (self.pose_est is not None and self.pose_est.state is not None)
                else (self.last_rvec, self.last_tvec)
                if (self.last_rvec is not None and self.last_tvec is not None and self.miss_age <= 1)
                else None
            )
            K = self.pose_est.K if self.pose_est is not None else None
            D = self.pose_est.D if self.pose_est is not None else None
            ref = self.refiner.refine(im, coarse_pts, K=K, D=D, prior_pose=prior_pose, mask_hud=self.mask_hud)
            ms_ref = (time.perf_counter() - t1) * 1000.0

            out_pts = ref.points
            edge_count = ref.edge_count
            inlay_count = ref.inlay_count
            geom_rmse = ref.geom_rmse_px
            roi_net_pts = ref.roi_net_points
            edges_out = ref.edges
            hex_prob_48 = ref.hex_prob_48
            inlay_probs_48 = ref.inlay_probs_48
            ambiguity = ref.ambiguity_ratio
            inlay_dict = {
                int(k): [float(v.uv[0]), float(v.uv[1]), float(v.conf)]
                for k, v in ref.inlays.items()
            }

            measurement = out_pts
            pose_r, pose_t = ref.rvec, ref.tvec_mm
            if (self.fusion == "legacy" and self.pose_est is None and self.mode == "hybrid"
                    and flow_pts is not None and self.miss_age == 0):
                span = max(24., float(np.ptp(out_pts[:6, 0])))
                disagreement = np.linalg.norm(flow_pts - out_pts, axis=1).max() / span
                if disagreement < 0.25:
                    gain = max(1. / self.fps, (disagreement / 0.25) ** 4)
                    fused = fit_planar_hex7(flow_pts + min(gain, 1.) * (out_pts - flow_pts), self.hex_xy_mm)
                    if fused is not None:
                        out_pts = fused
                        flow_weight = 1. - min(gain, 1.)

            # Adaptive output must not drive the next LK estimate or YOLO crop.
            # Retain the same prediction state as the original, unfused tracker.
            next_prior = None
            if (guided or (self.fusion == "adaptive" and self.pose_est is None)) and self.mode == "hybrid":
                next_prior = measurement.copy()
                reliable_flow = flow_pts if self.miss_age == 0 and dt <= 2. / self.fps else None
                out_pts, flow_weight = _center_consensus(measurement, raw_coarse, reliable_flow)

                if guided and ref.valid:
                    if hud_m is None and self.mask_hud:
                        hud_m = hud_cyan_mask(im)
                    out_pts, factor, self.panel_observation = guide_panel(
                        gray, hud_m, self.geom, measurement, out_pts, raw_coarse,
                        reliable_flow, self.panel_observation, self.last_pts,
                    )
                    span = float(np.ptp(out_pts[:6, 0]))
                    for slot, obs in ref.inlays.items():
                        edge = self.geom.inlays[slot].edge_idx
                        tangent = out_pts[(edge+1)%6]-out_pts[edge]
                        uv = obs.uv
                        if D is not None and np.any(D):
                            ray = np.linalg.solve(K, np.r_[uv, 1.])
                            uv = cv.projectPoints(ray[None], np.zeros(3), np.zeros(3), K, D)[0][0,0]
                            inlay_dict[slot][:2] = uv.tolist()
                        poly = trace_inlay(im, uv, tangent, span, hud_m)
                        if poly is not None:
                            contours[slot] = poly.tolist()
                    if self.pose_est is not None:
                        # Do not duplicate correlated observations in the EKF.
                        # Trust a converged silhouette solution over a 2D seed.
                        trusted = any(v.source == "silhouette" for v in ref.inlays.values())
                        fit = None if trusted else fit_contour_pose(
                            self.geom, contours, ref.rvec, ref.tvec_mm, K, D, span)
                        if fit is not None:
                            pose_r, pose_t = fit
                            out_pts = cv.projectPoints(self.geom.keypoints7_mm, pose_r, pose_t, K, D)[0][:,0]
                            factor = float(np.ptp(out_pts[:6,0])/np.ptp(measurement[:6,0]))
                        elif not trusted:
                            # Do not infer metric depth from a 2D fastener fit.
                            pose_t = update_translation(ref.tvec_mm, out_pts[6], K, D, .3)
                    elif len(contours) >= 4:
                        # Approximate intrinsics may guide pixels only. Never publish
                        # this auxiliary solution as a metric pose.
                        approx = estimate_approx_K(*self.size)
                        fit = fit_contour_pose(
                            self.geom, contours, ref.rvec, ref.tvec_mm, approx, np.zeros(5), span)
                        if fit is not None:
                            projected = cv.projectPoints(
                                self.geom.keypoints7_mm, *fit, approx, None)[0][:, 0]
                            if np.linalg.norm(projected[6] - out_pts[6]) < .05 * span:
                                out_pts = projected
                                factor = float(np.ptp(out_pts[:6,0])/np.ptp(measurement[:6,0]))
                elif guided:
                    self.panel_observation = None

            if self.smooth_2d and self.last_smooth_pts is not None:
                # Optional display-only mild smoothing (disabled by default for zero control lag).
                span = max(24.0, float(np.ptp(out_pts[:6, 0])))
                move = float(np.linalg.norm(out_pts[6] - self.last_smooth_pts[6])) / span
                alpha = float(np.clip(0.45 + 6.0 * move, 0.45, 1.0))
                out_pts = self.last_smooth_pts + alpha * (out_pts - self.last_smooth_pts)
            self.last_smooth_pts = out_pts.copy()

            observed = True
            supported = ref.valid and (edge_count >= 2 or inlay_count >= 2)
            self.obs_streak = self.obs_streak + 1 if not guided or supported else 0
            was_missing = self.miss_age > 0
            self.miss_age = 0
            self.coast_time = 0.0
            self.last_pts = out_pts.copy() if next_prior is None else next_prior
            if ref.valid:
                self.last_rvec, self.last_tvec = ref.rvec.copy(), ref.tvec_mm.copy()
            confirmed = self.obs_streak >= 2
            if confirmed:
                self.ever_confirmed = True
            state = "RECOVER" if was_missing and self.ever_confirmed else ("TRACK" if confirmed else "INIT")

            # 3. Unified 3D EKF (only when calibrated).
            if self.pose_est is not None:
                t2 = time.perf_counter()
                span = max(24.0, float(np.ptp(out_pts[:6, 0])))
                pose_out = self.pose_est.step(
                    pose_r if ref.valid else None,
                    pose_t if ref.valid else None,
                    confirmed=confirmed,
                    dt=dt,
                    geom_rmse_px=geom_rmse if np.isfinite(geom_rmse) else 4.0,
                    edge_count=edge_count,
                    inlay_count=inlay_count,
                    width_px=span,
                    odom_twist=odom_twist,
                )
                ms_pose = (time.perf_counter() - t2) * 1000.0
        else:
            self.panel_observation = None
            self.obs_streak = 0
            self.miss_age += 1
            self.coast_time += dt
            self.last_smooth_pts = None
            # Non-confirming short-term LK coast (never triggers confirmed=True!).
            if guided and flow_pts is None:
                prior_pts = None
            if self.ever_confirmed and prior_pts is not None and self.coast_time <= 0.25 and self.miss_age <= 6:
                out_pts = prior_pts
                self.last_pts = prior_pts.copy()
                state = "COAST"
            else:
                if self.miss_age > 6 or self.coast_time > 0.25:
                    self.last_pts = None
                    self.last_rvec = None
                    self.last_tvec = None
                    self.ever_confirmed = False
                state = "LOST"
            if self.pose_est is not None:
                self.pose_est.step(None, None, confirmed=False, dt=dt, odom_twist=odom_twist)

        if guided and state == "LOST":
            self.last_pts = None
            self.ever_confirmed = False
            self.last_rvec = self.last_tvec = None
        self.prev_gray = gray
        total_ms = (time.perf_counter() - t_start) * 1000.0
        tracking_state = {
            "LOST": "SEARCH",
            "INIT": "VERIFY",
            "RECOVER": "RELOCALIZE",
            "COAST": "COAST",
            "TRACK": "PARTIAL" if (edge_count < 3 and inlay_count < 2) else "TRACK",
        }.get(state, state)

        return {
            "state": state,
            "tracking_state": tracking_state,
            "score": float(score),
            "points": out_pts,
            "raw_coarse_points": raw_coarse,
            "measurement": measurement,
            "flow_pts": flow_pts,
            "flow_weight": flow_weight,
            "roi_net_points": roi_net_pts,
            "inlays": inlay_dict,
            "contours": contours,
            "scale_factor": factor,
            "edges": edges_out,
            "edge_count": int(edge_count),
            "inlay_count": int(inlay_count),
            "geom_rmse_px": float(geom_rmse) if np.isfinite(geom_rmse) else None,
            "ambiguity_ratio": float(ambiguity),
            "confirmed": bool(confirmed),
            "observed": bool(observed),
            "pose": pose_out,
            "pose_covariance": self.pose_est.cov6 if (self.pose_est is not None and pose_out is not None) else None,
            "T_base_station": self.pose_est.base_pose if (self.pose_est is not None and pose_out is not None) else None,
            "roi": roi_box,
            "searches": int(searches),
            "ms": round(total_ms, 2),
            "latency_ms": round(total_ms, 2),
            "stage_ms": {
                "detector": round(ms_det, 2),
                "refiner": round(ms_ref, 2),
                "pose": round(ms_pose, 2),
            },
            "hex_prob_48": hex_prob_48,
            "inlay_probs_48": inlay_probs_48,
        }
