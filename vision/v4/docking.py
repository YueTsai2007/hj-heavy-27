"""Hardened planar 3-DoF docking controller (mm, s, rad). No actuator IO.

Improvements over V3.1 (vision/docking/dock.py):
1. Fixes prior-overwrite bug: evaluates Huber residual at BOTH the velocity/odometry
   prior and the current visual estimate rel = T_base_station @ inv(T_goal_station),
   initializing Gauss-Newton from the lower-residual hypothesis (resilient to wheel slip!).
2. Supports joint 7-point + observed 3D inlay reprojection optimization when available.
3. Optional chassis odometry twist & latency compensation (now - stamp, capped safely).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2 as cv
import numpy as np

from vision.v4.cad_model import StationGeometry, load_station_geometry
from vision.v4.pose3d import PoseEstimatorV4, _is_rigid, _planar_se3


def pose_error_3dof(T: np.ndarray) -> np.ndarray:
    """Extract [forward_mm, left_mm, yaw_rad] from a 4x4 planar transform."""
    return np.array([T[0, 3], T[1, 3], np.arctan2(T[1, 0], T[0, 0])], dtype=np.float64)


def project_3d(pts_mm: np.ndarray, T_cam_obj: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    pts_cam = pts_mm @ T_cam_obj[:3, :3].T + T_cam_obj[:3, 3]
    if float(pts_cam[:, 2].min()) <= 1.0:
        raise ValueError("Target behind camera")
    rvec, _ = cv.Rodrigues(T_cam_obj[:3, :3])
    uv, _ = cv.projectPoints(pts_mm, rvec, T_cam_obj[:3, 3], K, D)
    return uv.reshape(-1, 2)


def teach_goal(samples: list[np.ndarray]) -> np.ndarray:
    """Robust SE(3) average of stationary correctly docked T_base_station samples."""
    arr = np.asarray(samples, dtype=np.float64)
    if len(arr) < 20 or not all(_is_rigid(m) for m in arr):
        raise ValueError("Need at least 20 valid rigid transforms to teach goal")

    def _mean(group: np.ndarray) -> np.ndarray:
        u, _, vt = np.linalg.svd(group[:, :3, :3].mean(axis=0))
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = u @ np.diag([1.0, 1.0, float(np.linalg.det(u @ vt))]) @ vt
        T[:3, 3] = np.median(group[:, :3, 3], axis=0)
        return T

    g = _mean(arr)
    keep = []
    for m in arr:
        t_err = float(np.linalg.norm(m[:3, 3] - g[:3, 3]))
        r_err = float(np.linalg.norm(cv.Rodrigues(m[:3, :3] @ g[:3, :3].T)[0]))
        if t_err < 12.0 and r_err < 0.035:
            keep.append(m)
    if len(keep) < max(16, int(0.8 * len(arr))):
        raise ValueError("Unstable stationary reference frames")
    return _mean(np.asarray(keep))


class DockV4:
    """Planar 3-DoF visual docking state machine with strict safety fail-safes."""

    def __init__(
        self,
        camera_cfg: dict,
        goal_T_base_station: np.ndarray,
        geom: StationGeometry | None = None,
        tol: Tuple[float, float, float] = (10.0, 8.0, float(np.deg2rad(1.5))),
        hold_s: float = 0.4,
        max_vel: Tuple[float, float, float, float] = (220.0, -120.0, 160.0, 0.40),
    ):
        self.geom = geom if geom is not None else load_station_geometry()
        est = PoseEstimatorV4(camera_cfg, tuple(camera_cfg["size"]))
        if not est.has_base or not _is_rigid(goal_T_base_station):
            raise ValueError("Valid camera extrinsics T_base_camera and rigid goal transform required")
        self.T_cam_base = est.T_camera_base
        self.K = est.K
        self.D = est.D
        self.size = np.asarray(camera_cfg["size"], dtype=np.float64)
        self.goal = np.asarray(goal_T_base_station, dtype=np.float64)
        self.goal_inv = np.linalg.inv(self.goal)
        self.tol = np.asarray(tol, dtype=np.float64)
        self.hold_s = float(hold_s)
        self.vx_max, self.vx_min, self.vy_max, self.w_max = max_vel

        # Validate goal projects in front of camera.
        project_3d(self.geom.keypoints7_mm, self.T_cam_base @ self.goal, self.K, self.D)
        self.last_stamp: Optional[float] = None
        self.reset()

    def reset(self) -> None:
        self.v = np.zeros(3, dtype=np.float64)
        self.count = 0
        self.prev_err: Optional[np.ndarray] = None
        self.since: Optional[float] = None
        self.ready = False

    def _assemble_obs(
        self, points7: np.ndarray, inlays: Dict[int, list] | None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts3_list = [self.geom.keypoints7_mm]
        obs_list = [points7]
        w_list = [np.ones(7, dtype=np.float64)]
        if inlays:
            extra_3d = []
            extra_2d = []
            extra_w = []
            for k, val in sorted(inlays.items()):
                sid = int(k)
                if sid not in self.geom.inlays:
                    continue
                if isinstance(val, dict):
                    uv = [val["u"], val["v"]]
                    conf = float(val.get("conf", 0.7))
                else:
                    uv = [val[0], val[1]]
                    conf = float(val[2]) if len(val) >= 3 else 0.7
                if np.isfinite(uv).all() and 0.15 <= conf <= 1.0:
                    extra_3d.append(self.geom.inlays[sid].center_mm)
                    extra_2d.append(uv)
                    extra_w.append(0.85 * conf)
            if extra_3d:
                pts3_list.append(np.asarray(extra_3d, dtype=np.float64))
                obs_list.append(np.asarray(extra_2d, dtype=np.float64))
                w_list.append(np.asarray(extra_w, dtype=np.float64))
        return np.vstack(pts3_list), np.vstack(obs_list), np.concatenate(w_list)

    def _eval_huber_cost(
        self,
        e: np.ndarray,
        pts3: np.ndarray,
        obs_2d: np.ndarray,
        weights: np.ndarray,
        delta: float = 2.0,
    ) -> float:
        try:
            pred = project_3d(pts3, self.T_cam_base @ _planar_se3(*e) @ self.goal, self.K, self.D)
        except ValueError:
            return float("inf")
        r = np.abs((obs_2d - pred).ravel())
        ww = np.repeat(weights, 2)
        quad = r <= delta
        rho = np.where(quad, 0.5 * r * r, delta * (r - 0.5 * delta))
        return float((ww * rho).sum())

    def solve(
        self,
        T_base_station: np.ndarray,
        points7: np.ndarray,
        dt: float,
        inlays: Dict[int, list] | None = None,
        odom_twist: Tuple[float, float, float] | None = None,
    ) -> Tuple[np.ndarray, float, np.ndarray, str]:
        """Planar 3-DoF Gauss-Newton refinement with dual-hypothesis initialization."""
        rel = T_base_station @ self.goal_inv
        e_vis = pose_error_3dof(rel)
        if abs(float(T_base_station[2, 3] - self.goal[2, 3])) > 65.0 or float(rel[2, 2]) < 0.93:
            raise ValueError("plane mismatch")

        pts3, obs_2d, weights = self._assemble_obs(points7, inlays)

        # Evaluate BOTH visual estimate and motion prior to avoid wheel-slip lock-in.
        e_init = e_vis.copy()
        init_src = "visual"
        prior = None
        if self.prev_err is not None:
            v_use = np.asarray(odom_twist, dtype=np.float64) if odom_twist is not None else self.v
            prior = pose_error_3dof(_planar_se3(*(-v_use * dt)) @ _planar_se3(*self.prev_err))
            c_vis = self._eval_huber_cost(e_vis, pts3, obs_2d, weights)
            c_pri = self._eval_huber_cost(prior, pts3, obs_2d, weights)
            if c_pri < c_vis:
                e_init = prior.copy()
                init_src = "prior"

        def _pred(u: np.ndarray) -> np.ndarray:
            return project_3d(pts3, self.T_cam_base @ _planar_se3(*u) @ self.goal, self.K, self.D)

        e = e_init
        step = np.array([0.1, 0.1, 1e-4], dtype=np.float64)
        ww = np.repeat(weights, 2)
        H_mat = np.eye(3, dtype=np.float64)

        for _ in range(8):
            base = _pred(e)
            r = (obs_2d - base).ravel()
            J = np.stack([((_pred(e + d) - base) / s).ravel() for d, s in zip(np.diag(step), step)], axis=1)
            huber = np.minimum(1.0, 2.0 / np.maximum(0.01, np.abs(r)))
            A = J.T * (huber * ww)[None, :]
            H_mat = A @ J
            rhs = A @ r
            # Apply gentle yaw prior only when visual estimate is close to motion prior (not during slip).
            if prior is not None and abs(e[2] - prior[2]) < 0.06 and np.linalg.norm(e[:2] - prior[:2]) < 25.0:
                prec = 1.0 / (0.012 + dt * 0.16) ** 2
                H_mat[2, 2] += prec
                rhs[2] += prec * (prior[2] - e[2])
            delta = np.linalg.solve(H_mat + np.diag([1e-6, 1e-6, 1e-6]), rhs)
            delta = np.clip(delta, [-120.0, -120.0, -0.35], [120.0, 120.0, 0.35])
            e = e + delta
            if float(np.linalg.norm(delta / step)) < 0.01:
                break

        res_all = np.linalg.norm(obs_2d - _pred(e), axis=1)
        rms = float(np.sqrt(np.mean(res_all * res_all)))
        sigma = np.sqrt(np.maximum(0.0, np.diag(np.linalg.inv(H_mat + np.diag([1e-6, 1e-6, 1e-6]))))) * max(1.0, rms)
        if (
            not np.isfinite(np.concatenate([e, sigma, [rms]])).all()
            or rms > 3.2
            or float(res_all.max()) > 7.5
            or np.any(sigma > [55.0, 85.0, 0.12])
            or np.any(np.abs(e) > [1700.0, 650.0, 0.78])
        ):
            raise ValueError("uncertain geometry")
        return e, rms, sigma, init_src

    def step(
        self,
        result: dict,
        stamp: float,
        now: float,
        odom_twist: Tuple[float, float, float] | None = None,
    ) -> dict:
        def _stop(reason: str) -> dict:
            self.reset()
            return {"state": reason, "velocity": [0.0, 0.0, 0.0], "ready": False, "error": None}

        if not np.isfinite([stamp, now]).all() or now < stamp or now - stamp > 0.15:
            return _stop("STALE")
        if self.last_stamp is not None and stamp <= self.last_stamp:
            return _stop("TIME")
        dt = stamp - self.last_stamp if self.last_stamp is not None else 0.0
        self.last_stamp = stamp
        if dt > 0.22:
            self.reset()
        if not result.get("observed") or not result.get("confirmed"):
            return _stop("LOST")
        T = result.get("T_base_station")
        if T is None or result.get("pose") is None:
            return _stop("NO_POSE")
        T_arr = np.asarray(T, dtype=np.float64)
        p_raw = result.get("points")
        if p_raw is None:
            return _stop("INVALID")
        p = np.asarray(p_raw, dtype=np.float64)
        if (
            not _is_rigid(T_arr)
            or p.shape != (7, 2)
            or not np.isfinite(p).all()
            or np.any(p < 0.0)
            or np.any(p >= self.size)
            or float(np.ptp(p[:6, 0])) < 40.0
        ):
            return _stop("INVALID")

        try:
            e, rms, sigma, init_src = self.solve(T_arr, p, dt, result.get("inlays"), odom_twist=odom_twist)
        except (ValueError, cv.error, np.linalg.LinAlgError):
            return _stop("REJECT")

        # Allow modest jump tolerance scaled by dt (wheel slip recovery handled cleanly).
        if self.prev_err is not None:
            jump_lim = np.array([35.0 + 550.0 * dt, 35.0 + 550.0 * dt, 0.065 + dt])
            if np.any(np.abs(self.prev_err - e) > jump_lim):
                return _stop("JUMP")

        self.prev_err = e
        self.count += 1

        # Latency compensation for transport/inference delay (uses odometry if available, else last cmd).
        latency = float(np.clip(now - stamp, 0.0, 0.12))
        v_comp = np.asarray(odom_twist, dtype=np.float64) if odom_twist is not None else self.v
        e_ctrl = pose_error_3dof(_planar_se3(*(-v_comp * latency)) @ _planar_se3(*e)) if latency > 0.005 else e

        if self.count < 3:
            state = "VERIFY"
        elif np.all(np.abs(e_ctrl) <= self.tol * (1.4 if self.ready else 1.0)):
            self.v[:] = 0.0
            if self.since is None:
                self.since = stamp
            self.ready = (stamp - self.since) >= self.hold_s
            state = "ALIGNED" if self.ready else "SETTLE"
        else:
            self.ready = False
            self.since = None
            far = abs(e_ctrl[1]) > 75.0 or abs(e_ctrl[2]) > 0.15
            state = "ALIGN" if far else "APPROACH"
            goal_v = np.clip(
                e_ctrl * np.array([1.5, 1.8, 1.8]),
                [self.vx_min, -self.vy_max, -self.w_max],
                [self.vx_max, self.vy_max, self.w_max],
            )
            if far:
                goal_v[0] = min(0.0, goal_v[0])
            dist_xy = float(np.linalg.norm(e_ctrl[:2]))
            if dist_xy < 85.0:
                goal_v[:2] = np.clip(goal_v[:2], -55.0, 55.0)
            accel_lim = np.array([400.0, 400.0, 1.2]) * min(0.1, max(0.01, dt))
            self.v += np.clip(goal_v - self.v, -accel_lim, accel_lim)

        return {
            "state": state,
            "velocity": self.v.tolist(),
            "ready": self.ready,
            "error": e.tolist(),
            "error_compensated": e_ctrl.tolist(),
            "rmse_px": rms,
            "sigma": sigma.tolist(),
            "init_source": init_src,
            "expires_at": stamp + 0.15,
        }
