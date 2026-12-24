"""Unified Left-Error 3D Pose EKF consuming non-coplanar refiner poses directly.

Supports optional chassis odometry / IMU velocity twist (vx_mm_s, vy_mm_s, omega_rad_s)
mapped rigorously through T_base_camera via SE(3) adjoint kinematics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2 as cv
import numpy as np


def _is_rigid(T: np.ndarray) -> bool:
    a = np.asarray(T, dtype=np.float64)
    return (
        a.shape == (4, 4)
        and np.isfinite(a).all()
        and np.allclose(a[3], [0.0, 0.0, 0.0, 1.0], atol=1e-5)
        and float(np.linalg.det(a[:3, :3])) > 0.999
        and np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-3)
    )


def _planar_se3(dx_mm: float, dy_mm: float, dyaw_rad: float) -> np.ndarray:
    c, s = np.cos(dyaw_rad), np.sin(dyaw_rad)
    return np.array(
        [
            [c, -s, 0.0, dx_mm],
            [s, c, 0.0, dy_mm],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _left_rotate(rvec: np.ndarray, delta: np.ndarray) -> np.ndarray:
    R_cur, _ = cv.Rodrigues(rvec)
    R_inc, _ = cv.Rodrigues(delta)
    r_new, _ = cv.Rodrigues(R_inc @ R_cur)
    return r_new.ravel()


def _pose_to_mat(rvec: np.ndarray, tvec_mm: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3], _ = cv.Rodrigues(rvec)
    T[:3, 3] = tvec_mm
    return T


@dataclass
class PoseState:
    rvec: np.ndarray  # (3,)
    tvec_mm: np.ndarray  # (3,)


class PoseEstimatorV4:
    """Left-error 12-state EKF [t(3), r(3), v(3), w(3)] with optional odometry prediction."""

    def __init__(self, camera_cfg: dict, size: Tuple[int, int]):
        self.K = np.asarray(camera_cfg["K"], dtype=np.float64)
        self.D = np.asarray(camera_cfg.get("distortion", [0, 0, 0, 0, 0]), dtype=np.float64).ravel()
        if (
            tuple(camera_cfg["size"]) != tuple(size)
            or self.K.shape != (3, 3)
            or min(self.K[0, 0], self.K[1, 1]) <= 0.0
            or self.D.size not in (4, 5, 8, 12, 14)
            or not (np.isfinite(self.K).all() and np.isfinite(self.D).all())
        ):
            raise ValueError("Invalid camera resolution, intrinsics K, or distortion D")

        self.has_base = "T_base_camera" in camera_cfg
        self.T_base_camera = (
            np.asarray(camera_cfg["T_base_camera"], dtype=np.float64) if self.has_base else np.eye(4, dtype=np.float64)
        )
        if not _is_rigid(self.T_base_camera):
            raise ValueError("T_base_camera must be a valid 4x4 rigid transform")
        self.T_camera_base = np.linalg.inv(self.T_base_camera)

        self.state: Optional[PoseState] = None
        self.rate = np.zeros(6, dtype=np.float64)  # [vx, vy, vz (mm/s), wx, wy, wz (rad/s)]
        self.P: Optional[np.ndarray] = None
        self.nis: Optional[float] = None
        self.missed = 0
        self.base_pose: Optional[np.ndarray] = None
        self.cov6: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.state = None
        self.rate[:] = 0.0
        self.P = None
        self.nis = None
        self.missed = 0
        self.base_pose = None
        self.cov6 = None

    def _init_filter(self, rvec: np.ndarray, tvec_mm: np.ndarray) -> None:
        self.state = PoseState(rvec.astype(np.float64).copy(), tvec_mm.astype(np.float64).copy())
        self.rate[:] = 0.0
        self.P = np.diag(np.square([3.0, 3.0, 10.0, 0.035, 0.035, 0.025, 220.0, 220.0, 450.0, 0.6, 0.6, 0.4]))
        self.missed = 0

    def predict(
        self,
        dt: float,
        odom_twist: Tuple[float, float, float] | None = None,
    ) -> Optional[PoseState]:
        if self.state is None or self.P is None:
            return None
        dt = float(np.clip(dt, 1e-4, 0.5))
        self.nis = None
        F = np.eye(12, dtype=np.float64)

        if odom_twist is not None and self.has_base:
            vx, vy, omega = odom_twist
            # Exact SE(3) relative motion of static station in camera frame.
            T_step_base = _planar_se3(vx * dt, vy * dt, omega * dt)
            T_step_cam = self.T_camera_base @ np.linalg.inv(T_step_base) @ self.T_base_camera
            T_next = T_step_cam @ _pose_to_mat(self.state.rvec, self.state.tvec_mm)
            r_next, _ = cv.Rodrigues(T_next[:3, :3])
            prior = PoseState(r_next.ravel(), T_next[:3, 3].copy())
            F[:3, :3] = T_step_cam[:3, :3]
            F[3:6, 3:6] = T_step_cam[:3, :3]
            F[:6, 6:] = 0.0
            # Keep modest process noise accounting for tire slip / odom bias.
            q_pose = [1.5, 1.5, 4.0, 0.015, 0.015, 0.012]
        else:
            step = self.rate * dt
            F[:6, 6:] = dt * np.eye(6)
            F[3:6, 3:6], _ = cv.Rodrigues(step[3:])
            prior = PoseState(
                _left_rotate(self.state.rvec, step[3:]),
                self.state.tvec_mm + step[:3],
            )
            q_pose = [2.5, 2.5, 8.0, 0.025, 0.025, 0.020]

        Q = np.diag(np.square(q_pose + [85.0, 85.0, 160.0, 0.25, 0.25, 0.18])) * (dt * 30.0)
        self.P = F @ self.P @ F.T + Q
        self.state = prior
        return prior

    def _observe(self, t_mm: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x, y, z = t_mm
        fx, fy = self.K[0, 0], self.K[1, 1]
        J = np.array(
            [[fx / z, 0.0, -x * fx / (z * z)], [0.0, fy / z, -y * fy / (z * z)], [0.0, 0.0, 1.0 / z]],
            dtype=np.float64,
        )
        return np.array([self.K[0, 2] + x * fx / z, self.K[1, 2] + y * fy / z, np.log(z)], dtype=np.float64), J

    def _adaptive_R(self, geom_rmse_px: float, edge_count: int, inlay_count: int, width_px: float) -> np.ndarray:
        """Scale measurement noise from actual geometric support instead of fixed magic numbers."""
        w = max(30.0, width_px)
        # Pixel noise scales down with strong edge + inlay count.
        support_bonus = 1.0 + 0.65 * max(0, 4 - edge_count) + 0.45 * max(0, 3 - inlay_count)
        sigma_px = float(np.clip(max(0.65, geom_rmse_px * 1.15) * support_bonus, 0.65, 8.0))
        # Depth log-noise shrinks when 3D non-coplanar inlays and wide panel span are observed.
        sigma_logz = float(np.clip((1.25 / max(0.5, w / 120.0)) * (0.018 if inlay_count >= 3 else 0.032) * support_bonus, 0.012, 0.08))
        # Orientation noise shrinks dramatically when >=3 non-coplanar inlays break planar ambiguity.
        sigma_rot_xy = float(np.clip((0.028 if inlay_count >= 3 else 0.060) * support_bonus, 0.020, 0.14))
        sigma_rot_z = float(np.clip(0.018 * support_bonus, 0.014, 0.06))
        return np.diag(np.square([sigma_px, sigma_px, sigma_logz, sigma_rot_xy, sigma_rot_xy, sigma_rot_z]))

    def step(
        self,
        rvec_obs: np.ndarray | None,
        tvec_obs_mm: np.ndarray | None,
        confirmed: bool,
        dt: float,
        geom_rmse_px: float = 1.0,
        edge_count: int = 0,
        inlay_count: int = 0,
        width_px: float = 120.0,
        odom_twist: Tuple[float, float, float] | None = None,
    ) -> Optional[list]:
        self.base_pose = None
        self.cov6 = None
        if not confirmed or rvec_obs is None or tvec_obs_mm is None:
            self.missed += 1
            if self.missed >= 3 or not confirmed:
                self.reset()
            return None

        rv = np.asarray(rvec_obs, dtype=np.float64).ravel()
        tv = np.asarray(tvec_obs_mm, dtype=np.float64).ravel()
        if not (np.isfinite(rv).all() and np.isfinite(tv).all()) or tv[2] <= 50.0:
            self.missed += 1
            if self.missed >= 3:
                self.reset()
            return None

        if self.state is None or self.P is None:
            self._init_filter(rv, tv)
        else:
            self.predict(dt, odom_twist=odom_twist)
            pred_z, J = self._observe(self.state.tvec_mm)
            obs_z, _ = self._observe(tv)
            R_obs, _ = cv.Rodrigues(rv)
            R_pri, _ = cv.Rodrigues(self.state.rvec)
            d_rot, _ = cv.Rodrigues(R_obs @ R_pri.T)
            innov = np.concatenate([obs_z - pred_z, d_rot.ravel()])

            H = np.zeros((6, 12), dtype=np.float64)
            H[:3, :3] = J
            H[3:6, 3:6] = np.eye(3)
            R = self._adaptive_R(geom_rmse_px, edge_count, inlay_count, width_px)
            S = H @ self.P @ H.T + R
            try:
                nis = float(innov @ np.linalg.solve(S, innov))
            except np.linalg.LinAlgError:
                self.reset()
                return None
            self.nis = nis
            if not np.isfinite(nis) or nis > 25.0:
                self.missed += 1
                if self.missed >= 3:
                    # Re-lock cleanly after sustained innovation mismatch rather than deadlocking.
                    self._init_filter(rv, tv)
                else:
                    return None
            else:
                G = np.linalg.solve(S, H @ self.P).T
                dx = G @ innov
                self.state = PoseState(
                    _left_rotate(self.state.rvec, dx[3:6]),
                    self.state.tvec_mm + dx[:3],
                )
                self.rate += dx[6:]
                I_GH = np.eye(12) - G @ H
                self.P = I_GH @ self.P @ I_GH.T + G @ R @ G.T
                self.missed = 0

        self.cov6 = self.P[:6, :6].copy()
        if self.has_base:
            self.base_pose = self.T_base_camera @ _pose_to_mat(self.state.rvec, self.state.tvec_mm)
        return [*self.state.tvec_mm.tolist(), *self.state.rvec.tolist(), float(geom_rmse_px)]
