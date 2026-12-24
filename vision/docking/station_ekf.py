"""Left-error pose EKF. Translation in mm, orientation increments in radians."""

import cv2
import numpy as np

from collections import namedtuple
_Pose=namedtuple("Pose","rotation translation")


def rotate(r, delta):
    return cv2.Rodrigues(cv2.Rodrigues(delta)[0] @ cv2.Rodrigues(r)[0])[0].ravel()


class PoseEKF:
    def __init__(self, pose):
        self.pose = pose
        self.rate = np.zeros(6)
        self.P = np.diag(np.square([3.0, 3.0, 12.0, 0.04, 0.04, 0.03, 200.0, 200.0, 450.0, 0.6, 0.6, 0.4]))
        self.nis = None

    def predict(self, dt, flow):
        self.nis = None
        step = self.rate * dt
        F = np.eye(12)
        F[:6, 6:] = dt * np.eye(6)
        F[3:6, 3:6] = cv2.Rodrigues(step[3:])[0]
        prior = _Pose(rotate(self.pose.rotation, step[3:]), self.pose.translation + step[:3])
        if flow is not None:
            # LK gives relative motion, not another independent absolute measurement.
            prior = flow
            F[:6, 6:] = 0
            F[3:6, 3:6] = cv2.Rodrigues(flow.rotation)[0] @ cv2.Rodrigues(self.pose.rotation)[0].T
            noise = [0.3, 0.3, 3.0, 0.020, 0.020, 0.012]
        else:
            noise = [2.0, 2.0, 7.0, 0.025, 0.025, 0.02]
        Q = np.diag(np.square(noise + [65.0, 65.0, 125.0, 0.22, 0.22, 0.16])) * dt * 30
        self.P = F @ self.P @ F.T + Q
        self.pose = prior
        return prior

    @staticmethod
    def observe(t, K):
        x, y, z = t
        fx, fy = K[0, 0], K[1, 1]
        J = np.array([[fx / z, 0, -x * fx / z**2], [0, fy / z, -y * fy / z**2], [0, 0, 1 / z]])
        return np.r_[K[:2, 2] + [x * fx / z, y * fy / z], np.log(z)], J

    def correct(self, candidate, camera, sigma):
        if candidate.translation[2] <= 0 or self.pose.translation[2] <= 0:
            return False
        predicted, J = self.observe(self.pose.translation, camera)
        observed, _ = self.observe(candidate.translation, camera)
        angle = cv2.Rodrigues(cv2.Rodrigues(candidate.rotation)[0] @ cv2.Rodrigues(self.pose.rotation)[0].T)[
            0
        ]
        innovation = np.r_[observed - predicted, angle.ravel()]
        H = np.eye(6, 12)
        H[:3, :3] = J
        R = np.diag(np.square([sigma, sigma, 0.035, 0.065, 0.065, 0.035]))
        S = H @ self.P @ H.T + R
        self.nis = float(innovation @ np.linalg.solve(S, innovation))
        if not np.isfinite(self.nis) or self.nis > 22.46:
            return False
        G = np.linalg.solve(S, H @ self.P).T
        dx = G @ innovation
        self.pose = _Pose(rotate(self.pose.rotation, dx[3:6]), self.pose.translation + dx[:3])
        self.rate += dx[6:]
        A = np.eye(12) - G @ H
        self.P = A @ self.P @ A.T + G @ R @ G.T
        return True
