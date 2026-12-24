"""Offline docking, mm and radians. A_T_B maps B coordinates to A."""

import json, math
from pathlib import Path
import cv2
import numpy as np
from station_precision import XYZ
from station_ekf import PoseEKF
from station_wireframe import _Pose


def as_pose(M):
    return _Pose(cv2.Rodrigues(M[:3, :3])[0].ravel(), M[:3, 3].copy())


def T(R, t):
    a = np.eye(4)
    a[:3, :3] = R
    a[:3, 3] = t
    return a


def yaw(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def station_base(x, z, a, h):
    return T(np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]) @ yaw(a), [x, -h, z])


def error(relative):
    return np.r_[relative[:2, 3], math.atan2(relative[1, 0], relative[0, 0])]


class Dock:
    def __init__(self, cfg):
        self.K = np.array(cfg["K"], float)
        self.dist = np.array(cfg["dist"], float)
        self.mount = np.array(cfg["B_T_C"], float)
        self.goal = station_base(
            cfg["lateral"],
            cfg["distance"],
            np.deg2rad(cfg["yaw_deg"]),
            cfg["station_height"],
        )
        self.ekf = None
        self.motion = np.eye(4)
        self.prev = None
        self.count = self.hold = 0
        self.smooth = None

    def planar(self, B, xyz, px):
        u = np.r_[B[:2, 3], math.atan2(-B[1, 2], -B[0, 2])]
        inv = np.linalg.inv(self.mount)

        def transform(u):
            return T(
                yaw(u[2]) @ station_base(0, 0, 0, 0)[:3, :3].T,
                [*u[:2], -self.goal[1, 3]],
            )

        def project(u):
            c = inv @ transform(u)
            return cv2.projectPoints(
                xyz, cv2.Rodrigues(c[:3, :3])[0], c[:3, 3], self.K, self.dist
            )[0][:, 0].ravel()

        for _ in range(8):
            q = project(u)
            J = np.stack(
                [
                    (project(u + d) - q) / d[i]
                    for i, d in enumerate(np.diag([0.01, 0.01, 0.0001]))
                ],
                axis=1,
            )
            res = px.ravel() - q
            w = np.sqrt(np.minimum(1, 2 / np.maximum(0.001, abs(res))))
            step = np.linalg.lstsq(J * w[:, None], res * w, rcond=None)[0]
            u += np.clip(step, [-25, -25, -0.1], [25, 25, 0.1])
            if np.linalg.norm(step) < 0.0001:
                break
        return transform(u), np.linalg.norm(project(u) - px.ravel()) / np.sqrt(len(px))

    def solve(self, pts, strips=None):
        p = np.asarray(pts, float)
        if (
            p.shape != (7, 2)
            or not np.isfinite(p).all()
            or not cv2.isContourConvex(p[:6].astype("f"))
            or cv2.contourArea(p[:6].astype("f")) < 500
        ):
            return None
        H, inliers = cv2.findHomography(XYZ[:7, :2], p, cv2.RANSAC, 3.0)
        if H is None or inliers.sum() < 6:
            return None
        ids = inliers.ravel() != 0
        # IPPE is better conditioned in an image-aligned plane near frontal views.
        flip = np.diag([1.0, -1.0, -1.0])
        obj = XYZ[:7][ids] @ flip
        _, rs, ts, _ = cv2.solvePnPGeneric(
            obj, p[ids], self.K, self.dist, flags=cv2.SOLVEPNP_IPPE
        )
        choices = []
        for r, t in zip(rs, ts):
            R = cv2.Rodrigues(r)[0] @ flip
            if t[2, 0] < 150 or (R.T @ t)[2, 0] >= 0:
                continue
            B = self.mount @ T(R, t.ravel())
            if (
                not np.isfinite(B).all()
                or B[2, 1] < 0.94
                or abs(B[2, 3] + self.goal[1, 3]) > 110
            ):
                continue
            xyz, px = (XYZ[:7][ids], p[ids]) if strips is None else strips
            B, rms = self.planar(B, xyz, px)
            if not np.isfinite(rms) or rms > 4 or B[0, 3] < 150:
                continue
            score = rms
            if self.ekf is not None:
                import copy

                trial = copy.deepcopy(self.ekf)
                if not trial.correct(
                    as_pose(np.linalg.inv(self.mount) @ B), self.K, 2.5 + rms
                ):
                    continue
                score += 0.25 * trial.nis
            if self.prev is not None:
                da = np.linalg.norm(B[:3, 2] - self.prev[:3, 2])
                if da > 0.25 or np.linalg.norm(B[:3, 3] - self.prev[:3, 3]) > 150:
                    continue
                score += 4 * da
            choices.append((score, B, rms))
        if not choices:
            return None
        _, B, rms = min(choices, key=lambda x: x[0])
        return B, rms

    def step(self, pts, dt, strips=None, fallback=None):
        if self.ekf is not None:
            self.prev = np.linalg.inv(self.motion) @ self.prev
            self.ekf.predict(
                dt if 0 < dt <= 0.2 else 0.1,
                as_pose(np.linalg.inv(self.mount) @ self.prev),
            )
        self.motion = np.eye(4)
        relative = False
        sol = None if pts is None else self.solve(pts, strips)
        if sol is None and fallback is not None and self.ekf is not None:
            sol = self.solve(fallback)
            relative = True
        stop = np.zeros(3)
        if sol is None or not 0 < dt <= 0.2:
            self.ekf = self.prev = self.smooth = None
            self.count = self.hold = 0
            return "LOST", stop, None
        B, rms = sol
        measurement = as_pose(np.linalg.inv(self.mount) @ B)
        if self.ekf is None:
            self.ekf = PoseEKF(measurement)
        else:
            self.ekf.correct(measurement, self.K, (5 if relative else 2.5) + rms)
            filtered = self.mount @ T(
                cv2.Rodrigues(self.ekf.pose.rotation)[0], self.ekf.pose.translation
            )
            B = T(
                yaw(math.atan2(-filtered[1, 2], -filtered[0, 2]))
                @ station_base(0, 0, 0, 0)[:3, :3].T,
                [*filtered[:2, 3], -self.goal[1, 3]],
            )
        self.prev = B
        self.count += 1
        rel = B @ self.goal
        raw = error(rel)
        e = self.smooth = (
            raw if self.smooth is None else 0.55 * raw + 0.45 * self.smooth
        )
        info = dict(
            source="panel_flow" if relative else "absolute",
            nis=self.ekf.nis,
            B_T_S=B.tolist(),
            B_T_goal=rel.tolist(),
            error=e.tolist(),
            rms=float(rms),
        )
        if -B[:3, 2] @ B[:3, 3] < 350 or B[0, 3] <= 0 or abs(raw[2]) > 0.8:
            self.hold = self.count = 0
            return "STOP", stop, info
        if self.count < 4:
            return "LOCK", stop, info
        tol = [5, 3, np.deg2rad(0.65)]
        if np.all(abs(e) < tol) and np.all(abs(raw) < tol):
            self.hold = 0 if relative else self.hold + dt
            return ("READY" if self.hold >= 0.499999 else "HOLD"), stop, info
        self.hold = 0
        state = (
            "APPROACH"
            if abs(e[0]) > 200
            else "ALIGN" if np.linalg.norm(e[:2]) > 55 else "FINE"
        )
        limit = {"APPROACH": 260, "ALIGN": 130, "FINE": 45}[state]
        v = e * np.array([1.5, 1.6, 1.8])
        v[:2] *= min(1.0, limit / max(1.0, np.linalg.norm(v[:2])))
        v[2] = np.clip(v[2], -0.35, 0.35)
        if relative:
            v *= 0.35
        self.motion = T(yaw(dt * v[2]), [dt * v[0], dt * v[1], 0])
        return state, v, info


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--config", type=Path, default=Path("dock.json"))
    parser.add_argument("--fps", type=float, default=30)
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("invalid frame rate")
    dock = Dock(json.loads(args.config.read_text()))
    last = None
    for line in args.input.read_text().splitlines():
        row = json.loads(line)
        pts = row.get("face7") or row.get("cad_pose", {}).get("face7")
        if (
            not row.get("found")
            or row.get("track_state", "measured") != "measured"
            or not pts
        ):
            pts = None
        else:
            pts = [[p["x"], p["y"]] for p in pts]
        idx = row["frame"]
        if last is not None and idx != last + 1:
            dock.step(None, 0)
        last = idx
        state, velocity, info = dock.step(pts, 1 / args.fps)
        print(
            json.dumps(
                dict(
                    frame=idx, state=state, estimate=info, sim_command=velocity.tolist()
                )
            )
        )
