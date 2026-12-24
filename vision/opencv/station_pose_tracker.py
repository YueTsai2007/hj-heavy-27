"""Temporal tracking of a shared CAD pose, with capped optical-flow and prediction fallbacks."""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from station_wireframe import ModelFit, StationWireframe, _Pose


@dataclass(frozen=True)
class PoseEstimate:
    fit: ModelFit
    state: str


def _rotation_step(rotation, step):
    return cv2.Rodrigues(cv2.Rodrigues(step)[0] @ cv2.Rodrigues(rotation)[0])[0].ravel()


def _rotation_delta(target, base):
    return cv2.Rodrigues(cv2.Rodrigues(target)[0] @ cv2.Rodrigues(base)[0].T)[0].ravel()


class StationPoseTracker:
    """Smooth absolute poses and bridge temporary occlusion with surviving image features."""

    max_prediction_s = 0.25
    max_relative_s = 1.25

    def __init__(self, model: StationWireframe, fps: float) -> None:
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("tracker needs a positive frame rate")
        self.model = model
        self.enhanced = getattr(model, "enhanced", False)
        self.ekf = None
        self.regions = np.zeros(7, dtype=int)
        self.zone_ids = None
        self.missing = np.zeros(7, dtype=int)
        self.dt = 1.0 / fps
        self.pose = None
        self.previous_gray = None
        self.points = None
        self.shaft_locked = False
        self.object_points = None
        self.pending = None
        self.velocity = np.zeros(3)
        self.angular_velocity = np.zeros(3)
        self.prediction_time = 0.0
        self.relative_time = 0.0

    @staticmethod
    def _junction(pose, camera):
        x, y, z = pose.translation
        return camera.diagonal()[:2] * (np.array((x, y)) / z) + camera[:2, 2]

    def _compatible(self, measured, predicted, camera):
        span = 146.0 * camera[0, 0] / predicted.translation[2]
        separation = np.linalg.norm(self._junction(measured, camera) - self._junction(predicted, camera))
        return (
            separation <= max(12.0, 0.28 * span)
            and abs(np.log(measured.translation[2] / predicted.translation[2])) < 0.19
            and np.linalg.norm(_rotation_delta(measured.rotation, predicted.rotation)) < 0.36
        )

    def _flow(self, gray, camera, front_only=False):
        if self.points is None or len(self.points) < 8 or self.prediction_time > 0.0:
            return None
        lk = dict(winSize=(19, 19), maxLevel=2)
        forward, kept, error = cv2.calcOpticalFlowPyrLK(self.previous_gray, gray, self.points, None, **lk)
        if forward is None:
            return None
        backward, returned, _ = cv2.calcOpticalFlowPyrLK(gray, self.previous_gray, forward, None, **lk)
        if backward is None:
            return None
        good = (
            (kept.ravel() != 0)
            & (returned.ravel() != 0)
            & (error.ravel() <= 17.0)
            & (np.linalg.norm((backward - self.points).reshape(-1, 2), axis=1) <= 1.0)
        )
        if self.enhanced:
            # Reject inconsistent motion within each zone before the global RANSAC.
            shifts = (forward - self.points).reshape(-1, 2)
            for region in range(7):
                ids = np.flatnonzero(good & (self.zone_ids == region))
                if len(ids) >= 4:
                    diff = np.linalg.norm(shifts[ids] - np.median(shifts[ids], axis=0), axis=1)
                    good[ids[diff > max(2.5, 3 * np.median(diff))]] = False
        old = self.points.reshape(-1, 2)[good]
        new = forward.reshape(-1, 2)[good]
        if len(old) < 8:
            return None
        transform, inliers = cv2.estimateAffinePartial2D(
            old, new, method=cv2.RANSAC, ransacReprojThreshold=1.8
        )
        if transform is None:
            return None
        keep = inliers.ravel() != 0
        retained = new[keep]
        span = 146.0 * camera[0, 0] / self.pose.translation[2]
        area = cv2.contourArea(cv2.convexHull(retained)) if len(retained) >= 3 else 0.0
        if len(retained) < max(8, 0.54 * len(old)) or area < 0.10 * span**2:
            if not self.enhanced:
                return None
            # When parallax breaks a whole-rack similarity, retry on the rigid front.
            ids = np.flatnonzero(self.zone_ids[good] == 0)
            if len(ids) < 8:
                return None
            transform, inliers = cv2.estimateAffinePartial2D(old[ids], new[ids], ransacReprojThreshold=2.5)
            if transform is None or inliers.sum() < max(8, 0.6 * len(ids)):
                return None
            keep = np.zeros(len(old), bool)
            keep[ids] = inliers.ravel() != 0
            retained = new[keep]
            if cv2.contourArea(cv2.convexHull(retained)) < 0.07 * span**2:
                return None
        scale = np.hypot(transform[0, 0], transform[1, 0])
        roll = np.arctan2(transform[1, 0], transform[0, 0])
        center = self._junction(self.pose, camera)
        mapped = transform[:, :2] @ center + transform[:, 2]
        if (
            not 0.93 < scale < 1.075
            or abs(roll) > 0.10
            or np.linalg.norm(mapped - center) > max(12.0, 0.24 * span)
        ):
            return None
        z = self.pose.translation[2] / scale
        xy = (mapped - camera[:2, 2]) * z / camera.diagonal()[:2]
        rotation = _rotation_step(self.pose.rotation, np.array([0.0, 0.0, roll]))
        approximate = _Pose(rotation, np.r_[xy, z])
        if self.enhanced:
            self.flow_zones = self.zone_ids[good][keep]
            self.regions = np.bincount(self.flow_zones, minlength=7)
            if not self.regions[0] and np.count_nonzero(self.regions) < 2:
                return None
        anchors = self.object_points[good][keep]
        pose = self._surface_motion(anchors, retained, approximate, camera)
        if self.enhanced and front_only and self.regions[0] >= 8:
            front = self.flow_zones == 0
            affine, support = cv2.estimateAffinePartial2D(
                old[keep][front], retained[front], ransacReprojThreshold=1.8
            )
            if affine is not None and support.sum() >= max(8, 0.7 * front.sum()):
                face_center = affine[:, :2] @ center + affine[:, 2]
                if np.linalg.norm(face_center - mapped) < 3:
                    # Preserve the depth/rotation fit but transfer the face directly in image space.
                    motion = approximate if pose is None else pose
                    z = motion.translation[2]
                    xy = (face_center - camera[:2, 2]) * z / camera.diagonal()[:2]
                    pose = _Pose(motion.rotation, np.r_[xy, z])
        return (approximate if pose is None else pose, retained.reshape(-1, 1, 2), anchors)

    def _front_retry(self, gray, camera, candidate):
        """Recover from fast scale changes using the plate, corroborated by a fresh fit."""
        center = self._junction(self.pose, camera)
        radius = round(102 * camera[0, 0] / self.pose.translation[2])
        mask = np.zeros_like(gray)
        cv2.circle(mask, tuple(np.rint(center).astype(int)), radius, 255, -1)
        for x, y, w, h in self.model.ignored:
            mask[y : y + h, x : x + w] = 0
        points = cv2.goodFeaturesToTrack(self.previous_gray, 90, 0.003, 5, mask=mask)
        if points is None or len(points) < 12:
            return None
        nxt, st, err = cv2.calcOpticalFlowPyrLK(self.previous_gray, gray, points, None)
        if nxt is None:
            return None
        good = (st.ravel() != 0) & (err.ravel() < 18.0)
        if good.sum() < 12:
            return None
        M, mask = cv2.estimateAffinePartial2D(points[good], nxt[good], ransacReprojThreshold=2.5)
        if M is None or mask.sum() < max(10, 0.50 * good.sum()):
            return None
        mapped = M[:, :2] @ center + M[:, 2]
        scale = np.linalg.norm(M[:, 0])
        if (
            not 0.88 < scale < 1.15
            or abs(M[1, 0]) > 0.15
            or np.linalg.norm(mapped - self._junction(candidate, camera)) > 0.22 * radius
        ):
            return None
        z = candidate.translation[2]
        xy = (mapped - camera[:2, 2]) * z / camera.diagonal()[:2]
        # Only a motion prior. Do not reuse these unregistered features for longer coasting.
        self.flow_zones = np.empty(0, dtype=int)
        self.regions[0] = int(mask.sum())
        return _Pose(candidate.rotation, np.r_[xy, z]), None, None

    def _surface_motion(self, anchors, pixels, seed, camera):
        finite = np.isfinite(anchors).all(axis=1)
        points = anchors[finite]
        if len(points) < 8 or np.linalg.svd(points - points.mean(axis=0), compute_uv=False)[-1] < 12.0:
            return None
        ok, rotation, translation, inliers = cv2.solvePnPRansac(
            points,
            pixels[finite],
            camera,
            None,
            seed.rotation.copy(),
            seed.translation.copy(),
            useExtrinsicGuess=True,
            iterationsCount=55,
            reprojectionError=3.0,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok or inliers is None or len(inliers) < max(8, 0.65 * len(points)):
            return None
        pose = _Pose(rotation.ravel(), translation.ravel())
        if (
            pose.translation[2] < 180.0
            or abs(np.log(pose.translation[2] / seed.translation[2])) > 0.065
            or np.linalg.norm(_rotation_delta(pose.rotation, self.pose.rotation)) > 0.11
            or np.linalg.norm(self._junction(pose, camera) - self._junction(seed, camera)) > 7.0
        ):
            return None
        return pose

    def _remember(self, gray, pose, camera, view):
        mask = self.model.tracking_mask(gray.shape, pose, camera, mesh_image=view)
        if self.enhanced:
            parts, labels = [], []
            for i in range(7):
                local = mask * view.part(i or 7)
                x, y, w, h = cv2.boundingRect(local)
                if min(w, h) < 5:
                    continue
                points = cv2.goodFeaturesToTrack(
                    gray[y : y + h, x : x + w],
                    maxCorners=40 if not i else 14,
                    qualityLevel=0.008,
                    minDistance=5,
                    mask=local[y : y + h, x : x + w],
                    blockSize=5,
                )
                if points is not None:
                    parts.append(points + np.float32([x, y]))
                    labels.extend([i] * len(points))
            self.points = np.vstack(parts) if parts else None
            self.zone_ids = np.array(labels)
        else:
            self.points = cv2.goodFeaturesToTrack(
                gray, maxCorners=90, qualityLevel=0.012, minDistance=7, mask=mask, blockSize=5
            )
        self.object_points = (
            None
            if self.points is None
            else view.points_on_surface(
                self.points.reshape(-1, 2),
                pose.rotation,
                pose.translation,
                camera,
            )
        )

    def update(self, frame, measurement: ModelFit | None, source: str | None) -> PoseEstimate | None:
        camera = self.model._camera(frame.shape[:2])
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        candidate = None
        trusted_face = source in ("face_texture", "face_holes", "rib_edges", "yolo_pose")
        shaft_supported = measurement is not None and bool(measurement.shaft_slots)
        if measurement is not None and (shaft_supported or trusted_face or measurement.edge_support >= 0.11):
            candidate = _Pose(np.asarray(measurement.rotation_vector), np.asarray(measurement.translation_mm))

        self.regions.fill(0)
        previous = self.pose
        flow = None if previous is None else self._flow(gray, camera, candidate is not None)
        if (
            self.enhanced
            and previous is not None
            and flow is None
            and candidate is not None
            and self.prediction_time == 0
            and self._compatible(candidate, previous, camera)
        ):
            flow = self._front_retry(gray, camera, candidate)
        reference = None if flow is None else flow[0]
        if self.shaft_locked and flow is not None and not shaft_supported and not trusted_face:
            candidate = None
        if previous is not None and reference is None:
            reference = _Pose(
                _rotation_step(previous.rotation, self.angular_velocity * self.dt),
                previous.translation + self.velocity * self.dt,
            )
        state = "measured"
        if self.enhanced:
            from station_ekf import PoseEKF

            if previous is not None:
                reference = self.ekf.predict(self.dt, None if flow is None else flow[0])
                if candidate is not None and self._compatible(candidate, reference, camera):
                    confident = trusted_face or measurement.precision_source == "shoulders"
                    sigma = 2.1 if confident else (9.0 if flow is not None else 6.0)
                    sigma *= 1.0 + max(0.0, 0.25 - measurement.edge_support) * 2
                    if not self.ekf.correct(candidate, camera, sigma):
                        candidate = None
        if candidate is not None and (reference is None or self._compatible(candidate, reference, camera)):
            if self.enhanced and reference is not None:
                self.pose = self.ekf.pose
            elif reference is None:
                self.pose = candidate
                self.velocity.fill(0.0)
                self.angular_velocity.fill(0.0)
            else:
                gap = np.linalg.norm(self._junction(candidate, camera) - self._junction(reference, camera))
                gain = (
                    (0.63 if trusted_face or shaft_supported else 0.32)
                    if gap > 1.2
                    else (0.42 if trusted_face or shaft_supported else 0.24)
                )
                rotation = _rotation_step(
                    reference.rotation, 0.55 * gain * _rotation_delta(candidate.rotation, reference.rotation)
                )
                self.pose = _Pose(
                    rotation, reference.translation + gain * (candidate.translation - reference.translation)
                )
            self.pending = None
        elif (
            candidate is not None
            and self.pending is not None
            and self._compatible(candidate, self.pending, camera)
        ):
            self.pose = candidate
            self.velocity.fill(0.0)
            self.angular_velocity.fill(0.0)
            previous = None
            self.pending = None
        else:
            self.pending = candidate
            if flow is not None and self.relative_time + self.dt <= self.max_relative_s + 1e-9:
                self.pose, self.points, self.object_points = flow
                if self.enhanced:
                    self.zone_ids = self.flow_zones
                state = "tracked"
            elif (
                (not self.enhanced or flow is None)
                and reference is not None
                and self.prediction_time + self.dt <= self.max_prediction_s + 1e-9
            ):
                self.pose = reference
                self.velocity *= 0.77
                self.angular_velocity *= 0.65
                state = "predicted"
            else:
                self.pose = self.points = None
                self.shaft_locked = False
                return None

        if previous is not None and state != "predicted":
            linear = (self.pose.translation - previous.translation) / self.dt
            angular = _rotation_delta(self.pose.rotation, previous.rotation) / self.dt
            self.velocity = 0.52 * self.velocity + 0.48 * linear
            self.angular_velocity = 0.60 * self.angular_velocity + 0.40 * angular
        if self.enhanced:
            if previous is None:
                self.ekf = PoseEKF(self.pose)
                self.missing.fill(0)
            elif state == "predicted":
                self.ekf.rate *= 0.70
            elif flow is not None:
                self.ekf.rate = np.r_[self.velocity, self.angular_velocity]
                # Velocity was replaced from LK. Do not let unused velocity variance
                # accumulate across a long run of optical-flow predictions.
                self.ekf.P[6:, 6:] = np.diag(np.square([80.0, 80.0, 160.0, 0.5, 0.5, 0.4]))
        self.prediction_time = self.prediction_time + self.dt if state == "predicted" else 0.0
        self.relative_time = 0.0 if state == "measured" else self.relative_time + self.dt
        center = self._junction(self.pose, camera)
        if not np.all((center >= 0) & (center < frame.shape[1::-1])) or self.pose.translation[2] < 180.0:
            self.pose = self.points = None
            return None
        view = self.model.mesh.render(gray.shape, self.pose.rotation, self.pose.translation, camera)
        if state == "measured":
            self.shaft_locked = shaft_supported
            self._remember(gray, self.pose, camera, view)
        self.previous_gray = gray
        fit = self.model.project_pose(
            frame, self.pose, camera, predicted=state == "predicted", mesh_image=view
        )
        if state == "measured" and shaft_supported:
            fit = replace(fit, shaft_slots=measurement.shaft_slots)
        if self.enhanced:
            zones = []
            for item in fit.wireframes:
                i = item.unit_id or 0
                strength = item.edge_support
                confirmed = (strength or 0.0) > 0.17 or i in fit.shaft_slots
                if state == "measured":
                    self.missing[i] = 0 if confirmed else self.missing[i] + 1
                label = "uncertain"
                if state != "predicted":
                    if confirmed:
                        label = "visible"
                    elif self.regions[i] >= 3:
                        label = "partial"
                    elif i and self.missing[i] >= max(5, 0.5 / self.dt) and fit.edge_support > 0.17:
                        label = "possibly_empty"
                    else:
                        label = "occluded_or_missing"
                zones.append(dict(slot=i, state=label, flow_inliers=int(self.regions[i])))
            fit = replace(
                fit,
                regions=tuple(zones),
                nis=self.ekf.nis,
                precision_source=measurement.precision_source if state == "measured" else "",
            )
        return PoseEstimate(fit, state)
