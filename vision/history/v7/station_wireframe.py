"""Fit one rigid CAD model to a frame and project its complete wireframe."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path

import cv2
import numpy as np

from station_face import FaceMarker, feature_gray
from station_mesh import HUB, StationMesh
from station_shaft import SHAFT_CAP_MM, SHAFT_MIDDLE_MM, SHAFT_ROOT_MM


Point = tuple[float, float]
_ROOT = Path(__file__).resolve().parent / "model"
# Axial cross sections of the official unit STEP, in mm (axis position, radius).
_PROFILE = np.array([(0.2, 35.2), (7.3, 40.), (23., 40.), (36., 32.3), (109., 32.3), (120.8, 47.5),
                     (142., 47.5), (149.7, 42.8)])
# Main housing cross-section picked from the supplied GLB mesh near z = -48 mm.
_HOUSING = np.float32([
    (-109.2, 3.3, -48), (-104.3, -20.8, -48), (-65.8, -83.5, -48),
    (-34.2, -100.7, -48), (39.4, -98.8, -48), (62.3, -89.7, -48),
    (109.1, -3.6, -48), (104.3, 20.7, -48), (65.8, 83.4, -48),
    (34.2, 100.6, -48), (-39.4, 98.7, -48), (-62.3, 89.7, -48),
])


@dataclass(frozen=True)
class Stroke:
    points: tuple[Point, ...]
    observed: bool


@dataclass(frozen=True)
class Wireframe:
    unit_id: int | None
    strokes: tuple[Stroke, ...]
    edge_support: float | None


def _unit_rings(camera: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    theta = np.arctan2(camera[2], camera[0])
    view_radius = np.hypot(camera[0], camera[2])

    def ring(y, r, angles):
        return np.column_stack((r * np.cos(angles), np.full(len(angles), y), r * np.sin(angles)))

    strong = []
    detail = []
    for i in (1, 2, 5, 7, 6):
        y, radius = _PROFILE[i]
        half = np.arccos(np.clip(radius / max(view_radius, 1.), 0, 1))
        angles = np.linspace(theta - half, theta + half, 33)
        strong.append(ring(y, radius, angles))
        # The opposite sides of the outer rims complete the modeled end cap.
        if i in (6, 7):
            detail.append(ring(y, radius, np.linspace(theta + half, theta + 2*np.pi - half, 31)))
    for sign in (-1, 1):
        angles = theta + sign * np.arccos(np.clip(_PROFILE[:, 1] / max(view_radius, 1.), 0, 1))
        strong.append(np.column_stack((_PROFILE[:, 1] * np.cos(angles), _PROFILE[:, 0],
                                       _PROFILE[:, 1] * np.sin(angles))))
        angle = theta + sign * .55
        waist = _PROFILE[3:5]
        detail.append(np.column_stack((waist[:, 1] * np.cos(angle), waist[:, 0],
                                       waist[:, 1] * np.sin(angle))))
    return strong, detail


def _densify(points: np.ndarray, spacing: float = 3.) -> np.ndarray:
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    pos = np.r_[0., np.cumsum(lengths)]
    if pos[-1] < 2.:
        return points
    samples = np.linspace(0., pos[-1], max(3, int(pos[-1] / spacing) + 1))
    return np.column_stack([np.interp(samples, pos, values) for values in points.T])


class _Evidence:
    def __init__(self, frame: np.ndarray, ignored, face=()):
        gray = cv2.GaussianBlur(feature_gray(frame, face), (3, 3), 0)
        self.x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=.125)
        self.y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=.125)
        b, g, r = frame.astype(np.int16).transpose(2, 0, 1)
        hud = (g > 174) & (b > 154) & (g > r + 42) & (b > r + 34)
        self.visible = ~cv2.dilate(hud.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        self.view = np.ones_like(self.visible)
        for x, y, width, height in ignored:
            self.view[y:y + height, x:x + width] = False
        self.visible &= self.view

    def search(self, points: np.ndarray, normals: np.ndarray, tolerance: float, mask=None):
        offsets = np.linspace(-tolerance, tolerance, 2 * max(2, round(tolerance / 1.5)) + 1, dtype=np.float32)
        q = points[None] + offsets[:, None, None] * normals[None]
        maps = [np.ascontiguousarray(coord, dtype=np.float32) for coord in (q[..., 0], q[..., 1])]
        dx = cv2.remap(self.x, *maps, cv2.INTER_LINEAR)
        dy = cv2.remap(self.y, *maps, cv2.INTER_LINEAR)
        amplitude = np.hypot(dx, dy)
        response = np.abs(dx * normals[:, 0] + dy * normals[:, 1])
        allowed = self.visible if mask is None else mask
        x, y = np.rint(q).astype(np.int32).transpose(2, 0, 1)
        h, w = allowed.shape
        inside = (x >= 1) & (x < w-1) & (y >= 1) & (y < h-1)
        inside &= allowed[np.clip(y, 0, h-1), np.clip(x, 0, w-1)]
        eligible = inside & (amplitude >= 4.) & (response >= .73 * amplitude) & (response >= 3.2)
        confidence = np.where(eligible, np.minimum(response / 9., 1.) - .07 * np.abs(offsets[:, None]), 0.)
        best = np.argmax(confidence, axis=0)
        indices = np.arange(len(points))
        return confidence[best, indices], q[best, indices]


def _normals(points: np.ndarray) -> np.ndarray:
    tangent = np.gradient(points, axis=0)
    return tangent[:, ::-1] * [-1, 1] / np.maximum(1e-6, np.linalg.norm(tangent, axis=1, keepdims=True))


@dataclass(frozen=True)
class ModelFit:
    wireframes: tuple[Wireframe, ...]
    junction: Point
    rib_tips: tuple[Point, ...]
    rotation_vector: tuple[float, ...]
    translation_mm: tuple[float, ...]
    focal_px: float
    edge_support: float
    shaft_slots: tuple[int, ...] = ()
    precision_source: str = ""
    regions: tuple = ()
    nis: float | None = None
    face7: tuple = ()


def _strokes(points: np.ndarray, supported: np.ndarray) -> list[Stroke]:
    # Split at segment midpoints so confirmed and projected sections share endpoints.
    midpoint = (points[:-1] + points[1:]) / 2
    spanning = np.empty((len(points) * 2 - 1, 2))
    spanning[::2], spanning[1::2] = points, midpoint
    flags = np.repeat(supported, 2)[1:-1]
    sections = np.split(np.arange(len(flags)), np.flatnonzero(flags[1:] != flags[:-1]) + 1)
    return [
        Stroke(tuple(map(tuple, spanning[group[0]:group[-1] + 2])), bool(flags[group[0]]))
        for group in sections if len(group)
    ]


@dataclass(frozen=True)
class _Pose:
    rotation: np.ndarray
    translation: np.ndarray

    def viewpoint(self) -> np.ndarray:
        matrix = cv2.Rodrigues(self.rotation)[0]
        return -matrix.T @ self.translation


def _project(points: np.ndarray, pose: _Pose, camera: np.ndarray):
    image, jacobian = cv2.projectPoints(
        np.ascontiguousarray(points, dtype=np.float64), pose.rotation, pose.translation, camera, None,
    )
    return image[:, 0], jacobian[:, :6].reshape(-1, 2, 6)


class StationWireframe:
    def __init__(self, ignored=(), slots=tuple(range(1, 7))):
        self.enhanced = False
        self.ignored = ignored
        landmarks = json.loads((_ROOT / "visual_landmarks.json").read_text(encoding="utf-8"))
        self.face = np.asarray(landmarks["front_hex_corners"], dtype=np.float64)
        self.ribs = np.asarray([landmarks["rib_junction"], *landmarks["rib_display_tips"]])
        data = json.loads((_ROOT / "official/stations/placements.json").read_text(encoding="utf-8"))
        self.slots = {unit["slot"]: np.asarray(unit["unit_part_to_station_landmark"], dtype=float)
                      for unit in data["teams"]["blue"]["units"] if unit["slot"] in slots}
        self.axis = {slot: self._to_station(np.array([[0., 45., 0.], [0., 102., 0.]]), slot)
                     for slot in self.slots}
        self.face_edges = [self.face[[i, (i+1) % 6]] for i in range(6)]
        self.mesh = StationMesh(self.slots)

    def _to_station(self, points, slot):
        placement = self.slots[slot]
        return points @ placement[:3, :3].T + placement[:3, 3]

    def _unit_lines(self, slot, viewpoint):
        placement = self.slots[slot]
        local_camera = placement[:3, :3].T @ (viewpoint - placement[:3, 3])
        primary, details = _unit_rings(local_camera)
        return self._to_station_lines(primary, slot), self._to_station_lines(details, slot)

    def _to_station_lines(self, lines, slot):
        return [self._to_station(line, slot) for line in lines]

    @staticmethod
    def _normal_rows(axes):
        rows = {}
        for slot, segment in axes.items():
            points = np.asarray(segment, dtype=float)
            vector = points[1] - points[0]
            length = np.linalg.norm(vector)
            if length > 1:
                rows[slot] = (points.mean(axis=0), np.array([-vector[1], vector[0]]) / length)
        return rows

    @staticmethod
    def _camera(shape):
        height, width = shape
        f = 1.14 * width
        return np.array([[f, 0., width / 2], [0., f, height / 2], [0., 0., 1.]])

    def _initial_pose(self, face, camera, axes):
        face = np.ascontiguousarray(face, dtype=np.float64)
        count, angles, translations, errors = cv2.solvePnPGeneric(
            self.face, face, camera, None, flags=cv2.SOLVEPNP_IPPE,
        )
        options = []
        if not count:
            return None
        for angle, translation, error in zip(angles, translations, errors.ravel()):
            pose = _Pose(angle[:, 0], translation[:, 0])
            if not np.isfinite(pose.viewpoint()).all() or pose.viewpoint()[2] <= 85 or pose.translation[2] <= 180:
                continue
            distances = []
            for slot, (_, normal) in axes.items():
                model, _ = _project(self.axis[slot], pose, camera)
                distances.append(abs((model[1] - model[0]) @ normal))
            score = float(error) + (.5 * float(np.mean(distances)) if distances else 0.)
            options.append((score, pose))
        return min(options, key=lambda row: row[0])[1] if options else None

    @staticmethod
    def _sample_3d(line, count):
        distances = np.r_[0., np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        values = np.linspace(0., distances[-1], count)
        return np.column_stack([np.interp(values, distances, col) for col in line.T])

    def _edge_observations(self, pose, camera, evidence, axes, radius):
        models = [(line, None) for line in self.face_edges]
        viewpoint = pose.viewpoint()
        for slot in axes:
            lines, details = self._unit_lines(slot, viewpoint)
            cap = np.vstack([lines[2], lines[3], lines[4], *details[:2]])
            shaft = np.vstack((lines[5][3:5], lines[6][3:5], details[2], details[3]))
            cap_hull = cv2.convexHull(np.float32(_project(cap, pose, camera)[0]))
            shaft_hull = cv2.convexHull(np.float32(_project(shaft, pose, camera)[0]))
            models.extend(((lines[2], cap_hull), (lines[3], cap_hull),
                           (lines[5][3:5], shaft_hull), (lines[6][3:5], shaft_hull)))

        points = np.vstack([self._sample_3d(line, 9) for line, _ in models])
        image, jacobian = _project(points, pose, camera)
        normals = np.vstack([_normals(line) for line in np.split(image, len(models))])
        strength, matches = evidence.search(image, normals, radius)
        if axes:
            hull = self._housing_hull(pose, camera)
            for index, (_, part_hull) in enumerate(models[len(self.face_edges):], start=len(self.face_edges)):
                for i in range(index * 9, (index + 1) * 9):
                    if strength[i] < .45:
                        continue
                    point = tuple(matches[i])
                    if (cv2.pointPolygonTest(hull, point, False) >= 0
                            or cv2.pointPolygonTest(part_hull, point, True) < -2.5):
                        strength[i] = 0.
        good = strength >= .45
        return (
            np.einsum("ni,nij->nj", normals[good], jacobian[good]),
            np.sum((matches[good] - image[good]) * normals[good], axis=1),
            .28 * strength[good],
        )

    def _housing_hull(self, pose, camera):
        front = np.vstack((self.face, _HOUSING))
        return cv2.convexHull(np.float32(_project(front, pose, camera)[0]))

    def _equations(self, pose, camera, target, center, axes, evidence, radius, observation):
        pts = np.vstack((self.face, self.ribs[:1]))
        landmarks = np.vstack((target, center))
        point_weights = [.4] * 6 + [1.5]
        if observation is not None:
            if observation.source in ("face_texture", "face_holes", "rib_edges"):
                pts = np.vstack((pts, self.ribs[1:]))
                landmarks = np.vstack((landmarks, observation.tips))
                point_weights = [.19] * 6 + [5.] + [.35] * 3
            else:
                point_weights = [.14] * 6 + [.45]
        pixels, jac = _project(pts, pose, camera)
        rows = [jac.reshape(-1, 6)]
        residuals = [(landmarks - pixels).ravel()]
        weights = [np.repeat(point_weights, 2)]
        for slot, (_, normal) in axes.items():
            pixels, jac = _project(self.axis[slot], pose, camera)
            rows.append((normal @ (jac[1] - jac[0]))[None])
            residuals.append(np.array([(pixels[0] - pixels[1]) @ normal]))
            weights.append(np.array([.65]))
        j, r, w = self._edge_observations(pose, camera, evidence, axes, radius)
        rows.append(j)
        residuals.append(r)
        weights.append(w)
        result = np.concatenate(residuals)
        weighted = np.sqrt(np.concatenate(weights) * np.minimum(1., 5. / np.maximum(np.abs(result), .001)))
        return np.vstack(rows) * weighted[:, None], result * weighted

    def _refine_pose(self, initial, camera, face, center, axes, evidence, observation=None):
        pose = initial
        size = np.ptp(face, axis=0).max()
        step_scale = np.array([.08, .08, .08, 18., 18., 70.])
        damping = np.eye(6) * 2.5
        max_center_error = max(9., .10 * size)
        if observation is not None and observation.source in ("face_texture", "face_holes", "rib_edges"):
            initial_center = _project(self.ribs[:1], initial, camera)[0][0]
            max_center_error = max(2., .018 * size, np.linalg.norm(initial_center - center))
        for radius in (np.clip(.073 * size, 4., 10.), 4., 3., 2.6):
            j, r = self._equations(pose, camera, face, center, axes, evidence, radius, observation)
            regularized = np.vstack((j * step_scale, damping))
            raw_delta = np.linalg.lstsq(regularized, np.r_[r, np.zeros(6)], rcond=None)[0]
            delta = np.clip(raw_delta, -.80, .80) * step_scale
            for proportion in (1., .5, .25):
                updated = _Pose(pose.rotation + proportion * delta[:3], pose.translation + proportion * delta[3:])
                if updated.translation[2] <= 180 or updated.viewpoint()[2] <= 85:
                    continue
                projection = _project(np.vstack((self.face, self.ribs[:1])), updated, camera)[0]
                if (np.linalg.norm(projection[-1] - center) <= max_center_error
                        and np.mean(np.linalg.norm(projection[:-1] - face, axis=1)) <= max(8., .10 * size)):
                    pose = updated
                    break
            else:
                break
        return pose

    def _fit_score(self, pose, camera, face, center, axes, evidence):
        _, residuals, weights = self._edge_observations(pose, camera, evidence, axes, 3.5)
        support = float(weights @ (1. - .20 * np.abs(residuals)))
        pixels = _project(np.vstack((self.face, self.ribs[:1])), pose, camera)[0]
        corner_error = np.linalg.norm(pixels[:-1] - face, axis=1).mean()
        center_error = np.linalg.norm(pixels[-1] - center)
        axes_2d = [(normal, _project(self.axis[slot], pose, camera)[0]) for slot, (_, normal) in axes.items()]
        axis_errors = [abs((points[1] - points[0]) @ normal) for normal, points in axes_2d]
        return support - .30 * sum(axis_errors) - .14 * corner_error - .38 * center_error

    def _render_pixels(self, contours, evidence, allowed):
        wire = []
        total = confirmed = 0
        for contour in contours:
            points = _densify(contour)
            if len(points) < 2:
                continue
            observed = np.zeros(len(points), dtype=bool)
            if evidence is not None:
                strengths, _ = evidence.search(points, _normals(points), 1.8, mask=allowed)
                observed = strengths >= .43
                if len(observed) > 2:
                    observed &= np.r_[False, observed[:-1]] | np.r_[observed[1:], False]
            total += len(observed)
            confirmed += np.count_nonzero(observed)
            wire.extend(_strokes(points, observed))
        return tuple(wire), confirmed, total

    def _mesh_refine(self, pose, camera, center, axes, evidence, view, radius=2.6):
        samples, targets, directions, weights = [], [], [], []
        for slot in axes:
            for contour in view.contours(slot):
                if len(contour) < 12:
                    continue
                indices = np.arange(2, len(contour) - 2, max(3, len(contour) // 30))
                p = contour[indices]
                tangents = np.float64(contour[indices + 2] - contour[indices - 2])
                normals = tangents[:, ::-1] * [-1, 1] / np.maximum(1., np.linalg.norm(tangents, axis=1, keepdims=True))
                tags = view.codes[p[:, 1], p[:, 0]]
                for zone in (2, 3):
                    code = 4 * slot + zone
                    choose = tags == code
                    if not choose.any():
                        continue
                    allowed = self._feature_neighborhood(view.codes == code, evidence.visible)
                    if self.enhanced:
                        from station_precision import DirectionalChamfer
                        selected = p[choose] + .5
                        chamfer = DirectionalChamfer(evidence, selected, radius)
                        strength, matched = chamfer.search(selected, normals[choose], radius, allowed)
                    else:
                        strength, matched = evidence.search(p[choose] + .5, normals[choose], 2.6, mask=allowed)
                    good = strength >= .48
                    if good.any():
                        samples.append(view.points_on_surface(p[choose][good] + .5, pose.rotation, pose.translation, camera))
                        targets.append(matched[good])
                        directions.append(normals[choose][good])
                        confidence = strength[good]
                        if self.enhanced:
                            # Balance visible regions and downweight cap highlights.
                            confidence = confidence * (1. if zone==2 else .5) * min(1.,12/len(confidence))
                        weights.append(confidence)
        if len(samples) < 4 or sum(map(len, samples)) < 24:
            return pose
        samples = np.vstack(samples)
        targets = np.vstack(targets)
        normals = np.vstack(directions)
        weights = np.sqrt(np.concatenate(weights))
        pixels, jac = _project(samples, pose, camera)
        error = np.sum((targets - pixels) * normals, axis=1)
        if self.enhanced:
            weights *= np.sqrt(np.minimum(1.,1.6/np.maximum(.01,abs(error))))
        center_px, center_jac = _project(self.ribs[:1], pose, camera)
        center_error = center - center_px[0]
        steps = np.array([.025, .025, .025, 5., 5., 20.])
        system = np.vstack((np.einsum("ni,nij->nj", normals, jac) * weights[:, None], 5 * center_jac[0]))
        residual = np.r_[error * weights, 5 * center_error]
        delta = np.linalg.lstsq(np.vstack((system * steps, np.eye(6) * 2.)), np.r_[residual, np.zeros(6)], rcond=None)[0]
        delta = np.clip(delta, -.65, .65) * steps
        candidate = _Pose(pose.rotation + delta[:3], pose.translation + delta[3:])
        updated, _ = _project(samples, candidate, camera)
        updated_error = np.sum((targets - updated) * normals, axis=1)
        shift = np.linalg.norm(_project(self.ribs[:1], candidate, camera)[0][0] - center)
        if shift <= max(2.5, np.linalg.norm(center_error)) and np.mean(np.abs(updated_error)) < np.mean(np.abs(error)):
            return candidate
        return pose

    @staticmethod
    def _feature_neighborhood(region, visible):
        band = cv2.dilate(region.astype(np.uint8), np.ones((3, 3), np.uint8))
        return (band != 0) & visible

    def _fit_shaft_positions(self, initial, camera, face, center, shafts, observation):
        if len(shafts) < 3:
            return initial
        points = np.vstack([self._to_station(np.array([[0., mark.axial_mm, 0.]]), mark.slot)
                            for mark in shafts])
        targets = np.array([mark.center for mark in shafts])
        directions = np.array([mark.direction for mark in shafts])
        # Give the longitudinal component more weight than the visual midline,
        # which can be displaced by reflections and perspective.
        norms = directions[:, ::-1] * [-1, 1] * .55
        basis = np.stack((directions, norms), axis=1)
        prior = np.vstack((self.face, self.ribs[:1]))
        prior_targets = np.vstack((face, center))
        reliable = observation is not None and observation.source in ("face_texture", "face_holes", "rib_edges")
        prior_weights = np.repeat([.40] * 6 + [3.5 if reliable else 1.2], 2)
        scale = np.array([.15, .15, .15, 25., 25., 135.])

        pairs = [mark for mark in shafts if mark.endpoints is not None]
        length_weights = np.empty(0)
        midpoint_weights = {}
        if pairs:
            root_points = np.vstack([self._to_station(np.array([[0., SHAFT_ROOT_MM, 0.]]), mark.slot)
                                     for mark in pairs])
            cap_points = np.vstack([self._to_station(np.array([[0., SHAFT_CAP_MM, 0.]]), mark.slot)
                                    for mark in pairs])
            pair_directions = np.array([mark.direction for mark in pairs])
            endpoints = np.array([mark.endpoints for mark in pairs])
            measured_lengths = np.sum((endpoints[:, 1] - endpoints[:, 0]) * pair_directions, axis=1)
            root_px, _ = _project(root_points, initial, camera)
            cap_px, _ = _project(cap_points, initial, camera)
            expected_lengths = np.sum((cap_px - root_px) * pair_directions, axis=1)
            log_ratios = np.log(np.maximum(.1, expected_lengths / measured_lengths))
            common_scale = np.median(log_ratios) if len(pairs) >= 3 else 0.
            # Compare foreshortened lengths rather than raw pixel lengths. A
            # truncated shaft can bias both its midpoint and its span.
            disagreement = np.maximum(.16, np.abs(log_ratios - common_scale))
            confidence = np.maximum(.08, (.16 / disagreement) ** 2)
            # Endpoint localization has a roughly fixed pixel error. Trust
            # the span more as its angular extent increases.
            angular_span = np.median(measured_lengths) / camera[0, 0]
            span_trust = np.clip((angular_span - .030) / .012, 0., 1.)
            length_weights = 3. * confidence * span_trust
            midpoint_weights = dict(zip((mark.slot for mark in pairs), confidence))

        def equations(pose):
            pixels, jac = _project(points, pose, camera)
            residual = np.einsum("nij,nj->ni", basis, targets - pixels).ravel()
            matrix = np.einsum("nij,njk->nik", basis, jac).reshape(-1, 6)
            prior_px, prior_jac = _project(prior, pose, camera)
            r = np.r_[residual, (prior_targets - prior_px).ravel()]
            j = np.vstack((matrix, prior_jac.reshape(-1, 6)))
            if pairs:
                root_px, root_jac = _project(root_points, pose, camera)
                cap_px, cap_jac = _project(cap_points, pose, camera)
                projected_lengths = np.sum((cap_px - root_px) * pair_directions, axis=1)
                length_jac = np.einsum("ni,nij->nj", pair_directions, cap_jac - root_jac)
                r = np.r_[r, measured_lengths - projected_lengths]
                j = np.vstack((j, length_jac))
            return j, r

        weights = np.r_[np.repeat([2.4 * midpoint_weights.get(mark.slot, 1.)
                                   if mark.axial_mm == SHAFT_MIDDLE_MM else 1.4 for mark in shafts], 2),
                        prior_weights, length_weights]
        def cost(residual):
            size = np.abs(residual)
            return weights @ np.where(size <= 9., .5 * size**2, 9. * (size - 4.5))

        pose = initial
        for _ in range(9):
            j, r = equations(pose)
            root = np.sqrt(weights * np.minimum(1., 9. / np.maximum(.001, np.abs(r))))
            augmented = np.vstack((j * scale * root[:, None], 2. * np.eye(6)))
            step = np.linalg.lstsq(augmented, np.r_[root*r, np.zeros(6)], rcond=None)[0]
            step = np.clip(step, -.8, .8) * scale
            for fraction in (1., .5, .25):
                trial = _Pose(pose.rotation + fraction * step[:3], pose.translation + fraction * step[3:])
                if trial.translation[2] <= 180 or trial.viewpoint()[2] <= 85:
                    continue
                if reliable and np.linalg.norm(_project(self.ribs[:1], trial, camera)[0][0]-center) > 5.:
                    continue
                if cost(equations(trial)[1]) < cost(r):
                    pose = trial
                    break
            else:
                break

        pixels, _ = _project(points, pose, camera)
        radial = np.abs(np.sum((pixels-targets) * directions, axis=1))
        if np.count_nonzero(radial < 10.) < max(3, (len(points)+1)//2):
            return initial
        return pose

    def trace(self, frame: np.ndarray, face, center: Point, axes: dict, *,
              observation: FaceMarker | None = None, template_face=None, shafts=()) -> ModelFit | None:
        face = np.asarray(face)
        center = np.asarray(center)
        axes = self._normal_rows({slot: line for slot, line in axes.items() if slot in self.slots})
        camera = self._camera(frame.shape[:2])
        seeds = [self._initial_pose(face, camera, axes)]
        if template_face is not None and axes:
            prior = self._initial_pose(template_face, camera, axes)
            if prior is not None:
                offset = center - _project(self.ribs[:1], prior, camera)[0][0]
                shift = offset * prior.translation[2] / camera.diagonal()[:2]
                seeds.append(_Pose(prior.rotation, prior.translation + np.r_[shift, 0.]))
        seeds = [seed for seed in seeds if seed is not None]
        if not seeds:
            return None

        evidence = _Evidence(frame, self.ignored, face)
        poses = [self._refine_pose(seed, camera, face, center, axes, evidence, observation) for seed in seeds]
        pose = max(poses, key=lambda candidate: self._fit_score(candidate, camera, face, center, axes, evidence))
        paired = tuple(mark for mark in shafts if mark.axial_mm == SHAFT_MIDDLE_MM)
        if len(paired) >= 3:
            shafts = paired
        refined = self._fit_shaft_positions(pose, camera, face, center, shafts, observation)
        shaft_slots = tuple(mark.slot for mark in shafts) if refined is not pose else ()
        pose = refined
        view = self.mesh.render(frame.shape[:2], pose.rotation, pose.translation, camera)
        source = ""
        if self.enhanced:
            from station_precision import ShoulderLocator, verified_face
            xy = _project(np.vstack([self.face,self.ribs[:1]]),pose,camera)[0]
            span = np.linalg.norm(xy[0]-xy[3])
            h,w = frame.shape[:2]
            left,top = np.maximum(0,(xy[6]-1.45*span).astype(int))
            right,bottom = np.minimum((w,h),(xy[6]+1.45*span).astype(int))
            gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            K = camera.copy()
            K[:2,2] -= (left,top)
            match = None
            if right>left+30 and bottom>top+30:
                match = ShoulderLocator().locate(gray[top:bottom,left:right],K)
            if match is not None and match[1]>=5/6:
                anchors = match[0]+[left,top]
                if (np.linalg.norm(anchors[6]-xy[6])<.14*span and
                        np.max(np.linalg.norm(anchors[:6]-xy[:6],axis=1))<.22*span):
                    xy = .8*anchors+.2*xy
                    source = 'shoulders'
            precise,sides = verified_face(gray,xy,evidence.visible)
            if sides or source:
                source = source or 'subpixel'
                center = precise[6]
                offset = center-_project(self.ribs[:1],pose,camera)[0][0]
                shift = offset * pose.translation[2]/camera.diagonal()[:2]
                pose = _Pose(pose.rotation,pose.translation+np.r_[shift,0.])
                view = None
        if axes:
            for radius in ((5.,2.) if self.enhanced else (2.6,)):
                if view is None:
                    view = self.mesh.render(frame.shape[:2],pose.rotation,pose.translation,camera)
                refined = self._mesh_refine(pose, camera, center, axes, evidence, view,radius)
                if refined is not pose:
                    view = None
                    pose = refined
        fit = self.project_pose(frame, pose, camera, evidence=evidence, mesh_image=view)
        return replace(fit, shaft_slots=shaft_slots,precision_source=source)

    def tracking_mask(self, shape, pose, camera, *, mesh_image=None):
        view = mesh_image if mesh_image is not None else self.mesh.render(
            shape, pose.rotation, pose.translation, camera,
        )
        front = np.zeros(shape, np.uint8)
        cv2.fillConvexPoly(front, np.rint(self._housing_hull(pose, camera)).astype(np.int32), 1)
        mask = ((view.codes >= 4) | (view.part(7) & (front != 0))).astype(np.uint8) * 255
        for x, y, w, h in self.ignored:
            mask[y:y+h, x:x+w] = 0
        return cv2.erode(mask, np.ones((5, 5), np.uint8))

    def _visible_detail(self, curve, pose, camera, view, code):
        samples = self._sample_3d(curve, max(25, len(curve) * 2))
        image = _project(samples, pose, camera)[0]
        depths = samples @ cv2.Rodrigues(pose.rotation)[0][2] + pose.translation[2]
        x, y = np.floor(image).astype(int).T
        h, w = view.codes.shape
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
        depth = view.inverse_depth[y, x]
        visible = inside & (view.codes[y, x] == code) & (np.abs(1. - depth * depths) <= .0035)
        changes = np.flatnonzero(visible[1:] != visible[:-1]) + 1
        return [group for group, keep in zip(np.split(image, changes), visible[np.r_[0, changes]])
                if keep and len(group) >= 3]

    def project_pose(self, frame, pose, camera, *, evidence=None, predicted=False, mesh_image=None):
        if evidence is None and not predicted:
            evidence = _Evidence(frame, self.ignored, _project(self.face, pose, camera)[0])
        view = mesh_image if mesh_image is not None else self.mesh.render(
            frame.shape[:2], pose.rotation, pose.translation, camera,
        )
        wires, confirmed, total = [], 0, 0
        for slot in (7, *self.slots):
            region = view.part(slot)
            allowed = None if evidence is None else self._feature_neighborhood(region, evidence.visible)
            contours = [line.astype(float) + .5 for line in view.contours(slot)]
            if slot == 7:
                for line in self.face_edges:
                    contours.extend(self._visible_detail(line, pose, camera, view, HUB))
            else:
                primary, _ = self._unit_lines(slot, pose.viewpoint())
                for index in (2, 3):
                    contours.extend(self._visible_detail(primary[index], pose, camera, view, slot * 4 + 3))
            strokes, support, count = self._render_pixels(contours, evidence, allowed)
            ratio = support / count if count and not predicted else None
            wires.append(Wireframe(None if slot == 7 else slot, strokes, ratio))
            total += count
            confirmed += support
        ribs = _project(self.ribs, pose, camera)[0]
        return ModelFit(tuple(wires), tuple(ribs[0]), tuple(map(tuple, ribs[1:])),
                        tuple(pose.rotation), tuple(pose.translation), camera[0, 0],
                        confirmed / max(1, total),
                        face7=tuple(map(tuple,np.vstack((_project(self.face,pose,camera)[0],ribs[:1]))))
                        if self.enhanced else ())
