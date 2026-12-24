"""Estimate the pixel center of a six-spoke mining station in a BGR frame."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path

import cv2
import numpy as np

from station_face import FaceMarker, feature_gray, locate_face
from station_templates import HousingMatcher, TemplateMatch, UnitGuide
from station_tracker import MarkerTracker
from station_shaft import ShaftObservation, observe_shaft
from station_pose_tracker import StationPoseTracker
from station_wireframe import ModelFit, StationWireframe, Wireframe


Point = tuple[float, float]
ROI = tuple[int, int, int, int]
Segment = tuple[Point, Point]


@dataclass(frozen=True)
class Detection:
    center: Point | None
    spokes: tuple[Segment, ...]
    candidates: tuple[Segment, ...] = ()
    method: str = "spokes"
    template_score: float | None = None
    template_box: ROI | None = None
    unit_numbers: tuple[int, ...] = ()
    marker: tuple[Point, ...] = ()
    face_source: str | None = None
    axis_center: Point | None = None
    raw_center: Point | None = None
    raw_marker: tuple[Point, ...] = ()
    track_state: str | None = None
    wireframes: tuple[Wireframe, ...] = ()
    cad_fit: ModelFit | None = None
    face_observation: FaceMarker | None = None
    shaft_observations: tuple[ShaftObservation, ...] = ()

    measurement_source: str | None = None
    plate_points: tuple[Point, ...] = ()
    pose_inliers: tuple[int, ...] = ()
    pose_reprojection_px: float | None = None

    @property
    def found(self) -> bool:
        return self.center is not None and self.track_state != "predicted"


@dataclass(frozen=True)
class _Axes:
    start: np.ndarray
    end: np.ndarray
    direction: np.ndarray
    length: np.ndarray
    width: np.ndarray


@dataclass(frozen=True)
class _GuidedAxis:
    number: int
    segment: Segment
    width: float
    quality: float


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _search_region(frame: np.ndarray, roi: ROI | None) -> ROI:
    height, width = frame.shape[:2]
    x, y, w, h = roi if roi is not None else (0, 0, width, height)
    if min(x, y) < 0 or min(w, h) < 32 or x + w > width or y + h > height:
        raise ValueError(f"ROI must be at least 32 x 32 and within the {width} x {height} frame")
    return x, y, w, h


def _pair_edges(lines: np.ndarray, size: int) -> _Axes:
    # Put a ceiling on the number of LSD segments in textured backgrounds.
    vectors = lines[:, 1] - lines[:, 0]
    length = np.linalg.norm(vectors, axis=1)
    eligible = np.flatnonzero(length >= max(6, size * 0.055))
    keep = eligible[np.argsort(-length[eligible], kind="stable")[:144]]
    lines = lines[keep]
    unit = vectors[keep] / length[keep, None]

    left, right = np.triu_indices(len(lines), k=1)
    alignment = np.sum(unit[left] * unit[right], axis=1)
    parallel = np.abs(alignment) >= np.cos(np.deg2rad(16))
    left, right, alignment = left[parallel], right[parallel], alignment[parallel]
    a, b = lines[left], lines[right].copy()
    b[alignment < 0] = b[alignment < 0, ::-1]

    # Find the shared longitudinal interval and sample both edges at its ends.
    direction = unit[left] + unit[right] * np.sign(alignment)[:, None]
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    a_pos = np.sum(a * direction[:, None, :], axis=2)
    b_pos = np.sum(b * direction[:, None, :], axis=2)
    start = np.maximum(a_pos[:, 0], b_pos[:, 0])
    end = np.minimum(a_pos[:, 1], b_pos[:, 1])
    span = end - start
    enough_overlap = span >= np.maximum(size * 0.045, 0.55 * np.minimum(
        length[keep[left]], length[keep[right]],
    ))
    a, b = a[enough_overlap], b[enough_overlap]
    a_pos, b_pos = a_pos[enough_overlap], b_pos[enough_overlap]
    direction, span = direction[enough_overlap], span[enough_overlap]
    ends = np.column_stack((start[enough_overlap], end[enough_overlap]))
    a_fraction = (ends - a_pos[:, :1]) / (a_pos[:, 1:] - a_pos[:, :1])
    b_fraction = (ends - b_pos[:, :1]) / (b_pos[:, 1:] - b_pos[:, :1])
    a_at = a[:, :1] + (a[:, 1:] - a[:, :1]) * a_fraction[..., None]
    b_at = b[:, :1] + (b[:, 1:] - b[:, :1]) * b_fraction[..., None]
    gap = _cross(direction[:, None, :], b_at - a_at)
    width = np.mean(np.abs(gap), axis=1)
    similar = (
        (gap[:, 0] * gap[:, 1] > 0)
        & (np.min(np.abs(gap), axis=1) >= max(2, size * 0.005))
        & (np.max(np.abs(gap), axis=1) <= np.minimum(size * 0.10, span * 0.72))
    )

    axis = (a_at[similar] + b_at[similar]) / 2
    width = width[similar]
    vector = axis[:, 1] - axis[:, 0]
    length = np.linalg.norm(vector, axis=1)
    keep = np.argsort(-length, kind="stable")[:96]
    return _Axes(
        axis[keep, 0], axis[keep, 1],
        vector[keep] / length[keep, None], length[keep], width[keep],
    )


def _intersections(axes: _Axes, shape: tuple[int, int], size: int) -> np.ndarray:
    i, j = np.triu_indices(len(axes.length), k=1)
    determinant = _cross(axes.direction[i], axes.direction[j])
    distinct = np.abs(determinant) >= np.sin(np.deg2rad(22))
    i, j = i[distinct], j[distinct]
    distance = _cross(axes.start[j] - axes.start[i], axes.direction[j]) / determinant[distinct]
    centers = axes.start[i] + distance[:, None] * axes.direction[i]

    height, width = shape
    margin = size * 0.06
    centers = centers[np.all(
        (centers >= margin) & (centers < np.array((width, height)) - margin), axis=1,
    )]
    # Many edges from the same arm generate essentially the same intersection.
    _, unique = np.unique(np.round(centers / max(2, size * 0.009)), axis=0, return_index=True)
    return centers[unique]


def _support(
    centers: np.ndarray, axes: _Axes, size: int,
) -> tuple[np.ndarray, np.ndarray]:
    delta = axes.start - centers[:, None, :]
    along = np.sum(delta * axes.direction, axis=2)
    gap = np.maximum(along, -along - axes.length)
    error = np.abs(_cross(axes.direction, delta))
    tolerance = np.maximum(size * 0.011, axes.width * 0.45)
    plausible = (
        (gap >= size * 0.025)
        & (gap <= np.minimum(size * 0.34, axes.length * 3.4))
        & (error <= tolerance)
    )
    weight = np.where(plausible, 1 - 0.65 * (error / tolerance) ** 2, 0)
    return weight, gap


def _distinct_spokes(
    center: np.ndarray, axes: _Axes, scores: np.ndarray, gaps: np.ndarray,
) -> np.ndarray:
    offsets = (axes.start + axes.end) / 2 - center
    radius = np.linalg.norm(offsets, axis=1)
    rays = offsets / np.maximum(radius[:, None], 1)
    # Pick one supporting axis per radial direction, allowing opposite arms.
    order = np.argsort(-scores, kind="stable")
    chosen = []
    for index in order[scores[order] > 0]:
        if np.any(rays[chosen] @ rays[index] > np.cos(np.deg2rad(22))):
            continue
        if chosen and not 0.42 <= gaps[index] / np.median(gaps[chosen]) <= 2.4:
            continue
        if chosen and not 0.35 <= axes.width[index] / np.median(axes.width[chosen]) <= 2.85:
            continue
        chosen.append(index)
        if len(chosen) == 6:
            break
    return np.asarray(chosen, dtype=int)


def _fit_center(
    axes: _Axes, centers: np.ndarray, size: int, min_spokes: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    if len(centers) == 0:
        return None
    # Prefer a pair spanning the width of the arm to the edges of a single
    # narrow highlight running alongside its center.
    width_bonus = 0.3 * np.minimum(axes.width / (0.33 * axes.length), 1)
    initial_weights, initial_gaps = _support(centers, axes, size)
    initial_scores = initial_weights + (initial_weights > 0) * width_bonus
    possible = np.flatnonzero(np.count_nonzero(initial_weights, axis=1) >= min_spokes)
    order = np.argsort(-initial_scores[possible].sum(axis=1), kind="stable")
    fits = []
    for index in possible[order[:100]]:
        center = centers[index]
        chosen = _distinct_spokes(center, axes, initial_scores[index], initial_gaps[index])
        if len(chosen) < min_spokes:
            continue

        # Refine using all the agreeing axes and check that the refined center
        # is still supported by the same neighborhood.
        normals = axes.direction[chosen, ::-1] * (-1, 1)
        rhs = np.sum(normals * axes.start[chosen], axis=1)
        refined, _, rank, _ = np.linalg.lstsq(normals, rhs, rcond=None)
        if rank < 2 or np.linalg.norm(refined - center) > size * 0.03:
            continue
        weights, gaps = _support(refined[None, :], axes, size)
        scores = weights[0] + (weights[0] > 0) * width_bonus
        chosen = _distinct_spokes(refined, axes, scores, gaps[0])
        if len(chosen) < min_spokes:
            continue

        # A small fan of nearly parallel lines is not enough to localize a hub.
        offsets = (axes.start[chosen] + axes.end[chosen]) / 2 - refined
        rays = offsets / np.linalg.norm(offsets, axis=1, keepdims=True)
        if np.min(rays @ rays.T) > np.cos(np.deg2rad(95)):
            continue
        mean_score = scores[chosen].mean()
        fits.append((len(chosen), mean_score, refined, chosen))

    if not fits:
        return None
    fits.sort(key=lambda fit: (fit[0], fit[1]), reverse=True)
    count, score, center, chosen = fits[0]
    for other_count, other_score, other_center, _ in fits[1:]:
        if other_count == count and other_score >= score - 0.04:
            if np.linalg.norm(other_center - center) > size * 0.10:
                return None
    return center, chosen


class PlateDetector:
    """Detect the front plate from its shoulder strips, without a video template."""

    def detect(self, frame, roi=None, *, debug=False):
        from station_precision import ShoulderLocator, verified_face, POINTS, warp
        x,y,w,h = _search_region(frame,roi)
        gray = cv2.cvtColor(frame[y:y+h,x:x+w],cv2.COLOR_BGR2GRAY)
        camera = StationWireframe._camera(frame.shape[:2])
        camera[:2,2] -= [x,y]
        match = ShoulderLocator().locate(gray,camera)
        if match is None:
            return Detection(None,(),method="plate")
        points, count = match
        points, sides = verified_face(gray,points)
        points += [x,y]
        H = cv2.findHomography(POINTS[:6],points[:6])[0]
        if H is None:
            return Detection(None,(),method="plate")
        tips = warp(POINTS[7:],H)
        return Detection(tuple(points[6]),(),method="plate",plate_points=tuple(map(tuple,points)),
                         marker=tuple(map(tuple,tips)),face_source="subpixel" if sides else "shoulders")


class StationDetector:
    def __init__(self, min_spokes: int = 3) -> None:
        if not 3 <= min_spokes <= 6:
            raise ValueError("min_spokes must be between 3 and 6")
        self.min_spokes = min_spokes
        self._lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)

    def detect(self, frame: np.ndarray, roi: ROI | None = None, *, debug: bool = False) -> Detection:
        x, y, w, h = _search_region(frame, roi)

        crop = frame[y:y + h, x:x + w]
        shrink = min(1.0, 720 / max(h, w))
        if shrink < 1:
            crop = cv2.resize(crop, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        lines, *_ = self._lsd.detect(gray)
        if lines is None:
            return Detection(None, ())

        size = min(gray.shape)
        axes = _pair_edges(lines.reshape(-1, 2, 2).astype(np.float64), size)
        scale = np.array((w / gray.shape[1], h / gray.shape[0]))
        offset = np.array((x, y))
        segments = np.stack((axes.start, axes.end), axis=1)

        def map_segments(segments: np.ndarray) -> tuple[Segment, ...]:
            mapped = (segments * scale + offset).tolist()
            return tuple((tuple(start), tuple(end)) for start, end in mapped)

        candidates = map_segments(segments) if debug else ()
        centers = _intersections(axes, gray.shape, size)
        fit = _fit_center(axes, centers, size, self.min_spokes)
        if fit is None:
            return Detection(None, (), candidates)

        center, chosen = fit
        center = tuple((center * scale + offset).tolist())
        return Detection(center, map_segments(segments[chosen]), candidates)


def _unit_axes(
    gray: np.ndarray, lsd, guide: UnitGuide, station_size: int,
) -> list[_GuidedAxis]:
    start, end = np.asarray((guide.start, guide.end))
    length = np.linalg.norm(end - start)
    middle = (start + end) / 2
    direction = (end - start) / length
    padding = max(10, length * 0.43)
    bounds = np.array((gray.shape[1], gray.shape[0]))
    left, top = np.clip(np.floor(np.minimum(start, end) - padding), 0, bounds).astype(int)
    right, bottom = np.clip(np.ceil(np.maximum(start, end) + padding), 0, bounds).astype(int)
    if min(right - left, bottom - top) < 8:
        return []
    lines, *_ = lsd.detect(gray[top:bottom, left:right])
    if lines is None:
        return []

    axes = _pair_edges(lines.reshape(-1, 2, 2).astype(float) + (left, top), station_size)
    parallel = np.abs(axes.direction @ direction)
    along_start = (axes.start - middle) @ direction
    along_end = (axes.end - middle) @ direction
    overlap = (np.minimum(np.maximum(along_start, along_end), length / 2)
               - np.maximum(np.minimum(along_start, along_end), -length / 2))
    offset = np.abs(_cross(direction, (axes.start + axes.end) / 2 - middle))
    distance_limit = max(6, length * 0.31)
    valid = (
        (parallel >= np.cos(np.deg2rad(24)))
        & (offset <= distance_limit)
        & (overlap >= 0.28 * length)
        & (axes.width >= max(2, 0.08 * length))
        & (axes.width <= 0.75 * length)
    )
    quality = (
        0.34 * overlap / length
        + 0.37 * np.minimum(axes.width / (0.49 * length), 1)
        + 0.20 * parallel
        + 0.09 * (1 - offset / distance_limit)
    )
    order = np.argsort(-quality, kind="stable")
    return [
        _GuidedAxis(
            guide.number, (tuple(axes.start[i]), tuple(axes.end[i])),
            float(axes.width[i]), float(quality[i]),
        )
        for i in order[valid[order]][:8]
    ]


def _fit_guided_center(
    axes: list[_GuidedAxis], prior: Point, reach: float,
) -> tuple[Point, list[_GuidedAxis]] | None:
    numbers = np.array([axis.number for axis in axes])
    units = np.unique(numbers)
    if len(units) < 3:
        return None
    indices_by_unit = [np.flatnonzero(numbers == number) for number in units]

    segments = np.asarray([axis.segment for axis in axes])
    starts, ends = segments[:, 0], segments[:, 1]
    direction = ends - starts
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    normals = direction[:, ::-1] * (-1, 1)
    rhs = np.sum(normals * starts, axis=1)
    tolerance = np.clip(np.array([axis.width for axis in axes]) * .40, 2.8, max(4, reach * .069))
    quality = np.array([axis.quality for axis in axes])

    i, j = np.triu_indices(len(axes), k=1)
    determinant = _cross(direction[i], direction[j])
    distinct = (numbers[i] != numbers[j]) & (np.abs(determinant) >= np.sin(np.deg2rad(23)))
    i, j = i[distinct], j[distinct]
    distance = _cross(starts[j] - starts[i], direction[j]) / determinant[distinct]
    centers = starts[i] + distance[:, None] * direction[i]
    limit = max(13, reach * .43)
    centers = centers[np.linalg.norm(centers - prior, axis=1) < limit]
    if not len(centers):
        return None
    centers = np.vstack((centers, prior))

    def select(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        error = np.abs(points @ normals.T - rhs) / tolerance
        # Every measured unit must lie outside the fitted hub along its radial axis.
        outward = np.sum((starts - points[:, None]) * (ends - points[:, None]), axis=2) > 0
        scores = np.where((error <= 1) & outward, quality - .24 * error ** 2, 0)
        best = np.column_stack([
            indices[np.argmax(scores[:, indices], axis=1)]
            for indices in indices_by_unit
        ])
        return best, np.take_along_axis(scores, best, axis=1)

    best, scores = select(centers)
    counts = np.count_nonzero(scores, axis=1)
    # Use the template's center only as a weak tie-breaker between credible fits.
    penalty = .20 * np.linalg.norm(centers - prior, axis=1) / limit
    ranking = np.lexsort((-(scores.sum(axis=1) - penalty), -counts))
    for index in ranking[:16]:
        if counts[index] < 3:
            break
        chosen = best[index, scores[index] > 0]
        weights = np.sqrt(quality[chosen])
        refined, _, _, singular = np.linalg.lstsq(
            normals[chosen] * weights[:, None], rhs[chosen] * weights, rcond=None,
        )
        if singular[-1] < .40 or np.linalg.norm(refined - prior) > limit:
            continue
        best_refined, score_refined = select(refined[None])
        confirmed = best_refined[0, score_refined[0] > 0]
        if len(confirmed) < max(3, counts[index] - 1):
            continue
        return tuple(refined.tolist()), [axes[i] for i in confirmed]
    return None


class TemplateDetector:
    def __init__(self, manifest: Path, *, wireframe: bool = False, wire_ignore: tuple[ROI, ...] = (),
                 wire_slots: tuple[int, ...] = tuple(range(1, 7)), pose_detector=None) -> None:
        if pose_detector is not None and not wireframe:
            raise ValueError("YOLO pose needs CAD wireframe projection")
        self._pose_detector = pose_detector
        self._matcher = HousingMatcher(manifest, search_front=wireframe)
        self._lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        self._wireframe = StationWireframe(wire_ignore, wire_slots) if wireframe else None

    @property
    def has_face_markers(self) -> bool:
        return self._matcher.has_faces

    def _observe_front(self, frame, gray, match: TemplateMatch) -> FaceMarker | None:
        face = locate_face(gray, match.face, self._lsd, match.face_sample, use_holes=not match.units)
        if self._wireframe is None or not match.units:
            return face
        if face is not None and face.surface_source == "face_texture":
            return face

        corners = np.asarray(match.face)
        center = corners.mean(axis=0)
        span = np.ptp(corners, axis=0).max()
        lo = np.maximum(0, np.floor(center - 1.15 * span).astype(int))
        hi = np.minimum(frame.shape[1::-1], np.ceil(center + 1.15 * span).astype(int))
        x, y = lo
        w, h = hi - lo
        front = self._matcher.match_front(frame, (x, y, w, h))
        if (front is None or front.score < self._matcher.min_score
                or np.linalg.norm(np.subtract(front.center, center)) > .38 * span):
            return face
        measured = locate_face(gray, front.face, self._lsd, front.face_sample, use_holes=True)
        if measured is not None and measured.source in ("face_texture", "face_holes", "rib_edges"):
            return measured
        return face

    def _refine(self, frame: np.ndarray, match: TemplateMatch, debug: bool) -> Detection:
        gray = feature_gray(frame, match.face) if self._wireframe is not None else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        fit = None
        if match.units:
            reach = float(np.median([
                np.linalg.norm((np.asarray(guide.start) + guide.end) / 2 - match.center)
                for guide in match.units
            ]))
            size = max(38, round(reach * 1.7))
            axes = [
                axis
                for guide in match.units
                for axis in _unit_axes(gray, self._lsd, guide, size)
            ]
            fit = _fit_guided_center(axes, match.center, reach)
        center, spokes = fit if fit is not None else (None, [])
        if match.face:
            shafts = ()
            if self._wireframe is not None:
                guides = {guide.number: guide for guide in match.units}
                shafts = tuple(mark for spoke in spokes if spoke.number in self._wireframe.slots
                               if (mark := observe_shaft(gray, guides[spoke.number], spoke.segment,
                                                         self._wireframe.ignored,
                                                         station_center=match.center)) is not None)
            face = self._observe_front(frame, gray, match)
            if fit is None and face is not None:
                # The center plate remains visible after the removable units are gone.
                # Without outer axes, require verified current-frame face evidence.
                independent_face = (
                    face.source in ("rib_edges", "face_texture", "face_holes")
                    and match.score >= min(1., self._matcher.min_score + .05)
                )
                if not independent_face:
                    face = None
            return Detection(
                None if face is None else face.center,
                tuple(axis.segment for axis in spokes) if face is not None else (),
                method="front_face", template_score=match.score, template_box=match.box if debug else None,
                unit_numbers=tuple(axis.number for axis in spokes) if face is not None else (),
                marker=() if face is None else face.tips,
                face_source=None if face is None else face.source, axis_center=center,
                face_observation=face if self._wireframe is not None else None,
                shaft_observations=shafts if face is not None else (),
            )
        return Detection(
            center, tuple(axis.segment for axis in spokes), method="template_geometry",
            template_score=match.score, template_box=match.box if debug else None,
            unit_numbers=tuple(axis.number for axis in spokes),
        )

    def _fit_model(self, frame, detection, template_face=()):
        measured = detection.face_observation
        if self._wireframe is None or measured is None:
            return detection
        axes = dict(zip(detection.unit_numbers, detection.spokes))
        fit = self._wireframe.trace(frame, measured.corners, measured.center, axes,
                                    observation=measured, template_face=template_face, shafts=detection.shaft_observations)
        if fit is not None and self._wireframe.enhanced:
            return replace(detection,center=fit.junction,marker=fit.rib_tips,wireframes=fit.wireframes,cad_fit=fit)
        return detection if fit is None else replace(detection, wireframes=fit.wireframes, cad_fit=fit)

    def _recover_front(self, frame, region, debug):
        front = self._matcher.match_front(frame, region)
        if front is None or front.score < min(.96, max(.75, self._matcher.min_score + .09)):
            return None
        detection = self._refine(frame, front, debug)
        if detection.face_source not in ("face_texture", "face_holes", "rib_edges"):
            return None
        return self._fit_model(frame, detection)

    def _detect_yolo(self, frame, region):
        model = self._wireframe
        camera = model._camera(frame.shape[:2])
        measured = self._pose_detector.measure(frame, camera, region=region,
                                               ignored=model.ignored)
        if measured is None:
            return None
        fit = model.project_pose(frame, measured.pose, camera)
        x, y, w, h = region
        u, v = fit.junction
        if fit.edge_support < .11 or not (x <= u < x+w and y <= v < y+h):
            return None
        return Detection(
            fit.junction, (), method="front_face", marker=fit.rib_tips, face_source="yolo_pose",
            wireframes=fit.wireframes, cad_fit=fit, measurement_source=f"yolo_{measured.solver}",
            pose_inliers=measured.inliers, pose_reprojection_px=measured.rms_px,
        )

    def detect(self, frame: np.ndarray, roi: ROI | None = None, *, debug: bool = False) -> Detection:
        region = _search_region(frame, roi)
        if self._pose_detector is None:
            return self._detect_template(frame, region, debug)
        yolo = self._detect_yolo(frame, region)
        if yolo is not None:
            return yolo
        baseline = self._detect_template(frame, region, debug)
        return replace(baseline, measurement_source="opencv" if baseline.cad_fit is not None else "none")

    def _detect_template(self, frame, region, debug):
        match = self._matcher.match(frame, region)
        if match is None:
            return Detection(None, (), method="template")
        found = match.score >= self._matcher.min_score
        if found and (match.units or match.face):
            detection = self._refine(frame, match, debug)
            if detection.found:
                return self._fit_model(frame, detection, match.face)
        if self._wireframe is not None and match.face and match.score >= .50:
            recovered = self._recover_front(frame, region, debug)
            if recovered is not None and recovered.cad_fit is not None:
                return recovered
        if found and (match.units or match.face):
            return detection
        return Detection(
            match.center if found else None, (), method="template",
            template_score=match.score, template_box=match.box if found and debug else None,
        )


def draw_detection(frame: np.ndarray, detection: Detection, roi: ROI | None) -> np.ndarray:
    result = frame.copy()
    if roi is not None:
        x, y, w, h = roi
        cv2.rectangle(result, (x, y), (x + w - 1, y + h - 1), (80, 185, 255), 1)

    def pixel(point: Point) -> tuple[int, int]:
        return round(point[0]), round(point[1])

    for start, end in detection.candidates:
        cv2.line(result, pixel(start), pixel(end), (125, 125, 125), 1, cv2.LINE_AA)
    if detection.template_box is not None and not detection.wireframes:
        x, y, w, h = detection.template_box
        cv2.rectangle(result, (x, y), (x + w - 1, y + h - 1), (80, 125, 150), 1)
    if detection.center is not None:
        center = pixel(detection.center)
        spokes = () if detection.cad_fit is not None else detection.spokes
        for index, (start, end) in enumerate(spokes):
            nearest = min((start, end), key=lambda p: np.linalg.norm(np.subtract(p, detection.center)))
            mid = pixel(tuple((a + b) / 2 for a, b in zip(start, end)))
            cv2.line(result, center, pixel(nearest), (90, 185, 245), 2, cv2.LINE_AA)
            cv2.line(result, pixel(start), pixel(end), (30, 230, 255), 2, cv2.LINE_AA)
            cv2.circle(result, mid, 4, (30, 230, 255), -1, cv2.LINE_AA)
            if detection.unit_numbers:
                label = str(detection.unit_numbers[index])
                origin = (mid[0] + 7, mid[1] - 6)
                cv2.putText(result, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .52, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(result, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .52, (30, 230, 255), 1, cv2.LINE_AA)
        for wire in detection.wireframes:
            for stroke in wire.strokes:
                points = np.rint(stroke.points).astype(np.int32)
                if stroke.observed:
                    color = (119, 239, 104) if wire.unit_id is None else (39, 223, 255)
                    cv2.polylines(result, [points], False, (14, 25, 26), 4, cv2.LINE_AA)
                    cv2.polylines(result, [points], False, color, 2, cv2.LINE_AA)
                else:
                    color = (99, 166, 85) if wire.unit_id is None else (90, 161, 182)
                    for k in range(0, len(points) - 1, 4):
                        cv2.polylines(result, [points[k:k+3]], False, color, 1, cv2.LINE_AA)
        if detection.plate_points:
            cv2.polylines(result,[np.rint(detection.plate_points[:6]).astype(np.int32)],True,
                          (119,239,104),1,cv2.LINE_AA)
        marker_color = (74, 235, 105)
        marker = detection.marker
        if detection.cad_fit is not None:
            center = pixel(detection.cad_fit.junction)
            marker = detection.cad_fit.rib_tips
        if marker:
            for tip in marker:
                endpoint = pixel(tip)
                if detection.track_state == "predicted":
                    # A gap makes extrapolated marks identifiable in the video.
                    ax, ay = center
                    bx, by = endpoint
                    gap_start = (round(ax + .40 * (bx - ax)), round(ay + .40 * (by - ay)))
                    gap_end = (round(ax + .60 * (bx - ax)), round(ay + .60 * (by - ay)))
                    cv2.line(result, center, gap_start, marker_color, 2, cv2.LINE_AA)
                    cv2.line(result, gap_end, endpoint, marker_color, 2, cv2.LINE_AA)
                else:
                    cv2.line(result, center, endpoint, (20, 48, 26), 5, cv2.LINE_AA)
                    cv2.line(result, center, endpoint, marker_color, 2, cv2.LINE_AA)
        else:
            cv2.circle(result, center, 3, marker_color, -1, cv2.LINE_AA)
        label = "prediction" if detection.track_state == "predicted" else "center"
        if detection.cad_fit is not None:
            label = {"tracked": "CAD optical flow", "predicted": "CAD prediction"}.get(detection.track_state, "CAD center")
        caption = f"{label} ({center[0]}, {center[1]})"
    else:
        caption = "no detection"
    if detection.spokes:
        label = "axes" if detection.wireframes else "units"
        caption += f"  |  {len(detection.spokes)} {label}"
    if detection.wireframes:
        caption += f"  |  CAD {sum(w.unit_id is not None for w in detection.wireframes)} slots"
    if detection.template_score is not None:
        caption += f"  |  template {detection.template_score:.3f}"
    if detection.face_source is not None:
        labels = {"rib_edges": "rib edges", "face_texture": "face registration", "face_holes": "plate holes", "yolo_pose": "YOLO Pose"}
        caption += "  |  " + labels.get(detection.face_source, "projected Y")

    cv2.putText(result, caption, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(result, caption, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return result


def _report(detection: Detection, frame_index: int = 0) -> None:
    def point(value: Point | None) -> dict[str, float] | None:
        return None if value is None else {"x": round(value[0], 2), "y": round(value[1], 2)}

    record = {
        "frame": frame_index,
        "found": detection.found,
        "center": point(detection.center) if detection.found else None,
        "spokes": len(detection.spokes),
    }
    if detection.plate_points:
        record["face7"] = [point(p) for p in detection.plate_points]
    if detection.method != "spokes":
        score = detection.template_score
        record.update(method=detection.method, template_score=None if score is None else round(score, 4))
    record["units"] = [
        {
            "id": detection.unit_numbers[index] if detection.unit_numbers else None,
            "x": round((start[0] + end[0]) / 2, 2),
            "y": round((start[1] + end[1]) / 2, 2),
        }
        for index, (start, end) in enumerate(detection.spokes)
    ]
    if detection.method == "front_face" or detection.track_state is not None:
        record.update(
            face_source=detection.face_source, axis_center=point(detection.axis_center),
            marker=[point(tip) for tip in detection.marker] if detection.found else [],
        )
    if detection.track_state is not None:
        record["track_state"] = detection.track_state
        record["raw_center"] = point(detection.raw_center)
        record["raw_marker"] = [point(tip) for tip in detection.raw_marker]
        if detection.track_state == "predicted":
            record["prediction"] = {
                "center": point(detection.center),
                "marker": [point(tip) for tip in detection.marker],
            }
    if detection.shaft_observations:
        record["shaft_observations"] = [
            {"slot": mark.slot, "center": point(mark.center), "axial_mm": mark.axial_mm,
             **({"endpoints": [point(p) for p in mark.endpoints]} if mark.endpoints is not None else {})}
            for mark in detection.shaft_observations
        ]
    if detection.measurement_source is not None:
        record["measurement_source"] = detection.measurement_source
        record["pose_inlier_count"] = len(detection.pose_inliers)
        record["pose_inliers"] = list(detection.pose_inliers)
        record["pose_reprojection_px"] = (None if detection.pose_reprojection_px is None
                                          else round(detection.pose_reprojection_px, 3))
    if detection.wireframes:
        record["wireframe"] = [
            {"unit_id": item.unit_id, "edge_support": None if item.edge_support is None else round(item.edge_support, 3),
             "strokes": [{"observed": stroke.observed, "points": [point(p) for p in stroke.points]}
                         for stroke in item.strokes]}
            for item in detection.wireframes
        ]
    if detection.cad_fit is not None:
        fit = detection.cad_fit
        record["cad_pose"] = {
            "state": detection.track_state or "measured",
            "rotation_vector": [round(value, 6) for value in fit.rotation_vector],
            "translation_mm": [round(value, 3) for value in fit.translation_mm],
            "approximate_focal_px": round(fit.focal_px, 2),
            "projected_junction": point(fit.junction),
            "projected_rib_tips": [point(tip) for tip in fit.rib_tips],
            "edge_support": round(fit.edge_support, 3),
            "shaft_slots": list(fit.shaft_slots),
            "assumed_slots": [wire.unit_id for wire in fit.wireframes if wire.unit_id is not None],
        }
        if fit.face7:
            record["cad_pose"]["face7"] = [point(p) for p in fit.face7]
        if fit.regions or fit.precision_source:
            record["cad_pose"].update(regions=fit.regions,nis=fit.nis,precision_source=fit.precision_source)
    print(json.dumps(record), flush=True)


def _track_detection(detection: Detection, tracker: MarkerTracker, frame: np.ndarray) -> Detection:
    estimate = tracker.update(detection.center, detection.marker, source=detection.face_source)
    raw = detection.center if detection.marker else None
    if estimate is not None and estimate.state == "measured":
        return replace(
            detection, center=estimate.center, marker=estimate.tips, track_state=estimate.state,
            raw_center=raw, raw_marker=detection.marker,
        )
    height, width = frame.shape[:2]
    if estimate is not None:
        points = (estimate.center, *estimate.tips)
        if not all(0 <= x < width and 0 <= y < height for x, y in points):
            estimate = None
    return Detection(
        None if estimate is None else estimate.center, (), method="front_face",
        template_score=detection.template_score, template_box=detection.template_box,
        marker=() if estimate is None else estimate.tips, raw_center=raw, raw_marker=detection.marker,
        track_state="lost" if estimate is None else estimate.state,
    )


def _track_pose(detection: Detection, tracker: StationPoseTracker, frame: np.ndarray) -> Detection:
    estimate = tracker.update(frame, detection.cad_fit, detection.face_source)
    fit = None if estimate is None else estimate.fit
    state = "lost" if estimate is None else estimate.state
    return replace(
        detection, cad_fit=fit, track_state=state, raw_center=detection.center, raw_marker=detection.marker,
        center=None if fit is None else fit.junction, marker=() if fit is None else fit.rib_tips,
        wireframes=() if fit is None else fit.wireframes,
        spokes=detection.spokes if state == "measured" else (),
        unit_numbers=detection.unit_numbers if state == "measured" else (),
    )


def _run_image(
    detector: StationDetector | TemplateDetector | PlateDetector, source: Path, output: Path | None, roi: ROI | None,
) -> None:
    image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode image: {source}")
    detection = detector.detect(image, roi, debug=output is not None)
    if output is not None:
        if output.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            raise ValueError("Image output must end in .png or .jpg")
        ok, encoded = cv2.imencode(output.suffix, draw_detection(image, detection, roi))
        if not ok:
            raise ValueError(f"Could not encode image: {output}")
        encoded.tofile(output)
    _report(detection)


def _run_video(
    detector: StationDetector | TemplateDetector | PlateDetector, source: Path, output: Path | None, roi: ROI | None,
    *, filter_marker: bool = True,
) -> None:
    if output is not None and output.suffix.lower() != ".mp4":
        raise ValueError("Video output must end in .mp4")
    capture = cv2.VideoCapture(str(source))
    writer = None
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {source}")
        success, frame = capture.read()
        if not success:
            raise ValueError(f"Could not read the first frame: {source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        tracker = None
        pose_tracker = None
        if filter_marker and isinstance(detector, TemplateDetector) and detector.has_face_markers:
            if detector._wireframe is None:
                tracker = MarkerTracker(fps)
            else:
                pose_tracker = StationPoseTracker(detector._wireframe, fps)
        if output is not None:
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError("The input video has no usable frame rate")
            writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame.shape[1::-1])
            if not writer.isOpened():
                raise ValueError(f"Could not write video: {output}")
        index = 0
        while success:
            detection = detector.detect(frame, roi, debug=writer is not None)
            if tracker is not None:
                detection = _track_detection(detection, tracker, frame)
            if pose_tracker is not None:
                detection = _track_pose(detection, pose_tracker, frame)
            if writer is not None:
                writer.write(draw_detection(frame, detection, roi))
            _report(detection, index)
            index += 1
            success, frame = capture.read()
    finally:
        capture.release()
        if writer is not None:
            writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input image or video")
    parser.add_argument("--video", action="store_true", help="Read input as a video, reporting each frame")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                        help="Crop around the station, in source pixels")
    parser.add_argument("--output", type=Path, help="Annotated PNG/JPG image or MP4 video")
    parser.add_argument("--no-filter", action="store_true", help="Disable temporal filtering for video")
    parser.add_argument("--wireframe", action="store_true", help="Fit and project a single CAD pose for the station")
    parser.add_argument("--wire-ignore", type=int, nargs=4, action="append", default=[],
                        metavar=("X", "Y", "W", "H"), help="Exclude a scoreboard or HUD rectangle from edge matching")
    parser.add_argument("--precision",action="store_true",help="Opt in to refined OpenCV pose, regional flow and EKF")
    parser.add_argument("--wire-slots", type=int, nargs="*", choices=range(1, 7),
                        help="Known occupied CAD slots, all six by default, or no IDs for the empty station")
    parser.add_argument("--pose-model", type=Path, help="Opt into station YOLO Pose measurements")
    parser.add_argument("--pose-keypoints", type=Path, help="3D keypoint schema from render_station_pose.py")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--min-spokes", type=int, choices=range(3, 7), default=3)
    mode.add_argument("--plate-only",action="store_true",help="Independent seven-point shoulder detector without tracking")
    mode.add_argument("--templates", type=Path, help="Match station housing patches from a JSON manifest")
    args = parser.parse_args()
    if args.output is not None and args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files")
    if args.precision and (not args.wireframe or args.pose_model):
        parser.error("--precision requires --wireframe and OpenCV templates only")
    if args.wireframe and not args.templates:
        parser.error("--wireframe requires --templates")
    if bool(args.pose_model) != bool(args.pose_keypoints) or (args.pose_model and not args.wireframe):
        parser.error("--pose-model and --pose-keypoints must be used together with --wireframe")
    if args.wire_ignore and not args.wireframe:
        parser.error("--wire-ignore requires --wireframe")
    if args.wire_slots is not None and not args.wireframe:
        parser.error("--wire-slots requires --wireframe")
    if any(min(x, y) < 0 or min(w, h) <= 0 for x, y, w, h in args.wire_ignore):
        parser.error("--wire-ignore expects nonnegative coordinates and positive dimensions")
    try:
        slots = tuple(range(1, 7)) if args.wire_slots is None else tuple(sorted(set(args.wire_slots)))
        pose_detector = None
        if args.pose_model:
            from station_yolo_pose import YoloPoseDetector
            pose_detector = YoloPoseDetector(args.pose_model, args.pose_keypoints)
        detector = (TemplateDetector(args.templates, wireframe=args.wireframe, wire_slots=slots,
                                     pose_detector=pose_detector,
                                     wire_ignore=tuple(tuple(rect) for rect in args.wire_ignore))
                    if args.templates else StationDetector(args.min_spokes))
        if args.plate_only:
            detector = PlateDetector()
        if args.precision:
            detector._wireframe.enhanced = True
            cv2.setNumThreads(1)
        if args.video:
            _run_video(detector, args.input, args.output, args.roi, filter_marker=not args.no_filter)
        else:
            _run_image(detector, args.input, args.output, args.roi)
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
