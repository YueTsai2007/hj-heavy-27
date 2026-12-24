"""Locate the Y-shaped raised ribs in the plane of the front hexagonal plate."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np


Point = tuple[float, float]
_LANDMARKS = json.loads(
    (Path(__file__).resolve().parent / "model" / "visual_landmarks.json").read_text(encoding="utf-8")
)
# Model coordinates are right/up in the plane. Image coordinates are right/down.
_HEX = np.float32(_LANDMARKS["front_hex_corners"])[:, :2] * np.float32([1, -1])
_RIBS = np.float32([_LANDMARKS["rib_junction"], *_LANDMARKS["rib_display_tips"]])[:, :2]
_RIBS *= np.float32([1, -1])
_HOLES = np.float32(_LANDMARKS["front_fastener_holes"])[:, :2] * np.float32([1, -1])


@dataclass(frozen=True)
class FaceMarker:
    center: Point
    tips: tuple[Point, ...]
    source: str
    corners: tuple[Point, ...] = ()
    surface_source: str = "face_projection"


@dataclass(frozen=True)
class FacePatch:
    pixels: np.ndarray
    points: np.ndarray


@dataclass(frozen=True)
class FaceSample:
    patch: FacePatch
    origin: Point
    scale: Point


def feature_gray(frame: np.ndarray, points=()) -> np.ndarray:
    """Raise dark-region contrast for feature detection without changing the source frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    probe = gray
    if len(points):
        face = np.asarray(points)
        center = face.mean(axis=0)
        half_span = max(12., .75 * np.ptp(face, axis=0).max())
        x0, y0 = np.maximum(0, np.floor(center - half_span).astype(int))
        x1, y1 = np.minimum(gray.shape[::-1], np.ceil(center + half_span).astype(int))
        if x0 < x1 and y0 < y1:
            probe = gray[y0:y1, x0:x1]
    level = float(np.percentile(probe[::5, ::5], 90))
    if level < 100.:
        gray = cv2.convertScaleAbs(gray, alpha=min(2., 100. / max(1., level)))
    return gray


def make_face_patch(image: np.ndarray, corners: np.ndarray) -> FacePatch | None:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2., tileGridSize=(4, 4)).apply(gray)
    center = corners.mean(axis=0)
    inner = np.rint(center + .87 * (corners - center)).astype(np.int32)
    mask = cv2.fillConvexPoly(np.zeros_like(gray), inner, 255)
    blue, green, red = image.astype(np.int16).transpose(2, 0, 1)
    cyan = ((green > red + 32) & (blue > red + 18) & (green > 115)).astype(np.uint8)
    mask[cv2.dilate(cyan, np.ones((5, 5), np.uint8)) != 0] = 0
    points = cv2.goodFeaturesToTrack(
        gray, maxCorners=44, qualityLevel=.018, minDistance=max(5., min(gray.shape) * .058),
        mask=mask, blockSize=5,
    )
    return None if points is None or len(points) < 6 else FacePatch(gray, points)


def _register_face(gray: np.ndarray, face: np.ndarray, sample: FaceSample) -> np.ndarray | None:
    sx, sy = sample.scale
    x, y = sample.origin
    reference = sample.patch.pixels
    mapping = np.array([[sx, 0., x], [0., sy, y]])
    live = cv2.warpAffine(gray, mapping, reference.shape[::-1],
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    live = cv2.createCLAHE(clipLimit=2., tileGridSize=(4, 4)).apply(live)
    query = sample.patch.points
    settings = dict(winSize=(19, 19), maxLevel=2, minEigThreshold=1e-4)
    tracked, forward, _ = cv2.calcOpticalFlowPyrLK(reference, live, query, None, **settings)
    if tracked is None or np.count_nonzero(forward) < 6:
        return None
    backward, returned, _ = cv2.calcOpticalFlowPyrLK(live, reference, tracked, None, **settings)
    if backward is None:
        return None
    consistent = (forward.ravel() != 0) & (returned.ravel() != 0)
    consistent &= np.linalg.norm((query - backward).reshape(-1, 2), axis=1) < 1.35
    start = query[consistent].reshape(-1, 2)
    end = tracked[consistent].reshape(-1, 2)
    if len(start) < 6:
        return None
    affine, inlier_mask = cv2.estimateAffinePartial2D(start, end, ransacReprojThreshold=2.)
    if affine is None:
        return None
    inliers = start[inlier_mask.ravel() != 0]
    width, height = reference.shape[::-1]
    if (len(inliers) < max(6, .62 * len(start))
            or cv2.contourArea(cv2.convexHull(inliers)) < .05 * width * height):
        return None
    scale = np.hypot(affine[0, 0], affine[1, 0])
    angle = np.arctan2(affine[1, 0], affine[0, 0])
    if not .86 <= scale <= 1.16 or abs(angle) > np.deg2rad(11):
        return None
    local = (face - sample.origin) / sample.scale
    new_face = (local @ affine[:, :2].T + affine[:, 2]) * sample.scale + sample.origin
    radius = np.median(np.linalg.norm(face - face.mean(axis=0), axis=1))
    if np.linalg.norm((new_face - face).mean(axis=0)) > max(5., .14 * radius):
        return None
    return new_face


def _surface_edges(crop: np.ndarray, corners: np.ndarray, radius: float, lsd) -> np.ndarray | None:
    lines = lsd.detect(crop)[0]
    if lines is None:
        return None
    segments = lines.reshape(-1, 2, 2).astype(float)
    vectors = segments[:, 1] - segments[:, 0]
    lengths = np.linalg.norm(vectors, axis=1)
    selected = []
    limit = max(3.0, .12 * radius)
    for start, end in zip(corners, np.roll(corners, -1, axis=0)):
        length = np.linalg.norm(end - start)
        axis = (end - start) / length
        normal = np.array((-axis[1], axis[0]))
        along = (segments - start) @ axis
        overlap = np.minimum(along.max(axis=1), length) - np.maximum(along.min(axis=1), 0)
        offsets = ((segments.mean(axis=1) - start) @ normal)
        valid = (
            (np.abs(vectors @ axis) >= .955 * lengths)
            & (overlap >= .43 * length)
            & (np.abs(offsets) <= limit)
        )
        if not np.any(valid):
            continue
        score = overlap / length - .55 * np.abs(offsets) / limit
        i = np.argmax(np.where(valid, score, -np.inf))
        selected.append((normal, offsets[i]))
    if len(selected) < 3:
        return None

    normals = np.asarray([normal for normal, _ in selected])
    offsets = np.asarray([offset for _, offset in selected])
    tolerance = max(1.8, .043 * radius)
    best = np.zeros(len(selected), dtype=bool)
    best_error = np.inf
    for i, j in combinations(range(len(selected)), 2):
        rows = normals[[i, j]]
        if abs(np.linalg.det(rows)) < .5:
            continue
        shift = np.linalg.solve(rows, offsets[[i, j]])
        if np.linalg.norm(shift) > 1.15 * limit:
            continue
        error = np.abs(normals @ shift - offsets)
        inliers = error <= tolerance
        total = float(error[inliers].sum()) + .15 * np.linalg.norm(shift)
        if (np.count_nonzero(inliers), -total) > (np.count_nonzero(best), -best_error):
            best, best_error = inliers, total
    if np.count_nonzero(best) < 3:
        return None
    shift = np.linalg.lstsq(normals[best], offsets[best], rcond=None)[0]
    return shift if np.linalg.norm(shift) <= limit else None


def _rib_offsets(gray: np.ndarray, marker: np.ndarray, radius: float) -> np.ndarray | None:
    center = marker[0]
    normals, offsets = [], []
    # Match opposite gradients along both sides of each raised rib, avoiding
    # the rounded ends and the junction where the three ribs merge.
    half_band = max(7, round(radius * .3))
    samples = np.arange(-half_band, half_band + 1)
    max_shift = max(2, round(radius * .10))
    min_width = max(3, round(radius * .09))
    max_width = max(min_width + 1, round(radius * .25))
    for tip in marker[1:]:
        direction = tip - center
        normal = np.array((-direction[1], direction[0])) / np.linalg.norm(direction)
        points = (center + np.linspace(.27, .87, 19)[:, None, None] * direction
                  + samples[None, :, None] * normal)
        profile = cv2.remap(
            gray, points[:, :, 0].astype(np.float32), points[:, :, 1].astype(np.float32),
            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101,
        ).astype(float)
        derivative = np.diff(profile, axis=1)
        median = np.median(derivative, axis=0)
        support = np.mean(derivative * np.sign(median) > .8, axis=0)
        left, right = np.triu_indices(len(median), k=min_width)
        midpoints = (samples[left] + samples[right]) / 2 + .5
        strength = np.minimum(np.abs(median[left]), np.abs(median[right]))
        valid = (
            (right - left <= max_width) & (np.abs(midpoints) <= max_shift)
            & (median[left] * median[right] < 0) & (strength >= 1.65)
            & (np.minimum(support[left], support[right]) >= .68)
        )
        if not np.any(valid):
            return None
        score = strength / (1 + .65 * np.abs(midpoints) / max_shift)
        best = np.argmax(np.where(valid, score, -np.inf))
        normals.append(normal)
        offsets.append(midpoints[best])
    normals, offsets = np.asarray(normals), np.asarray(offsets)
    shift = np.linalg.lstsq(normals, offsets, rcond=None)[0]
    if (np.linalg.norm(shift) > max_shift
            or np.max(np.abs(normals @ shift - offsets)) > max(1.6, radius * .029)):
        return None
    return shift


def _hole_projection(gray: np.ndarray, face: np.ndarray, initial: np.ndarray) -> np.ndarray | None:
    predicted = cv2.perspectiveTransform(_HOLES[None], initial)[0]
    center = cv2.perspectiveTransform(_RIBS[None, :1], initial)[0, 0]
    if not np.isfinite(predicted).all() or not np.isfinite(center).all():
        return None
    radius = float(np.median(np.linalg.norm(face - center, axis=1)))
    sigma = max(.60, radius * .014)
    window = int(np.clip(round(radius * .10), 4, 12))
    gray = gray.astype(np.float32)
    response = (cv2.GaussianBlur(gray, (0, 0), sigma * 2.4)
                - cv2.GaussianBlur(gray, (0, 0), sigma))
    found = []
    expected = []
    for model_point, (u, v) in zip(_HOLES, predicted):
        cx, cy = round(u), round(v)
        x, y = cx - window, cy - window
        if x < 1 or y < 1 or cx + window + 1 >= gray.shape[1] or cy + window + 1 >= gray.shape[0]:
            continue
        patch = response[y:cy + window + 1, x:cx + window + 1]
        dy, dx = np.indices(patch.shape) - window
        dist = np.hypot(dx, dy)
        merit = np.where(dist <= window, patch - .37 * dist, -np.inf)
        iy, ix = np.unravel_index(np.argmax(merit), merit.shape)
        px, py = x + ix, y + iy
        strength = patch[iy, ix]
        if strength < max(2.2, float(np.median(patch) + 1.9 * patch.std())):
            continue
        local = response[py - 1:py + 2, px - 1:px + 2]
        weights = np.maximum(local - .6 * strength, 0)
        gy, gx = np.mgrid[-1:2, -1:2]
        point = (px + (gx * weights).sum() / weights.sum(), py + (gy * weights).sum() / weights.sum())
        found.append(point)
        expected.append(model_point)
    if len(found) < 6:
        return None
    observed = np.float32(found)
    fitted, inliers = cv2.findHomography(np.float32(expected), observed, cv2.RANSAC, max(1.5, radius * .022))
    if fitted is None or inliers is None:
        return None
    accepted = observed[inliers.ravel() != 0]
    area = abs(cv2.contourArea(face.astype(np.float32)))
    if len(accepted) < max(6, .68 * len(observed)) or cv2.contourArea(cv2.convexHull(accepted)) < .35 * area:
        return None
    corners = cv2.perspectiveTransform(_HEX[None], fitted)[0]
    fitted_center = cv2.perspectiveTransform(_RIBS[None, :1], fitted)[0, 0]
    if (not cv2.isContourConvex(corners)
            or cv2.contourArea(corners, oriented=True) <= 0
            or np.linalg.norm(fitted_center - center) > window
            or np.max(np.linalg.norm(corners - face, axis=1)) > 2 * window):
        return None
    return fitted


def locate_face(
    gray: np.ndarray, corners: tuple[Point, ...], lsd, sample: FaceSample | None = None,
    *, use_holes: bool = False,
) -> FaceMarker | None:
    face = np.asarray(corners, dtype=float)
    if len(face) != 6:
        return None
    source = "face_projection"
    if sample is not None:
        registered = _register_face(gray, face, sample)
        if registered is not None:
            face = registered
            source = "face_texture"
    # Surface landmarks are projected separately from the outer energy units.
    projection, _ = cv2.findHomography(_HEX, face)
    if projection is None:
        return None
    if use_holes:
        refined = _hole_projection(gray, face, projection)
        if refined is not None:
            projection = refined
            face = cv2.perspectiveTransform(_HEX[None], projection)[0]
            source = "face_holes"
    marker = cv2.perspectiveTransform(_RIBS[None], projection)[0].astype(float)
    radius = float(np.median(np.linalg.norm(face - marker[0], axis=1)))
    if not np.isfinite(marker).all() or radius < 9:
        return None

    bounds = (gray.shape[1], gray.shape[0])
    padding = max(5, .21 * radius)
    left, top = np.clip(np.floor(face.min(axis=0) - padding), 0, bounds).astype(int)
    right, bottom = np.clip(np.ceil(face.max(axis=0) + padding), 0, bounds).astype(int)
    if min(right - left, bottom - top) < 16:
        return None
    offset = np.array((left, top))
    crop = gray[top:bottom, left:right]
    if source == "face_projection":
        correction = _surface_edges(crop, face - offset, radius, lsd)
        if correction is not None:
            marker += correction
            face = face + correction
            source = "face_edges"
    surface_source = source
    local = marker - offset
    if np.all(local >= 1) and np.all(local < (crop.shape[1] - 1, crop.shape[0] - 1)):
        ribs = _rib_offsets(crop, local, radius)
        if ribs is not None:
            marker += ribs
            face = face + ribs
            source = "rib_edges"
    if not np.all((marker >= 0) & (marker < bounds)):
        return None
    return FaceMarker(tuple(marker[0]), tuple(map(tuple, marker[1:])), source,
                      tuple(map(tuple, face)), surface_source)
