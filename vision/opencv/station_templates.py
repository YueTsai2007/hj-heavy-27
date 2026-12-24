"""Multi-scale matching of the station's central housing in grayscale."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from station_face import FacePatch, FaceSample, make_face_patch


Point = tuple[float, float]


@dataclass(frozen=True)
class UnitGuide:
    number: int
    start: Point
    end: Point


@dataclass(frozen=True)
class TemplateMatch:
    center: tuple[float, float]
    box: tuple[int, int, int, int]
    score: float
    units: tuple[UnitGuide, ...]
    face: tuple[Point, ...]
    face_sample: FaceSample | None


@dataclass(frozen=True)
class _Variant:
    pixels: np.ndarray
    mask: np.ndarray | None
    anchor: tuple[float, float]
    units: tuple[UnitGuide, ...]
    face: np.ndarray | None
    face_patch: FacePatch | None
    patch_origin: Point
    scale: Point


class HousingMatcher:
    """Search for a user-annotated housing patch and map its anchor back."""

    _search_scale = 0.47

    def __init__(self, manifest: Path, *, search_front: bool = False) -> None:
        try:
            settings = json.loads(manifest.read_text(encoding="utf-8"))
            self.min_score = float(settings["min_score"])
            if not 0 < self.min_score <= 1:
                raise ValueError("min_score must be in (0, 1]")
            self._front_variants = []
            self._variants = [
                variant
                for item in settings["templates"]
                for variant in self._load_variants(manifest.parent, item, search_front)
            ]
            if not self._variants:
                raise ValueError("at least one template is required")
            self.has_faces = any(variant.face is not None for variant in self._variants)
        except (KeyError, TypeError, ValueError, OSError) as error:
            raise ValueError(f"Invalid template manifest {manifest}: {error}") from error

    @staticmethod
    def _face_mask(bgr: np.ndarray, face: np.ndarray) -> np.ndarray:
        midpoint = face.mean(axis=0)
        region = midpoint + 1.10 * (face - midpoint)
        mask = cv2.fillConvexPoly(np.zeros(bgr.shape[:2], np.uint8), np.rint(region).astype(np.int32), 255)
        blue, green, red = bgr.astype(np.int16).transpose(2, 0, 1)
        cyan = ((green > red + 32) & (blue > red + 18) & (green > 115)).astype(np.uint8)
        mask[cv2.dilate(cyan, np.ones((5, 5), np.uint8)) != 0] = 0
        return mask

    def _load_variants(self, directory: Path, item: dict, search_front: bool) -> list[_Variant]:
        path = directory / item["image"]
        pixels = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if pixels is None or min(pixels.shape) < 16 or pixels.std() < 5:
            raise ValueError(f"template is too small or has too little contrast: {path}")
        h, w = pixels.shape
        x, y = (float(value) for value in item["anchor"])
        if not np.isfinite((x, y)).all() or not (-w <= x <= 2 * w and -h <= y <= 2 * h):
            raise ValueError(f"anchor is too far from the template: {path}")
        smallest, largest = (float(value) for value in item["scales"])
        if not 0.15 <= smallest <= largest <= 5:
            raise ValueError(f"invalid scale range: {path}")

        encoded_guides = item.get("units", {})
        if not isinstance(encoded_guides, dict):
            raise ValueError(f"units must map unit numbers to guide endpoints: {path}")
        guides = []
        for key, endpoints in encoded_guides.items():
            number = int(key)
            points = np.asarray(endpoints, dtype=float)
            if (not 1 <= number <= 6 or points.shape != (2, 2)
                    or not np.isfinite(points).all() or np.linalg.norm(points[1] - points[0]) < 4):
                raise ValueError(f"invalid guide for energy unit {key}: {path}")
            guides.append(UnitGuide(number, tuple(points[0]), tuple(points[1])))
        if 0 < len(guides) < 3 or len({guide.number for guide in guides}) != len(guides):
            raise ValueError(f"expected at least three distinct guides: {path}")
        face = None
        patch = None
        pixels_bgr = None
        patch_origin = (0., 0.)
        if "face" in item:
            face = np.asarray(item["face"], dtype=float)
            if (face.shape != (6, 2) or not np.isfinite(face).all()
                    or not cv2.isContourConvex(face.astype(np.float32))
                    or cv2.contourArea(face.astype(np.float32), oriented=True) <= 32):
                raise ValueError(f"expected six ordered convex face corners: {path}")
            if "face_patch" in item:
                entry = item["face_patch"]
                patch_path = directory / entry["image"]
                pixels_bgr = cv2.imdecode(np.fromfile(patch_path, dtype=np.uint8), cv2.IMREAD_COLOR)
                patch_origin = tuple(float(value) for value in entry["origin"])
                if (pixels_bgr is None or min(pixels_bgr.shape[:2]) < 16
                        or len(patch_origin) != 2 or not np.isfinite(patch_origin).all()):
                    raise ValueError(f"invalid front-plate patch: {patch_path}")
                patch = make_face_patch(pixels_bgr, face - patch_origin)

        template_mask = None
        if item.get("face_only", False):
            if face is None or guides:
                raise ValueError(f"a face-only template needs a face and no guides: {path}")
            bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            template_mask = self._face_mask(bgr, face)
        elif face is not None and len(guides) < 3:
            raise ValueError(f"a guided front template needs at least three guides: {path}")
        scales = np.geomspace(smallest, largest, 9) if smallest < largest else (smallest,)
        variants = self._scale_variants(pixels, template_mask, (x, y), guides, face, patch, patch_origin, scales)
        if not variants:
            raise ValueError(f"no usable scaled template: {path}")
        if search_front and pixels_bgr is not None and guides:
            local_face = face - patch_origin
            front = cv2.cvtColor(pixels_bgr, cv2.COLOR_BGR2GRAY)
            front_anchor = np.asarray((x, y)) - patch_origin
            front_mask = self._face_mask(pixels_bgr, local_face)
            self._front_variants.extend(self._scale_variants(
                front, front_mask, front_anchor, (), local_face, patch, (0., 0.), scales,
            ))
        return variants

    def _scale_variants(self, pixels, template_mask, anchor, guides, face, patch, patch_origin, scales):
        variants = []
        h, w = pixels.shape
        for scale in scales:
            factor = scale * self._search_scale
            width, height = round(w * factor), round(h * factor)
            if min(width, height) < 8:
                continue
            sample = cv2.resize(pixels, (width, height), interpolation=cv2.INTER_AREA)
            mask = (None if template_mask is None else
                    cv2.resize(template_mask, (width, height), interpolation=cv2.INTER_NEAREST))
            signal = sample if mask is None else sample[mask > 0]
            if signal.size >= 40 and signal.std() >= 5:
                scale_x, scale_y = width / w, height / h
                units = tuple(UnitGuide(
                    guide.number,
                    (guide.start[0] * scale_x, guide.start[1] * scale_y),
                    (guide.end[0] * scale_x, guide.end[1] * scale_y),
                ) for guide in guides)
                mapped_face = None if face is None else face * (scale_x, scale_y)
                variants.append(_Variant(
                    sample, mask, (anchor[0] * scale_x, anchor[1] * scale_y), units, mapped_face,
                    patch, patch_origin, (scale_x, scale_y),
                ))
        return variants

    def match(self, frame: np.ndarray, roi: tuple[int, int, int, int]) -> TemplateMatch | None:
        return self._match(frame, roi, self._variants)

    def match_front(self, frame: np.ndarray, roi: tuple[int, int, int, int]) -> TemplateMatch | None:
        return self._match(frame, roi, self._front_variants) if self._front_variants else None

    def _match(self, frame, roi, variants):
        x, y, w, h = roi
        gray = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=self._search_scale, fy=self._search_scale,
                          interpolation=cv2.INTER_AREA)
        search_h, search_w = gray.shape
        scale_x, scale_y = w / search_w, h / search_h
        best = None
        for variant in variants:
            height, width = variant.pixels.shape
            if height > search_h or width > search_w:
                continue
            scores = cv2.matchTemplate(gray, variant.pixels, cv2.TM_CCOEFF_NORMED, mask=variant.mask)
            if variant.mask is not None:
                valid = np.isfinite(scores) & (scores <= 1.01)
                scores[~valid] = -1.
            _, score, _, (left, top) = cv2.minMaxLoc(scores)
            if best is not None and score <= best[0]:
                continue
            u = x + (left + variant.anchor[0]) * scale_x
            v = y + (top + variant.anchor[1]) * scale_y
            if x <= u < x + w and y <= v < y + h:
                best = (score, variant, left, top, u, v)
        if best is None:
            return None

        score, variant, left, top, u, v = best
        scale = np.array((scale_x, scale_y))
        height, width = variant.pixels.shape
        origin = np.array((x + left * scale_x, y + top * scale_y))
        units = tuple(UnitGuide(
            guide.number,
            tuple(origin + np.asarray(guide.start) * scale),
            tuple(origin + np.asarray(guide.end) * scale),
        ) for guide in variant.units)
        face = () if variant.face is None else tuple(map(tuple, origin + variant.face * scale))
        sample = None
        if variant.face_patch is not None:
            patch_scale = scale * variant.scale
            patch_origin = origin + patch_scale * variant.patch_origin
            sample = FaceSample(variant.face_patch, tuple(patch_origin), tuple(patch_scale))
        return TemplateMatch(
            (u, v), (round(origin[0]), round(origin[1]), round(width * scale_x), round(height * scale_y)),
            score, units, face, sample,
        )
