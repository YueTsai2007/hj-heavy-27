"""Locate visible brightness transitions delimiting an energy-unit shaft."""

from dataclasses import dataclass

import cv2
import numpy as np

SHAFT_ROOT_MM = 36.
SHAFT_CAP_MM = 109.
SHAFT_MIDDLE_MM = (SHAFT_ROOT_MM + SHAFT_CAP_MM) / 2
Point = tuple[float, float]


@dataclass(frozen=True)
class ShaftObservation:
    slot: int
    center: Point
    direction: Point
    axial_mm: float = SHAFT_MIDDLE_MM
    endpoints: tuple[Point, Point] | None = None


def observe_shaft(gray, guide, segment, ignored=(), *, station_center=None):
    ends = np.array((guide.start, guide.end), dtype=float)
    if station_center is not None and np.linalg.norm(ends[0] - station_center) > np.linalg.norm(ends[1] - station_center):
        ends = ends[::-1].copy()
    length = np.linalg.norm(ends[1] - ends[0])
    if length < 15.:
        return None
    axis = (ends[1] - ends[0]) / length
    normal = np.array([-axis[1], axis[0]])
    midpoint = np.mean(segment, axis=0)
    offset = float(np.clip((midpoint - ends.mean(axis=0)) @ normal, -.18 * length, .18 * length))
    ends += .6 * offset * normal
    shifts = np.arange(-round(.33 * length), round(.33 * length) + 1)
    offsets = np.linspace(-.18, .18, 11) * length
    positions, strengths = [], []

    for endpoint, sign in zip(ends, (1, -1)):
        samples = endpoint + shifts[:, None, None] * axis + offsets[None, :, None] * normal
        # Compare the inside and outside of each candidate edge along the shaft.
        distance = float(np.clip(.07 * length, 2., 5.))
        results = []
        valid = np.ones(samples.shape[:2], dtype=bool)
        for side in (1, -1):
            q = samples + side * sign * distance * axis
            x, y = q.transpose(2, 0, 1)
            valid &= (x >= 2) & (x < gray.shape[1]-2) & (y >= 2) & (y < gray.shape[0]-2)
            for left, top, width, height in ignored:
                valid &= ~((x >= left) & (x < left+width) & (y >= top) & (y < top+height))
            results.append(cv2.remap(gray, q[..., 0].astype(np.float32), q[..., 1].astype(np.float32),
                                     cv2.INTER_LINEAR).astype(float))
        contrast = results[0] - results[1]
        support = valid & (contrast > 6.)
        response = np.mean(np.where(support, np.minimum(contrast, 45.), 0.), axis=1)
        score = response * (1. - .55 * np.abs(shifts) / max(1., np.max(np.abs(shifts))))
        score[np.count_nonzero(support, axis=1) < 5] = 0.
        best = int(np.argmax(score))
        strengths.append(score[best] if np.count_nonzero(support[best]) >= 7 else 0.)
        if score[best] < 6.:
            positions.append(None)
            continue
        # A two-sided contrast window can give a flat maximum around a sharp edge.
        # Center that contiguous response before using it as a geometric point.
        strong = response >= .85 * response[best]
        run = next(group for group in np.split(np.arange(len(shifts)),
                   np.flatnonzero(strong[1:] != strong[:-1]) + 1) if best in group)
        position = np.average(shifts[run], weights=response[run])
        positions.append(endpoint + position * axis)

    root, cap = positions
    if root is not None and cap is not None:
        if .60 * length <= (cap - root) @ axis <= 1.40 * length:
            return ShaftObservation(guide.number, tuple((root + cap) / 2), tuple(axis),
                                    endpoints=(tuple(root), tuple(cap)))
        return None
    for endpoint, strength, axial in zip(positions, strengths, (SHAFT_ROOT_MM, SHAFT_CAP_MM)):
        if endpoint is not None and strength >= 8.:
            # Require the independently detected longitudinal edges to reach the transition.
            span = (np.asarray(segment) - endpoint) @ axis
            inward = span if axial == SHAFT_ROOT_MM else -span
            if np.max(inward) >= .20 * length and np.min(inward) >= -.25 * length and np.min(inward) <= .48 * length:
                return ShaftObservation(guide.number, tuple(endpoint), tuple(axis), axial)
    return None
