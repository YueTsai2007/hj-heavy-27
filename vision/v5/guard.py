"""Visual confirmation independent of detector score. No metric assumptions."""
import numpy as np


def supported_slots(points, contours, geometry):
    p = np.asarray(points, float)
    if p.shape != (7, 2) or not np.isfinite(p).all():
        return set()
    center = p[6]
    hits = set()
    for key, polygon in contours.items():
        slot = int(key)
        if slot not in geometry.inlays:
            continue
        vertices = np.asarray(polygon, float)
        if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3:
            continue
        j = geometry.inlays[slot].edge_idx
        a, b = p[j], p[(j + 1) % 6]
        # Express contour center in the radial and tangent basis of this edge.
        basis = np.column_stack(((a + b) / 2 - center, b - a))
        if abs(np.linalg.det(basis)) < 1:
            continue
        radial, along = np.linalg.solve(basis, vertices.mean(0) - center)
        if 1.0 < radial < 1.95 and abs(along) < .52:
            hits.add(slot)
    return hits


class EvidenceGate:
    def __init__(self):
        self.reset()

    def reset(self):
        self.last = None
        self.weak = 0

    def check(self, result, geom):
        if not result['observed'] or not result['confirmed']:
            self.reset()
            return False, 'unconfirmed', 0, 0
        p = np.asarray(result['points'], float)
        hits = supported_slots(p, result['contours'], geom)
        count = len(hits)
        if not count:
            self.reset()
            return False, 'no_support', 0, 0
        motion = 0.
        if self.last is not None:
            span = max(24., np.ptp(self.last[:6, 0]))
            motion = max(np.linalg.norm(p[6] - self.last[6]) / span,
                         abs(np.ptp(p[:6, 0]) / span - 1.))
        if count == 1:
            if self.last is None or motion > .12 or self.weak >= 3:
                self.reset()
                return False, 'weak', 1, 0
            self.weak += 1
        else:
            self.weak = 0
        self.last = p.copy()
        limit = 1 if motion > .15 else 3 if motion > .06 or count < 3 else 5
        return True, 'hold' if self.weak else 'supported', count, limit
