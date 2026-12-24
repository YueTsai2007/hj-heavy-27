"""Independent seven-point front plate registration. No camera intrinsics needed."""

import cv2
import numpy as np

from station_face import _HEX, _RIBS, _rib_offsets

POINTS = np.vstack((_HEX, _RIBS)).astype(float)


def warp(points, H):
    return cv2.perspectiveTransform(np.float64(points)[None], H)[0]


def rectify(gray, initial, visible=None):
    """Fit six signed edges in a rectified plane, then check the raised ribs."""
    H = cv2.findHomography(POINTS[:6], np.float64(initial))[0]
    if H is None:
        return None
    T = np.array([[1.0, 0.0, -96.0], [0.0, 1.0, -96.0], [0.0, 0.0, 1.0]])
    crop = cv2.warpPerspective(gray, H @ T, (192, 192), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    if visible is not None:
        mask = cv2.warpPerspective(
            visible.astype("uint8"), H @ T, (192, 192), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
        )
    else:
        mask = np.ones_like(crop)
    crop = cv2.GaussianBlur(crop, (5, 5), 1.25)
    a = POINTS[:6]
    delta = np.roll(a, -1, axis=0) - a
    n = delta[:, ::-1] * [1, -1] / np.linalg.norm(delta, axis=1)[:, None]
    pos = a[:, None] + delta[:, None] * np.linspace(0.14, 0.86, 29)[None, :, None]
    steps = np.arange(-16, 17)
    q = (96 + pos[:, :, None] + n[:, None, None] * steps[None, None, :, None]).reshape(-1, 33, 2).astype("f")
    lines = cv2.remap(crop, q, None, cv2.INTER_LINEAR).astype(float)
    allowed = cv2.remap(mask, q, None, cv2.INTER_NEAREST) > 0
    lines = np.minimum(lines, 25.0)
    g = (lines[:, 4:] - lines[:, :-4]).reshape(6, 29, -1)
    valid = (allowed[:, 4:] & allowed[:, :-4]).reshape(g.shape)
    # Cap gradients to avoid selecting the bright shoulder instead of the plate edge.
    score = np.where(valid, np.minimum(g, 9.0), 0.0) * np.exp(-0.5 * (steps[2:-2] / 9) ** 2)
    profiles = np.median(score, axis=1)
    src, dst, edges = [], [], []
    for i, p in enumerate(profiles):
        k = int(np.argmax(p))
        if p[k] < 1.7 or k in (0, len(p) - 1):
            continue
        j = np.arange(29)
        s = score[i] * np.exp(-0.5 * ((np.arange(len(p)) - k) / 2.5) ** 2)
        b = np.clip(s.argmax(1), 1, len(p) - 2)
        l, m, r = (s[j, b + t] for t in (-1, 0, 1))
        off = b - 14 + np.clip(0.5 * (r - l) / np.maximum(0.001, 2 * m - l - r), -0.5, 0.5)
        good = (m > 1.4) & (abs(b - k) <= 4)
        if good.sum() < 15:
            continue
        xy = pos[i, good] + off[good, None] * n[i]
        vx, vy, x, y = cv2.fitLine(np.float32(xy), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        normal = np.array([vy, -vx])
        if abs(normal @ n[i]) < 0.984:
            continue
        u = pos[i, [3, -4]]
        dst.extend(u + np.outer(([x, y] - u) @ normal, normal))
        src.extend(u)
        edges.append(i)
    if len(edges) < 3:
        return None
    src, dst = np.asarray(src), np.asarray(dst)
    # Tangential coordinates are unconstrained. Fit the normal residuals only.
    normals = np.repeat(n[edges], 2, axis=0)
    x, y = src.T / 70.0
    u, v = normals.T
    A = np.column_stack([u, v, u * x, u * y, v * x, v * y, -(u * x + v * y) * x, -(u * x + v * y) * y])
    b = ((dst - src) * normals).sum(1)
    reg = np.diag([0.22, 0.22, 0.48, 0.48, 0.48, 0.48, 1.25, 1.25])
    w = np.ones(len(b))
    for _ in range(3):
        z = np.linalg.solve(A.T @ (w[:, None] * A) + reg, A.T @ (w * b))
        w = np.minimum(1.0, 3.0 / np.maximum(0.01, abs(A @ z - b)))
    if np.linalg.norm(z[:2]) > 13:
        return None
    correction = np.array(
        [[1 + z[2] / 70, z[3] / 70, z[0]], [z[4] / 70, 1 + z[5] / 70, z[1]], [z[6] / 4900, z[7] / 4900, 1.0]]
    )
    local = warp(POINTS, correction)
    shift = _rib_offsets((np.minimum(crop, 63) * 4).astype("uint8"), local[6:] + 96, 73.0)
    if shift is not None and np.linalg.norm(shift) < 5:
        local += 0.4 * shift
    return warp(local, H), len(edges)


# Shoulder centers in millimetres, on the inclined housing behind the face.
ANG = np.deg2rad(np.arange(6) * 60 - 1.5)
RADIAL = np.column_stack([np.sin(ANG), -np.cos(ANG)])
INSERTS = np.column_stack([RADIAL * [81.72, -81.72], np.full(6, -21.7)])
XYZ = np.column_stack((POINTS * [1, -1], np.zeros(len(POINTS))))


def strips(gray):
    candidates = []
    h, w = gray.shape
    for threshold in (70, 105, 142, 180, 210, 48):
        for c in cv2.findContours(
            cv2.threshold(gray, threshold, 255, 0)[1], cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )[0]:
            if len(c) < 4:
                continue
            (x, y), (a, b), angle = cv2.minAreaRect(c)
            if a < b:
                a, b, angle = b, a, angle + 90
            if not 0.026 * h < a < 0.31 * h or not 1.2 < b < 0.54 * a or cv2.contourArea(c) < 0.63 * a * b:
                continue
            angle = np.deg2rad(angle)
            if any((x - u) ** 2 + (y - v) ** 2 < (0.15 * a) ** 2 for u, v, *_ in candidates):
                continue
            candidates.append((x, y, a, b, np.cos(angle), np.sin(angle)))
    return np.asarray(candidates[:100])


def correspond(candidates):
    if len(candidates) < 4:
        return None
    xy = candidates[:, :2]
    lengths = candidates[:, 2]
    tangent = candidates[:, 4:]
    # Opposite strips form a diameter. A third strip determines the affine basis.
    i, j = np.triu_indices(len(xy), 1)
    delta = xy[j] - xy[i]
    diam = np.linalg.norm(delta, axis=1)
    ok = (diam > 2.15 * np.maximum(lengths[i], lengths[j])) & (
        diam < 5.7 * np.minimum(lengths[i], lengths[j])
    )
    ok &= (abs((delta * tangent[i]).sum(1)) < 0.49 * diam) & (abs((delta * tangent[j]).sum(1)) < 0.49 * diam)
    i, j = i[ok], j[ok]
    if not len(i):
        return None
    d = (xy[i] - xy[j]) / 2
    center = (xy[i] + xy[j]) / 2
    radius = np.linalg.norm(d, axis=1)
    ideal = center[:, None] + radius[:, None, None] * RADIAL
    distance = np.linalg.norm(ideal[:, :, None] - xy, axis=3) / radius[:, None, None]
    cost = distance + 0.28 * abs(RADIAL @ tangent.T) + 0.35 * abs(lengths / radius[:, None, None] - 0.57)
    choices = cost.argmin(2)
    best = cost.min(2)
    score = np.maximum(0.54 - best, 0).sum(1)
    k = score.argmax()
    ids = choices[k]
    valid = best[k] < 0.46
    if valid.sum() < 4 or len(set(ids[valid])) != valid.sum():
        return None
    # Re-assign after fitting foreshortening and roll.
    mapping = cv2.estimateAffine2D(RADIAL[valid], xy[ids[valid]], ransacReprojThreshold=0.09 * radius[k])[0]
    if mapping is None or np.linalg.det(mapping[:, :2]) <= 0:
        return None
    pred = RADIAL @ mapping[:, :2].T + mapping[:, 2]
    errors = np.linalg.norm(pred[:, None] - xy, axis=2) / radius[k]
    ids = errors.argmin(1)
    valid = (errors.min(1) < 0.16) & (abs((RADIAL * tangent[ids]).sum(1)) < 0.48)
    if valid.sum() < 4 or len(set(ids[valid])) != valid.sum():
        return None
    return np.flatnonzero(valid), candidates[ids[valid]]


class ShoulderLocator:
    def locate(self, gray, camera=None):
        if camera is None:
            h, w = gray.shape
            camera = np.array([[1.14 * w, 0, w / 2], [0, 1.14 * w, h / 2], [0, 0, 1.0]])
        match = correspond(strips(gray))
        if match is None:
            return None
        ids, obs = match
        obj = INSERTS[ids]
        try:
            ok, rv, tv = cv2.solvePnP(obj.copy(), obs[:, :2].copy(), camera, None, flags=cv2.SOLVEPNP_SQPNP)
        except cv2.error:
            return None
        if not ok or tv[2, 0] < 150 or cv2.Rodrigues(rv)[0][2, 2] > -0.5:
            return None
        rv, tv = cv2.solvePnPRefineLM(obj.copy(), obs[:, :2].copy(), camera, None, rv, tv)
        reproj = cv2.projectPoints(obj, rv, tv, camera, None)[0][:, 0]
        residual = np.linalg.norm(reproj - obs[:, :2], axis=1)
        if len(ids) > 4 and residual.max() > 0.06 * obs[:, 2].mean():
            keep = np.arange(len(ids)) != residual.argmax()
            rv, tv = cv2.solvePnPRefineLM(obj[keep], obs[keep, :2].copy(), camera, None, rv, tv)
            reproj = cv2.projectPoints(obj[keep], rv, tv, camera, None)[0][:, 0]
            residual = np.linalg.norm(reproj - obs[keep, :2], axis=1)
            ids = ids[keep]
        if residual.max() > 0.12 * obs[:, 2].mean() or not np.isfinite(tv).all() or tv[2, 0] < 150:
            return None
        xy = cv2.projectPoints(XYZ, rv, tv, camera, None)[0][:, 0]
        return xy[:7], float(len(ids) / 6)


def verified_face(gray, xy, visible=None):
    fit = rectify(gray, xy[:6], visible)
    if fit is None:
        return xy, 0
    refined, sides = fit
    span = np.linalg.norm(xy[0] - xy[3])
    if (
        sides < 4
        or np.linalg.norm(refined[6] - xy[6]) > 0.026 * span
        or np.max(np.linalg.norm(refined[:6] - xy[:6], axis=1)) > 0.065 * span
    ):
        return xy, 0
    return 0.8 * xy + 0.2 * refined[:7], sides


class DirectionalChamfer:
    """Local oriented distance fields at two search radii, queried along model normals."""

    def __init__(self, evidence, points, radius):
        h, w = evidence.visible.shape
        lo = np.maximum(0, np.floor(points.min(0) - radius - 5).astype(int))
        hi = np.minimum((w, h), np.ceil(points.max(0) + radius + 5).astype(int))
        x, y = lo
        endx, endy = hi
        self.origin = lo
        self.fields = []
        if min(hi - lo) < 8:
            return
        dx, dy = [v[y:endy, x:endx] for v in (evidence.x, evidence.y)]
        mag = np.hypot(dx, dy)
        valid = (mag >= 4) & evidence.visible[y:endy, x:endx]
        for angle in np.arange(6) * np.pi / 6:
            response = np.abs(dx * np.cos(angle) + dy * np.sin(angle))
            edge = valid & (response > 0.91 * mag)
            self.fields.append(cv2.distanceTransform((~edge).astype("uint8"), cv2.DIST_L2, 3))

    def search(self, points, normals, tolerance, allowed):
        offsets = np.linspace(-tolerance, tolerance, 2 * int(tolerance) + 1)
        q = points[:, None] + normals[:, None] * offsets[None, :, None]
        field = np.full(q.shape[:2], 50.0, dtype="f")
        bins = np.rint(np.arctan2(normals[:, 1], normals[:, 0]) * 6 / np.pi).astype(int) % 6
        for k, dist in enumerate(self.fields):
            ids = bins == k
            if ids.any():
                field[ids] = cv2.remap(
                    dist, np.float32(q[ids] - self.origin), None, cv2.INTER_LINEAR, borderValue=50
                )
        ok = cv2.remap(allowed.astype("uint8"), q.astype("f"), None, cv2.INTER_NEAREST)
        cost = field + 0.13 * np.abs(offsets) + 50 * (ok == 0)
        i = np.arange(len(points))
        j = cost.argmin(1)
        return np.exp(-0.60 * cost[i, j]), q[i, j]
