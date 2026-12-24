"""Independent seven-point front plate registration. No camera intrinsics needed."""

import cv2
import numpy as np

from stabilize import XY

POINTS = XY * [1., -1.]


def warp(points, H):
    return cv2.perspectiveTransform(np.float64(points)[None], H)[0]


def rectify(gray, initial, visible=None):
    """Fit six signed edges in a rectified plane, excluding the interior."""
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
    lum=cv2.createCLAHE(1.8,(6,6)).apply(crop)
    crop=cv2.addWeighted(crop,.72,lum,.28,0)
    crop = cv2.GaussianBlur(crop, (5, 5), 1.25)
    a = POINTS[:6]
    delta = np.roll(a, -1, axis=0) - a
    n = delta[:, ::-1] * [1, -1] / np.linalg.norm(delta, axis=1)[:, None]
    pos = a[:, None] + delta[:, None] * np.linspace(0.14, 0.86, 48)[None, :, None]
    steps = np.arange(-16, 17)
    q = (96 + pos[:, :, None] + n[:, None, None] * steps[None, None, :, None]).reshape(-1, 33, 2).astype("f")
    lines = cv2.remap(crop, q, None, cv2.INTER_LINEAR).astype(float)
    allowed = cv2.remap(mask, q, None, cv2.INTER_NEAREST) > 0
    lines = np.minimum(lines, 38.0)
    g = (lines[:, 4:] - lines[:, :-4]).reshape(6, 48, -1)
    valid = (allowed[:, 4:] & allowed[:, :-4]).reshape(g.shape)
    # Cap gradients to avoid selecting the bright shoulder instead of the plate edge.
    score = np.where(valid, np.minimum(g, 9.0), 0.0) * np.exp(-0.5 * (steps[2:-2] / 9) ** 2)
    profiles = np.median(score, axis=1)
    src, dst, edges = [], [], []
    for i, p in enumerate(profiles):
        k = int(np.argmax(p))
        if p[k] < 1.7 or k in (0, len(p) - 1):
            continue
        j = np.arange(48)
        s = score[i] * np.exp(-0.5 * ((np.arange(len(p)) - k) / 2.5) ** 2)
        b = np.clip(s.argmax(1), 1, len(p) - 2)
        l, m, r = (s[j, b + t] for t in (-1, 0, 1))
        off = b - 14 + np.clip(0.5 * (r - l) / np.maximum(0.001, 2 * m - l - r), -0.5, 0.5)
        good = (m > 1.4) & (abs(b - k) <= 4)
        if good.sum() < 25:
            continue
        xy = pos[i, good] + off[good, None] * n[i]
        pts=pos[i,good] @ (delta[i]/np.linalg.norm(delta[i]))
        offsets=off[good]
        hypotheses=np.linspace(-.15,.15,13)[:,None]
        residual=offsets-hypotheses*pts
        inliers=np.abs(residual-np.median(residual,axis=1)[:,None])<2.4
        selected=inliers[inliers.sum(1).argmax()]
        if selected.sum()<20:continue
        xy=xy[selected]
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
    return warp(local, H), len(edges)


