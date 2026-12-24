"""Image evidence independent of the network's apparent hexagon size."""

import cv2 as cv
import numpy as np


def fastener_fit(gray, points, geom, hud=None):
    """Find both upper pairs of fasteners, estimate relative scale and center.

    Reject isolated glints and false correspondences by testing pair spacing,
    inclination and agreement of the two sides with a similarity transform.
    """
    w = np.ptp(points[:6, 0])
    if w < 78:
        return None
    H = cv.findHomography(geom.hex_corners_mm[:, :2], points[:6])[0]
    if H is None:
        return None
    holes = geom.fastener_holes_mm[[10, 9, 1, 2], :2]
    pred = cv.perspectiveTransform(holes[None], H)[0]
    # Sample in a fixed-resolution image, preserving foreshortening.
    s = 200.0 / w
    A = np.column_stack((np.eye(2) * s, [130, 114] - s * points[6]))
    uv = cv.transform(pred[None], A)[0]
    patch = cv.warpAffine(gray, A, (260, 128)).astype(np.float32)
    high = cv.GaussianBlur(patch, (5, 5), 1)
    dog = high - cv.GaussianBlur(patch, (19, 19), 4)
    peaks = (dog >= cv.dilate(dog, np.ones((7, 7), np.uint8))) & (dog > 3) & (high < 170)
    if hud is not None:
        peaks &= cv.warpAffine(hud, A, (260, 128)) == 0
    y, x = np.where(peaks)
    loc = np.column_stack((x, y))
    strength = dog[y, x]
    pairs = []
    for a, b in uv.reshape(2, 2, 2):
        da = np.linalg.norm(loc - a, axis=1)
        db = np.linalg.norm(loc - b, axis=1)
        i, j = [v.ravel() for v in np.meshgrid(np.flatnonzero(da < 25), np.flatnonzero(db < 25))]
        delta = loc[j] - loc[i] - (b - a)
        score = np.minimum(strength[i], strength[j]).clip(0, 24) * np.exp(
            -np.sum(delta**2, axis=1) / 36 - (da[i] ** 2 + db[j] ** 2) / 950
        )
        if not score.size or score.max() < 1.5:
            return None
        n = np.argmax(score)
        pairs.extend([loc[i[n]], loc[j[n]]])
    obs = np.array(pairs)
    M, _ = cv.estimateAffinePartial2D(uv, obs.astype(float), method=cv.LMEDS)
    if M is None:
        return None
    residual = np.linalg.norm(cv.transform(uv[None], M)[0] - obs, axis=1)
    scale = np.linalg.norm(M[:, 0])
    shift = M @ [130.0, 114.0, 1.0] - [130.0, 114.0]
    if residual.max() > 3 or not 0.89 < scale < 1.11 or abs(M[0, 1]) > 0.08 or np.linalg.norm(shift) > 16:
        return None
    return scale, shift / s


def guide_panel(gray, hud, geom, measurement, fused, coarse, flow, previous, last_raw):
    """Correct scale from current image. Use LK only as a bounded one-step check."""
    width = float(np.ptp(measurement[:6, 0]))
    if width < 24:
        return fused, 1.0, None
    # Detect an isolated shape jump even when the detector underestimates size.
    # Transport the *last measurement* by local LK, not the previous fused output.
    predicted = None
    if flow is not None and previous is not None and last_raw is not None:
        a = last_raw[3] - last_raw[0]
        b = flow[3] - flow[0]
        denom = max(1.0, a @ a)
        c, s = (a @ b) / denom, (a[0] * b[1] - a[1] * b[0]) / denom
        predicted = flow[6] + (previous - last_raw[6]) @ np.array([[c, s], [-s, c]])
    fit = fastener_fit(gray, fused, geom, hud)
    factor = 1.0
    if fit is not None and abs(fit[0] - 1) > 0.025:
        factor, delta = fit
        fused = fused[6] + 0.6 * delta + factor * (fused - fused[6])
    if fit is not None and factor != 1.0 and predicted is not None:
        # A large isolated scale step needs support in two successive frames.
        # Retain the candidate only for the next pairwise check.
        old_width = np.ptp(predicted[:6, 0])
        if abs(width * factor - old_width) > 0.055 * width and abs(width - old_width) < 0.035 * width:
            return measurement, 1.0, fused.copy()
    current = fused.copy()
    if predicted is not None:
        disagreement = np.linalg.norm(fused[6] - coarse[6]) / width
        agreement = np.linalg.norm(predicted[6] - coarse[6]) / width
        jump = np.linalg.norm(predicted[6] - fused[6]) / width
        if jump > 0.05 and agreement < 0.045 and agreement < 0.65 * disagreement:
            fused = predicted + 0.25 * (coarse[6] - predicted[6])
        elif jump < 0.045:
            # Blend entire shape only for close matches. Avoid long-term scale drift.
            weight = 0.3 if fit is not None else 0.6
            fused = (1 - weight) * fused + weight * predicted
    return fused, float(factor), current


def update_translation(tvec, center, K, D, gain):
    """Fuse one observation in bearing space, preserving orientation and depth."""
    ray = cv.undistortPoints(np.asarray(center, dtype=float).reshape(1, 1, 2), K, D)[0, 0]
    prior = tvec[:2] / tvec[2]
    delta = ray - prior
    # Cap the angular correction at roughly one degree.
    delta *= min(1.0, 0.018 / max(1.0e-9, np.linalg.norm(delta)))
    return np.r_[prior + gain * delta, 1.0] * tvec[2]


def trace_inlay(image, seed, tangent, span, hud=None):
    """Find a complete bright component near a slot. Do not close gaps across HUDs."""
    radius = int(np.ceil(0.31 * span))
    x, y = np.rint(seed).astype(int)
    x0, y0 = max(0, x - radius), max(0, y - radius)
    tile = image[y0 : y + radius + 1, x0 : x + radius + 1]
    if tile.size == 0 or min(tile.shape[:2]) < 8:
        return None
    signal = cv.max(cv.max(tile[:, :, 0], tile[:, :, 1]), tile[:, :, 2])
    u, v = x - x0, y - y0
    if not (0 <= u < signal.shape[1] and 0 <= v < signal.shape[0]):
        return None
    r = max(1, round(0.038 * span))
    mid = signal[max(0, v - r) : v + r + 1, max(0, u - r) : u + r + 1]
    bg, peak = float(np.percentile(signal, 25)), float(np.percentile(mid, 80))
    if peak - bg < 20:
        return None
    best, best_cost = None, np.inf
    for alpha in (0.5, 0.67, 0.82, 0.91, 0.955):
        mask = (signal > bg + alpha * (peak - bg)).astype("uint8")
        if hud is not None:
            mask[hud[y0 : y0 + mask.shape[0], x0 : x0 + mask.shape[1]] > 0] = 0
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv.contourArea(contour)
            if not 0.004 * span**2 < area < 0.085 * span**2:
                continue
            left, top, w, h = cv.boundingRect(contour)
            if min(left, top) == 0 or left + w >= mask.shape[1] or top + h >= mask.shape[0]:
                continue
            box = cv.boxPoints(cv.minAreaRect(contour))
            edges = box[1:3] - box[:2]
            sizes = np.linalg.norm(edges, axis=1)
            length, thin = sizes.max(), sizes.min()
            if (
                not 0.16 * span < length < 0.52 * span
                or thin < 2
                or thin > 0.65 * length
                or area < 0.52 * thin * length
            ):
                continue
            long_axis = edges[np.argmax(sizes)] / length
            alignment = abs(long_axis @ tangent) / max(np.linalg.norm(tangent), 1.0)
            offset = np.linalg.norm(box.mean(0) - [u, v]) / span
            if alignment < 0.82 or offset > 0.11:
                continue
            cost = offset + 0.25 * (1 - alignment) + 0.06 * (alpha - 0.5)
            if cost < best_cost:
                best_cost = cost
                best = cv.approxPolyDP(contour, max(0.65, 0.004 * span), True)[:, 0] + [x0, y0]
    return best


def fit_contour_pose(geom, contours, rv, tv, K, D, span):
    """Refine pose from dispersed, resolved contours in undistorted pixels."""
    from vision.v4.refiner import _silhouette_system

    if len(contours) < 4 or span < 70:
        return None
    polygons, targets = [], []
    for slot, vertices in contours.items():
        uv = np.float32(vertices)
        if np.any(D):
            uv = cv.undistortPoints(uv[:, None, :], K, D, P=K)[:, 0]
        m = cv.moments(uv)
        area = m["m00"]
        if area < 45:
            continue
        # Contours connect outermost pixel centers, losing half a pixel at the rim.
        target = [m["m10"] / area, m["m01"] / area, area + 0.5 * cv.arcLength(uv, True)]
        poly = geom.inlays[slot].polygon_mm
        proj = cv.projectPoints(poly, rv, tv, K, None)[0][:, 0]
        expected = cv.contourArea(proj.astype(np.float32))
        if (
            0.57 * expected < target[2] < 1.55 * expected
            and np.linalg.norm(proj.mean(0) - target[:2]) < 0.075 * span
        ):
            polygons.append(poly)
            targets.append(target)
    if len(targets) < 4:
        return None
    targets = np.array(targets)
    r, t = rv.copy(), tv.copy()
    # Soft rotation prior limits near-frontal normal flips. The area cue
    # disambiguates tilt but receives less weight than the centroid.
    for _ in range(4):
        system = _silhouette_system(polygons, targets, r, t, K)
        if system is None:
            return None
        residual, J = system
        weight = np.minimum(1.0, 2.0 / np.maximum(0.01, np.linalg.norm(residual, axis=1)))
        W = (weight[:, None] * [1.0, 1.0, 0.30]).ravel()
        reg = np.diag([10.0, 10.0, 10.0, 0.03, 0.03, 0.015])
        dx = np.linalg.lstsq(
            np.vstack([J * W[:, None], reg]),
            np.r_[-residual.ravel() * W, reg @ np.r_[rv - r, tv - t]],
            rcond=None,
        )[0]
        r += dx[:3]
        t += dx[3:]
        if np.linalg.norm(r - rv) > 0.16 or np.linalg.norm(t - tv) > 0.06 * tv[2] or t[2] <= 50:
            return None
    final = _silhouette_system(polygons, targets, r, t, K)
    if final is None or np.max(np.linalg.norm(final[0][:, :2], axis=1)) > max(1.4, 0.012 * span):
        return None
    return r, t
