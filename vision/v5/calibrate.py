"""Temporary multi-view calibration using Guided JSONL in original image pixels."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares

from vision.v4.cad_model import load_station_geometry
from vision.v4.refiner import _silhouette_system


@dataclass
class View:
    frame: int
    xyz: np.ndarray
    uv: np.ndarray
    polygons: list
    moments: np.ndarray


def observations(rows):
    geom = load_station_geometry()
    views = []
    for row in rows:
        if not row.get("confirmed") or row.get("points") is None:
            continue
        lamps = {int(k): v[:2] for k, v in row["inlays"].items() if v[2] >= 0.5}
        if len(lamps) < 4:
            continue
        xyz = np.vstack([geom.keypoints7_mm, *[geom.inlays[k].center_mm for k in lamps]])
        uv = np.vstack([row["points"], *lamps.values()]).astype(float)
        if np.isfinite(uv).all():
            polygons, moments = [], []
            for slot, points in row.get("contours", {}).items():
                contour = np.float32(points)
                m = cv.moments(contour)
                area = m["m00"]
                if area < 45:
                    continue
                polygons.append(geom.inlays[int(slot)].polygon_mm)
                moments.append([m["m10"]/area, m["m01"]/area, area + 0.5*cv.arcLength(contour, True)])
            views.append(View(row["frame"], xyz, uv, polygons, np.array(moments)))
    return views


def intrinsics(params):
    f, cx, cy, k1, k2 = params
    return np.array([[f, 0., cx], [0., f, cy], [0., 0., 1.]]), np.array([k1, k2, 0., 0., 0.])


def contour_system(view, rvec, tvec, K):
    # Seven Guided points can already encode an assumed focal length. Fit
    # independently traced lamp centroids and areas whenever available.
    system = _silhouette_system(view.polygons, view.moments, rvec, tvec, K)
    if system is None:
        raise ValueError("Degenerate lamp projection")
    residual, jac = system
    # Projected centroid relative to principal point and sqrt(area) scale
    # linearly with the shared focal length.
    measured = np.column_stack((view.moments[:, :2]-K[:2, 2], np.sqrt(view.moments[:, 2])))
    focal_jac = (residual + measured) / K[0, 0]
    weight = np.tile([1., 1., 0.3], len(measured))
    return residual.ravel()*weight, jac*weight[:, None], focal_jac.ravel()*weight


def bundle(views, camera, poses, count, size, contours=False):
    """Shared intrinsics and per-frame Rodrigues pose, analytic OpenCV Jacobian."""
    if contours and count > 1:
        raise ValueError("Contour bundle supports focal length only")

    def system(x, derivative=False):
        params = camera.copy()
        params[:count] = x[:count]
        K, D = intrinsics(params)
        residuals = []
        if derivative:
            rows = sum(v.moments.size if contours else v.uv.size for v in views)
            J = np.zeros((rows, len(x)))
        offset = 0
        for i, view in enumerate(views):
            start = count + 6*i
            rv, tv = x[start:start+3], x[start+3:start+6]
            if contours:
                residual, pose_jac, focal_jac = contour_system(view, rv, tv, K)
            else:
                predicted, jac = cv.projectPoints(view.xyz, rv, tv, K, D)
                residual = (predicted[:, 0] - view.uv).ravel()
                pose_jac = jac[:, :6]
                focal_jac = jac[:, 6] + jac[:, 7]
            if derivative:
                block = J[offset:offset+residual.size]
                block[:, start:start+6] = pose_jac
                block[:, 0] = focal_jac
                if count > 1:
                    block[:, 1:count] = jac[:, 8:7+count]
                offset += residual.size
            else:
                residuals.append(residual)
        return J if derivative else np.concatenate(residuals)

    x = np.r_[camera[:count], poses.ravel()]
    w, h = size
    lower = np.full_like(x, -np.inf)
    upper = np.full_like(x, np.inf)
    lower[:count] = [0.25*w, 0.25*w, 0.25*h, -1., -1.][:count]
    upper[:count] = [3*w, 0.75*w, 0.75*h, 1., 1.][:count]
    lower[count+5::6] = 50.
    fit = least_squares(system, x, jac=lambda p: system(p, True), bounds=(lower, upper),
                        loss="soft_l1", f_scale=1.5, x_scale="jac", max_nfev=100)
    if not fit.success or fit.active_mask.any():
        raise ValueError("Unstable calibration or parameter at bound")
    camera[:count] = fit.x[:count]
    pixel_error = fit.fun.reshape(-1, 3 if contours else 2)[:, :2]
    return fit.x[count:].reshape(-1, 6), np.linalg.norm(pixel_error, axis=1)


def calibrate(views, size, initial_focal=None, extended=False):
    w, h = size
    if w <= 0 or h <= 0:
        raise ValueError("Image size must be positive")
    camera = np.array([initial_focal if initial_focal is not None else 0.9*w,
                       (w-1)/2, (h-1)/2, 0., 0.])
    K, D = intrinsics(camera)
    accepted, seeds = [], []
    use_contours = not extended and sum(len(v.polygons) >= 5 for v in views) >= 5
    for view in views:
        if use_contours and len(view.polygons) < 5:
            continue
        ok, rotation, translation = cv.solvePnP(view.xyz, view.uv, K, D, flags=cv.SOLVEPNP_SQPNP)
        if ok and translation[2, 0] > 50 and cv.Rodrigues(rotation)[0][2, 2] < 0:
            accepted.append(view)
            seeds.append(np.r_[rotation.ravel(), translation.ravel()])
    if len(seeds) < (10 if extended else 5):
        raise ValueError("Too few usable views")
    poses, error = bundle(accepted, camera, np.array(seeds), 1, size, use_contours)
    normals = np.array([cv.Rodrigues(p[:3])[0][:, 2] for p in poses])
    if np.min(normals @ normals.T) > np.cos(np.deg2rad(15)) or np.ptp(poses[:, 5]) < 0.15*np.median(poses[:, 5]):
        raise ValueError("Insufficient viewing angle or distance variation")
    if extended:
        centers = np.array([v.uv[6] for v in accepted])
        if np.any(np.ptp(centers, axis=0) < np.array(size)*0.3):
            raise ValueError("Insufficient image coverage for principal point and distortion")
        poses, error = bundle(accepted, camera, poses, 5, size)
    K, D = intrinsics(camera)
    if np.median(error) > 3 or np.percentile(error, 90) > 8:
        raise ValueError("Excessive reprojection error")
    return dict(size=list(size), K=K.tolist(), distortion=D.tolist(), provisional=True,
                median_px=float(np.median(error)), p90_px=float(np.percentile(error, 90)),
                source="contours" if use_contours else "landmarks",
                views=[dict(frame=view.frame, rvec=p[:3].tolist(), t_mm=p[3:].tolist())
                       for view, p in zip(accepted, poses)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, nargs=2, required=True, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--focal", type=float)
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    views = observations(json.loads(line) for line in args.jsonl.read_text().splitlines() if line.strip())
    # Bound dense bundle adjustment memory for long recordings.
    indices = np.linspace(0, len(views)-1, min(32, len(views)), dtype=int)
    try:
        result = calibrate([views[i] for i in indices], args.size, args.focal, args.extended)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
