import cv2 as cv
import numpy as np
import pytest

from vision.v4.cad_model import load_station_geometry
from vision.v5.calibrate import calibrate, observations


def views(distortion, center):
    geom = load_station_geometry()
    xyz = np.vstack((geom.keypoints7_mm, geom.inlay_centers_mm))
    K = np.array([[930., 0., center[0]], [0., 930., center[1]], [0., 0., 1.]])
    rng = np.random.default_rng(42)
    for i in range(20):
        rv = rng.uniform([-0.5, -0.6, -0.1], [0.5, 0.6, 0.1])
        rotation = cv.Rodrigues(rv)[0] @ np.diag([1., -1., -1.])
        z = rng.uniform(700, 1300)
        shift = rng.uniform([-410, -155], [410, 155]) * z / 930
        t = np.r_[shift, z]
        uv = cv.projectPoints(xyz, rotation, t, K, distortion)[0][:, 0]
        uv += rng.normal(0, 0.05, uv.shape)
        yield dict(frame=i, confirmed=True, points=uv[:7],
                   inlays={str(k+1): [*p, 1.] for k, p in enumerate(uv[7:])})


def test_focal_and_poses():
    samples = observations(views(None, (639.5, 295.5)))
    result = calibrate(samples, (1280, 592))
    assert len(result["views"]) == 20
    assert abs(result["K"][0][0] - 930) < 5
    assert result["median_px"] < 0.15
    assert result["distortion"] == [0.] * 5


def test_extended_intrinsics():
    distortion = np.array([-0.18, 0.055, 0., 0., 0.])
    samples = observations(views(distortion, (650., 285.)))
    result = calibrate(samples, (1280, 592), extended=True)
    np.testing.assert_allclose(np.array(result["K"])[:2, 2], [650., 285.], atol=5)
    np.testing.assert_allclose(result["distortion"], distortion, atol=0.04)
    assert abs(result["K"][0][0] - 930) < 5


def test_reject_duplicate_views():
    samples = observations(views(None, (639.5, 295.5)))
    with pytest.raises(ValueError, match="variation"):
        calibrate(samples[:1]*10, (1280, 592))


def test_contour_focal_jacobian():
    from vision.v5.calibrate import contour_system, intrinsics

    geom = load_station_geometry()
    row = next(views(None, (639.5, 295.5)))
    K, _ = intrinsics([930., 639.5, 295.5, 0., 0.])
    rv = np.array([3., 0.06, -0.2])
    tv = np.array([40., 60., 900.])
    row["contours"] = {
        str(k): cv.projectPoints(lamp.polygon_mm, rv, tv, K, None)[0][:, 0]
        for k, lamp in geom.inlays.items()
    }
    view = observations([row])[0]
    assert len(view.polygons) == 6
    _, _, analytic = contour_system(view, rv, tv, K)
    delta = np.diag([0.001, 0.001, 0.])
    numerical = (contour_system(view, rv, tv, K+delta)[0] - contour_system(view, rv, tv, K-delta)[0]) / 0.002
    np.testing.assert_allclose(analytic, numerical, atol=1e-7)
