"""Independent projected geometry and safety checks without recorded labels."""

from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest

from vision.v4.cad_model import load_station_geometry
from vision.v4.detector import CoarseDetector
from vision.v4.support import fastener_fit, fit_contour_pose, trace_inlay, update_translation
from vision.v4.tracker import StationTrackerV4


def test_pair_scale_requires_bilateral_evidence():
    g = load_station_geometry()
    p = g.keypoints7_mm[:, :2] * [1.5, -1.5] + [200, 180]
    image = np.zeros((360, 400), np.uint8)
    seed = p[6] + (p - p[6]) * 0.93
    for i, hole in enumerate(g.fastener_holes_mm[[10, 9, 1, 2], :2]):
        xy = np.rint(hole * [1.5, -1.5] + [200, 180]).astype(int)
        cv.circle(image, tuple(xy), 2, 90, -1)
        if i == 1:
            assert fastener_fit(image, seed, g) is None
    scale, shift = fastener_fit(image, seed, g)
    assert abs(scale * 0.93 - 1) < 0.012
    assert np.linalg.norm(shift) < 2
    assert fastener_fit(image, seed, g, np.full_like(image, 255)) is None


def test_partial_boundary_not_filled():
    im = np.zeros((200, 200, 3), np.uint8)
    cv.rectangle(im, (67, 90), (133, 110), (210, 190, 150), -1)
    seed = np.array([100.0, 100.0])
    tangent = np.array([1.0, 0.0])
    poly = trace_inlay(im, seed, tangent, 200)
    assert abs(cv.contourArea(poly.astype(np.float32)) - 1320) < 1
    assert trace_inlay(im, seed, tangent[::-1], 200) is None
    im[:, 80:] = 0
    assert trace_inlay(im, seed, tangent, 200) is None


def test_distorted_bearing_preserves_depth():
    K = np.array([[820.0, 0, 320], [0, 835.0, 240], [0, 0, 1.0]])
    D = np.array([0.1, -0.05, 0.001, 0.002, 0])
    t = np.array([110.0, 40.0, 700.0])
    uv = cv.projectPoints(t[None], np.zeros(3), np.zeros(3), K, D)[0][0, 0]
    obs = update_translation(t + [5.0, -3.0, 0], uv, K, D, 1.0)
    np.testing.assert_allclose(obs, t, atol=1e-6)
    assert update_translation(t, uv + 300, K, D, 0.3)[2] == t[2]


def test_recover_pose_from_lamp_polygons():
    g = load_station_geometry()
    K = np.array([[900.0, 0, 640], [0, 900.0, 296], [0, 0, 1.0]])
    D = np.array([0.05, -0.03, 0.001, 0.002, 0])
    rv = np.array([3.0, 0.08, 0.24])
    tv = np.array([75.0, 0, 720.0])
    contours = {k: cv.projectPoints(v.polygon_mm, rv, tv, K, D)[0][:, 0] for k, v in g.inlays.items()}
    initial = tv + [3.0, 2.0, 8.0]
    assert fit_contour_pose(g, dict(list(contours.items())[:3]), rv, initial, K, D, 180) is None
    r, t = fit_contour_pose(g, contours, rv, initial, K, D, 180)
    assert np.linalg.norm(t - tv) < 3
    assert np.linalg.norm(r - rv) < 0.05


def test_coast_never_confirms_or_returns_pose(monkeypatch):
    import vision.v4.tracker as tracking

    monkeypatch.setattr(
        tracking,
        "CoarseDetector",
        lambda *a, **kw: SimpleNamespace(detect_frame=lambda *a, **kw: (None, 0.0, None, 2)),
    )
    monkeypatch.setattr(tracking, "GeometricRefiner", lambda **kw: None)
    monkeypatch.setattr(tracking, "_lk_coast_step", lambda a, b, p, *args: p.copy())
    cam = dict(size=[400, 360], K=[[500.0, 0, 200], [0, 500.0, 180], [0, 0, 1.0]])
    tracker = StationTrackerV4((400, 360), fusion="guided", camera=cam)
    tracker.last_pts = tracker.geom.keypoints7_mm[:, :2] * [1.0, -1.0] + [200, 180]
    tracker.prev_gray = np.zeros((360, 400), np.uint8)
    tracker.ever_confirmed = True
    for i in range(7):
        result = tracker.step(np.zeros((360, 400, 3), np.uint8), i / 30)
        assert not result["confirmed"] and not result["observed"]
        assert result["pose"] is None and result["T_base_station"] is None
        assert result["state"] == ("COAST" if i < 6 else "LOST")
    assert tracker.last_pts is None


def test_retry_rejects_wrong_target(monkeypatch):
    detector = CoarseDetector.__new__(CoarseDetector)
    g = load_station_geometry()
    detector.hex_xy_mm = g.keypoints7_mm[:, :2]
    p = detector.hex_xy_mm * [1.0, -1.0] + [200, 180]
    monkeypatch.setattr("vision.v4.detector.verify_station_patch", lambda *args: True)
    monkeypatch.setattr(detector, "_run_yolo", lambda *args: [(0.98, p + [45, 0]), (0.76, p)])
    got, score, _, cost = detector.retry_partial(np.zeros((360, 400, 3), np.uint8), p)
    assert score == 0.76 and cost == 1
    np.testing.assert_allclose(got, p)
    with pytest.raises(ValueError, match="hybrid"):
        StationTrackerV4((400, 360), mode="geometric", fusion="guided")
