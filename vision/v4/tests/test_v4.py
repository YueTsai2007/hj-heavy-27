"""Comprehensive pytest suite for vision.v4."""

from __future__ import annotations

import numpy as np
import cv2 as cv
import pytest

from vision.v4.cad_model import (
    gl_view_to_cv_pose,
    load_station_geometry,
    project_points,
    verify_projection_alignment,
)
from vision.v4.docking import DockV4, _planar_se3, pose_error_3dof, project_3d, teach_goal
from vision.v4.pose3d import PoseEstimatorV4
from vision.v4.refiner import GeometricRefiner, InlayObs, _inverse_left_jacobian, _left_update_rvec
from vision.v4.roi_net import hud_cyan_mask
from vision.v4.synth.renderer import StationRenderer


def _dock_fixture():
    mount = np.array([[0, 0, 1, 105], [-1, 0, 0, -18], [0, -1, 0, 490], [0, 0, 0, 1.0]])
    goal = np.array([[0, 0, -1, 710], [-1, 0, 0, 15], [0, 1, 0, 575], [0, 0, 0, 1.0]])
    cam = dict(
        K=[[910.0, 0.0, 640.0], [0.0, 910.0, 296.0], [0.0, 0.0, 1.0]],
        distortion=[0.01, -0.02, 0.0, 0.0, 0.0],
        size=[1280, 592],
        T_base_camera=mount.tolist(),
    )
    return cam, goal


def test_hud_mask_rejects_pale_and_red_dominant_pixels():
    image = np.full((16, 24, 3), (163, 168, 126), dtype=np.uint8)
    image[:, 2] = [253, 215, 34]
    image[:, 12:] = [95, 150, 135]
    image[5:8, 7:10] = [253, 215, 34]
    mask = hud_cyan_mask(image)
    assert mask[:, 2].all()
    assert not mask[:, 5:].any()


@pytest.mark.parametrize("rot", [[0., 0., 0.], [2.97, 0.1, -0.4], [0.2, -1.1, 0.5]])
def test_left_projection_jacobian(rot):
    camera, _ = _dock_fixture()
    K = np.array(camera["K"])
    D = np.array(camera["distortion"])
    points = load_station_geometry().inlay_centers_mm
    rv = np.array(rot)
    tv = np.array([10., 5., 700.])
    _, jac = cv.projectPoints(points, rv, tv, K, D)
    analytic = jac[:, :3] @ _inverse_left_jacobian(rv)
    eps = 1e-4
    for i, delta in enumerate(eps * np.eye(3)):
        plus = project_points(points, _left_update_rvec(rv, delta), tv, K, D)
        minus = project_points(points, _left_update_rvec(rv, -delta), tv, K, D)
        np.testing.assert_allclose(analytic[:, i], ((plus - minus) / (2 * eps)).ravel(), atol=1e-5)


def test_slot_gate_handles_oblique_view_and_housing_variation():
    refiner = GeometricRefiner(mode="geometric")
    K = np.array(_dock_fixture()[0]["K"])
    rv, tv = np.array([2.8, 0.4, 0.7]), np.array([60., 5., 600.])
    xyz = refiner.geom.inlay_centers_mm.copy()
    xyz[:, :2] *= 1.15
    xyz[0] = xyz[2]
    xyz[1, :2] *= 0.4
    uv = project_points(xyz, rv, tv, K)
    obs = {i: InlayObs(i, p, 0.9, "roi_net") for i, p in enumerate(uv, 1)}
    assert set(refiner._gate_inlays(obs, [(rv, tv)], K)) == {3, 4, 5, 6}


def test_cad_geometry_and_projection_alignment():
    geom = load_station_geometry()
    assert geom.hex_corners_mm.shape == (6, 3)
    assert geom.keypoints7_mm.shape == (7, 3)
    assert len(geom.inlays) == 6
    stats = verify_projection_alignment(num_views=8)
    assert stats["inlays_checked"] >= 35
    assert stats["centroid_err_median_px"] < 0.6
    assert stats["iou_median"] > 0.90


def test_exposure_adaptive_hex_edges():
    geom = load_station_geometry()
    renderer = StationRenderer(geom=geom)
    refiner = GeometricRefiner(geom=geom, mode="geometric", mask_hud=False)
    try:
        for exp in (-2.0, 0.0, 1.2):
            a, b, c = np.deg2rad([8.0, -5.0, 2.0])
            z = np.array([np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), np.sin(b)])
            x = np.array([np.cos(a), np.sin(a), 0.0])
            y = np.cross(z, x)
            M = np.eye(4)
            M[:3, :3] = [x * np.cos(c) + y * np.sin(c), y * np.cos(c) - x * np.sin(c), z]
            M[:3, 3] = [0.0, 0.0, -0.147 * 820.0 / 160.0]
            out = renderer.render(
                dict(world_to_camera=M.tolist(), focal=820.0, installed=[1, 2, 3, 4, 5, 6], powers=[1.0] * 6, exposure=exp)
            )
            gray = cv.cvtColor(out["bgr"], cv.COLOR_BGR2GRAY)
            # Perturb seed slightly so edge extractor has to find true edge.
            seed = out["keypoints_uv"] + np.array([3.0, -2.5])
            edges = refiner.extract_hex_edges(gray, seed)
            assert len(edges) >= 4, f"Expected >=4 edges at exposure={exp}, got {len(edges)}"
    finally:
        renderer.close()


def test_3d_inlay_ippe_disambiguation():
    """Verify non-coplanar 3D inlays break planar IPPE flip ambiguity on near-fronto-parallel views."""
    geom = load_station_geometry()
    refiner = GeometricRefiner(geom=geom, mode="geometric")
    K = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 320.0], [0.0, 0.0, 1.0]])
    D = np.zeros(5)
    rng = np.random.default_rng(77)

    correct = 0
    total = 0
    for yaw in (-11.0, -7.0, -3.5, 3.5, 7.0, 11.0):
        for pitch in (-6.0, 0.0, 6.0):
            R_true, _ = cv.Rodrigues(np.deg2rad([pitch, yaw, 0.0]))
            # Orient landmark +Z back toward camera (-Z_cv).
            R_lm_to_cv = R_true @ np.diag([1.0, -1.0, -1.0])
            rv_true, _ = cv.Rodrigues(R_lm_to_cv)
            tv_true = np.array([15.0, -10.0, 820.0])

            kp7 = project_points(geom.keypoints7_mm, rv_true, tv_true, K, D) + rng.normal(0, 0.5, (7, 2))
            inlay_uv = project_points(geom.inlay_centers_mm, rv_true, tv_true, K, D) + rng.normal(0, 0.5, (6, 2))
            inlays = {k + 1: InlayObs(k + 1, inlay_uv[k], 0.9, "roi_net") for k in range(6)}

            hyps = refiner._ippe_hypotheses(kp7, K, D)
            assert len(hyps) >= 1
            sols_h = [
                refiner._joint_lm(rv0, tv0, [], inlays, kp7, K, D, n_iters=10, has_roi_net=True)
                for rv0, tv0 in hyps
            ]
            sols_h.sort(key=lambda s: s[2])
            R_est_h, _ = cv.Rodrigues(sols_h[0][0])
            ang_h = float(np.rad2deg(np.linalg.norm(cv.Rodrigues(R_est_h @ R_lm_to_cv.T)[0])))

            sols_g = [
                refiner._joint_lm(rv0, tv0, [], inlays, kp7, K, D, n_iters=10, has_roi_net=False)
                for rv0, tv0 in hyps
            ]
            sols_g.sort(key=lambda s: s[2])
            R_est_g, _ = cv.Rodrigues(sols_g[0][0])
            ang_g = float(np.rad2deg(np.linalg.norm(cv.Rodrigues(R_est_g @ R_lm_to_cv.T)[0])))
            if ang_h < 2.5 and ang_g < 6.0:
                correct += 1
            total += 1
    assert correct == total, f"3D inlay disambiguation succeeded {correct}/{total}"


def test_pose_estimator_v4_and_odometry():
    geom = load_station_geometry()
    cam, goal = _dock_fixture()
    est = PoseEstimatorV4(cam, (1280, 592))
    T_cam_base = np.linalg.inv(np.asarray(cam["T_base_camera"]))
    T_cam_station = T_cam_base @ goal
    rv_true, _ = cv.Rodrigues(T_cam_station[:3, :3])
    tv_true = T_cam_station[:3, 3]

    for k in range(8):
        out = est.step(rv_true, tv_true, confirmed=True, dt=1 / 30, geom_rmse_px=0.5, edge_count=6, inlay_count=6)
        assert out is not None
    assert np.linalg.norm(np.array(out[:3]) - tv_true) < 1.0
    assert np.linalg.norm(cv.Rodrigues(cv.Rodrigues(np.array(out[3:6]))[0] @ T_cam_station[:3, :3].T)[0]) < np.deg2rad(0.1)

    # Check odometry prediction moves station backward when robot moves forward +100 mm/s for 0.1 s.
    x_before = float(est.base_pose[0, 3])
    est.predict(0.1, odom_twist=(100.0, 0.0, 0.0))
    T_pred_base = est.T_base_camera @ np.vstack(
        [np.column_stack([cv.Rodrigues(est.state.rvec)[0], est.state.tvec_mm]), [0, 0, 0, 1]]
    )
    assert abs((T_pred_base[0, 3] - x_before) + 10.0) < 0.2

    # Check reset on unconfirmed frame.
    assert est.step(None, None, confirmed=False, dt=1 / 30) is None
    assert est.state is None


def test_dock_v4_safety_and_wheel_slip_recovery():
    geom = load_station_geometry()
    cam, goal = _dock_fixture()
    assert np.allclose(teach_goal([goal] * 30), goal, atol=1e-6)
    # Outlier rejection in teach_goal.
    noisy = [goal.copy() for _ in range(28)] + [_planar_se3(50.0, 0.0, 0.0) @ goal for _ in range(2)]
    assert np.allclose(teach_goal(noisy), goal, atol=1e-5)

    ctrl = DockV4(cam, goal, geom=geom)

    def make_obs(e):
        T = _planar_se3(*e) @ goal
        pts = project_3d(geom.keypoints7_mm, ctrl.T_cam_base @ T, ctrl.K, ctrl.D)
        inl_uv = project_3d(geom.inlay_centers_mm, ctrl.T_cam_base @ T, ctrl.K, ctrl.D)
        inlays = {k + 1: [float(inl_uv[k, 0]), float(inl_uv[k, 1]), 0.9] for k in range(6)}
        return dict(observed=True, confirmed=True, pose=[0] * 7, T_base_station=T, points=pts, inlays=inlays)

    r = make_obs([120.0, -40.0, 0.10])
    for i in range(3):
        out = ctrl.step(r, i / 30.0, i / 30.0)
    assert np.allclose(out["error"], [120.0, -40.0, 0.10], atol=1e-2)
    assert np.all(np.sign(out["velocity"]) == [1, -1, 1])

    # Safety gates.
    for j, (bad, reason) in enumerate(
        [
            (dict(r, confirmed=False), "LOST"),
            (dict(r, pose=None), "NO_POSE"),
            (dict(r, points=np.zeros((7, 2))), "INVALID"),
            (dict(r, points=np.full((7, 2), np.nan)), "INVALID"),
        ]
    ):
        t = 0.2 + j / 30.0
        o = ctrl.step(bad, t, t)
        assert o["state"] == reason and o["velocity"] == [0.0, 0.0, 0.0] and not o["ready"]

    assert ctrl.step(r, 1.0, 1.3)["state"] == "STALE"
    assert ctrl.step(r, 2.0, 2.0)["state"] == "VERIFY"
    assert ctrl.step(r, 2.0, 2.0)["state"] == "TIME"

    # Wheel-slip recovery test: robot unexpectedly slips 30 mm laterally between frames.
    ctrl2 = DockV4(cam, goal, geom=geom)
    for i in range(4):
        out = ctrl2.step(make_obs([80.0, 0.0, 0.0]), i / 30.0, i / 30.0)
    slipped = make_obs([80.0, 30.0, 0.0])
    out_slip = ctrl2.step(slipped, 4 / 30.0, 4 / 30.0)
    assert out_slip["error"] is not None
    assert abs(out_slip["error"][1] - 30.0) < 1.5, f"Failed to track wheel slip: {out_slip}"

    # Hold and ready release.
    for i in range(25):
        out = ctrl2.step(make_obs([0.0, 0.0, 0.0]), 1.0 + i / 30.0, 1.0 + i / 30.0)
    assert out["ready"] and out["velocity"] == [0.0, 0.0, 0.0]
    assert not ctrl2.step({}, 2.0, 2.0)["ready"]


def test_large_roi_correction_requires_segmentation_support():
    from vision.v4.refiner import _validated_roi_seed

    xy = load_station_geometry().keypoints7_mm[:, :2].copy()
    points = xy * (32 / np.ptp(xy[:, 0])) + 24
    coarse = (points - 24) / 1.5 + 24
    mask = np.zeros((48, 48), np.uint8)
    prediction = dict(keypoints_img=points, hex_prob_48=mask, M_grid_to_img=np.eye(2, 3))
    assert _validated_roi_seed(prediction, coarse, xy) is None
    cv.fillConvexPoly(mask, np.rint(points[:6]).astype(np.int32), 1)
    np.testing.assert_allclose(_validated_roi_seed(prediction, coarse, xy), points, atol=1e-4)


def test_silhouette_jacobian():
    from vision.v4.refiner import _silhouette_system

    geom = load_station_geometry()
    polygons = [geom.inlays[k].polygon_mm for k in (1, 3, 5)]
    K = np.array([[540., 0., 223.5], [0., 540., 223.5], [0., 0., 1.]])
    pose = np.array([3.1, 0.06, -0.2, -10., 5., 710.])
    observed = np.array([[210., 150., 360.], [275., 260., 325.], [160., 250., 340.]])

    def system(p):
        return _silhouette_system(polygons, observed, p[:3], p[3:], K)

    _, analytic = system(pose)
    for index, step in enumerate(np.eye(6) * 1e-5):
        numerical = (system(pose + step)[0] - system(pose - step)[0]) / 2e-5
        np.testing.assert_allclose(analytic[:, index], numerical.ravel(), atol=1e-5)


def test_silhouette_fit_rejects_clutter_and_recovers_oblique_lamps():
    from vision.v4.cad_model import S_LM_TO_RENDER

    geom = load_station_geometry()
    renderer = StationRenderer(geom=geom)
    refiner = GeometricRefiner(geom=geom, mode="geometric")
    camera = np.eye(4)
    camera[:3, :3] = S_LM_TO_RENDER.T
    camera[2, 3] = -0.66
    try:
        frame = renderer.render(dict(world_to_camera=camera.tolist(), focal=540., installed=[],
                                     powers=[1.] * 6, exposure=0.2))
    finally:
        renderer.close()
    image = frame["bgr"].max(axis=2).astype(np.float32)
    inlays = {k + 1: InlayObs(k + 1, uv, 0.9, "roi_net")
              for k, uv in enumerate(frame["inlay_centers_uv"])}
    K = np.array([[540., 0., 223.5], [0., 540., 223.5], [0., 0., 1.]])
    rv = np.array([np.pi, 0., 0.05])
    tv = np.array([0., 0., 661.])
    fit = refiner._fit_inlay_silhouettes(image, np.zeros(2), inlays, rv, tv, K, 120.)
    assert fit is not None
    rvec, tvec, corrected, _ = fit
    # The upper lamp merges with a reflection in this exposure.
    assert 1 not in corrected
    assert len(corrected) >= 4
    points = project_points(geom.keypoints7_mm, rvec, tvec, K)
    np.testing.assert_allclose(points, frame["keypoints_uv"], atol=0.3)
    assert refiner._fit_inlay_silhouettes(np.zeros_like(image), np.zeros(2), inlays, rv, tv, K, 120.) is None


def test_uncalibrated_front_edges_bound_network_drift():
    from vision.v4.refiner import EdgeObs, _front_plane_update

    points = load_station_geometry().keypoints7_mm[:, :2] * [1., -1.] + [180., 125.]
    edges = []
    for i in range(6):
        a, b = points[i], points[(i + 1) % 6]
        dx, dy = b - a
        normal = np.array([dy, -dx]) / np.hypot(dx, dy)
        edges.append(EdgeObs(i, a, b, normal, 1., 36))
    proposal = points + [14., 10.]
    assert _front_plane_update(points, proposal, edges[:3]) is None
    assert _front_plane_update(points, proposal, [edges[0]] * 5) is None
    refined, rms = _front_plane_update(points, proposal, edges)
    assert np.linalg.norm(refined[6] - points[6]) < 3.
    assert rms < 3.
    conflict, _ = _front_plane_update(points, points + [25., 20.], edges)
    assert np.linalg.norm(conflict[6] - points[6]) < 0.5
    # A real translation supported by the raw image lines should be recovered.
    moved, rms = _front_plane_update(points + [1., -2.], points, edges)
    np.testing.assert_allclose(moved, points, atol=1e-8)
    assert rms < 1e-8


def test_roi_roundtrip_off_axis():
    from vision.v4.roi_net import compute_roi_transform, map_points

    for scale in (0.6, 1.5, 3.0):
        points = load_station_geometry().keypoints7_mm[:, :2] * [scale, -scale] + [815.5, 176.25]
        forward, inverse, _ = compute_roi_transform(points)
        np.testing.assert_allclose(map_points(map_points(points, forward), inverse), points, atol=1e-7)
