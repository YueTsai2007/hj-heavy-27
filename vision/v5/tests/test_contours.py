import cv2 as cv
import numpy as np

from vision.v4.cad_model import S_LM_TO_RENDER
from vision.v4.synth.renderer import StationRenderer
from vision.v5.contours import Chamfer, DepthBuffer, station_curves
from vision.v5.window import PoseWindow


def render():
    renderer = StationRenderer()
    camera = np.eye(4)
    camera[:3, :3] = S_LM_TO_RENDER.T
    camera[2, 3] = -0.72
    try:
        return renderer.render(dict(world_to_camera=camera.tolist(), focal=540., installed=[2, 4],
                                    powers=[1.] * 6, exposure=0.2))
    finally:
        renderer.close()


def test_visible_geometry_and_splat_derivative():
    frame = render()
    pose = np.r_[frame["rvec"], frame["tvec_mm"]]
    gray = cv.cvtColor(frame["bgr"], cv.COLOR_BGR2GRAY)
    curves = station_curves()
    assert set(curves[2]) == {"hex", "inlay", "rib", "hole", "mount"}
    buffer = DepthBuffer(gray.shape[::-1], frame["K"], [2, 4])
    try:
        depth = buffer.render(pose)
    finally:
        buffer.close()
    valid = (frame["depth_m"] > 0) & (depth > 0)
    assert valid.mean() > 0.1
    assert np.median(np.abs(depth[valid] - 1000 * frame["depth_m"][valid])) < 0.1
    field = Chamfer(gray, pose, frame["K"], curves, depth)
    assert 100 < len(field.xyz) < len(curves[0])
    hidden = Chamfer(gray, pose, frame["K"], curves, np.full_like(depth, 100))
    assert not len(hidden.xyz)
    _, J = field.linearize(pose)
    for step, column in zip(np.eye(6)*1e-7, J.T):
        numerical = (field.linearize(pose+step)[0] - field.linearize(pose-step)[0]) / 2e-7
        np.testing.assert_allclose(column, numerical, atol=1e-4)


def test_window_motion_and_blank_fallback():
    frame = render()
    pose = np.r_[frame["rvec"], frame["tvec_mm"]]
    gray = cv.cvtColor(frame["bgr"], cv.COLOR_BGR2GRAY)
    window = PoseWindow(gray.shape[::-1], frame["K"], [2, 4])
    try:
        for i in range(6):
            shifted = cv.warpAffine(gray, np.float32([[1, 0, i], [0, 1, 0]]), gray.shape[::-1])
            seed = pose.copy()
            seed[3] += i * pose[5] / frame["K"][0, 0]
            result = window.step(shifted, seed)
            assert np.linalg.norm(result[3:] - seed[3:]) < 4
        assert len(window.frames) == 5
        assert window.frames[-1].flow is not None
        np.testing.assert_array_equal(window.step(np.zeros_like(gray), pose), pose)
        assert not window.frames
    finally:
        window.close()


def test_mounting_edges_unique_and_safe_close_and_hud_mask():
    from vision.v5.contours import mesh, mounting_edges

    edges = list(mounting_edges(mesh(0)))
    keys = [tuple(sorted((tuple(e[0].round(2)), tuple(e[1].round(2))))) for e in edges]
    assert len(edges) == len(set(keys))

    frame = render()
    pose = np.r_[frame["rvec"], frame["tvec_mm"]]
    gray = cv.cvtColor(frame["bgr"], cv.COLOR_BGR2GRAY)
    curves = station_curves()
    with DepthBuffer(gray.shape[::-1], frame["K"], [2, 4]) as buffer:
        depth = buffer.render(pose)
    # Idempotent close after context exit.
    buffer.close()

    empty = Chamfer(gray, pose, frame["K"], curves, np.full_like(depth, 100))
    dist, jac = empty.linearize(pose)
    assert dist.shape == (0,) and jac.shape == (0, 6)

    all_hud = np.ones_like(gray, dtype=bool)
    masked = Chamfer(gray, pose, frame["K"], curves, depth, hud_mask=all_hud)
    assert np.allclose(masked.linearize(pose)[0], 9.0)


def test_dark_panel_direction_and_feature_isolation():
    gray = np.full((80, 100), 12, np.uint8)
    gray[:, 50:] = 18
    names = np.array(["hex", "rib", "inlay", "hole", "mount", "rib"])
    # Stay within one 4x4 footprint for the finite difference.
    xyz = np.tile([50.2, 40.3, 1000.], (len(names), 1))
    tangent = np.tile([0., 1., 0.], (len(names), 1))
    tangent[-1] = [1., 0., 0.]
    pose = np.zeros(6)
    camera = np.diag([1000., 1000., 1.])
    curves = xyz, tangent, names
    depth = np.zeros_like(gray)
    field = Chamfer(gray, pose, camera, curves, depth)
    dist, jac = field.linearize(pose)
    assert np.all(dist[:2] < 2)
    assert np.allclose(dist[2:], 9)
    assert np.all((field.confidence[:2] > 0) & (field.confidence[:2] < 1))
    assert np.all(field.confidence[2:] == 1)
    shift = np.array([0., 0., 0., 1e-4, 0., 0.])
    diff = field.linearize(shift)[0] - field.linearize(-shift)[0]
    assert np.allclose(jac[:, 3], diff / 2e-4, atol=1e-4)
    hud = np.zeros_like(gray)
    hud[:, 49:51] = 255
    masked = Chamfer(gray, pose, camera, curves, depth, hud_mask=hud)
    assert np.allclose(masked.linearize(pose)[0], 9)

    # A nearby high-contrast transition takes priority over the faint one.
    gray[:, 56:] = 140
    strong = Chamfer(gray, pose, camera, curves, depth)
    assert np.all(strong.confidence == 1)
    assert np.all(strong.linearize(pose)[0][:2] > 4)
