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
