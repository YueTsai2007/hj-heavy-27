import unittest
import numpy as np
import cv2
from station_ekf import PoseEKF
from station_precision import ShoulderLocator, verified_face, DirectionalChamfer, POINTS
from station_wireframe import _Pose, _Evidence


class PrecisionTests(unittest.TestCase):
    def test_blank(self):
        frame = np.zeros((360, 480), np.uint8)
        self.assertIsNone(ShoulderLocator().locate(frame))
        xy = POINTS[:7] + [240, 180]
        pts, n = verified_face(frame, xy)
        self.assertEqual(n, 0)
        np.testing.assert_allclose(pts, xy)

    def test_ekf(self):
        camera = np.array([[900.0, 0, 480], [0, 900, 222], [0, 0, 1.0]])
        initial = _Pose(np.array([np.pi, 0.0, 0.0]), np.array([0.0, 0.0, 1000.0]))
        k = PoseEKF(initial)
        for i in range(20):
            k.predict(1 / 30, None)
            self.assertTrue(
                k.correct(_Pose(initial.rotation, np.array([float(i), 0.0, 1000.0])), camera, 2.0)
            )
            self.assertGreater(np.linalg.eigvalsh(k.P)[0], 0)
        self.assertFalse(k.correct(_Pose(initial.rotation, np.array([500.0, 0.0, 900.0])), camera, 2.0))
        self.assertLess(abs(k.pose.translation[0] - 19), 2)

    def test_direction_and_mask(self):
        img = np.zeros((100, 100, 3), np.uint8)
        img[:, 50:] = 255
        evidence = _Evidence(img, [])
        p = np.array([[47.0, 40.0], [47.0, 50.0]])
        field = DirectionalChamfer(evidence, p, 5.0)
        strength, _ = field.search(p, np.eye(2), 5.0, evidence.visible)
        self.assertGreater(strength[0], strength[1])
        hidden, _ = field.search(p, np.eye(2), 5.0, np.zeros((100, 100), bool))
        self.assertLess(hidden.max(), 0.01)
