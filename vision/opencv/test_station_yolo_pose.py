"""Check the optional seven-point face solver without running a neural network."""
import unittest

import cv2
import numpy as np

from station_wireframe import _Pose, _project
from station_yolo_pose import PoseLandmarks, solve_station_pose


class PoseSolverTest(unittest.TestCase):
    def setUp(self):
        angle = np.arange(6) * np.pi / 3
        radial = np.stack((np.cos(angle), np.sin(angle)), axis=1)
        face = np.column_stack((72 * radial, np.zeros(6)))
        self.landmarks = PoseLandmarks(np.vstack((face, [0, 0, 0])))
        self.camera = np.array([[800., 0., 360.], [0., 800., 270.], [0., 0., 1.]])
        rotation = cv2.Rodrigues(np.array([0., .28, .03]))[0] @ np.diag([1., -1., -1.])
        self.pose = _Pose(cv2.Rodrigues(rotation)[0].ravel(), np.array([25., 14., 1050.]))
        self.pixels = _project(self.landmarks.xyz, self.pose, self.camera)[0]

    def test_planar_pose_handles_around_pi_rotation(self):
        fit = solve_station_pose(self.landmarks, self.pixels, np.ones(7), self.camera)
        self.assertIsNotNone(fit)
        self.assertEqual(fit.solver, "planar")
        np.testing.assert_allclose(fit.pose.translation, self.pose.translation, atol=.01)

    def test_loss_of_one_corner_and_an_outlier(self):
        confidence = np.ones(7)
        confidence[3] = 0.
        self.pixels[1] += (75., -42.)
        fit = solve_station_pose(self.landmarks, self.pixels, confidence, self.camera)
        self.assertIsNotNone(fit)
        self.assertNotIn(3, fit.inliers)
        self.assertNotIn(1, fit.inliers)
        np.testing.assert_allclose(fit.pose.translation, self.pose.translation, atol=.01)

    def test_too_few_visible_corners_rejects_pose(self):
        confidence = np.array([1., 1., 1., 0., 0., 0., 1.])
        self.assertIsNone(solve_station_pose(self.landmarks, self.pixels, confidence, self.camera))
