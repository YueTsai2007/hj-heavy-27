import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from detect_station import StationDetector, TemplateDetector
from station_face import FaceMarker
from station_templates import TemplateMatch, UnitGuide


SIZE = (640, 480)
CENTER = np.array((326, 236))
ROI = (130, 50, 390, 390)


def scene(spokes=range(6)):
    width, height = SIZE
    frame = np.full((height, width, 3), (29, 31, 33), dtype=np.uint8)
    cv2.rectangle(frame, (137, 40), (504, 434), (49, 52, 52), -1)
    cv2.rectangle(frame, (196, 48), (459, 431), (23, 23, 25), -1)
    rng = np.random.default_rng(12)
    for _ in range(32):
        x, y = rng.integers((8, 25), (600, 456))
        dx, dy = rng.integers(-45, 45, size=2)
        cv2.line(frame, (x, y), (x + dx, y + dy), (64, 64, 67), 2, cv2.LINE_AA)
    if not spokes:
        return frame

    angles = np.arange(6) * np.pi / 3 - np.pi / 2
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    bars = (
        (45, 161, -16, 16, (49, 50, 52)),
        (61, 146, -11, -2, (133, 165, 165)),
        (61, 146, 3, 11, (179, 185, 184)),
        (149, 171, -20, 20, (50, 53, 54)),
    )
    for index in spokes:
        radial = directions[index]
        across = np.array((-radial[1], radial[0]))
        for inner, outer, left, right, color in bars:
            corners = [CENTER + r * radial + a * across for r, a in (
                (inner, left), (outer, left), (outer, right), (inner, right),
            )]
            cv2.fillConvexPoly(frame, np.rint(corners).astype(np.int32), color, cv2.LINE_AA)
    hub = np.rint(CENTER + 62 * directions).astype(np.int32)
    cv2.fillConvexPoly(frame, hub, (34, 37, 39), cv2.LINE_AA)
    cv2.rectangle(frame, (303, 196), (348, 207), (130, 149, 151), -1)
    return frame


class StationDetectorTests(unittest.TestCase):
    def setUp(self):
        self.detector = StationDetector()

    def assert_center(self, frame, expected, roi):
        result = self.detector.detect(frame, roi, debug=True)
        self.assertTrue(result.found)
        self.assertLess(np.linalg.norm(result.center - expected), 5)
        self.assertGreaterEqual(len(result.candidates), len(result.spokes))
        return result

    def test_center_uses_original_frame_coordinates(self):
        frame = scene()
        self.assert_center(frame, CENTER, ROI)
        large_frame = cv2.resize(frame, None, fx=2, fy=2)
        self.assert_center(large_frame, CENTER * 2, tuple(value * 2 for value in ROI))

    def test_perspective_and_blur(self):
        original = np.float32([[0, 0], [639, 0], [639, 479], [0, 479]])
        oblique = np.float32([[100, 68], [565, 14], [595, 432], [155, 449]])
        transform = cv2.getPerspectiveTransform(original, oblique)
        frame = cv2.warpPerspective(scene(), transform, SIZE)
        frame = cv2.GaussianBlur(frame, (7, 7), 1.4)
        expected = cv2.perspectiveTransform(CENTER.astype(np.float32).reshape(1, 1, 2), transform)[0, 0]
        self.assert_center(frame, expected, (160, 50, 402, 360))

    def test_partial_occlusion(self):
        result = self.assert_center(scene((0, 2, 4, 5)), CENTER, ROI)
        self.assertEqual(len(result.spokes), 4)

    def test_rejects_clutter_and_insufficient_spokes(self):
        for frame in (np.zeros_like(scene()), scene(()), scene((4, 5))):
            with self.subTest(frame_mean=frame.mean()):
                result = self.detector.detect(frame, ROI)
                self.assertIsNone(result.center)
                self.assertEqual(result.spokes, ())

    def test_rejects_out_of_bounds_roi(self):
        with self.assertRaisesRegex(ValueError, "ROI"):
            self.detector.detect(scene(), (620, 25, 75, 80))


class TemplateDetectorTests(unittest.TestCase):
    def test_face_evidence_can_locate_the_plate_without_reporting_units(self):
        detector = TemplateDetector(Path(__file__).parent / "match_video" / "templates.json")
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        guides = (
            UnitGuide(1, (160., 68.), (160., 34.)),
            UnitGuide(2, (205., 91.), (231., 76.)),
            UnitGuide(4, (160., 165.), (160., 200.)),
        )
        corners = ((112., 120.), (135., 78.), (184., 78.), (208., 120.), (185., 161.), (135., 161.))
        match = TemplateMatch((160., 120.), (96, 68, 128, 106), .86, guides, corners, None)
        tips = ((196., 120.), (142., 89.), (142., 151.))
        with patch("detect_station.locate_face", return_value=FaceMarker((160., 120.), tips, "face_texture")):
            observation = detector._refine(frame, match, debug=False)
            self.assertTrue(observation.found)
            self.assertEqual(observation.marker, tips)
            self.assertIsNone(observation.axis_center)
            self.assertEqual(observation.spokes, ())
        with patch("detect_station.locate_face", return_value=FaceMarker((160., 120.), tips, "face_projection")):
            self.assertFalse(detector._refine(frame, match, debug=False).found)

    def test_crop_anchor_maps_to_source_and_low_score_has_no_center(self):
        frame = scene()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertTrue(cv2.imwrite(str(root / "housing.png"), frame[145:285, 228:422]))
            manifest = root / "templates.json"
            manifest.write_text(json.dumps({
                "min_score": 0.8,
                "templates": [{
                    "image": "housing.png", "anchor": (98, 91), "scales": (0.75, 1.35),
                }],
            }))
            detector = TemplateDetector(manifest)

        result = detector.detect(frame, ROI, debug=True)
        self.assertTrue(result.found)
        self.assertLess(np.linalg.norm(result.center - CENTER), 5)
        self.assertIsNotNone(result.template_box)
        rejected = detector.detect(scene(()), ROI)
        self.assertFalse(rejected.found)
        self.assertIsNone(rejected.center)
        self.assertLess(rejected.template_score, 0.8)

    def test_guided_center_uses_measured_axes_and_omits_a_hidden_unit(self):
        frame = scene()
        origin = np.array((235, 156))
        directions = np.column_stack((
            np.cos(np.arange(6) * np.pi / 3 - np.pi / 2),
            np.sin(np.arange(6) * np.pi / 3 - np.pi / 2),
        ))
        guides = {
            str(index): (CENTER + np.array((67, 143))[:, None] * ray - origin).tolist()
            for index, ray in enumerate(directions, start=1)
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertTrue(cv2.imwrite(str(root / "housing.png"), frame[156:315, 235:417]))
            manifest = root / "templates.json"
            manifest.write_text(json.dumps({
                "min_score": 0.7,
                "templates": [{
                    "image": "housing.png",
                    "anchor": (CENTER - origin + (16, 18)).tolist(),
                    "scales": (0.84, 1.18),
                    "units": guides,
                }],
            }))
            detector = TemplateDetector(manifest)

        result = detector.detect(frame, ROI)
        self.assertTrue(result.found)
        self.assertLess(np.linalg.norm(result.center - CENTER), 9)
        self.assertEqual(result.unit_numbers, (1, 2, 3, 4, 5, 6))

        occluded = frame.copy()
        occluded[115:204, 190:272] = frame[374:463, 500:582]
        result = detector.detect(occluded, ROI)
        self.assertTrue(result.found)
        self.assertLess(np.linalg.norm(result.center - CENTER), 9)
        self.assertEqual(result.unit_numbers, (1, 2, 3, 4, 5))


if __name__ == "__main__":
    unittest.main()
