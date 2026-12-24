import json
from pathlib import Path
import unittest

import cv2
import numpy as np

from station_face import FaceSample, locate_face, make_face_patch
from station_mesh import HUB, StationMesh
from station_pose_tracker import StationPoseTracker
from station_shaft import SHAFT_CAP_MM, SHAFT_ROOT_MM, ShaftObservation, observe_shaft
from station_templates import UnitGuide
from station_tracker import MarkerTracker
from station_wireframe import StationWireframe, _Pose, _project


class ShaftTests(unittest.TestCase):
    def test_finds_midpoint_and_retains_unmasked_root(self):
        frame = np.full((100, 140), 25, np.uint8)
        frame[39:62, 48:96] = 145
        guide = UnitGuide(2, (44., 50.), (92., 50.))
        result = observe_shaft(frame, guide, ((50., 50.), (94., 50.)))
        self.assertIsNotNone(result)
        np.testing.assert_allclose(result.center, (71.5, 50.), atol=2.)
        np.testing.assert_allclose(result.endpoints, ((47.5, 50.), (95.5, 50.)), atol=2.)
        partial = observe_shaft(frame, guide, ((50., 50.), (94., 50.)), ((75, 0, 65, 100),))
        self.assertIsNotNone(partial)
        self.assertEqual(partial.axial_mm, SHAFT_ROOT_MM)
        np.testing.assert_allclose(partial.center, (47.5, 50.), atol=2.)

    def test_keeps_cap_label_with_reversed_guide_and_cropped_root(self):
        frame = np.zeros((100, 140), np.uint8)
        frame[39:62, :60] = 145
        guide = UnitGuide(2, (60., 50.), (-3., 50.))
        result = observe_shaft(frame, guide, ((0., 50.), (57., 50.)), station_center=(-35., 50.))
        self.assertIsNotNone(result)
        self.assertEqual(result.axial_mm, SHAFT_CAP_MM)
        np.testing.assert_allclose(result.center, (59.5, 50.), atol=2.)

    def test_image_border_is_not_a_cap_edge(self):
        frame = np.full((100, 140), 145, np.uint8)
        guide = UnitGuide(2, (80., 50.), (139., 50.))
        self.assertIsNone(observe_shaft(frame, guide, ((82., 50.), (137., 50.))))


class FaceTests(unittest.TestCase):
    def test_hole_pattern_corrects_pose_without_visible_ribs(self):
        path = Path(__file__).parent / "model" / "visual_landmarks.json"
        landmarks = json.loads(path.read_text(encoding="utf-8"))
        matrix = np.array([[1.45, -.17, 174.], [.10, 1.26, 155.], [.0012, -.0007, 1.]])

        def project(key):
            points = np.float32([(x, -y) for x, y, _ in landmarks[key]])
            return cv2.perspectiveTransform(points[None], matrix)[0]

        canvas = np.full((320, 350), 113, dtype=np.uint8)
        for x, y in project("front_fastener_holes")[2:-1]:
            cv2.circle(canvas, (round(x), round(y)), 3, 29, -1, cv2.LINE_AA)
        guessed = tuple(map(tuple, project("front_hex_corners") + (4., -3.)))
        result = locate_face(canvas, guessed, cv2.createLineSegmentDetector(), use_holes=True)
        self.assertIsNotNone(result)
        self.assertEqual(result.source, "face_holes")
        self.assertLess(np.linalg.norm(np.subtract(result.center, (174., 155.))), 1.3)
        corner_error = np.linalg.norm(np.subtract(result.corners, project("front_hex_corners")), axis=1)
        self.assertLess(corner_error.mean(), 3.)
        self.assertEqual(
            locate_face(np.full_like(canvas, 113), guessed,
                        cv2.createLineSegmentDetector(), use_holes=True).source,
            "face_projection",
        )

    def test_rib_junction_refines_a_shifted_perspective_projection(self):
        path = Path(__file__).parent / "model" / "visual_landmarks.json"
        landmark = json.loads(path.read_text(encoding="utf-8"))
        shape = np.float32([[x, -y] for x, y, _ in landmark["front_hex_corners"]])
        ribs = np.float32([[0., 0.], *[[x, -y] for x, y, _ in landmark["rib_display_tips"]]])
        self.assertEqual(len(landmark["front_fastener_holes"]), 12)
        perspective = np.array([[1.37, .07, 173.], [.08, 1.24, 174.], [.0015, -.0008, 1.]])
        corners = cv2.perspectiveTransform(shape[None], perspective)[0]
        marker = cv2.perspectiveTransform(ribs[None], perspective)[0]
        frame = np.full((350, 350), 49, dtype=np.uint8)
        center = tuple(np.rint(marker[0]).astype(int))
        for tip in marker[1:]:
            cv2.line(frame, center, tuple(np.rint(tip).astype(int)), 114, 13, cv2.LINE_AA)
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
        guessed = tuple(map(tuple, corners + (6., -4.)))
        found = locate_face(frame, guessed, cv2.createLineSegmentDetector())
        self.assertIsNotNone(found)
        self.assertEqual(found.source, "rib_edges")
        self.assertLess(np.linalg.norm(np.subtract(found.center, marker[0])), 2.5)
        self.assertLess(np.max(np.linalg.norm(np.subtract(found.corners, corners), axis=1)), 2.5)
        self.assertEqual(len(found.tips), 3)
        self.assertLess(np.max(np.linalg.norm(np.asarray(found.tips) - marker[1:], axis=1)), 3)

    def test_front_plate_texture_registers_rotation_in_the_image(self):
        center = np.array((111., 111.))
        corners = center + np.array([
            (-90., 0.), (-45., -78.), (45., -78.), (90., 0.), (45., 78.), (-45., 78.),
        ])
        reference = np.full((222, 222, 3), 43, dtype=np.uint8)
        rng = np.random.default_rng(24)
        for x, y in rng.integers((54, 58), (165, 165), size=(47, 2)):
            value = int(rng.integers(62, 155))
            cv2.circle(reference, (x, y), 2, (value,) * 3, -1, cv2.LINE_AA)
        patch = make_face_patch(reference, corners)
        self.assertIsNotNone(patch)
        shift = np.array([73., 49.])
        move = cv2.getRotationMatrix2D(tuple(center), 6., 1.035)
        move[:, 2] += shift + (5., -4.)
        expected = move[:, :2] @ center + move[:, 2]
        frame = cv2.warpAffine(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), move,
                               (395, 359), borderValue=43)
        marker = locate_face(frame, tuple(map(tuple, corners + shift)),
                             cv2.createLineSegmentDetector(), FaceSample(patch, tuple(shift), (1., 1.)))
        self.assertIsNotNone(marker)
        self.assertEqual(marker.source, "face_texture")
        self.assertLess(np.linalg.norm(marker.center - expected), 1.5)


class TrackerTests(unittest.TestCase):
    offsets = np.array([(36., 0.), (-18., -31.), (-18., 31.)])

    def tips(self, center, scale=1.):
        return tuple(map(tuple, self.offsets * scale + center))

    def test_smooths_stationary_jitter_and_rejects_a_single_jump(self):
        tracker = MarkerTracker(30)
        rng = np.random.default_rng(6)
        reference = np.array([520., 280.])
        raw_error = []
        filtered_error = []
        for i in range(90):
            center = reference + rng.normal(0, 4.6, size=2)
            observed = tracker.update(tuple(center), self.tips(center), source="face_edges")
            if i > 10 and observed.state == "measured":
                raw_error.append(np.linalg.norm(center - reference))
                filtered_error.append(np.linalg.norm(observed.center - reference))
        self.assertLess(np.mean(filtered_error), .82 * np.mean(raw_error))
        jump = np.array([740., 175.])
        predicted = tracker.update(tuple(jump), self.tips(jump))
        self.assertEqual(predicted.state, "predicted")
        self.assertLess(np.linalg.norm(predicted.center - reference), 18)
        recovered = tracker.update(tuple(reference), self.tips(reference))
        self.assertEqual(recovered.state, "measured")

    def test_stops_coasting_and_can_reinitialize_after_a_camera_pan(self):
        tracker = MarkerTracker(30)
        origin = (320., 190.)
        target = (680., 305.)
        tracker.update(origin, self.tips(origin))
        self.assertEqual(tracker.update(target, self.tips(target)).state, "predicted")
        self.assertEqual(tracker.update(target, self.tips(target)).state, "measured")
        for _ in range(3):
            self.assertEqual(tracker.update(None, ()).state, "predicted")
        self.assertIsNone(tracker.update(None, ()))


class WireframeTests(unittest.TestCase):
    def test_shaft_spans_fit_scale_with_one_truncated_observation(self):
        model = StationWireframe()
        camera = model._camera((592, 1280))
        actual = _Pose(np.array([3.0, .05, -.1]), np.array([12., -8., 1200.]))
        initial = _Pose(actual.rotation, actual.translation * .88)
        face = _project(model.face, actual, camera)[0]
        center = _project(model.ribs[:1], actual, camera)[0][0]
        marks, model_points = [], []
        for slot in model.slots:
            local = np.array([[0., SHAFT_ROOT_MM, 0.], [0., SHAFT_CAP_MM, 0.]])
            part = model._to_station(local, slot)
            model_points.append(part)
            root, cap = _project(part, actual, camera)[0]
            if slot == 5:
                cap = root + .63 * (cap - root)
            direction = (cap - root) / np.linalg.norm(cap - root)
            marks.append(ShaftObservation(slot, tuple((root + cap) / 2), tuple(direction),
                                          endpoints=(tuple(root), tuple(cap))))
        result = model._fit_shaft_positions(initial, camera, face, center, marks, None)
        points = np.vstack([p for slot, p in enumerate(model_points, start=1) if slot != 5])
        reference = _project(points, actual, camera)[0]
        before = np.linalg.norm(_project(points, initial, camera)[0] - reference, axis=1)
        after = np.linalg.norm(_project(points, result, camera)[0] - reference, axis=1)
        self.assertLess(np.median(after), .30 * np.median(before))

    def test_mesh_depth_hides_outline_behind_another_component(self):
        mesh = StationMesh.__new__(StationMesh)
        mesh.vertices = np.float32([[-28, -20, 180], [28, -20, 180], [0, 25, 180],
                                    [-5, -15, 135], [6, -15, 135], [6, 15, 135], [-5, 15, 135]])
        mesh.faces = np.int32([[0, 1, 2], [3, 4, 5], [3, 5, 6]])
        mesh.codes = np.uint8([6, HUB, HUB])
        camera = np.array([[120., 0., 40.], [0., 120., 30.], [0., 0., 1.]])
        pose = np.zeros(3)
        frame = mesh.render((60, 80), pose, pose, camera)
        self.assertEqual(frame.codes[30, 40], HUB)
        self.assertAlmostEqual(frame.points_on_surface(np.array([[40, 30]]), pose, pose, camera)[0, 2], 135., places=2)
        raw = cv2.findContours(frame.part(1).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        visible = np.vstack(list(frame.contours(1)))
        self.assertLess(len(visible), sum(map(len, raw)))
        next_to_foreground = cv2.dilate(frame.part(7).astype(np.uint8), np.ones((3, 3), np.uint8))
        self.assertFalse(next_to_foreground[visible[:, 1], visible[:, 0]].any())

    def test_temporal_pose_uses_partial_flow_and_stops_after_full_occlusion(self):
        self.check_occlusion(False)

    def test_ekf_tracks_partial_and_reinitializes(self):
        self.check_occlusion(True)

    def check_occlusion(self, enhanced):
        model = StationWireframe()
        model.enhanced = enhanced
        camera = model._camera((360, 480))
        pose = _Pose(np.array([np.pi, 0., 0.]), np.array([0., 0., 850.]))
        mask = model.tracking_mask((360, 480), pose, camera)
        gray = np.full(mask.shape, 25, dtype=np.uint8)
        rng = np.random.default_rng(12)
        for x, y in rng.integers((90, 40), (390, 340), size=(450, 2)):
            if mask[y, x]:
                cv2.circle(gray, (int(x), int(y)), 2, int(rng.integers(90, 205)), -1)
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        model_fit = model.project_pose(frame, pose, camera)
        tracker = StationPoseTracker(model, 20.)
        self.assertEqual(tracker.update(frame, model_fit, "face_texture").state, "measured")
        moving = cv2.warpAffine(frame, np.array([[1., 0., 2.], [0., 1., -1.]]), frame.shape[1::-1])
        moving[:, :235] = 20
        partial = tracker.update(moving, None, None)
        self.assertEqual(partial.state, "tracked")
        np.testing.assert_allclose(partial.fit.junction, (242., 179.), atol=1.)
        blocked = np.full_like(frame, 20)
        for _ in range(5):
            coasting = tracker.update(blocked, None, None)
            self.assertEqual(coasting.state, "predicted")
            self.assertFalse(any(stroke.observed for wire in coasting.fit.wireframes for stroke in wire.strokes))
        self.assertIsNone(tracker.update(blocked, None, None))
        self.assertEqual(tracker.update(frame, model_fit, "face_texture").state, "measured")

    def test_blank_frame_keeps_all_configured_parts_as_model_estimates(self):
        detector = StationWireframe(slots=(1, 2, 4, 5, 6))
        width, height = 720, 540
        camera = detector._camera((height, width))
        rotation = np.array([2.95, .14, -.26])
        translation = np.array([12., -7., 1100.])
        vertices = np.vstack((detector.face, detector.ribs))
        face_and_ribs = cv2.projectPoints(vertices, rotation, translation, camera, None)[0].reshape(-1, 2)
        image = np.zeros((height, width, 3), np.uint8)
        output = detector.trace(image, face_and_ribs[:6], face_and_ribs[6], {})
        self.assertIsNotNone(output)
        self.assertEqual([wire.unit_id for wire in output.wireframes], [None, 1, 2, 4, 5, 6])
        self.assertTrue(all(wire.strokes for wire in output.wireframes))
        self.assertFalse(any(stroke.observed for wire in output.wireframes for stroke in wire.strokes))
        np.testing.assert_allclose(output.junction, face_and_ribs[6], atol=.01)
        np.testing.assert_allclose(output.rib_tips, face_and_ribs[7:], atol=.01)
        np.testing.assert_allclose(output.translation_mm, translation, atol=.01)


if __name__ == "__main__":
    unittest.main()
