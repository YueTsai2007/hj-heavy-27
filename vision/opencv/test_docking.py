from docking import *
import unittest


class Tests(unittest.TestCase):
    def setUp(self):
        self.d = Dock(json.loads(Path("dock.json").read_text()))

    def pixels(self, x, z, a):
        C = np.linalg.inv(station_base(x, z, a, 500) @ self.d.mount)
        return cv2.projectPoints(
            XYZ[:7], cv2.Rodrigues(C[:3, :3])[0], C[:3, 3], self.d.K, None
        )[0][:, 0]

    def test_coordinates(self):
        for x, z, a in [(130, 950, 0.14), (-160, 1100, -0.18), (0, 500, 0)]:
            B, _ = self.d.solve(self.pixels(x, z, a))
            np.testing.assert_allclose(
                B @ station_base(x, z, a, 500), np.eye(4), atol=1e-4
            )

    def test_guard(self):
        for i in range(8):
            s, v, _ = self.d.step(self.pixels(0, 500, 0), 0.1)
        self.assertEqual(s, "READY")
        for p in (None, np.zeros((7, 2)), self.pixels(0, 300, 0)):
            s, v, _ = self.d.step(p, 0.1)
            self.assertIn(s, ["STOP", "LOST"])
            self.assertFalse(v.any())

    def test_panel_bridge(self):
        from panel_flow import PanelFlow

        panel = PanelFlow()
        xy = self.pixels(0, 500, 0)
        gray = np.zeros((444, 960), np.uint8)
        rng = np.random.default_rng(5)
        for p in rng.integers([-65, -65], [65, 65], (160, 2)):
            cv2.circle(gray, tuple(np.int32(p + xy[6])), 2, 130, -1)
        panel.update(gray, xy, 0.1, True)
        for i in range(6):
            moved = cv2.warpAffine(
                gray, np.float32([[1, 0, 2], [0, 1, -1]]), (960, 444)
            )
            flow = panel.track(moved, 0.1)
            self.assertIsNotNone(flow)
            np.testing.assert_allclose(flow[6], xy[6] + [2, -1], atol=0.5)
            panel.update(moved, flow, 0.1, False)
            gray, xy = moved, flow
        self.assertIsNone(panel.track(gray, 0.1))
        panel.update(gray, xy, 0.1, True)
        self.assertIsNone(panel.track(np.zeros_like(gray), 0.1))

    def test_no_ready_on_flow(self):
        xy = self.pixels(0, 500, 0)
        for _ in range(6):
            self.d.step(xy, 0.1)
        state, v, info = self.d.step(None, 0.1, None, xy)
        self.assertEqual(info["source"], "panel_flow")
        self.assertEqual(state, "HOLD")
        self.assertFalse(v.any())
        self.assertEqual(self.d.step(None, 0.1)[0], "LOST")

    def test_jump_rejection(self):
        self.d.step(self.pixels(0, 600, 0), 0.1)
        self.assertEqual(self.d.step(self.pixels(110, 600, 0), 0.1)[0], "LOST")
