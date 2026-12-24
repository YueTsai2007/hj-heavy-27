import numpy as np
from vision.v4.cad_model import load_station_geometry
from vision.v5.guard import EvidenceGate
from vision.v5.tracker import StationTrackerV5

G = load_station_geometry()


def frame(slots=(), x=0):
    p = G.keypoints7_mm[:, :2] * [1., -1.] + [200.+x, 180.]
    polygons = {}
    for k in slots:
        j = G.inlays[k].edge_idx
        center = p[6] + 1.35 * ((p[j]+p[(j+1)%6])/2-p[6])
        polygons[k] = center + np.array([[-5,-3],[5,-3],[5,3],[-5,3]])
    return dict(observed=True, confirmed=True, score=.999, state='TRACK',
                points=p, contours=polygons, pose=[1.]*7)


def test_lock_and_expiry():
    gate = EvidenceGate()
    assert not gate.check(frame([1]), G)[0]
    assert gate.check(frame([1,2]), G)[0]
    assert all(gate.check(frame([1]), G)[0] for _ in range(3))
    assert not gate.check(frame([1]), G)[0]
    assert not gate.check(frame(), G)[0]


def test_wrong_sector_and_jump():
    gate = EvidenceGate()
    f = frame([1,2])
    f['contours'][2] = f['contours'][1]
    assert not gate.check(f, G)[0]
    assert gate.check(frame([1,2,3]), G)[3] == 5
    assert gate.check(frame([1,2,3], 12), G)[3] == 3
    assert gate.check(frame([1,2,3], 52), G)[3] == 1
    assert not gate.check(frame([1], 100), G)[0]


def test_rejection_drops_pose_and_window():
    from types import SimpleNamespace
    tr = StationTrackerV5.__new__(StationTrackerV5)
    tr.gate = EvidenceGate()
    tr.guided = SimpleNamespace(geom=G)
    tr.gap = 0
    calls = []
    tr.window = SimpleNamespace(reset=lambda: calls.append(1))
    out = tr.refine_observation(None, frame())
    assert calls and not out['confirmed'] and out['points'] is None
    assert out['pose'] is None and out['guided']['pose'] is None
