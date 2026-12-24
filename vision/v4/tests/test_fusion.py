import numpy as np
import pytest

from vision.v4.cad_model import load_station_geometry
from vision.v4.tracker import StationTrackerV4, _center_consensus


def test_translation_preserves_shape_and_limits_flow():
    p = load_station_geometry().keypoints7_mm[:, :2] * [1., -1.] + [400, 300]
    out, weight = _center_consensus(p, p + [1., 0.], p + [2., 0.])
    assert 0 < weight <= .35
    assert 0 < out[6, 0] - p[6, 0] < 1
    np.testing.assert_allclose(out - out[6], p - p[6], atol=1e-10)
    far, weak = _center_consensus(p, p, p + [100., 0.])
    assert weak < .001
    assert np.linalg.norm(far[6] - p[6]) < .1


def test_truncated_seed_and_no_flow():
    p = load_station_geometry().keypoints7_mm[:, :2] * [1., -1.] + [400, 300]
    out, weight = _center_consensus(p, p*.5, None)
    np.testing.assert_allclose(out, p)
    assert weight == 0


def test_invalid_fusion_mode():
    with pytest.raises(ValueError, match="fusion"):
        StationTrackerV4((640, 480), fusion="unknown")


def test_large_disagreement_requires_corroboration():
    p = load_station_geometry().keypoints7_mm[:, :2] * [1., -1.] + [400, 300]
    jumped = p + [30., 20.]
    kept, _ = _center_consensus(jumped, p, None)
    np.testing.assert_allclose(kept, jumped)
    corrected, weight = _center_consensus(jumped, p, p + [1., 0.])
    assert np.linalg.norm(corrected[6] - p[6]) < 5.
    assert weight <= .35
    np.testing.assert_allclose(corrected - corrected[6], p - p[6], atol=1e-10)
