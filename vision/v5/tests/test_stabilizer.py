import numpy as np
from vision.v5.stabilizer import Stabilizer
from vision.v4.cad_model import load_station_geometry

def setup_filter():
    s = Stabilizer(load_station_geometry().keypoints7_mm,[[500,0,160],[0,500,120],[0,0,1]],np.zeros(5))
    im = np.random.default_rng(91).integers(0,255,(240,320,3),dtype=np.uint8)
    s.update(im,dict(confirmed=True,pose=[0,0,550,3.14,0,0]))
    return s,im

def test_gap_limit():
    s,im = setup_filter()
    row = dict(confirmed=False,state='COAST',pose=None)
    for _ in range(3):
        s.update(im,row)
        assert row['prediction'] and not row['confirmed'] and row['pose'] is None
    s.update(im,row)
    assert row['prediction'] is None and s.last is None

def test_rotation_wrap_and_rejection():
    s,im = setup_filter()
    row = dict(confirmed=True,pose=[1,0,550,-3.14,0,0])
    s.update(im,row)
    assert row['stabilized'] and abs(row['pose'][3])>3.13
    np.testing.assert_allclose(s.project(np.array(row['pose'])),row['points'])
    s.update(im,dict(confirmed=False,pose=None,state='REJECTED'))
    assert s.last is None
