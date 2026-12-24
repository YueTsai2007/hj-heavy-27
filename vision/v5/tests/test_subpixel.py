import cv2 as cv
import numpy as np
from vision.v4.cad_model import load_station_geometry
from vision.v5.subpixel import InlayFit

G = load_station_geometry()
K = [[800,0,320],[0,800,240],[0,0,1]]
X = np.array([0.,0.,600.,np.pi,0.,0.])


def test_signed_edges():
    fit = InlayFit(G,K,np.zeros(5))
    im = np.zeros((480,640,3),np.uint8)
    for lamp in G.inlays.values():
        poly = fit.project(X,lamp.polygon_mm)[0]
        cv.fillConvexPoly(im,np.rint(poly*16).astype('i'),(210,210,210),cv.LINE_AA,4)
    row = dict(pose=(X+[1.,0,0,0,0,0]).tolist(),confirmed=True)
    fit.update(im,row,holdout=1)
    assert row['edge_used'] and 1 not in row['edge_slots']
    assert abs(row['points'][6,0]-320)<800/600
    np.testing.assert_allclose(row['points'],fit.project(np.array(row['pose']),fit.keys)[0][:,0])


def test_blank_and_lost():
    fit = InlayFit(G,K,np.zeros(5))
    row = dict(pose=X.tolist(),confirmed=True)
    fit.update(np.zeros((480,640,3),np.uint8),row)
    assert not row['edge_used'] and row['pose']==X.tolist()
    fit.update(None,dict(pose=None,confirmed=False))
    assert fit.bias is None
