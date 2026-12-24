import cv2 as cv
import numpy as np
from vision.v4.cad_model import load_station_geometry
from vision.v5.joint import measure
from vision.v5.translation import TranslationFit

G = load_station_geometry()
K = np.array([[800.,0,320],[0,800,240],[0,0,1]])
X = np.array([0.,0.,600.,np.pi,0.,0.])


def scene():
    fit = TranslationFit(G,K,np.zeros(5))
    im = np.zeros((480,640),np.uint8)
    for lamp in G.inlays.values():
        poly = fit.project(X,lamp.polygon_mm)[0]
        cv.fillConvexPoly(im,np.rint(poly*16).astype('i'),210,cv.LINE_AA,4)
    return fit,im


def test_factor_derivative_and_mask():
    fit,im = scene()
    seed = np.roll(X,3)
    assert measure(fit,im,seed,np.ones_like(im)) is None
    f = measure(fit,im,seed,exclude=2)
    assert 2 not in f.slots
    r,J = f.linearize(seed,K)
    for i in range(6):
        h = np.eye(6)[i]*1e-6
        np.testing.assert_allclose((f.linearize(seed+h,K)[0]-r)/1e-6,J[:,i],atol=.001)


def test_translation_only_and_reset():
    fit,im = scene()
    for dx in [1.,1.5,1.]:
        row = dict(confirmed=True,pose=(X+[dx,0,0,0,0,0]).tolist())
        fit.update(im,row)
        assert row['translation_used']
        np.testing.assert_array_equal(X[3:],row['pose'][3:])
        np.testing.assert_allclose(fit.project(np.array(row['pose']),fit.keys)[0][:,0],row['points'])
    fit.update(None,dict(confirmed=False,pose=None))
    assert not fit.centers and fit.bias is None
