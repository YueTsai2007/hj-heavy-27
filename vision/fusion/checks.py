from pose import CalibratedPose,XYZ,cv,np
from fusion import Fusion
from confirm import Confirmation

K=np.array([[900.,0,640],[0,902,296],[0,0,1]])
cfg=dict(size=[1280,592],K=K,distortion=[.015,-.02,0,0,0])
model=CalibratedPose(cfg,(1280,592),30)
def project(x):
    return cv.projectPoints(XYZ,np.array([2.91,.04,.28]),np.array([x,12.,850]),K,np.array(cfg['distortion']))[0][:,0]
p=project(45.)
for k in range(10):
    pose=model.step(p,True)
    assert pose and np.linalg.norm(np.array(pose[:3])-[45,12,850])<.01
assert model.step(p,False) is None and model.filter is None
try:CalibratedPose(cfg,(960,448),30)
except ValueError:pass
else:raise AssertionError('resolution mismatch')
f=Fusion()
im=np.zeros((592,1280,3),np.uint8)
assert f.step(im,None,'LOST',0) is None
q=f.step(im,p,'INIT',.9)
assert f.edges==0 and np.isfinite(q).all()
assert f.step(im,None,'LOST',0) is None
new=project(-100.)
assert np.linalg.norm(f.step(im,new,'INIT',.8)-new)<.1
gate=Confirmation()
assert [gate.update(k) for k in ['INIT','TRACK','TEMPLATE','RECOVER','TRACK','LOST']]==[False,True,False,False,True,False]
print('PASS: IPPE, EKF, resolution, blank, reset, confirmation')
# Regression: verify frequency-domain correlation against OpenCV.
from align import Align
rng=np.random.default_rng(18)
block=rng.uniform(0,255,(200,200)).astype('f')
for name in ('354.npz','450.npz'):
    bank=Align(name)
    def corr(im,k):
        return cv.idft(cv.mulSpectrums(cv.dft(im),k,0,conjB=True),flags=cv.DFT_SCALE)[:41,:41]
    r=corr(block,bank.kernels[0])/(bank.norm*np.sqrt(corr(block*block,bank.kernels[1])))
    t=cv.matchTemplate(block,bank.ref.astype('f'),cv.TM_CCORR_NORMED,mask=bank.mask)
    assert np.max(abs(r-t))<1.e-5
print('PASS: masked correlation')
from post import Post
post=Post(30)
_,_,ok=post.step(im,p,'INIT',.9)
assert not ok
_,_,ok=post.step(im,p,'TRACK',.9)
assert ok
assert post.step(im,None,'LOST',0,.5)==(None,'LOST',False)
T=np.eye(4);T[:3,3]=[1,2,3]
m=CalibratedPose(dict(cfg,T_base_camera=T),(1280,592),30)
m.step(p,True)
assert np.allclose(m.base[:3,3],[46,14,853],atol=.01)
assert m.cov.shape==(6,6)
print('PASS: timestamp reset, extrinsics and covariance')
