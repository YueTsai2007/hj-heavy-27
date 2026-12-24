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
