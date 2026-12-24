from simulate import *
cam,g=fixture()
assert np.allclose(teach([g]*30),g)
controller=Dock(cam,g)
def obs(e):
    T=planar(e)@g
    return dict(observed=True,confirmed=True,pose=[0]*7,T_base_station=T,points=project(controller.C@T,controller.K,controller.D))
r=obs([110,-35,.09])
for i in range(3):out=controller.step(r,i/30,i/30)
assert np.allclose(out['error'],[110,-35,.09],atol=1e-4)
assert np.all(np.sign(out['velocity'])==[1,-1,1])
for j,(a,reason) in enumerate([(dict(r,confirmed=False),'LOST'),(dict(r,pose=None),'NO_POSE'),(dict(r,points=np.zeros((7,2))),'INVALID'),(dict(r,points=np.full((7,2),np.nan)),'INVALID')]):
    t=.1+j/30
    out=controller.step(a,t,t)
    assert out['state']==reason and not any(out['velocity'])
assert controller.step(r,1,1.3)['state']=='STALE'
assert controller.step(r,2,2)['state']=='VERIFY'
assert controller.step(r,2,2)['state']=='TIME'
for i in range(25):out=controller.step(obs([0,0,0]),3+i/30,3+i/30)
assert out['ready'] and not any(out['velocity'])
assert not controller.step({},4,4)['ready']
print('PASS reference, direction, missing, invalid, stale, repeated, hold and release')
