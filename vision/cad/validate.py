from track import *
from docking import Dock,T,yaw,error,station_base
from calibrate import fit

def base_error(row,cfg):
    if row['state']!='TRACK' or not row['measured']:return None
    B_T_C=np.array(cfg['B_T_C'])
    C_T_S=T(cv.Rodrigues(np.array(row['r']))[0],row['t'])
    return error(B_T_C@C_T_S@Dock(cfg).goal)

def closed_loop():
    cfg=json.load(open('dock.json'))
    rng=np.random.default_rng(37)
    for x,z,angle in [(150,1120,.21),(-140,900,-.19),(20,680,0)]:
        ctrl=Dock(cfg)
        pose=station_base(x,z,angle,500)
        for i in range(180):
            C=np.linalg.inv(pose@ctrl.mount)
            r=cv.Rodrigues(C[:3,:3])[0].ravel()
            row=dict(state='TRACK',measured=True,r=r,t=C[:3,3])
            truth=error(np.linalg.inv(pose)@ctrl.goal)
            np.testing.assert_allclose(base_error(row,cfg),truth,atol=1e-4)
            pts=project(hex3,r,C[:3,3],ctrl.K)+rng.normal(0,.18,(7,2))
            blind=i in (6,7,8)
            state,v,_=ctrl.step(None if blind else pts,.1)
            if blind:assert not v.any()
            if state=='READY':break
            pose=pose@T(yaw(.1*v[2]),[.1*v[0],.1*v[1],0])
        print('sim',x,z,angle,state,i,truth.round(3))
        assert state=='READY' and np.all(abs(truth)<[7,5,.02])
def calibration():
    K=np.array([[820.,0,360],[0,820,270],[0,0,1]])
    board=np.zeros((54,3),'f');board[:,:2]=np.indices((9,6)).T.reshape(-1,2)*22
    rng=np.random.default_rng(11);images=[]
    for i in range(20):
        images.append(cv.projectPoints(board,rng.uniform(-.4,.4,3),np.array([-80.,-52,600+i*9]),K,None)[0])
    cfg=fit([board]*len(images),images,(720,540))
    assert np.max(abs(np.array(cfg['K'])-K))<.1
    print('synthetic calibration',cfg['test_rms'])
def recovery():
    cap=cv.VideoCapture('test.mp4')
    rows=json.load(open('best.json'))
    tr=Tracker(np.array(json.load(open('match.json'))['K']),1/30)
    log=[]
    for i in range(24):
        f=cap.read()[1]
        if i in (5,6) or 12<=i<19:f[:]=0
        row=tr.step(f,rows[i])
        log.append(row['state'])
        if i in (5,6) or 12<=i<19:assert not row['measured']
    print('outage',log)
    assert log[6]=='OCCLUDED' and log[18]=='LOST' and 'TRACK' in log[19:]
if __name__=='__main__':calibration();closed_loop();recovery()
