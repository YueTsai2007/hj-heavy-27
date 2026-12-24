import csv
import numpy as np
from dock import Dock,planar,project,error,teach
from pose import CalibratedPose

def fixture():
    mount=np.array([[0,0,1,105],[-1,0,0,-18],[0,-1,0,490],[0,0,0,1.]])
    g=np.array([[0,0,-1,710],[-1,0,0,15],[0,1,0,575],[0,0,0,1.]])
    camera=dict(K=[[910,0,640],[0,910,296],[0,0,1]],distortion=[.01,-.02,0,0,0],size=[1280,592],T_base_camera=mount.tolist())
    return camera,g

def trial(initial,noise,seed,loss=False,save=None):
    cam,g=fixture()
    controller=Dock(cam,g)
    pose=CalibratedPose(cam,(1280,592),30)
    truth=planar(initial)
    rng=np.random.default_rng(seed)
    log=[]
    for i in range(360):
        points=project(controller.C@truth@g,pose.K,pose.D)+rng.normal(0,noise,(7,2))
        ok=not(loss and 35<=i<47)
        sol=pose.step(points,ok)
        r=dict(confirmed=ok,observed=ok,pose=sol,T_base_station=pose.base,points=points)
        out=controller.step(r,i/30,i/30+.035)
        v=np.array(out['velocity'])
        if not ok:assert not v.any()
        log.append([i,out['state'],*error(truth),*v])
        if out['ready']:break
        truth=planar(-v/30)@truth
    if save:
        with open(save,'w',newline='') as f:
            w=csv.writer(f);w.writerow('frame state forward_mm left_mm yaw_rad vx vy omega'.split());w.writerows(log)
    return out['ready'],i,error(truth)

if __name__=='__main__':
    for i,a in enumerate([[320,120,.19],[210,-145,-.14],[0,0,0],[-60,36,.04],[360,105,-.11]]):
        print(a,trial(a,.35,i,i==4,'trajectory.csv' if i==4 else None))
