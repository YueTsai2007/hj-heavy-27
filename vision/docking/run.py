import json
import time
import cv2 as cv
import torch
from dynamic import ROOT, Detector
from fusion import Fusion
from pose import CalibratedPose
from confirm import Confirmation
from post import Post
import numpy as np
from recover import Recovery

class StationTracker:
    """One instance per continuous camera stream. size is (width, height)."""
    def __init__(self,size,fps,weights=ROOT/'best.pt',camera=None,mode='balanced'):
        if not 0<fps<1000:
            raise ValueError('Invalid frame rate')
        self.size=tuple(size)
        self.pose=CalibratedPose(camera,self.size,fps) if camera is not None else None
        self.detector=Detector(weights,fps)
        self.recovery=Recovery(self.detector,fps)
        self.post=Post(fps,mode)
        self.prev_ts=None
        self.fps=fps

    def step(self,im,timestamp=None):
        if im.shape[1::-1]!=self.size or im.ndim!=3 or im.shape[2]!=3:
            raise ValueError('Expected fixed-size BGR frame')
        start=time.perf_counter()
        dt=1/self.fps
        if timestamp is not None:
            if not np.isfinite(timestamp):raise ValueError('timestamp')
            if self.prev_ts is not None:dt=timestamp-self.prev_ts
            if dt<=0:raise ValueError('Expected increasing timestamps in seconds')
        self.prev_ts=timestamp
        d=self.detector
        if dt>.3:
            d.last=None
            d.tr.p=None
            d.age=d.count=0
            self.recovery=Recovery(d,self.fps)
            if self.pose:self.pose.step(None,False)
        p,state,score=d.step(im)
        p,state,score,box=self.recovery.step(im,p,state,score,d.box)
        p,state,confirmed=self.post.step(im,p,state,score,dt)
        f=self.post.fusion
        observed=state in ('TRACK','INIT','RECOVER')
        confidence=float(np.clip(score*(.65+.35*f.edges/6),0,1)) if observed else 0.
        cov=visibility=None
        sigma=1.
        if p is not None:
            w=np.ptp(p[:,0])
            sigma=max(1.,w*(.018+.045*(1-confidence))) if observed else .12*w
            visibility=[]
            for x,y in np.rint(p).astype(int):
                crop=im[max(0,y-5):y+6,max(0,x-5):x+6] if 0<=x<im.shape[1] and 0<=y<im.shape[0] else None
                visibility.append(bool(observed and crop is not None and crop.std()>4 and np.mean(cv.inRange(crop,(95,105,0),(255,255,135)))<40))
            cov=np.array([np.eye(2)*sigma**2*(1 if v else 4) for v in visibility])
        pose=None
        if self.pose:
            self.pose.dt=dt
            pose=self.pose.step(p,confirmed,sigma)
        status=dict(LOST='SEARCH',INIT='VERIFY',FLOW_ONLY='COAST',TEMPLATE='COAST',RECOVER='RELOCALIZE').get(state,state)
        if status=='TRACK' and f.edges<3:status='PARTIAL'
        ms=round((time.perf_counter()-start)*1000,2)
        return dict(state=state,score=score,points=p,confirmed=confirmed,
                    pose=pose,roi=box,searches=d.cost,edges=f.edges,weight=f.weight,ms=ms,
                    observed=observed,tracking_state=status,visibility=visibility,confidence=confidence,
                    point_covariance=cov,latency_ms=ms,pose_covariance=self.pose.cov if pose else None,
                    T_base_station=self.pose.base if pose else None)

def run(path,tag,weights=ROOT/'best.pt',camera=None,mode='balanced'):
    cap=cv.VideoCapture(path)
    try:
        if not cap.isOpened():raise ValueError(path)
        tracker=StationTracker((int(cap.get(3)),int(cap.get(4))),cap.get(5),weights,
                               json.loads(camera.read_text()) if camera else None,mode)
        with open(tag+'.jsonl','w') as out:
            i=0
            while True:
                ok,im=cap.read()
                if not ok:break
                result=tracker.step(im)
                if i==0:torch.set_num_threads(1)
                p=result['points']
                result['points']=p.tolist() if p is not None else None
                keys='state score points roi searches ms edges weight pose'.split()
                print(json.dumps([result[k] for k in keys],allow_nan=False),file=out,flush=True)
                if i%200==0:print(tag,i,flush=True)
                i+=1
            if not i:raise ValueError('No decoded frames')
    finally:
        cap.release()
