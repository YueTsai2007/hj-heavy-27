import json
import time
import cv2 as cv
import torch
from dynamic import ROOT, Detector
from fusion import Fusion
from pose import CalibratedPose
from confirm import Confirmation
from align import Precision
from recover import Recovery

class StationTracker:
    """One instance per continuous camera stream. size is (width, height)."""
    def __init__(self,size,fps,weights=ROOT/'best.pt',camera=None):
        if not 0<fps<1000:
            raise ValueError('Invalid frame rate')
        self.size=tuple(size)
        self.pose=CalibratedPose(camera,self.size,fps) if camera is not None else None
        self.detector=Detector(weights,fps)
        self.recovery=Recovery(self.detector,fps)
        self.precision=Precision(fps)
        self.fusion=Fusion(fps)
        self.gate=Confirmation()

    def step(self,im):
        if im.shape[1::-1]!=self.size or im.ndim!=3 or im.shape[2]!=3:
            raise ValueError('Expected fixed-size BGR frame')
        start=time.perf_counter()
        d=self.detector
        p,state,score=d.step(im)
        p,state,score,box=self.recovery.step(im,p,state,score,d.box)
        p=self.precision.step(im,p)
        p=self.fusion.step(im,p,state,score)
        confirmed=self.gate.update(state)
        pose=self.pose.step(p,confirmed) if self.pose else None
        return dict(state=state,score=score,points=p,confirmed=confirmed,
                    pose=pose,roi=box,searches=d.cost,edges=self.fusion.edges,
                    weight=self.fusion.weight,ms=round((time.perf_counter()-start)*1000,2))

def run(path,tag,weights=ROOT/'best.pt',camera=None):
    cap=cv.VideoCapture(path)
    try:
        if not cap.isOpened():raise ValueError(path)
        tracker=StationTracker((int(cap.get(3)),int(cap.get(4))),cap.get(5),weights,
                               json.loads(camera.read_text()) if camera else None)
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
