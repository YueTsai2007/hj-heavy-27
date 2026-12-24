"""Causal seven-point station detector. Frames are BGR, coordinates in original pixels."""
from pathlib import Path
import json,cv2 as cv,numpy as np,torch
from ultralytics import YOLO
from stabilize import Tracker,fit
ROOT=Path(__file__).resolve().parent

def window(shape,center,width):
    h,w=shape[:2]
    side=int(np.clip(round(width),min(76,h,w),min(h,w)))
    x,y=np.clip(np.rint(center-side/2),0,[w-side,h-side]).astype(int)
    return int(x),int(y),side,side

def evidence(im,p):
    # Check the central dark face and the light upper rim. No text template.
    side=round(2*np.ptp(p[:,0]))
    g=cv.cvtColor(cv.resize(cv.getRectSubPix(im,(side,side),tuple(p[6])),(100,100)),6)
    inside=np.median(g[37:63,36:64])
    top=g[7:29,33:67]
    flank=np.r_[g[18:45,10:32].ravel(),g[18:45,68:90].ravel()]
    return inside<87 and np.percentile(top,85)>inside+41 and np.percentile(flank,90)>inside+28

class Detector:
    def __init__(self,weights,fps=30,cache=None):
        self.net=YOLO(str(weights))
        self.tr=Tracker(fps)
        self.cache=cache
        self.last=None
        self.count=self.age=self.index=self.search=0
        self.box=None
        self.cost=0
    def detect(self,im,box,size):
        x,y,w,h=box
        self.box=box
        self.cost+=1
        if self.cache is not None and size==768 and (w,h)==im.shape[1::-1]:
            s,arr=self.cache[self.index]
            return s,np.array(arr)[:,:2] if arr else None
        r=self.net.predict(im[y:y+h,x:x+w],imgsz=size,device=0 if torch.cuda.is_available() else 'cpu',conf=.25,max_det=5,verbose=False)[0]
        if not len(r):return 0.,None
        return float(r.boxes.conf[0]),r.keypoints.xy[0].cpu().numpy()+[x,y]
    def step(self,im):
        h,w=im.shape[:2]
        self.box=None
        self.cost=0
        active=self.last is not None
        if active:
            size=np.ptp(self.last[:,0])
            side=size*[2.85,3.6,2.35,4.1][min(self.age,3)]
            jobs=[(window(im.shape,self.last[6],side),320)]
            if self.age>=2:jobs.append(((0,0,w,h),768))
        else:
            locations=[(.5,.45),(.26,.48),(.74,.48),(.5,.54),(.5,.27),(.5,.73)]
            x,y=locations[self.search%len(locations)]
            jobs=[(window(im.shape,np.array([x*w,y*h]),.43*h),384)]
            if self.search%3==0:jobs.insert(0,((0,0,w,h),768))
            self.search+=1
        p=None;score=0
        for box,side in jobs:
            s,obs=self.detect(im,box,side)
            q=fit(obs)
            if q is None or s<(.31 if active else .55):continue
            if not evidence(im,q):continue
            if active and (np.linalg.norm(q[6]-self.last[6])>size*.54 or not .63<np.ptp(q[:,0])/size<1.5):continue
            p=obs;score=s;break
        self.index+=1
        if p is not None:
            self.count+=1;self.age=0
            self.last=p
        else:
            self.age+=1
            if self.count<3 or self.age>3:
                self.last=None;self.count=0
        if self.count<3:
            self.tr.p=None;self.tr.gap=0
            return None,'VERIFY' if p is not None else 'LOST',score
        out=self.tr.step(im,p)
        if out is not None:self.last=out
        return out,self.tr.state,score
