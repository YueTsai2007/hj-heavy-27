"""Causal image-space tracker for the seven station keypoints."""
import cv2 as cv
import numpy as np
import json
from pathlib import Path
XY=np.array([v['xyz_mm'][:2] for v in json.loads(Path(__file__).with_name('keypoints.json').read_text())])
def fit(p):
    if p is None:return None
    p=np.asarray(p,float)[:,:2]
    if p.shape!=(7,2) or not np.isfinite(p).all() or not cv.isContourConvex(p[:6].astype('f')):return None
    w=np.ptp(p[:,0])
    if w<20 or cv.pointPolygonTest(p[:6].astype('f'),tuple(p[6]),False)<0:return None
    H=cv.findHomography(XY,p)[0]
    if H is None:return None
    q=cv.perspectiveTransform(XY[None],H)[0]
    if np.linalg.norm(q-p,axis=1).max()>.15*w:return None
    return q

def motion(prev,gray,p,mask):
    w=np.ptp(p[:,0])
    # Sample the rim and surrounding mechanical features, excluding the middle.
    m=np.zeros_like(prev)
    for k,val in [(1.62,255),(.84,0)]:
        cv.fillConvexPoly(m,np.int32(p[6]+k*(p[:6]-p[6])),val)
    m[mask>0]=0
    # Restrict corner scoring to the mask bounds with a derivative halo.
    x0,y0=np.maximum(0,np.floor(p[:6].min(0)*1.62-.62*p[6]-9).astype(int))
    x1,y1=np.ceil(p[:6].max(0)*1.62-.62*p[6]+9).astype(int)
    if x0>=min(prev.shape[1],x1) or y0>=min(prev.shape[0],y1):return None
    region=np.s_[y0:y1,x0:x1]
    x=cv.goodFeaturesToTrack(prev[region],100,.008,max(4,w*.035),mask=m[region],blockSize=5)
    if x is not None:x+=np.float32([x0,y0])
    if x is None or len(x)<8:return None
    opts=dict(winSize=(19,19),maxLevel=3)
    y,s,e=cv.calcOpticalFlowPyrLK(prev,gray,x,None,**opts)
    back,b,_=cv.calcOpticalFlowPyrLK(gray,prev,y,None,**opts)
    ok=(s[:,0]>0)&(b[:,0]>0)&(e[:,0]<22)&(np.linalg.norm((back-x)[:,0],axis=1)<1.2)
    if ok.sum()<7:return None
    A,good=cv.estimateAffinePartial2D(x[ok],y[ok],ransacReprojThreshold=max(1.5,.013*w))
    if A is None or good.sum()<max(6,.5*ok.sum()):return None
    points=x[ok][good.ravel()>0]
    if cv.contourArea(cv.convexHull(points))<.1*w*w:return None
    if not .88<np.linalg.norm(A[:,0])<1.14:return None
    return cv.transform(p[None],A)[0]

class Tracker:
    def __init__(self,fps=30):
        self.p=None
        self.gap=0
        self.fps=fps
    def step(self,frame,pts):
        gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
        obs=fit(pts)
        pred=motion(self.gray,gray,self.p,self.mask) if self.p is not None else None
        self.gray=gray
        self.mask=cv.dilate(cv.inRange(frame,(95,105,0),(255,255,135)),np.ones((5,5),np.uint8))
        self.state='LOST'
        if pred is not None and obs is not None:
            w=np.ptp(pred[:,0])
            err=np.median(np.linalg.norm(obs-pred,axis=1))/w
            if err>.32:obs=None
        if pred is not None and obs is not None:
            alpha=1-(1-np.clip(.105+1.4*max(0,err-.05),.105,.4))**(30/self.fps)
            self.p=fit(pred+(obs-pred)*alpha)
            self.gap=0
            self.state='TRACK'
        elif obs is not None:
            self.p=obs
            self.gap=0
            self.state='INIT'
        elif pred is not None and self.gap<2:
            self.p=pred
            self.gap+=1
            self.state='FLOW_ONLY'
        else:self.p=None
        if self.p is None:self.state='LOST'
        return self.p
