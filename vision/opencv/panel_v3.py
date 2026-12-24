"""Offline camera-relative pose. Missing observations never authorize movement."""
import copy
import cv2 as cv
import numpy as np
from station_precision import XYZ, INSERTS, strips, correspond
from station_ekf import PoseEKF, _Pose

def project(p,K):
    return cv.projectPoints(XYZ,p.rotation,p.translation,K,None)[0][:,0]

def hypotheses(g,K):
    h,w=g.shape
    left=w//4
    roi=g[:,left:w-left]
    for blur in (0,1.5):
        m=correspond(strips(cv.GaussianBlur(roi,(0,0),blur) if blur else roi))
        if m is None:continue
        ids,obs=m
        uv=obs[:,:2]+[left,0]
        obj=INSERTS[ids].copy()
        plane=obj.copy()
        plane[:,1]*=-1
        plane[:,2]=0
        _,rs,ts,_=cv.solvePnPGeneric(plane,uv,K,None,flags=cv.SOLVEPNP_IPPE)
        choices=[]
        for r,t in zip(rs,ts):
            R=cv.Rodrigues(r)[0]@np.diag([1.,-1.,-1.])
            t=t.ravel()-R[:,2]*obj[0,2]
            if not np.isfinite(t).all() or t[2]<200 or R[2,2]>-.78 or R[0,0]<.75:continue
            p=_Pose(cv.Rodrigues(R)[0].ravel(),t)
            q=project(p,K)
            span=np.linalg.norm(q[0]-q[3])
            if span<34:continue
            patch=cv.getRectSubPix(g,(int(span*.55),)*2,tuple(q[6]))
            if np.median(patch)>55 or np.median(patch)+25>np.mean(g[np.int32(uv[:,1]),np.int32(uv[:,0])]):continue
            err=cv.projectPoints(obj,p.rotation,t,K,None)[0][:,0]-uv
            rms=np.sqrt(np.mean(np.sum(err**2,axis=1)))
            if rms<np.clip(.04*span,1.8,4):choices.append((rms,p,len(ids)))
        if choices:return choices
    return []

class Tracker:
    def __init__(self,K):
        self.K=K
        self.ekf=self.seed=self.anchor=self.live=self.box=None
        self.age=self.count=0

    def match(self,g):
        if self.box is None:return None
        x,y,s=self.box
        l,u=max(0,int(x-s)),max(0,int(y-s))
        roi=g[u:int(y+s),l:int(x+s)]
        best=None
        for ref,angle in [(self.live,0),(self.anchor,-8),(self.anchor,8),(self.anchor,0)]:
            ref=cv.warpAffine(ref,cv.getRotationMatrix2D((32,32),angle,1),(64,64),borderMode=cv.BORDER_REPLICATE)
            for scale in (.94,1,1.06):
                d=round(s*scale)
                if min(roi.shape)<d:continue
                _,v,_,(a,b)=cv.minMaxLoc(cv.matchTemplate(roi,cv.resize(ref,(d,d)),cv.TM_CCOEFF_NORMED))
                if best is None or v>best[0]:best=(v,l+a+d/2,u+b+d/2,d)
        if best and best[0]>.71:return np.array(best[1:])

    def step(self,g,dt):
        if not 0<dt<=.2:
            self.__init__(self.K)
            return 'lost',None,None,None
        if self.ekf:self.ekf.predict(dt,None)
        candidates=[]
        for rms,p,n in hypotheses(g,self.K):
            q=project(p,self.K)
            box=np.r_[q[6],1.32*np.linalg.norm(q[0]-q[3])]
            if self.ekf:
                trial=copy.deepcopy(self.ekf)
                if not trial.correct(p,self.K,1.5+rms):continue
                cost=rms+.22*trial.nis
            else:
                if n<5:continue
                trial=PoseEKF(p)
                cost=rms
            candidates.append((cost,trial,box,rms,n))
        if candidates:
            _,trial,box,rms,n=min(candidates,key=lambda a:a[0])
            if self.ekf is None and (self.seed is None or np.linalg.norm(box-self.seed)>.25*box[2]):
                self.seed=box
                return 'confirm',None,box,None
            self.ekf=trial
            self.age=0
            self.count+=1
            self.box=box
            if self.anchor is None or (self.count%10==0 and n>=5 and rms<2):
                patch=cv.resize(cv.getRectSubPix(g,(round(box[2]),)*2,tuple(box[:2])),(64,64))
                if self.anchor is None:self.anchor=self.live=patch
                elif cv.matchTemplate(patch,self.anchor,cv.TM_CCOEFF_NORMED)[0,0]>.78:
                    self.live=cv.addWeighted(self.live,.8,patch,.2,0)
            return 'measured',self.ekf.pose,box,rms
        self.seed=None
        self.age+=dt
        box=self.match(g) if self.age<=.5 else None
        if box is not None:self.box=box
        if self.ekf and self.age<=.135:
            if box is not None:
                delta=np.linalg.norm(project(self.ekf.pose,self.K)[6]-box[:2])
                if delta>max(4,.075*box[2]):
                    self.ekf=None
                    return 'panel',None,box,None
            elif np.linalg.norm(self.ekf.rate[:2])*self.age*self.K[0,0]/self.ekf.pose.translation[2]>4:
                return 'lost',None,None,None
            return 'predict',self.ekf.pose,box,None
        self.ekf=None
        if self.age>.5:self.box=self.live=self.anchor=None
        return ('panel' if box is not None else 'lost'),None,box,None
