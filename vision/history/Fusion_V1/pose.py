import cv2 as cv
import numpy as np
from stabilize import XY
from station_ekf import PoseEKF,_Pose

XYZ=np.column_stack((XY,np.zeros(7)))

class CalibratedPose:
    def __init__(self,cfg,size,fps):
        self.K=np.asarray(cfg['K'],float)
        self.D=np.asarray(cfg['distortion'],float).ravel()
        if (tuple(cfg['size'])!=size or self.K.shape!=(3,3) or
            min(self.K[0,0],self.K[1,1])<=0 or self.D.size not in (4,5,8,12,14)
            or not np.isfinite(self.K).all() or not np.isfinite(self.D).all()):
            raise ValueError('Check camera resolution, matrix and distortion coefficients')
        self.dt=1/fps
        self.filter=None
        self.missed=0

    def step(self,p,confirmed):
        if not confirmed or p is None:
            self.filter=None
            return None
        prior=self.filter.predict(self.dt,None) if self.filter else None
        self.missed+=1
        if self.missed>=3:
            self.filter=None
            prior=None
        ok,rs,ts,_=cv.solvePnPGeneric(XYZ,p,self.K,self.D,flags=cv.SOLVEPNP_IPPE)
        options=[]
        for r,t in zip(rs,ts):
            R=cv.Rodrigues(r)[0]
            if not np.isfinite(R).all() or not np.isfinite(t).all():continue
            if (XYZ@R.T+t.ravel())[:,2].min()<=0 or R[:,2]@t.ravel()>=0:continue
            projected=cv.projectPoints(XYZ,r,t,self.K,self.D)[0].reshape(-1,2)
            err=float(np.sqrt(np.mean(np.sum((projected-p)**2,axis=1))))
            if err>max(1.5,.02*np.ptp(p[:,0])):continue
            penalty=0.
            if prior:
                diff=R@cv.Rodrigues(prior.rotation)[0].T
                penalty=3*np.linalg.norm(cv.Rodrigues(diff)[0])
            options.append((err+penalty,err,_Pose(r.ravel(),t.ravel())))
        if not options:return None
        options.sort(key=lambda a:a[0])
        _,err,candidate=options[0]
        if len(options)>1 and options[1][0]-options[0][0]<.25:
            diff=cv.Rodrigues(candidate.rotation)[0]@cv.Rodrigues(options[1][2].rotation)[0].T
            if np.linalg.norm(cv.Rodrigues(diff)[0])>.15:return None
        if not self.filter:self.filter=PoseEKF(candidate)
        elif not self.filter.correct(candidate,self.K,max(.8,err)):return None
        self.missed=0
        pose=self.filter.pose
        return [*pose.translation,*pose.rotation,err]
