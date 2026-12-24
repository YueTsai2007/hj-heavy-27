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
        self.T=np.asarray(cfg.get('T_base_camera',np.eye(4)),float)
        self.has_base='T_base_camera' in cfg
        if (self.T.shape!=(4,4) or not np.isfinite(self.T).all() or not np.allclose(self.T[3],[0,0,0,1])
            or not np.allclose(self.T[:3,:3].T@self.T[:3,:3],np.eye(3),atol=.0001)
            or np.linalg.det(self.T[:3,:3])<.999):raise ValueError('Rigid T_base_camera required')
        self.hyp=[]
        self.dt=1/fps
        self.filter=None
        self.missed=0

    def step(self,p,confirmed,sigma=1.):
        self.base=None
        self.cov=None
        if not confirmed or p is None:
            self.filter=None
            self.hyp=[]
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
            if self.hyp:
                penalty+=min(.65*cost+min(1.,2*np.linalg.norm(cv.Rodrigues(R@old.T)[0])) for old,cost in self.hyp)
            options.append((err+penalty,err,_Pose(r.ravel(),t.ravel())))
        if not options:
            self.hyp=[]
            return None
        options.sort(key=lambda a:a[0])
        self.hyp=[(cv.Rodrigues(opt.rotation)[0],cost-options[0][0]) for cost,_,opt in options[:2]]
        _,err,candidate=options[0]
        if len(options)>1 and options[1][0]-options[0][0]<.25:
            diff=cv.Rodrigues(candidate.rotation)[0]@cv.Rodrigues(options[1][2].rotation)[0].T
            if np.linalg.norm(cv.Rodrigues(diff)[0])>.15:return None
        if not self.filter:self.filter=PoseEKF(candidate)
        elif not self.filter.correct(candidate,self.K,max(.8,err,sigma)):return None
        self.missed=0
        pose=self.filter.pose
        self.cov=self.filter.P[:6,:6].copy()
        if self.has_base:
            self.base=self.T@np.vstack([np.column_stack([cv.Rodrigues(pose.rotation)[0],pose.translation]),[0,0,0,1]])
        return [*pose.translation,*pose.rotation,err]
