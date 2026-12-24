"""Omnidirectional docking, millimetres, seconds, radians. No actuator IO."""
import numpy as np
import cv2 as cv
from pose import XYZ

def planar(e):
    x,y,a=e
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s,0,x],[s,c,0,y],[0,0,1,0],[0,0,0,1.]])

def error(T):
    return np.array([*T[:2,3],np.arctan2(T[1,0],T[0,0])])

def rigid(T):
    a=np.asarray(T,float)
    return (a.shape==(4,4) and np.isfinite(a).all() and
            np.allclose(a[3],[0,0,0,1]) and np.linalg.det(a[:3,:3])>.999 and
            np.allclose(a[:3,:3].T@a[:3,:3],np.eye(3),atol=.0001))

def project(T,K,D):
    if np.min((XYZ@T[:3,:3].T+T[:3,3])[:,2])<=1:raise ValueError('behind camera')
    return cv.projectPoints(XYZ,cv.Rodrigues(T[:3,:3])[0],T[:3,3],K,D)[0][:,0]

def teach(samples):
    """Robust average of a stationary, correctly docked reference."""
    samples=np.asarray(samples,float)
    if len(samples)<20 or not all(map(rigid,samples)):raise ValueError('Need 20 valid transforms')
    def mean(group):
        u,_,vt=np.linalg.svd(group[:,:3,:3].mean(0))
        T=np.eye(4)
        T[:3,:3]=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
        T[:3,3]=np.median(group[:,:3,3],axis=0)
        return T
    g=mean(samples)
    keep=[m for m in samples if np.linalg.norm(m[:3,3]-g[:3,3])<12 and
          np.linalg.norm(cv.Rodrigues(m[:3,:3]@g[:3,:3].T)[0])<.035]
    if len(keep)<max(16,.8*len(samples)):raise ValueError('Unstable reference')
    return mean(np.asarray(keep))

class Dock:
    def __init__(self,camera,goal):
        from pose import CalibratedPose
        pose=CalibratedPose(camera,tuple(camera['size']),30)
        if not pose.has_base or not rigid(goal):raise ValueError('Need camera extrinsics and rigid docking reference')
        self.C=np.linalg.inv(pose.T)
        self.K,self.D=pose.K,pose.D
        self.goal=np.array(goal,float)
        self.inv=np.linalg.inv(self.goal)
        self.size=np.array(camera['size'])
        project(self.C@self.goal,self.K,self.D)
        self.last=None
        self.reset()

    def reset(self):
        self.v=np.zeros(3)
        self.count=0
        self.prev=None
        self.since=None
        self.ready=False

    def solve(self,T,points,dt):
        # T_current_station = T_current_goal @ T_goal_station.
        rel=T@self.inv
        e=error(rel)
        if abs(T[2,3]-self.goal[2,3])>60 or rel[2,2]<.94:raise ValueError('plane mismatch')
        prior=None if self.prev is None else error(planar(-self.v*dt)@planar(self.prev))
        if prior is not None:e=prior.copy()
        def pred(u):return project(self.C@planar(u)@self.goal,self.K,self.D)
        step=np.array([.1,.1,.0001])
        for _ in range(8):
            base=pred(e)
            r=(points-base).ravel()
            J=np.stack([((pred(e+d)-base)/s).ravel() for d,s in zip(np.diag(step),step)],1)
            weight=np.minimum(1.,2/np.maximum(.01,abs(r)))
            A=J.T*weight
            H=A@J
            rhs=A@r
            if prior is not None:
                precision=1/(.007+dt*.12)**2
                H[2,2]+=precision
                rhs[2]+=precision*(prior[2]-e[2])
            delta=np.linalg.solve(H,rhs)
            e+=delta
            if np.linalg.norm(delta/step)<.01:break
        residual=np.linalg.norm(points-pred(e),axis=1)
        rms=np.sqrt(np.mean(residual**2))
        sigma=np.sqrt(np.diag(np.linalg.inv(H)))*max(1.,rms)
        if (not np.isfinite(np.r_[e,sigma,rms]).all() or rms>3 or residual.max()>7 or
            np.any(sigma>[50,80,.11]) or np.any(abs(e)>[1700,650,.75])):
            raise ValueError('uncertain geometry')
        return e,float(rms),sigma

    def step(self,result,stamp,now):
        def stop(reason):
            self.reset()
            return dict(state=reason,velocity=[0.,0.,0.],ready=False,error=None)
        if not np.isfinite([stamp,now]).all() or now<stamp or now-stamp>.15:return stop('STALE')
        if self.last is not None and stamp<=self.last:return stop('TIME')
        dt=stamp-self.last if self.last is not None else 0
        self.last=stamp
        if dt>.2:self.reset()
        if not result.get('observed') or not result.get('confirmed'):return stop('LOST')
        T=result.get('T_base_station')
        if T is None or result.get('pose') is None:return stop('NO_POSE')
        p=np.asarray(result.get('points'),float)
        if (not rigid(T) or p.shape!=(7,2) or not np.isfinite(p).all() or
            np.any(p<0) or np.any(p>=self.size) or np.ptp(p[:,0])<45):return stop('INVALID')
        try:e,rms,sigma=self.solve(T,p,dt)
        except (ValueError,cv.error,np.linalg.LinAlgError):return stop('REJECT')
        if self.prev is not None and np.any(abs(self.prev-e)>[25+500*dt,25+500*dt,.055+dt]):
            return stop('JUMP')
        self.prev=e
        self.count+=1
        tol=np.array([10.,8.,np.deg2rad(1.5)])
        if self.count<3:
            state='VERIFY'
        elif np.all(abs(e)<=tol*(1.4 if self.ready else 1)):
            self.v[:]=0
            if self.since is None:self.since=stamp
            self.ready=stamp-self.since>=.4
            state='ALIGNED' if self.ready else 'SETTLE'
        else:
            self.ready=False
            self.since=None
            far=abs(e[1])>75 or abs(e[2])>.15
            state='ALIGN' if far else 'APPROACH'
            goal=np.clip(e*[1.5,1.8,1.8],[-120,-160,-.4],[220,160,.4])
            if far:goal[0]=min(0.,goal[0])
            if np.linalg.norm(e[:2])<85:goal[:2]=goal[:2].clip(-55,55)
            limit=np.array([400,400,1.2])*min(.1,dt)
            self.v+=np.clip(goal-self.v,-limit,limit)
        return dict(state=state,velocity=self.v.tolist(),ready=self.ready,error=e.tolist(),
                    rmse_px=rms,sigma=sigma.tolist(),expires_at=stamp+.15)
