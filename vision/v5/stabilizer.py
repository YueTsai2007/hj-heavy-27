"""Causal motion compensation for camera-frame [tx,ty,tz,rx,ry,rz]."""
import cv2 as cv
import numpy as np


def motion(previous, current, p):
    c = p[6]
    span = np.linalg.norm(p[3]-p[0])
    if span < 32:
        return None
    h,w = previous.shape
    lo = np.maximum(np.floor(c-1.28*span).astype(int),0)
    hi = np.minimum(np.ceil(c+1.28*span).astype(int),[w,h])
    if np.any(hi-lo<32):
        return None
    area = np.s_[lo[1]:hi[1],lo[0]:hi[0]]
    previous,current = previous[area],current[area]
    h,w = previous.shape
    p,c = p-lo,c-lo
    mask = np.zeros_like(previous)
    for radius, value in ((1.68,255),(.75,0)):
        cv.fillConvexPoly(mask,np.rint(c+radius*(p[:6]-c)).astype('i'),value)
    a = cv.goodFeaturesToTrack(previous,64,.012,max(4,span*.055),mask=mask)
    if a is None or len(a)<8:
        return None
    b,ok,e = cv.calcOpticalFlowPyrLK(previous,current,a,None,maxLevel=2)
    back,rev,_ = cv.calcOpticalFlowPyrLK(current,previous,b,None,maxLevel=2)
    keep = (ok & rev).astype(bool) & (e<22) & (np.linalg.norm(a-back,axis=2)<1.)
    keep &= (b>=0).all(2) & (b<[w,h]).all(2)
    a,b = a[keep],b[keep]
    if len(a)<8:
        return None
    M,inliers = cv.estimateAffinePartial2D(a,b,ransacReprojThreshold=max(1.4,.009*span))
    if M is None or inliers.sum()<max(8,.6*len(a)):
        return None
    support = a[inliers.ravel()>0]
    if np.min(np.ptp(support,axis=0))<.48*span:
        return None
    scale = np.linalg.norm(M[:,0])
    dst = M@np.r_[c,1.]
    if not .86<scale<1.16 or np.linalg.norm(dst-c)>.38*span:
        return None
    return dst+lo,scale,np.arctan2(M[1,0],M[0,0]),int(inliers.sum())


class Stabilizer:
    def __init__(self, xyz, K, D):
        self.xyz,self.K,self.D = xyz,np.asarray(K,float),np.asarray(D,float)
        self.reset()

    def reset(self):
        self.last = None
        self.gap = 0

    def project(self,x):
        return cv.projectPoints(self.xyz,x[3:],x[:3],self.K,self.D)[0][:,0]

    def update(self, image, row):
        row.update(stabilized=False, prediction=None, support=0)
        measured = row['confirmed'] and row['pose'] is not None
        if not measured and (self.last is None or self.gap>=3 or
                             row['state'] not in ('COAST','RECOVER','INIT')):
            self.reset()
            return
        gray = cv.cvtColor(image,cv.COLOR_BGR2GRAY)
        if measured:
            x = np.asarray(row['pose'],float)
        if self.last is not None:
            previous,old,pts = self.last
            flow = motion(previous,gray,pts)
            if flow is None and not measured:
                self.reset()
                return
            if flow is not None:
                uv,s,roll,n = flow
                # Limit high-frequency translation while capping the per-frame correction to 1.2 px.
                delta = uv-pts[6]
                uv -= delta*min(.14,1.2/max(.001,np.linalg.norm(delta)))
                ray = cv.undistortPoints(uv.reshape(1,1,2),self.K,self.D).ravel()
                t = np.r_[ray,1.]*(old[2]/s)
                R = cv.Rodrigues(np.array([0.,0.,roll]))[0] @ cv.Rodrigues(old[3:])[0]
                row['support'] = n
                if not measured:
                    self.gap += 1
                    pred = np.r_[t,cv.Rodrigues(R)[0].ravel()]
                    row['prediction'] = pred.tolist()
                    self.last = gray,pred,self.project(pred)
                    return
                span = np.linalg.norm(pts[3]-pts[0])
                err = np.linalg.norm(self.project(x)[6]-uv)/span
                angle = cv.Rodrigues(cv.Rodrigues(x[3:])[0]@R.T)[0].ravel()
                # Discard history on inconsistent pose or a planar branch flip.
                if err<.09 and abs(x[2]/t[2]-1)<.12 and np.linalg.norm(angle)<.48:
                    gain = np.clip(.19+5*err+.13*self.gap,.19,.92)
                    rot = cv.Rodrigues(gain*angle)[0]@R
                    # Scale from local LK is noisy in slow motion. Preserve
                    # image center while filtering camera depth separately.
                    trans = t+gain*(x[:3]-t)
                    weight = np.clip(.48+12*abs(x[2]/old[2]-1),.48,1.)
                    depth = weight*x[2]+(1-weight)*(.82*old[2]+.18*t[2])
                    x = np.r_[trans*(depth/trans[2]),cv.Rodrigues(rot)[0].ravel()]
                    row.update(pose=x.tolist(),points=self.project(x),stabilized=True)
        self.gap = 0
        self.last = gray,x,self.project(x)
