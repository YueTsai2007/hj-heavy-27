import cv2 as cv,numpy as np,json,copy,sys
from pathlib import Path
from station_precision import ShoulderLocator,XYZ,verified_face
from station_ekf import PoseEKF,_Pose

def size(q):
    return np.linalg.norm(q[0]-q[3])

def move(prev,g,p):
    r=np.linalg.norm(p[0]-p[3])
    mask=np.zeros_like(g)
    cv.circle(mask,tuple(np.int32(p[6])),int(.85*r),255,-1)
    a=cv.goodFeaturesToTrack(prev,120,.004,5,mask=mask)
    if a is None or len(a)<8:return
    b,s,e=cv.calcOpticalFlowPyrLK(prev,g,a,None,winSize=(21,21),maxLevel=3)
    c,t,_=cv.calcOpticalFlowPyrLK(g,prev,b,None,winSize=(21,21),maxLevel=3)
    ok=(s*t>0)&(e<18)&(np.linalg.norm(a-c,axis=2)<1)
    if ok.sum()<8:return
    A,inliers=cv.estimateAffinePartial2D(a[ok],b[ok],ransacReprojThreshold=2)
    if A is None or inliers.sum()<8 or not .82<np.linalg.det(A[:,:2])<1.22:return
    return p@A[:,:2].T+A[:,2]

class Fusion:
    def __init__(self,w,h,fps):
        self.K=np.array([[1.14*w,0,w/2],[0,1.14*w,h/2],[0,0,1.]])
        self.dt=1/fps
        self.reset()
    def reset(self):
        self.history=[]
        self.prev=None
        self.anchor_age=0
        self.last=self.ekf=None
        self.gap=0
        self.pose_gap=0

    def shoulder(self,g,q):
        s=int(2.1*size(q))
        x,y=np.maximum(0,np.int32(q[6]-s/2))
        K=self.K.copy()
        K[:2,2]-=[x,y]
        roi=g[y:y+s,x:x+s]
        obs=ShoulderLocator().locate(roi,K)
        if obs is None:return
        p=obs[0]+[x,y]
        if not .72<size(p)/size(q)<1.24 or np.linalg.norm(p[6]-q[6])>.23*size(q):return
        return verified_face(g,p)[0]

    def pose(self,q):
        if self.ekf:self.ekf.predict(self.dt,None)
        best=None
        if q is not None:
            flip=np.diag([1.,-1.,-1.])
            _,rs,ts,_=cv.solvePnPGeneric(XYZ[:7]@flip,np.ascontiguousarray(q),self.K,None,flags=cv.SOLVEPNP_IPPE)
            for r,t in zip(rs,ts):
                R=cv.Rodrigues(r)[0]@flip
                if t[2,0]<150 or R[2,2]>-.55 or not np.isfinite(R).all():continue
                p=_Pose(cv.Rodrigues(R)[0].ravel(),t.ravel())
                uv=cv.projectPoints(XYZ[:7],p.rotation,t,self.K,None)[0][:,0]
                rms=np.sqrt(np.mean(np.sum((uv-q)**2,axis=1)))
                if not np.isfinite(rms) or rms>np.clip(.055*size(q),3,10):continue
                trial=copy.deepcopy(self.ekf)
                if trial is None:trial=PoseEKF(p)
                elif not trial.correct(p,self.K,2+rms):continue
                cost=rms+.25*(trial.nis or 0)
                if best is None or cost<best[0]:best=cost,trial,rms
        if best:
            _,self.ekf,rms=best
            self.pose_gap=0
            p=self.ekf.pose
            return dict(t=p.translation.tolist(),r=p.rotation.tolist(),fit_px=float(rms))
        self.pose_gap+=1
        if self.pose_gap>3:self.ekf=None

    def step(self,f,rows):
        g=cv.cvtColor(f,cv.COLOR_BGR2GRAY)
        self.anchor_age+=self.dt
        predicted=None
        for row in rows:
            if row['score']<.25:continue
            q=np.array(row['pts'],float)[:,:2]
            if not np.isfinite(q).all() or size(q)<30 or not cv.isContourConvex(q[:6].astype('f')):continue
            if cv.pointPolygonTest(q[:6].astype('f'),tuple(q[6]),False)<0:continue
            if self.last is not None and (np.linalg.norm(q[6]-self.last[6])>.55*size(q) or not .68<size(q)/size(self.last)<1.5):continue
            p=self.shoulder(g,q)
            if p is None and not self.history:
                continue
            if p is None and self.anchor_age>0.35:
                if self.prev is None:continue
                predicted=move(self.prev[0],g,self.prev[1])
                if predicted is None or np.linalg.norm(predicted[6]-q[6])>.24*size(q):continue
            if p is not None:
                self.anchor_age=0
                self.history.append((p-q,size(q)))
                self.history=self.history[-45:]
            if len(self.history)>=4:
                offsets=np.stack([d*np.sqrt(np.clip(size(q)/s,.45,2.5)) for d,s in self.history])
                bias=np.median(offsets,axis=0)
                if np.median(np.linalg.norm(offsets[:,6]-bias[6],axis=1))<.06*size(q):
                    p=q+.6*bias[6]+.4*bias
                    mode='fusion'
                else:mode='geometry' if p is not None else 'yolo'
            else:mode='geometry' if p is not None else 'yolo'
            self.last=q
            self.gap=0
            if p is None:p=q
            # Keep corner shape close to the known planar geometry.
            H=cv.findHomography(XYZ[:7,:2],p)[0]
            if H is not None:
                fit=cv.perspectiveTransform(XYZ[None,:7,:2],H)[0]
                if np.max(np.linalg.norm(fit-p,axis=1))<.12*size(q):
                    p=.4*p+.6*fit
            if self.prev is not None and self.prev[0].shape==g.shape:
                pred=predicted if predicted is not None else move(self.prev[0],g,self.prev[1])
                if pred is not None and np.linalg.norm(pred[6]-p[6])<.12*size(p):
                    p=.48*p+.52*pred
            self.prev=(g,p)
            return dict(mode=mode,pts=p.tolist(),pose=self.pose(p))
        self.prev=None
        self.gap+=1
        self.pose(None)
        if self.gap>3:self.reset()
        return dict(mode='lost',pose=None)

def run(src,cache=None,output="fused.json"):
    cap=cv.VideoCapture(src)
    w,h,fps=[cap.get(i) for i in (3,4,5)]
    if not cap.isOpened():raise FileNotFoundError(src)
    tracker=Fusion(w,h,fps)
    cv.setNumThreads(1)
    if cache:cached=json.load(open(cache))
    else:
        from ultralytics import YOLO
        import torch
        torch.set_num_threads(2)
        model=YOLO(Path(__file__).with_name('best.pt'))
    results=[]
    while True:
        ok,f=cap.read()
        if not ok:break
        if cache:rows=cached[len(results)]
        else:
            r=model.predict(f,imgsz=512,conf=.25,max_det=5,verbose=False)[0]
            rows=[dict(score=float(b[4]),pts=k.tolist()) for b,k in zip(r.boxes.data,r.keypoints.data)]
        results.append(tracker.step(f,rows))
    Path(output).write_text(json.dumps(results))
if __name__=='__main__':run(*sys.argv[1:])
