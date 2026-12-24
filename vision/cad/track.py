from station_precision import XYZ
from station_ekf import _Pose
from optimize import *
from v7 import detect
import argparse,time
from collections import Counter
class Tracker:
    def __init__(self,K,dt):
        self.K=K
        self.dt=dt
        self.ekf=None
        self.missed=0
        self.hits=0
        self.degraded=0
    def step(self,frame,rows):
        if self.ekf:self.ekf.predict(self.dt,None)
        g=cv.cvtColor(frame,6)
        best=None
        for row in rows:
            if row['score']<.25:continue
            obs=detect(g,np.array(row['pts'])[:,:2])
            if obs is None:continue
            seed=obs[0][:7].copy()
            for r,t in starts(seed,self.K):
                result=refine(frame,seed,self.K,r,t,'clahe')
                if result is None:continue
                r,t,d=result
                trial=copy.deepcopy(self.ekf)
                if trial is None or self.degraded>=5:trial=PoseEKF(_Pose(r,t))
                elif not trial.correct(_Pose(r,t),self.K,2+d['normal_median']):continue
                cost=d['normal_median']+np.mean(np.linalg.norm(np.array(d['uv'])-seed,axis=1))*.25+.16*(trial.nis or 0)-.018*d['support']
                if best is None or cost<best[0]:best=cost,trial,d,seed
        # No fastener pair: use predicted pose only as a search origin.
        if best is None and self.ekf is not None:
            prior=self.ekf.pose
            seed=project(hex3,prior.rotation,prior.translation,self.K)
            if np.all(seed>=0) and np.all(seed<frame.shape[1::-1]):
                fit=refine(frame,seed,self.K,prior.rotation,prior.translation,'clahe')
                if fit is not None:
                    r,t,d=fit
                    trial=copy.deepcopy(self.ekf)
                    if d['support']>=48 and min(sorted(d['coverage'])[1:])>=16 and d['normal_median']<=2 and trial.correct(_Pose(r,t),self.K,4):
                        d['fallback']=True
                        best=0,trial,d,seed
        if best is None:
            self.missed+=1
            self.hits=0
            if self.missed*self.dt>.14:self.ekf=None
            return dict(state='OCCLUDED' if self.ekf else 'LOST',measured=False)
        cost,self.ekf,d,seed=best
        self.hits+=1
        state='REACQUIRED' if self.missed else 'INIT' if self.hits==1 else 'TRACK'
        if self.degraded and not d.get("fallback"):state="REACQUIRED"
        self.degraded=self.degraded+1 if d.get("fallback") else 0
        if d.get('fallback'):state='DEGRADED'
        d['control_valid']=False  # offline only
        self.missed=0
        p=self.ekf.pose
        pts=project(hex3,p.rotation,p.translation,self.K)
        d.update(state=state,measured=True,r=p.rotation.tolist(),t=p.translation.tolist(),points=pts.tolist(),seed=seed.tolist(),nis=self.ekf.nis)
        return d

def draw(f,row,K):
    if not row['measured']:return f
    r,t=np.array(row['r']),np.array(row['t'])
    dep=mesh.render(f.shape[:2],r,t,K).inverse_depth
    for line in regions:
        uv,ok=visible(line,r,t,K,dep)
        for j in np.flatnonzero(ok & np.roll(ok,1)):
            cv.line(f,tuple(np.rint(uv[j-1]).astype(int)),tuple(np.rint(uv[j]).astype(int)),(25,218,252),1,16)
    p=np.int32(np.rint(project(XYZ,r,t,K)))
    for tip in p[7:]:cv.line(f,p[6],tuple(tip),(35,255,90),1,16)
    return f

def run(path,cache,name,config=None):
    cap=cv.VideoCapture(path)
    if not cap.isOpened():raise ValueError(path)
    w,h,fps=[cap.get(i) for i in (3,4,5)]
    if config:
        cfg=json.load(open(config))
        if cfg['size']!=[w,h] or cache:raise ValueError('Use matching camera resolution and uncached images')
        K=np.array(cfg['K'],float)
    else:K=np.array([[1.14*w,0,w/2],[0,1.14*w,h/2],[0,0,1.]])
    if cache:rows=json.load(open(cache))
    else:
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(2)
        net=YOLO('best.pt')
    tr=Tracker(K,1/fps)
    log=[]
    while True:
        ok,f=cap.read()
        if not ok:break
        start=time.perf_counter()
        if config:f=cv.undistort(f,K,np.array(cfg['dist']))
        if cache:b=rows[len(log)]
        else:
            result=net.predict(f,conf=.25,imgsz=512,max_det=5,verbose=False)[0]
            b=[dict(score=float(box[4]),pts=pts.tolist()) for box,pts in zip(result.boxes.data,result.keypoints.data)]
        d=tr.step(f,b)
        d['ms']=1000*(time.perf_counter()-start)
        log.append(d)
    print(name,Counter(x['state'] for x in log),'median ms',np.median([x['ms'] for x in log]))
    Path(name+'.json').write_text(json.dumps(dict(K=K.tolist(),fps=fps,frames=log)))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('video');a.add_argument('--cache');a.add_argument('--name',default='result');a.add_argument('--camera')
    args=a.parse_args()
    run(args.video,args.cache,args.name,args.camera)
