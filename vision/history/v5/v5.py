from bars import bars
from prior import correct
from fusion import *
from fit5 import fit,chamfer
from station_precision import POINTS

class Registration(Fusion):
    def __init__(self,w,h,fps):
        super().__init__(w,h,fps)
        self.output=Fusion(w,h,fps)
        self.bias=[]
    def shoulder(self,g,q):
        p=super().shoulder(g,q)
        if p is not None or self.history or size(q)<.10*g.shape[1]:
            return p
        # New close-range track. Require a long upper boundary and a dark face.
        seed=bars(g,q)
        if seed is None:return
        a=fit(g,seed)
        if a is None or not .72<size(a)/size(q)<1.16:return
        if np.linalg.norm(a[6]-q[6])>.17*size(q):return
        mask=np.zeros_like(g)
        cv.fillConvexPoly(mask,np.int32(.85*a[:6]+.15*a[6]),1)
        pixels=g[mask>0]
        if len(pixels)<.3*size(a)**2 or np.percentile(pixels,75)>28:return
        return a[:7]
    def step(self,f,rows):
        obs=super().step(f,rows)
        if 'pts' not in obs:
            self.output.pose(None)
            if self.last is None:self.bias.clear()
            return obs
        p=np.array(obs['pts'])
        g=cv.cvtColor(f,cv.COLOR_BGR2GRAY)
        a=fit(g,p)
        if a is not None and .72<size(a)/size(p)<1.2 and np.linalg.norm(a[6]-p[6])<.11*size(p):
            b=chamfer(g,a)
            q=.6*a+.4*b
            q=correct(q,self.last,g,self.bias)
            mode='cad'
        else:
            q=p
            mode='fallback'
        return dict(mode=mode,pts=q[:7].tolist(),pose=self.output.pose(q[:7].copy()))
def run(src,cache=None,output="v5.json"):
    cap=cv.VideoCapture(src)
    w,h,fps=[cap.get(i) for i in (3,4,5)]
    if not cap.isOpened():raise FileNotFoundError(src)
    tracker=Registration(w,h,fps)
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
