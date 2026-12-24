"""Panel geometry using paired fasteners, upper rim and two diagonal ribs."""
import json,sys
from pathlib import Path
import numpy as np, cv2 as cv
from station_precision import XYZ
from fusion import Fusion
cv.setNumThreads(1)
lut=np.uint8(255*np.log1p(np.arange(256)/4)/np.log1p(255/4))
clahe=cv.createCLAHE(2.,(6,6))
def enhance(b):
    smooth=cv.bilateralFilter(b,5,6,2)
    return clahe.apply(cv.LUT(smooth,lut))

def detect(g,q,method='full'):
    s=np.linalg.norm(q[3]-q[0])/200
    if s<.18:return
    M=np.c_[np.eye(2)*s,q[6]-160*s]
    b=cv.warpAffine(g,M,(321,321),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
    # Ignore the full horizontal centre band on the right.
    b[135:186,124:]=10
    f=enhance(b) if method=='full' else (cv.LUT(b,lut) if method=='log' else b)
    # Bright compact screws, suppress broad metal and compression noise.
    a=cv.GaussianBlur(b.astype('f'),(5,5),1)
    dog=a-cv.GaussianBlur(a,(19,19),4)
    keep=(dog==cv.dilate(dog,np.ones((9,9),'uint8')))&(dog>10)&(a>34)
    y,x=np.where(keep)
    peaks=[]
    for i,j in zip(x,y):
        if not (65<j<140 and 54<i<260):continue
        surround=a[j-7:j+8,i-7:i+8]
        if np.median(surround)>47:continue
        peaks.append((i,j,dog[j,i]))
    best=None
    for x,y,r in peaks:
        for X,Y,R in peaks:
            if not(92<X-x<162 and abs(Y-y)<15 and abs((x+X)/2-160)<41):continue
            score=min(r,65)+min(R,65)-.08*(Y-y-3)**2-.022*(X-x-124)**2-.05*((Y+y)/2-110)**2
            if best is None or score>best[0]:best=score,np.array([x,y]),np.array([X,Y])
    if not best:return
    _,l,r=best
    d=r-l
    u=d/np.linalg.norm(d)
    v=np.array([-u[1],u[0]])
    w=np.linalg.norm(d)/91.2
    c=(l+r)*.5+v*37.46*w
    # verify top plane and dark recess
    def profile(t):
        xy=c+w*(t[:,None,None]*v+np.linspace(-20,20,35)[None,:,None]*u)
        return np.median(cv.remap(b,xy.astype('f'),None,cv.INTER_LINEAR),axis=1)
    z=profile(np.arange(-90,-14))
    edge=z[:-6]-z[6:]
    j=np.argmax(edge[:42])
    if edge[j]<35 or np.median(z[-15:])>34:return
    h=(87-j-2)/63.5
    if not .78<h<1.18 or np.median(z[-15:])>17:return
    # align the two diagonal raised strips against local flanks
    matrix=np.stack([u,v])
    pts=(XYZ[:,:2]*[1,-(.5+.5*h)])@matrix
    shifts=np.arange(-13,14)
    normals=[];offsets=[];strength=[]
    for t in pts[8:10]:
        normal=np.array([-t[1],t[0]])/np.linalg.norm(t)
        xy=c+w*(np.linspace(.52,.88,24)[:,None,None]*t+shifts[None,:,None]*normal)
        b1=cv.remap(f,xy.astype('f'),None,cv.INTER_LINEAR).astype(float)
        contrast=b1[:,8:-8]-.5*(b1[:,:-16]+b1[:,16:])
        values=np.median(contrast,axis=0)
        idx=values.argmax()
        strength.append(float(values[idx]))
        normals.append(normal);offsets.append(shifts[idx+8])
    if max(strength)<(5 if method=="full" else 1):return
    delta=np.linalg.solve(normals,offsets)
    shift=np.clip(delta,-5,5)*.55
    p=(pts+shift)*w+c
    # Anchor the upper corners to the measured fasteners.
    src=np.vstack([XYZ[:7,:2],np.tile([[-45.83,36.54],[45.37,38.38]],(6,1))])
    dst=np.vstack([p[:7],np.tile([l,r],(6,1))])
    H=cv.findHomography(src,dst)[0]
    if H is None:return
    p=cv.perspectiveTransform(XYZ[None,:,:2],H)[0]
    return p*s+M[:,2],strength+[float(z[max(0,j-6):j+1].mean()),float(np.median(z[-15:])),float(h),float(best[0])]

def run(src,cache=None,output='res7.json',mask=False,method='full'):
    cap=cv.VideoCapture(src)
    if not cap.isOpened():raise FileNotFoundError(src)
    tracker=Fusion(*[cap.get(i) for i in (3,4,5)])
    if cache:cached=json.load(open(cache))
    else:
        from ultralytics import YOLO
        import torch
        torch.set_num_threads(2)
        model=YOLO(Path(__file__).with_name('best.pt'))
    if mask:boxes=json.load(open('best.json'))
    results=[]
    while True:
        ok,f=cap.read()
        if not ok:break
        i=len(results)
        if mask:
            q=np.array(boxes[i][0]['pts'])[:,:2]
            x,y=q[6];s=np.linalg.norm(q[3]-q[0])
            cv.rectangle(f,(int(x-.18*s),int(y-.12*s)),(int(x+.57*s),int(y+.13*s)),(10,10,10),-1)
        if cache:rows=cached[i]
        else:
            r=model.predict(f,imgsz=512,conf=.25,max_det=5,verbose=False)[0]
            rows=[dict(score=float(b[4]),pts=k.tolist()) for b,k in zip(r.boxes.data,r.keypoints.data)]
        g=cv.cvtColor(f,6)
        for row in rows:
            if row['score']<.25:continue
            obs=detect(g,np.array(row['pts'])[:,:2],method)
            if obs is None:continue
            p,t=obs
            results.append(dict(pts=p[:7].tolist(),tips=p[7:].tolist(),quality=t,pose=tracker.pose(p[:7].copy())))
            break
        else:
            tracker.pose(None)
            results.append(dict(pose=None))
    Path(output).write_text(json.dumps(results))
    print(src,method,len(results),sum('pts' in r for r in results),sum(bool(r['pose']) for r in results))
if __name__=='__main__':run(*sys.argv[1:])
