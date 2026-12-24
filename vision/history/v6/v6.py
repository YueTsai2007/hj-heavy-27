"""Front-face registration from relief lettering and physical plate boundaries."""
import cv2 as cv
import numpy as np
import json,sys
from pathlib import Path
from station_precision import XYZ

def detect(gray,q):
    scale=np.linalg.norm(q[3]-q[0])/200
    if scale<.18:return
    M=np.c_[np.eye(2)*scale,q[6]-160*scale]
    b=cv.warpAffine(gray,M,(321,321),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
    crop=b[113:205,100:299]
    candidates=[]
    for th in (26,30,34,38,42,46):
        mask=cv.morphologyEx(np.uint8(crop>=th),cv.MORPH_CLOSE,np.ones((2,6),np.uint8))
        for cnt in cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
            (x,y),(w,h),a=cv.minAreaRect(cnt)
            if h>w:w,h,a=h,w,a+90
            a=np.deg2rad((a+90)%180-90)
            x+=100;y+=112
            if not(58<w<123 and 3<h<.24*w and abs(a)<.19 and 150<x<235 and 124<y<193):continue
            if cv.contourArea(cnt)<.33*w*h:continue
            candidates.append([x,y,w,a])
    if len(candidates)<2:return
    x,y,w,a=np.median(candidates,axis=0)
    u=np.array([np.cos(a),np.sin(a)])
    v=np.array([-u[1],u[0]])
    # Embossed letters in mesh x = -2.81 .. 62.59 mm; midpoint y ~= 0.82 mm.
    sx=(w+1)/65.4
    c=np.array([x,y])-29.89*sx*u+.82*sx*v
    if np.linalg.norm(c-160)>45:return
    def strip(d,lo,hi):
        pos=c+v*d[:,None,None]+u*np.linspace(lo,hi,41)[None,:,None]
        return cv.remap(b,pos.astype('f'),None,cv.INTER_LINEAR).astype(float)
    d=np.arange(-144,145)
    z=strip(d,-28,28)
    prof=np.median(z,axis=1)
    j=np.where((d< -42*sx)&(d> -86*sx))[0]
    j=j[j>=6]
    if not len(j):return
    top=j[np.argmax((prof[j-5]-prof[j+5])*np.exp(-.5*((d[j]+66*sx)/(14*sx))**2))]
    if prof[top-5]-prof[top+5]<38:return
    if np.median(strip(np.arange(-40,-15),-26,26))>31:return
    near=np.arange(top-5,top+6)
    strength=np.maximum(prof[near-1]-prof[near+1],0)
    edge=np.average(d[near],weights=strength+1e-5)
    sy=(-edge-3)/63.5
    if not .61<sy/sx<1.35:return
    sy=.55*sy+.45*sx
    return (np.array([x,y]),c,u,v,sx,sy,scale,M)
def project(obs):
    xy,c,u,v,sx,sy,scale,M=obs
    return ((XYZ[:,:2]*[sx,-sy])@np.stack([u,v])+c)*scale+M[:,2]

def run(src,cache=None,output='res6.json'):
    from fusion import Fusion
    cap=cv.VideoCapture(src)
    if not cap.isOpened():raise FileNotFoundError(src)
    cv.setNumThreads(1)
    tracker=Fusion(*[cap.get(i) for i in (3,4,5)])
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
        g=cv.cvtColor(f,6)
        for row in rows:
            if row['score']<.25:continue
            obs=detect(g,np.array(row['pts'])[:,:2])
            if obs is None:continue
            p=project(obs)
            from screw import register,rim
            from quality6 import evidence
            p=rim(g,p)
            refined=register(g,p)
            if refined is not None:p=refined
            signals=evidence(g,p)
            if signals[0]<6 or max(signals[1:])<1:continue
            results.append(dict(mode='bolts' if refined is not None else 'relief',pts=p[:7].tolist(),tips=p[7:].tolist(),pose=tracker.pose(p[:7].copy())))
            break
        else:
            tracker.pose(None)
            results.append(dict(mode='lost',pose=None))
    Path(output).write_text(json.dumps(results))
    print(src,len(results),sum('pts' in r for r in results),sum(bool(r['pose']) for r in results))
if __name__=='__main__':run(*sys.argv[1:])
