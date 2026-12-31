"""Synthetic camera, independent perception and nominal intrinsics."""
from pathlib import Path
import time
import numpy as np
import cv2 as cv
from raster105 import Renderer
from servo10 import D,goal,move,norm,command

X=np.load('points105.npy')
K=np.array([[700.,0,320],[0,700,320],[0,0,1.]])
def frame(renderer,s,slots,exposure=0.,focal=700.,power=None):
    x,y,a=s
    c,b=np.cos(a),np.sin(a)
    m=np.array([[c,b,0,(y+15)/1000],[0,0,1,.05],[b,-c,0,-(x-60)/1000],[0,0,0,1.]])
    view=dict(world_to_camera=m,installed=slots,focal=focal,exposure=exposure,
              powers=[1]*6 if power is None else power)
    return renderer.render(view)[1]

def model(weights):
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    net=YOLO(weights)
    assert list(net.model.model[-1].kpt_shape)==[37,3]
    return net

def predict(net,im):
    res=net.predict(im,imgsz=384,conf=.35,max_det=1,device='cpu',verbose=False)[0]
    if not len(res.boxes):return None
    return res.keypoints.data[0].cpu().numpy().astype(float)
if __name__=='__main__':
    r=Renderer(Path('/dev/shm/mesh'));net=model('../best.pt')
    for i,s in enumerate([goal,[820,80,10*D],[650,0,-8*D],goal]):
        im=frame(r,s,range(1,7) if i!=2 else [],-.7)
        cv.imwrite('/dev/shm/p%d.jpg'%i,im)
        t=time.time();p=predict(net,im)
        print(i,time.time()-t,None if p is None else p[30:].round(2))

def refine(im,p):
    if p is None or np.min(p[30:,2])<.5:return
    # Threshold locally; associate contours by network landmark, not simulator IDs.
    gray=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
    span=norm(p[30,:2]-p[33,:2])
    if span<55:return
    points=[]
    for j in range(6):
        cx,cy=np.rint(p[5*j,:2]).astype(int)
        w=int(span*.28)
        x,y=max(cx-w,0),max(cy-w,0)
        patch=gray[y:cy+w,x:cx+w]
        if patch.size<100 or p[j*5,2]<.42:continue
        center=gray[max(0,cy-2):cy+3,max(0,cx-2):cx+3]
        if center.size==0 or np.median(center)<48:continue
        contours=cv.findContours((patch>max(39,np.median(center)*.56)).astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
        for c in contours:
            m=cv.moments(c)
            if not .006*span**2<m['m00']<.055*span**2:continue
            pos=np.array([x+m['m10']/m['m00'],y+m['m01']/m['m00']])
            if norm(pos-[cx,cy])<.06*span:
                points.append((5*j,pos));break
    if len(points)<3:return
    idx=np.array([j for j,_ in points]+list(range(30,37)))
    uv=np.vstack([*[v for _,v in points],p[30:,:2]])
    return idx,uv

def reproj(s,idx):
    x,y,a=s
    c,b=np.cos(a),np.sin(a)
    u,v,w=X[idx].T
    return 320+700*np.column_stack((y+15+c*u+b*w,v-50))/(x-60-b*u+c*w)[:,None]

def estimate(data):
    if data is None:return
    idx,uv=data
    try:
        ok,r,t=cv.solvePnP(X[idx],uv,K,None,flags=cv.SOLVEPNP_SQPNP)
    except cv.error:return
    if not ok or t[2,0]<200:return
    R=cv.Rodrigues(r)[0]
    s=np.array([t[2,0]+60,t[0,0]-15,np.arctan2(R[0,2],R[2,2])])
    if abs(s[2])>.7:return
    # Roll and pitch constrained by the nominal camera mount. Downweight panel corners.
    for _ in range(5):
        q=reproj(s,idx)
        residual=uv-q
        weight=1/np.sqrt(1+(norm(residual,axis=1)/3)**2)
        weight[-7:-1]*=.24
        J=np.stack([((reproj(s+e,idx)-q)/e[i]).ravel() for i,e in enumerate(np.diag([.1,.1,.0001]))],axis=1)
        W=weight.repeat(2)
        step=np.linalg.lstsq(J*W[:,None],residual.ravel()*W,rcond=None)[0]
        s+=step
        if norm(step)<.02:break
    errors=norm(reproj(s,idx)-uv,axis=1)
    if 350<s[0]<1200 and abs(s[2])<.55 and np.median(errors[:-7])<3 and errors[-1]<6:return s

def effects(im,rng,i,mode):
    if mode==0:return im
    dx,dy=rng.normal(0,.72,2)
    im=cv.warpAffine(im,np.float32([[1,0,dx],[0,1,dy]]),(640,640),borderMode=cv.BORDER_REPLICATE)
    if mode>=2 and 7<=i<=12:
        x=int(640-70*(i-7))
        cv.line(im,(x,655),(x-170,186),(8,10,11),87,cv.LINE_AA)
        cv.line(im,(x-36,655),(x-206,186),(65,72,79),7,cv.LINE_AA)
    if mode>=3 and 14<=i<18:im[:]=12
    im=cv.blur(im,(7 if i<14 else 3,2))
    return cv.imdecode(cv.imencode('.jpg',im,[cv.IMWRITE_JPEG_QUALITY,77])[1],cv.IMREAD_COLOR)
