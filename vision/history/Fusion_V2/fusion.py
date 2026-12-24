"""Streaming, camera-independent refinement. No temporal look-ahead."""
import cv2 as cv
import numpy as np
from edges import rectify
from stabilize import fit, motion

class Fusion:
    def __init__(self,fps=30):
        self.dt=30/fps
        self.last=None

    def step(self,im,p,state,score):
        self.edges=0
        self.weight=0.
        if p is None:
            self.last=None
            return None
        w=np.ptp(p[:,0])
        reset=(self.last is None or state=='INIT' or
               np.linalg.norm(p[6]-self.raw[6])>.32*w or
               abs(w/self.width-1)>.24)
        if reset:
            self.correction=np.zeros_like(p,dtype=float)
        target=np.zeros_like(p,dtype=float)
        if w>=53 and state in ('INIT','TRACK','RECOVER'):
            x,y=np.maximum(0,np.floor(p[6]-w).astype(int))
            bgr=im[y:y+int(2*w)+2,x:x+int(2*w)+2]
            if bgr.size:
                gray=cv.cvtColor(bgr,cv.COLOR_BGR2GRAY)
                hud=cv.inRange(bgr,(90,105,0),(255,255,140))
                mask=cv.dilate(hud,np.ones((5,5),np.uint8))==0
                result=rectify(gray,p[:6]-[x,y],mask)
                if result is not None:
                    q,n=result
                    q=fit(q+[x,y])
                    if q is not None and np.linalg.norm(q-p,axis=1).max()<.105*w:
                        self.edges=n
                        self.weight=float(np.clip((n-2)*.16+.15*(1-score),.1,.65))
                        target=(.8*(q[6]-p[6])+.2*(q-p))*self.weight*.38/w
        self.correction+=(target-self.correction)*(1-.72**self.dt)
        obs=p+w*self.correction
        gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
        gain=1.
        if not reset:

            step=np.linalg.norm(p[6]-self.raw[6])/w
            pred=motion(self.gray,gray,self.last,self.mask) if w>=75 and step<.055 else None
            # Preserve rapid motion; apply stronger filtering to relative shape.
            alpha=1-(1-np.clip((.23 if w<75 else .33)+step*15,.33,1))**self.dt
            beta=1-(1-np.clip((.19 if w<75 else .24)+step*5,.24,1))**self.dt
            prior=self.last
            if step<.055 and pred is not None and np.linalg.norm(pred[6]-obs[6])<.06*w:
                prior=pred
                alpha=1-.56**self.dt
                beta=1-.32**self.dt
            # A quiet, textured upper rim permits stronger smoothing. 
            # Translation or changes in exposure immediately release the hold.
            x,y=np.maximum(0,np.rint(self.raw[6]-[.42*w,.85*w]).astype(int))
            area=np.s_[y:y+round(.49*w),x:x+round(.84*w)]
            rim=gray[area]
            if rim.size and step<.035 and rim.std()>14:
                diff=cv.absdiff(self.gray[area],rim)
                change=float(diff.mean())+float(np.mean(diff>12))*20
                if change<3:
                    gain=.48+.52*(change/3)**2
            center=prior[6]+alpha*(obs[6]-prior[6])
            obs=center+(1-beta)*(prior-prior[6])+beta*(obs-obs[6])
        self.gray=gray
        self.mask=cv.dilate(cv.inRange(im,(90,105,0),(255,255,140)),np.ones((5,5),np.uint8))
        out=fit(obs)
        self.raw,self.width,self.last=p,w,p if out is None else out
        result=self.last
        if gain<1:
            delta=self.last-self.output
            # Bound displacement relative to the unmodified online trajectory.
            distance=np.linalg.norm(delta,axis=1).max()
            if distance<1.5:
                scale=(1-gain)*max(0,1-(distance/1.5)**2)
                filtered=fit(self.last-scale*delta)
                if filtered is not None:result=filtered
        self.output=result
        return result
