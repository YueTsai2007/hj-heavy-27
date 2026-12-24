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
        if not reset:
            pred=motion(self.gray,gray,self.last,self.mask) if w>=75 else None
            step=np.linalg.norm(p[6]-self.raw[6])/w
            # Preserve rapid motion; apply stronger filtering to relative shape.
            alpha=1-(1-np.clip(.33+step*13,.33,1))**self.dt
            beta=1-(1-np.clip(.24+step*4,.24,1))**self.dt
            prior=self.last
            if step<.055 and pred is not None and np.linalg.norm(pred[6]-obs[6])<.06*w:
                prior=pred
                alpha=1-.56**self.dt
                beta=1-.32**self.dt
            center=prior[6]+alpha*(obs[6]-prior[6])
            obs=center+(1-beta)*(prior-prior[6])+beta*(obs-obs[6])
        self.gray=gray
        self.mask=cv.dilate(cv.inRange(im,(90,105,0),(255,255,140)),np.ones((5,5),np.uint8))
        out=fit(obs)
        self.raw,self.width,self.last=p,w,p if out is None else out
        return self.last
