"""Online re-detection using the last confirmed panel, independent of the main search."""
import numpy as np,cv2 as cv
from dynamic import fit,evidence,window
from stabilize import motion

def patch(gray,p):
    w=np.ptp(p[:,0])
    return cv.resize(cv.getRectSubPix(gray,(round(w*1.75),round(w*1.6)),tuple(p[6])),(84,76))

def similarity(a,b):
    # Allow a few pixels of crop error. Exclude the horizontal middle strip.
    v=[]
    for y in [6,49]:
        v.append(cv.minMaxLoc(cv.matchTemplate(b[y-5:y+26],a[y:y+21,7:-7],cv.TM_CCOEFF_NORMED))[1])
    return float(np.mean(v))

def register(prev,gray,last):
    # Template on the upper housing. Motion may exceed LK capture range.
    w=np.ptp(last[:,0])
    r=min(2.,86/w)
    cx,cy=last[6]
    origin=np.array([cx,cy])-[0,.37*w]
    size=np.int32(np.array([1.5,.95])*w)
    radius=int(.57*w)
    templ=cv.getRectSubPix(prev,tuple(size),tuple(origin))
    region=cv.getRectSubPix(gray,tuple(size+2*radius),tuple(origin))
    dims=lambda a:cv.resize(a,None,fx=r,fy=r)
    a,b=dims(templ),dims(region)
    _,score,_,loc=cv.minMaxLoc(cv.matchTemplate(b,a,cv.TM_CCOEFF_NORMED))
    shift=(np.array(loc)-(np.array(b.shape[::-1])-a.shape[::-1])/2)/r
    return last+shift,score

class Recovery:
    def __init__(self,net,fps):
        self.net=net
        self.fps=fps
        self.prev=None
        self.last=None
        self.verified=False
        self.gap=self.missing=0
        self.anchor=None
    def step(self,im,p,state,score,box):
        raw=(p,state,score,box)
        if p is None and self.last is None:return raw
        gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
        def store(q):
            self.prev=gray
            self.last=q
            self.mask=cv.dilate(cv.inRange(im,(95,105,0),(255,255,135)),np.ones((5,5),'uint8'))
        if p is not None and state in ('TRACK','INIT'):
            if state=='TRACK':self.verified=True
            self.missing=self.gap=0
            self.anchor=patch(gray,p)
            store(p)
            return raw
        if not self.verified or self.last is None:
            self.last=None
            return raw
        self.gap+=1
        w=np.ptp(self.last[:,0])
        pred=motion(self.prev,gray,self.last,self.mask)
        shifted,corr=register(self.prev,gray,self.last)
        agrees=pred is not None and np.linalg.norm(pred[6]-shifted[6])<max(3,.095*w)
        ref=pred if agrees else shifted if corr>.62 else self.last
        pred=pred if agrees else None
        if self.gap>round(1.25*self.fps):
            self.last=None;self.verified=False
            return raw
        old=patch(self.prev,self.last)
        for scale,res in [(3.1,384),(4.7,448)]:
            roi=window(im.shape,ref[6],w*scale)
            s,obs=self.net.detect(im,roi,res)
            if s<.35:continue
            q=fit(obs)
            if q is None:continue
            if not .64<np.ptp(q[:,0])/w<1.48:continue
            if np.linalg.norm(q[6]-ref[6])>w*(.28 if pred is not None else .63):continue
            sim=similarity(old,patch(gray,q))
            if not evidence(im,q) or sim<(.23 if pred is None else .13):continue
            if pred is not None:q=fit(pred*.72+q*.28)
            if q is None:continue
            self.anchor=patch(gray,q)
            self.missing=0
            store(q)
            return q,'RECOVER',s,roi
        self.missing+=1
        match=similarity(self.anchor,patch(gray,ref))
        support=similarity(old,patch(gray,ref))
        if (self.missing<=round(.5*self.fps) and corr>.74 and match>.47
            and support>.59 and (agrees or corr>.92) and evidence(im,ref)):
            store(ref)
            return ref,'TEMPLATE',0,window(im.shape,ref[6],w*3)
        if corr>.7 and match>.32:
            store(ref)
        if self.missing>=round(.72*self.fps):
            self.last=None
            self.verified=False
        return raw
