"""Short, non-confirming recovery from a verified housing keyframe."""
import cv2 as cv,numpy as np
from stabilize import fit

class Bridge:
    def __init__(self):
        self.age=1.
        self.keys=[]
    def step(self,im,p,state,confirmed,dt):
        self.age+=dt
        # Allow re-lock only near an already verified target. Never promote the result.
        if state in ('INIT','RECOVER') and self.keys and self.age<.3 and p is not None:
            ref=self.keys[0][1]
            if np.linalg.norm(p[6]-ref[6])<.38*np.ptp(ref[:,0]):confirmed=True
            else:self.keys.clear();self.age=1.
        if not confirmed and (p is not None or self.age>.30001 or not self.keys):
            return p,state
        gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
        if confirmed:
            w=np.ptp(p[:,0])
            mask=np.zeros_like(gray)
            for k,v in ((1.8,255),(.87,0)):
                cv.fillConvexPoly(mask,np.int32(p[6]+k*(p[:6]-p[6])),v)
            hsv=cv.cvtColor(im,cv.COLOR_BGR2HSV)
            mask[(hsv[:,:,1]>95)&(hsv[:,:,2]>130)]=0
            # Exclude high-frequency text and fixed overlay lines.
            size=max(3,round(.045*w))|1
            bright=cv.morphologyEx((gray>48).astype(np.uint8),cv.MORPH_OPEN,np.ones((size,size),np.uint8))
            mask[cv.dilate(bright,np.ones((size,size),np.uint8))==0]=0
            x0,y0=np.maximum(0,np.int32(p[6]-1.2*w))
            area=np.s_[y0:y0+int(2.4*w),x0:x0+int(2.4*w)]
            xy=cv.goodFeaturesToTrack(gray[area],85,.009,max(3,w*.031),mask=mask[area])
            if xy is not None:xy+=np.float32([x0,y0])
            if xy is not None and len(xy)>=10:
                if self.age>.3:self.keys.clear()
                self.keys=[(gray,p.copy(),xy)]+self.keys[:2]
                self.age=0.
            return p,state
        for old,base,x in self.keys[::2]:
            w=np.ptp(base[:,0])
            opts=dict(winSize=(23,23),maxLevel=3)
            y,s,e=cv.calcOpticalFlowPyrLK(old,gray,x,None,**opts)
            back,b,_=cv.calcOpticalFlowPyrLK(gray,old,y,None,**opts)
            keep=(s*b).ravel().astype(bool)&(e.ravel()<28)&(np.linalg.norm((back-x)[:,0],axis=1)<1.6)
            if keep.sum()<9:continue
            a,c=x[keep,0],y[keep,0]
            choices=[]
            for j,fun in enumerate([cv.estimateAffinePartial2D,cv.estimateAffine2D,cv.findHomography]):
                if j==2 and len(a)<15:continue
                M,m=fun(a,c,cv.USAC_MAGSAC,3.) if j==2 else fun(a,c,ransacReprojThreshold=3.)
                if M is None or m.sum()<max(8,.55*len(a)):continue
                if j<2:M=np.vstack([M,[0,0,1]])
                if cv.contourArea(cv.convexHull(a[m.ravel()>0]))<.15*w*w:continue
                q=fit(cv.perspectiveTransform(base[None],M)[0])
                if q is None or not .7<np.ptp(q[:,0])/w<1.36 or np.linalg.norm(q[6]-base[6])>.76*w:continue
                residual=np.linalg.norm(cv.perspectiveTransform(a[None],M)[0]-c,axis=1)
                choices.append((np.minimum(residual,5).mean()+.24*j,q))
            if choices:
                loss,q=min(choices,key=lambda v:v[0])
                if loss<2.4:return q,'COAST'
        return p,state
