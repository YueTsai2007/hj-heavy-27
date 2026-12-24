import numpy as np,cv2 as cv
from confirm import Confirmation
from align import Precision
from fusion import Fusion
from bridge import Bridge
from refine import Joint
class Post:
    def __init__(self,fps,mode='balanced'):
        if mode not in ('balanced','accurate','realtime'):raise ValueError(mode)
        self.mode=mode
        self.dt=1/fps
        self.prec=Precision(fps)
        self.fusion=Fusion(fps)
        self.bridge=Bridge()
        self.gate=Confirmation()
        self.joint=Joint() if mode=='accurate' else None
    def step(self,im,p,t,s,dt=None):
        dt=self.dt if dt is None else dt
        if dt>.3:
            self.__init__(1/self.dt,self.mode)
        confirmed=self.gate.update(t)
        if self.mode!='realtime':p=self.prec.step(im,p)
        q=self.fusion.step(im,p,t,s)
        if q is not None and confirmed and self.joint:q=self.joint.step(im,q)
        q,t=self.bridge.step(im,q,t,confirmed,dt)
        return q,t,confirmed
