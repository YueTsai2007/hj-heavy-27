"""Pose-only update using signed normal profiles of visible white CAD inlays."""
import cv2 as cv
import numpy as np


class InlayFit:
    def __init__(self, geom, K, D):
        self.K, self.D = np.asarray(K,float), np.asarray(D,float)
        self.keys = geom.keypoints7_mm
        samples = []
        for slot, lamp in geom.inlays.items():
            poly = lamp.polygon_mm
            for a,b in zip(poly,np.roll(poly,-1,axis=0)):
                length = np.linalg.norm(b-a)
                if length < 8:
                    continue
                for u in np.linspace(.1,.9,round(length/4)):
                    samples.append((a+u*(b-a),(b-a)/length,lamp.center_mm,lamp.normal,slot))
        self.xyz,self.tan,self.cent,self.norm,self.ids = map(np.array,zip(*samples))
        self.reset()

    def reset(self):
        self.bias = None

    def project(self,x,xyz):
        return cv.projectPoints(xyz,x[3:],x[:3],self.K,self.D)

    def matches(self,image,x):
        uv,J = self.project(x,self.xyz)
        p = uv[:,0]
        tangent = self.project(x,self.xyz+self.tan)[0][:,0]-p
        n = tangent[:,::-1]*[-1,1]
        n /= np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-8)
        center = self.project(x,self.cent)[0][:,0]
        n *= np.sign(((center-p)*n).sum(1))[:,None]
        view = -cv.Rodrigues(x[3:])[0].T@x[:3]-self.cent
        facing = (view*self.norm).sum(1)>.16*np.linalg.norm(view,axis=1)
        grid = np.arange(-7,8)
        pos = p[:,None]+grid[None,:,None]*n[:,None]
        rgb = cv.remap(image,pos.astype('f'),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
        # Light plastic has positive contrast on the inward normal.
        vals = rgb.astype(float) if rgb.ndim == 2 else rgb.astype(float).mean(2)
        grad = (vals[:,2:]-vals[:,:-2])*.5
        i = np.argmax(grad[:,1:-1]/(1+(grid[2:-2]/4.)**2),axis=1)+1
        k = np.arange(len(i))
        a,b,c = (grad[k,i+j] for j in (-1,0,1))
        offset = grid[i+1]+np.clip(.5*(c-a)/np.maximum(2*b-a-c,1e-5),-.5,.5)
        valid = facing & (b>=a) & (b>=c) & (b>10) & (vals[k,i+2]>48)
        valid &= (p>7).all(1) & (p<np.array(image.shape[1::-1])-7).all(1)
        jac = (J[:,:6].reshape(-1,2,6)*n[:,:,None]).sum(1)
        return valid,jac,offset,n,p

    def update(self,image,row,holdout=0):
        row.update(edge_used=False,edge_slots=[])
        if not row['confirmed'] or row['pose'] is None:
            self.reset()
            return
        x = np.asarray(row['pose'],float)
        good,J,d,n,p = self.matches(image,x)
        slots = [int(s) for s in range(1,7) if s!=holdout and np.sum(good&(self.ids==s))>=6]
        row['edge_slots'] = slots
        use = good & np.isin(self.ids,slots)
        if len(slots)<3 or use.sum()<26:
            self.reset()
            return n,p,d,good
        kp,A = self.project(x,self.keys)
        A = A[:,:6]
        span = np.linalg.norm(kp[3]-kp[0])
        # Robust normal equations with seven-point anchors and rotation prior.
        prior = 2*A.T@A+30*A[-2:].T@A[-2:]+np.diag([2500]*3+[.01,.01,.001])
        step = np.zeros(6)
        for _ in range(3):
            w = use/(1+((J@step-d)/1.7)**2)
            step = np.linalg.solve((J.T*w)@J+prior,(J.T*w)@d)
        if np.max(abs(A@step))>min(3,.022*span) or abs(step[5])>.025*x[2]:
            self.reset()
            return n,p,d,good
        # Filter only the residual correction, never the station trajectory.
        if self.bias is not None:
            old,prev = self.bias
            if np.linalg.norm(prev[3:]-x[3:])<.3 and np.linalg.norm(prev[:3]-x[:3])<.08*x[2]:
                step = .88*old+.12*step
        self.bias = step,x
        y = x+np.roll(step,3)
        if np.sum(np.abs((J@step-d)[use]))<np.sum(abs(d[use])):
            row.update(edge_used=True,pose=y.tolist(),points=self.project(y,self.keys)[0][:,0])
        return n,p,d,good
