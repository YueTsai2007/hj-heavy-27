"""Causal pose filter. No prediction on missing observations."""
from verify66 import *
class Filter:
    def __init__(self,mode):
        self.mode=mode;self.prev=-2
    def update(self,i,z):
        if self.prev+1!=i or self.mode=='raw':
            self.prev=i;self.z=z.copy();return z,1.
        self.prev=i
        old=self.z
        uv=m.project(z);last=m.project(old)
        size=max(20,norm(uv[30]-uv[33]))
        R=cv.Rodrigues(z[:3])[0];B=cv.Rodrigues(old[:3])[0]
        dr=cv.Rodrigues(R@B.T)[0].ravel()
        if self.mode=='fixed':gain=.35
        else:
            ratio=max(norm(uv[36]-last[36])/size,abs(z[5]/old[5]-1),norm(dr)*.32)
            gain=min(1.,.20+ratio*12)
            if self.mode=='bounded':
                gain=max(gain,1-min(.9,.007*size)/max(1e-6,norm(uv[36]-last[36])),1-.012/max(1e-6,norm(dr)),1-.004/max(1e-6,abs(z[5]/old[5]-1)))
        rotation_gain=gain
        if self.mode=='split':
            delta=norm(uv[36]-last[36])
            gain=max(min(1.,.18+12*delta/size),1-min(.85,.007*size)/max(delta,1e-6),1-.004/max(1e-6,abs(z[5]/old[5]-1)))
            rotation_gain=max(min(1.,.2+norm(dr)*4),1-.022/max(1e-6,norm(dr)),gain*.75)
            if delta>.06*size or norm(dr)>.15:rotation_gain=gain=1.
        r=cv.Rodrigues(cv.Rodrigues(dr*rotation_gain)[0]@B)[0].ravel()
        self.z=np.r_[r,old[3:]+gain*(z[3:]-old[3:])]
        return self.z,gain
def evaluate(k):
    camera(k);data=np.genfromtxt(k+'65-combined.csv.gz',delimiter=',',skip_header=1)
    idx=data[:,0].astype(int);raw=data[:,3:9]
    prev=np.diff(idx)==1
    seq=prev[1:]&prev[:-1]
    uv0=np.array([m.project(z) for z in raw])
    for mode in ['raw','fixed','adaptive','bounded','split']:
        tracker=Filter(mode)
        start=time.perf_counter()
        values=[tracker.update(i,z) for i,z in zip(idx,raw)]
        print(k,mode,'us/frame',round(1e6*(time.perf_counter()-start)/len(raw)))
        z=np.array([x[0] for x in values]);uv=np.array([m.project(x) for x in z])
        R=np.array([cv.Rodrigues(x[:3])[0] for x in z])
        step=R[1:]@R[:-1].transpose(0,2,1)
        acc=np.degrees(np.arccos(np.clip((np.sum(step[1:]*step[:-1],axis=(1,2))-1)/2,-1,1)))
        cen=norm(np.diff(uv[:,36],2,axis=0),axis=1)
        pos=norm(uv[:,36]-uv0[:,36],axis=1)
        corners=norm(uv[:,slots]-uv0[:,slots],axis=-1).mean((1,2))
        print('center/rot accel',np.percentile(np.c_[cen,acc][seq],[50,95],axis=0).round(3).tolist(),'shift p95/max',np.percentile(np.c_[pos,corners],[95,100],axis=0).round(3).tolist())
        if mode in ('bounded','split'):
            assert np.allclose(z[np.r_[True,~prev]],raw[np.r_[True,~prev]])
            np.savetxt(k+'66-'+mode+'.csv.gz',np.c_[idx,z,[x[1] for x in values]],delimiter=',',header='frame,rx,ry,rz,tx,ty,tz,gain',comments='',fmt='%.7f')
if __name__=='__main__':
    for k in ['f9e','09d']:evaluate(k)
