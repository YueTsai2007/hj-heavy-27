"""Causal observations. Run from guided with the attachments root as argv[1]."""
from refine92 import Fine,cv,m,camera,install,extent,source,read,offsets,audit
from apply81 import evidence
import numpy as np, time, csv, gzip
from numpy.linalg import norm

def extract(k):
    camera(k); install(extent()); cv.setNumThreads(1)
    cap=cv.VideoCapture(source(k))
    a=read(k,'9lock.csv.gz')
    track=None
    with gzip.open(k+'93obs.csv.gz','wt') as f:
        w=csv.writer(f)
        w.writerow('frame span c d h sides hm region age score margin center scale shape dx dy logscale roll ms'.split())
        for i,r in enumerate(a):
            assert cap.grab() and r[0]==i
            if not r[1] and track is None: continue
            im=cap.retrieve()[1]
            start=time.perf_counter()
            result=track.measure(im) if track else None
            v=np.full(17,np.nan)
            if result:
                p,score,margin=result
                t=p[3]-p[0]
                u=track.q[3]-track.q[0]
                v[8:10]=score,margin
                v[13:]=[* (p[6]-track.center),np.log(norm(t)/norm(u)),np.arctan2(u[0]*t[1]-u[1]*t[0],u@t)]
            if track: v[7]=i-last
            if r[1]:
                gray=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
                q=m.project(r[4:])
                s=evidence(gray,offsets(q))
                span=norm(q[30]-q[33])
                v[:7]=[span,*audit(gray,r[4:]),s[0]-max(s[1:])]
                if result:
                    v[10:13]=norm(p[6]-q[36])/span,abs(np.log(norm(t)/span)),np.max(norm(p-q[30:],axis=1))/span
                track=Fine(im,q[30:]); last=i
            elif not result or i-last>=3: track=None
            w.writerow([i,*np.round(v,7),round(1000*(time.perf_counter()-start),4)])
    assert not cap.grab()
    cap.release()
if __name__=='__main__':
    for k in ('f9e','09d'):extract(k)
