"""Replay with an experimental effective corner extent; run in a fresh process."""
import dense65 as d
from scale65 import scaled
import sys
factor=1.1438989050374317
original=d.load
def init(k):
    poses,obs=original(k)
    a=d.np.genfromtxt(k+'G.csv',delimiter=',',skip_header=1)
    out={}
    with d.gzip.open(k+'65-seed.csv.gz','wt') as f:
        w=d.csv.writer(f);w.writerow('frame,rx,ry,rz,tx,ty,tz'.split(','))
        for i in poses:
            fit=d.m.solve(a[i,3:].reshape(37,3),obs.get(i,{}))
            if fit:
                out[i]=fit[0];w.writerow([i,*fit[0].round(6)])
    return out,obs
if __name__=='__main__':
    d.X=d.m.X=scaled(factor)
    d.samples=((1-d.u)*d.X[d.A,None]+d.u*d.X[d.B,None]).reshape(-1,3)
    d.load=init
    d.run(*sys.argv[1:],suffix='-combined')
