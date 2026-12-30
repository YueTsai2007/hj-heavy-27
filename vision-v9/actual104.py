"""Real-video repeatability only. No frame is considered the physical docking goal."""
import numpy as np
from numpy.linalg import norm
from trust93 import project

def freeze(k):
    d=dict(np.load(k+'93.npz'))
    o=np.load(k+'101.npz')['obs']
    g=np.genfromtxt(k+'G.csv',delimiter=',',skip_header=1)
    assert np.array_equal(g[:,0],np.arange(len(o)))
    points=g[:,3:].reshape(-1,37,3)[:,30:]
    panel=np.where(points[:,:,2:3]>.55,points[:,:,:2],np.nan)
    slots=np.full((len(o),6,2),np.nan)
    for i in np.where(np.isfinite(d['z'][:,0]))[0]:
        m=o[i,:,1]==1
        slots[i,m]=project(d,d['z'][i])[d['slots'][m]].mean(1)+o[i,m,2:4]
    np.savez_compressed(k+'pixels104.npz',panel=panel,slots=slots)

def compare(a,b):
    # Return independent pixel-error terms and yaw-sensitive left/right asymmetry.
    if not np.isfinite([a[:7],b[:7]]).all():return
    ok=np.isfinite(a[7:]+b[7:]).all(1)
    if ok.sum()<3:return
    def lengths(x):return norm(x[:6]-x[6],axis=1)
    r=lengths(a)/lengths(b)
    return [norm(a[6]-b[6]),np.sqrt(np.mean(norm(a[:6]-b[:6],axis=1)**2)),
            np.median(norm(a[7:][ok]-b[7:][ok],axis=1)),np.median(r)-1,
            np.mean(r[2:5])-np.mean(r[[0,1,5]]),ok.sum()]

def audit(k):
    d=np.load(k+'pixels104.npz')
    p=np.concatenate([d['panel'],d['slots']],axis=1)
    gate=np.load(k+'trace104.npz')['strict']
    records=[]
    for i in range(1,len(p)):
        if not (gate[i] and gate[i-1]):continue
        row=compare(p[i],p[i-1])
        if row is not None:records.append([i,*row])
    a=np.array(records)
    np.savetxt(k+'actual104.csv',a,fmt='%.6f',delimiter=',',header='frame,center_px,corner_rms_px,slot_px,scale_delta,asymmetry,common',comments='')
    print(k,'adjacent',sum(gate[1:]&gate[:-1]),'measured',len(a),'p50 p95',np.percentile(abs(a[:,1:]),[50,95],axis=0).round(4))
if __name__=='__main__':
    import sys
    for k in ['f9e','09d']:
        if '--freeze' in sys.argv:freeze(k)
        audit(k)
