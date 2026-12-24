"""Run from project root with PYTHONPATH set to the repository root."""
from pathlib import Path
import cv2 as cv
import numpy as np
import sys
from vision.v4.cad_model import load_station_geometry
from vision.v5.subpixel import InlayFit
cv.setNumThreads(1)

def read(path):
    result=[]
    for i,line in enumerate(open(path)):
        a=np.fromstring(line,sep=' ')
        assert a[0]==i and len(a) in (1,18)
        result.append(a if len(a)==18 else np.full(18,np.nan))
    return np.array(result)

for filename in sys.argv[1:]:
    tag=Path(filename).stem[:3]
    fx,fy,x,y,*d=map(float,open(tag+'.obs').readline().split())
    fit=InlayFit(load_station_geometry(),[[fx,0,x],[0,fy,y],[0,0,1]],d)
    raw,hold=read(tag+'.dat'),read(tag+'--hold.dat')
    assert len(raw)==len(hold)
    cap=cv.VideoCapture(filename)
    centers=np.full((2,len(raw),2),np.nan)
    valid=np.isfinite(raw[:,1])
    distances=[]
    for i,(a,b) in enumerate(zip(raw,hold)):
        assert cap.grab()
        if not valid[i]: continue
        assert np.allclose(a[6:12],b[6:12])
        ok,im=cap.retrieve()
        assert ok
        orig=a[6:12]
        centers[:,i]=[fit.project(p,fit.keys)[0][6,0] for p in (orig,a[12:])]
        good,_,offset,n,p=fit.matches(im,orig)
        good &= fit.ids==i%6+1
        shift=fit.project(b[12:],fit.xyz)[0][:,0]-p
        distances.extend(zip(abs(offset[good]),abs((offset-(shift*n).sum(1))[good])))
    assert not cap.grab()
    cap.release()
    print(tag,len(raw),'pose/refined/multi',valid.sum(),sum(raw[:,2]>0),sum(raw[:,2]>1))
    print('ms p50/p95',np.percentile(raw[valid,1]/1000,[50,95]))
    print('holdout n/mean px',len(distances),np.mean(distances,axis=0))
    print('center d2 p50/p95',np.nanpercentile(np.linalg.norm(np.diff(centers,2,axis=1),axis=2),[50,95],axis=1))
