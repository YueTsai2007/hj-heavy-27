"""Validate all files from the extracted project, independent of the renderer."""
from pathlib import Path
from collections import Counter
import cv2 as cv
import numpy as np
import json,hashlib
ROOT=Path(__file__).resolve().parent
def audit():
    if not __debug__:
        raise RuntimeError("Disable Python -O for validation")
    root=ROOT/'data'
    records=json.loads((root/'audit.json').read_text(encoding='utf8'))
    xyz=np.array([x['xyz_mm'] for x in json.loads((ROOT/'keypoints.json').read_text())],float)
    seen=set()
    splits=Counter()
    background={}
    geometry=set()
    groups=Counter()
    error=0.
    sig=[]
    vis=Counter()
    widths=[]
    inside=0
    for v in records:
        s=v['split']
        groups[v['group']]+=1
        name=str(v['index'])
        file=root/'images'/s/(name+'.jpg')
        h=hashlib.sha256(file.read_bytes()).digest()
        assert h not in seen,file
        seen.add(h)
        gray=cv.imread(str(file),0)
        assert gray.shape==(444,960),file
        a=cv.resize(gray,(16,16),interpolation=cv.INTER_AREA)
        sig.append(np.packbits(a>np.median(a)))
        if 'bg' in v:
            assert background.setdefault(v['bg'],s)==s,file
        txt=(root/'labels'/s/(name+'.txt')).read_text().strip()
        if v['group'] in ['empty','hard_negative']:
            assert not txt,file
            splits[s+' negative']+=1
            continue
        splits[s+' positive']+=1
        label=np.array([float(t) for t in txt.split()])
        assert label.size==26 and label[0]==0,file
        p=label[5:].reshape(7,3)
        assert np.array_equal(p[:,2],[1 if j in v['hidden'] else 2 for j in range(7)]),file
        vis.update(p[:,2].astype(int).tolist())
        assert np.all((p[:,:2]>0)&(p[:,:2]<1)),file
        q=p[:,:2]*[960,444]
        a,b=p[:,:2].min(0),p[:,:2].max(0)
        assert np.allclose(np.r_[(a+b)/2,b-a],label[1:5],rtol=0,atol=1e-7),file
        assert max(v['occlusion_mm'])<=5,file
        assert cv.isContourConvex(q[:6].astype('f')) and cv.pointPolygonTest(q[:6].astype('f'),tuple(q[6]),False)>0,file
        mat=np.array(v['world_to_camera'])
        axes=np.diag([1.,-1,-1])
        R=axes@mat[:3,:3]@np.array([[1.,0,0],[0,0,-1],[0,1,0]])
        f=v['focal']
        K=np.array([[f,0,480],[0,f,222],[0,0,1.]])
        projected=cv.projectPoints(xyz,cv.Rodrigues(R)[0],1000*axes@mat[:3,3],K,None)[0][:,0]
        delta=np.abs(q-projected).max()
        assert delta<.002,(file,delta)
        error=max(error,delta)
        code=tuple(np.round(q.ravel(),1))
        assert code not in geometry,file
        geometry.add(code)
        widths.append(np.ptp(q[:,0]))
        inside+=bool(v.get('cyan',False))
    sig=np.array(sig)
    dist=cv.batchDistance(sig,sig,cv.CV_32S,normType=cv.NORM_HAMMING,K=2)[0][:,1]
    assert dist.min()>=10
    assert len(seen)==len(list(root.glob('images/*/*.jpg')))==len(list(root.glob('labels/*/*.txt')))==5700
    print('Groups',dict(groups),'splits',dict(splits))
    print('Keypoints',sum(vis.values()),'visibility',dict(vis),'max abs reprojection px',error)
    print('Min image hash distance',dist.min(),'cyan overlays on positives',inside)
    print('Face width percentiles',np.percentile(widths,[0,10,50,90,100]))
if __name__=='__main__':
    audit()
