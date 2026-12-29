"""Extract tagged front faces from the original V6 render kit, in camera convention."""
import numpy as np, zipfile, io,sys
from pathlib import Path
from collections import Counter

def extract(path):
    if Path(path).suffix=='.npz':
        with np.load(path) as data:faces_xyz=data['faces']
    else:
        with zipfile.ZipFile(path) as f, np.load(io.BytesIO(f.read('0.npz'))) as d:
            t=d['v'][d['i']].reshape(-1,3,9)
            faces_xyz=np.stack([t[(t[:,:,6]==-j).all(axis=1),:,:3] for j in range(1,7)])
    assert faces_xyz.shape==(6,16,3,3)
    arr=[]
    for i in range(1,7):
        tri=faces_xyz[i-1][:,:,[0,2,1]]*[1.,-1.,1.]
        v,f=np.unique(tri.reshape(-1,3),axis=0,return_inverse=True)
        f=f.reshape(-1,3)
        assert len(f)==16 and len(v)==18
        n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        n[n[:,2]>0]*=-1
        normal=n.sum(0);normal/=np.linalg.norm(normal)
        flip=np.sum(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])*normal,axis=1)<0
        f[flip]=f[flip,::-1]
        counts=Counter(tuple(sorted((a,b))) for face in f for a,b in zip(face,np.roll(face,-1)))
        edges=[(a,b) for face in f for a,b in zip(face,np.roll(face,-1)) if counts[tuple(sorted((a,b)))]==1]
        assert len(edges)==18
        # Retain front tessellation, add the same synthetic backing as V9.
        faces=[*f,*(f[:,::-1]+18)]
        for a,b in edges:faces.extend([[b,a,a+18],[b,a+18,b+18]])
        assert set(Counter(tuple(sorted((a,b))) for face in faces for a,b in zip(face,np.roll(face,-1))).values())=={2}
        arr.append((np.vstack([v,v-.001*normal]),np.array(faces)))
    return arr
if __name__=='__main__':
    out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
    if (out/'inlays.bin').exists():raise RuntimeError('Use a fresh directory without an old M3T model')
    with (out/'inlays.obj').open('w') as f:
        for j,(v,faces) in enumerate(extract(sys.argv[1])):
            for p in v:print('v',*p,file=f)
            for ids in faces:print('f',*(ids+j*36+1),file=f)
