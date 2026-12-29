"""CAD edge sampling, visibility and multi-scale gradient profiles."""
from partial101 import *
import ctypes as ct,zipfile,io,sys
from pathlib import Path
from time import perf_counter
GRID=np.arange(-20,21)*.005

def mesh(path):
    with zipfile.ZipFile(path) as f:
        for j in range(7):
            with np.load(io.BytesIO(f.read(str(j)+'.npz'))) as z:
                yield np.ascontiguousarray(z['v'][z['i'],:3].reshape(-1,3,3)[:,:,[0,2,1]]*[1000,-1000,1000],dtype='f')

def edges(d):
    groups=[]
    for t in np.load('front91.npz')['faces']:
        v,idx=np.unique(t.reshape(-1,3),axis=0,return_inverse=True)
        idx=idx.reshape(-1,3)
        pairs,c=np.unique(np.sort(np.stack([idx,np.roll(idx,-1,1)],2).reshape(-1,2),1),axis=0,return_counts=True)
        sides=v[pairs[c==1]][:,:,[0,2,1]]*[1000,-1000,1000]
        assert len(sides)==18
        sides=sides[norm(sides[:,1]-sides[:,0],axis=1)>5]
        assert len(sides)==4
        groups.extend(sides)
    panel=d['X'][30:36]
    groups.extend(np.stack([panel,np.roll(panel,-1,axis=0)],axis=1))
    lines=np.array(groups)
    return lines[:,0:1]+(lines[:,1:]-lines[:,0:1])*np.linspace(.09,.91,9)[None,:,None]

def visibility(d,z,points,kit,so):
    lib=ct.CDLL(str(Path(so).resolve()))
    ptr=ct.c_void_p
    lib.setup.argtypes=[ptr,ct.c_int]
    lib.visible.argtypes=[ptr,ptr,ct.c_int,ct.c_float,ptr]
    lib.setup.restype=lib.visible.restype=None
    meshes=list(mesh(kit))
    p=np.ascontiguousarray(points,dtype='f')
    ids=np.flatnonzero(np.isfinite(z).all(1))
    arrays=[]
    for scene in (meshes[0],np.concatenate(meshes[1:])):
        lib.setup(scene.ctypes.data,len(scene))
        mask=np.zeros((len(z),*points.shape[:2]),np.uint8)
        for i in ids:
            origin=np.ascontiguousarray(-rot(z[i,:3]).T@z[i,3:],dtype='f')
            lib.visible(origin.ctypes.data,p.ctypes.data,p.size//3,1.5,mask[i].ctypes.data)
        if arrays:mask &=arrays[0]
        arrays.append(mask)
        print('triangles',len(scene),'visible',mask[ids,:24].mean(),mask[ids,24:].mean(),flush=True)
    assert np.all(arrays[0]>=arrays[1])
    return np.stack(arrays)

def profiles(gray,d,z,points):
    # Exact projection for translation scaled along camera ray. Keep bearing fixed.
    R=rot(z[:3])
    xyz=(points@R.T)[None]+z[3:]/(1+GRID[:,None,None,None])
    uv=xyz@d['K'].T
    xy=uv[...,:2]/uv[...,2:]
    e=xy[:,:,8]-xy[:,:,0]
    n=np.stack([-e[:,:,1],e[:,:,0]],2)/np.maximum(norm(e,axis=2,keepdims=True),1e-6)
    centers=np.repeat(xy[:,:24].reshape(len(GRID),6,36,2).mean(2),4,axis=1)
    center=(d['K']@z[3:])[:2]/z[5]
    centers=np.concatenate([centers,np.broadcast_to(center,(len(GRID),6,2))],axis=1)
    n*=np.sign(((xy[:,:,4]-centers)*n).sum(2,keepdims=True))
    width=norm(xy[20,24,4]-xy[20,27,4])
    dist=np.clip(width*.009,1.1,2.4)
    sample=xy[:,:,:,None,:]+n[:,:,None,None,:]*np.array([-dist,dist])[:,None]
    valid=((sample>0)&(sample<np.array(gray.shape[::-1])-1)).all((3,4))
    v=cv.remap(gray,sample.reshape(-1,2,2).astype('f'),None,cv.INTER_LINEAR).reshape(len(GRID),30,9,2)
    v=np.log(9+v.astype('f'))
    diff=v[...,0]-v[...,1]
    diff[:,24:]*=-1
    diff[~valid]=np.nan
    return diff

def extract(k,root,kit,so):
    d=dict(np.load(k+'93.npz'));z=run(d)[0];points=edges(d)
    vis=visibility(d,z,points,kit,so)
    cap=cv.VideoCapture(str(next(Path(root).glob('*/'+k+'*.mp4'))))
    ids=np.flatnonzero(np.isfinite(z).all(1));data=[];times=[]
    for i,r in enumerate(z):
        assert cap.grab()
        if not np.isfinite(r).all():continue
        im=cap.retrieve()[1];start=perf_counter()
        gray=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
        data.append(profiles(gray,d,r,points).astype('f2'))
        times.append((perf_counter()-start)*1000)
    cap.release()
    np.savez('/dev/shm/'+k+'raw102.npz',ids=ids,vis=vis[:,ids],data=data,ms=times)
if __name__=='__main__':
    cv.setNumThreads(1)
    for k in ['f9e','09d']:extract(k,*sys.argv[1:])
