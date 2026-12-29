"""Projective slot association using signed edges. Inputs in original image coordinates."""
from trust93 import np,cv,norm,project
from time import perf_counter
from pathlib import Path
import sys

def measure(gray,poly,span):
    # 6 disjoint CAD quadrilaterals, ordered inner/end/outer/end.
    w,h=gray.shape[::-1]
    visible=((poly>1)&(poly<[w-2,h-2])).all((1,2))
    edge=np.roll(poly,-1,axis=1)-poly
    lengths=norm(edge,axis=2)
    n=np.stack([-edge[:,:,1],edge[:,:,0]],2)/np.maximum(lengths[:,:,None],1e-6)
    mid=poly+edge*.5
    n*=np.sign(((mid-poly.mean(1,keepdims=True))*n).sum(2,keepdims=True))
    step=max(.32,span*.004)
    axis=np.arange(-18,19)
    p=mid[:,:,None,:]+edge[:,:,None,:]*np.linspace(-.32,.32,7)[None,None,:,None]
    xy=p[:,:,:,None,:]+n[:,:,None,None,:]*(axis*step)[None,None,None,:,None]
    lum=cv.remap(gray,xy.reshape(-1,len(axis),2).astype('f'),None,cv.INTER_LINEAR,
                 borderMode=cv.BORDER_REPLICATE).reshape(6,4,7,-1).astype('f')
    # Robust median per side makes isolated HUD lines less influential.
    diff=np.median(lum[:,:,:,:-6]-lum[:,:,:,6:],axis=2)
    u=axis[3:-3]
    score=diff/(1+(u/13)**2)
    peak=score.argmax(2)
    j=np.clip(peak,1,len(u)-2)
    row,side=np.indices(j.shape)
    a,b,c=[score[row,side,j+i] for i in (-1,0,1)]
    distance=step*(u[j]+np.clip(.5*(c-a)/np.maximum(2*b-a-c,.01),-.5,.5))
    strong=(b>=10)&(j==peak)&(lengths>=2)
    weights=np.clip(b/45,0,1)*strong
    M=n.transpose(0,2,1)*weights[:,None,:]
    shift=np.linalg.solve(M@n+np.eye(2)*.01,M@distance[:,:,None])[:,:,0]
    residual=np.abs((n@shift[:,:,None])[:,:,0]-distance)
    err=(residual*weights).sum(1)/np.maximum(weights.sum(1),.01)
    ok=visible & strong[:,0] & strong[:,2] & (strong.sum(1)>=3)
    ok &= (err<max(.95,.012*span)) & (norm(shift,axis=1)<max(2.5,.048*span))
    return np.column_stack([visible,ok,shift,err,b,strong.sum(1)])

def extract(k,root):
    cv.setNumThreads(1)
    d=dict(np.load(k+'93.npz'))
    video=cv.VideoCapture(str(next(Path(root).glob('*/'+k+'*.mp4'))))
    obs=np.full((len(d['z']),6,10),np.nan)
    ms=np.zeros(len(obs))
    for i,z in enumerate(d['z']):
        if not video.grab():raise ValueError((k,i))
        if not np.isfinite(z).all():continue
        im=video.retrieve()[1]
        start=perf_counter()
        gray=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
        q=project(d,z)
        obs[i]=measure(gray,q[d['slots']],norm(q[30]-q[33]))
        ms[i]=(perf_counter()-start)*1000
    assert not video.grab()
    video.release()
    np.savez_compressed(k+'101.npz',obs=obs,ms=ms)
if __name__=='__main__':
    for k in ('f9e','09d'):extract(k,sys.argv[1])
