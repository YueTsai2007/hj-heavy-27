from local67 import track
from strict67 import *
import time
def recover(old,im,uv):
    # Match forward from a wider ring. No current pose or predicted displacement.
    center=uv[36]; span=norm(uv[30]-uv[33])
    x,y=np.maximum(0,np.floor(center-1.4*span).astype(int))
    X,Y=np.ceil(center+1.4*span).astype(int)
    a,b=old[y:Y,x:X],im[y:Y,x:X]
    if min(a.shape)<30:return
    mask=np.zeros_like(a)
    c=tuple(np.rint(center-[x,y]).astype('i'))
    cv.circle(mask,c,int(span*.98),255,-1)
    cv.circle(mask,c,int(span*.34),0,-1)
    p=cv.goodFeaturesToTrack(a,140,.008,4,mask=mask)
    if p is None or len(p)<14:return
    opt=dict(winSize=(25,25),maxLevel=3)
    q,s,_=cv.calcOpticalFlowPyrLK(a,b,p,None,**opt)
    r,t,_=cv.calcOpticalFlowPyrLK(b,a,q,None,**opt)
    ok=(s.ravel()*t.ravel()>0)&(norm(p-r,axis=2).ravel()<1.)
    if sum(ok)<14:return
    M,inl=cv.estimateAffinePartial2D(p[ok],q[ok],ransacReprojThreshold=max(1.6,.012*span))
    if M is None or inl.mean()<.65 or inl.sum()<14:return
    hull=cv.convexHull(p[ok][inl.ravel()>0])
    if cv.contourArea(hull)<span*span*.4 or cv.pointPolygonTest(hull,tuple(map(float,c)),False)<0:return
    if not .85<norm(M[0,:2])<1.18:return
    M[:,2]+=np.array([x,y])-M[:,:2]@[x,y]
    return M
def run(src,k):
    camera(k);install(extent());cap=cv.VideoCapture(src)
    poses=read(k,'67-strict.csv.gz');prev=None;records=[]
    for i,r in enumerate(poses):
        assert cap.grab()
        if not np.isfinite(r[2]):prev=None;continue
        im=cv.cvtColor(cap.retrieve()[1],cv.COLOR_BGR2GRAY)
        if prev is not None:
            start=time.perf_counter();M=track(prev,im,q);fallback=M is None
            if fallback:M=recover(prev,im,q)
            if M is not None:records.append([i,int(fallback),1000*(time.perf_counter()-start),*M.ravel()])
        prev=im;q=m.project(r[2:])
    assert len(poses)==cap.get(7)
    a=np.array(records)
    print(k,len(records),sum(a[:,1]),np.percentile(a[:,2],[50,95]))
    np.savetxt(k+'69-flow.csv.gz',a,delimiter=',',fmt='%.7f',header='frame,fallback,ms,a,b,x,c,d,y',comments='')
if __name__=='__main__':run(*sys.argv[1:])
