from extent66 import *
import time
def track(old,im,q):
    corners=q[slots].reshape(-1,2)
    x,y=np.maximum(0,np.floor(corners.min(0)-32).astype(int))
    X,Y=np.ceil(corners.max(0)+32).astype(int)
    old,im=old[y:Y,x:X],im[y:Y,x:X]
    if old.size==0:return
    q=q-[x,y]
    mask=np.zeros_like(old)
    cv.fillConvexPoly(mask,cv.convexHull(np.rint(q[slots].reshape(-1,2)).astype('i')),255)
    cv.fillConvexPoly(mask,np.rint(q[36]+.60*(q[30:36]-q[36])).astype('i'),0)
    p=cv.goodFeaturesToTrack(old,80,.015,3,mask=mask)
    if p is None or len(p)<10:return
    opt=dict(winSize=(15,15),maxLevel=2)
    b,s,_=cv.calcOpticalFlowPyrLK(old,im,p,None,**opt)
    c,t,_=cv.calcOpticalFlowPyrLK(im,old,b,None,**opt)
    good=(s.ravel()*t.ravel()>0)&(norm(c-p,axis=2).ravel()<.75)
    if sum(good)<10:return
    M,inl=cv.estimateAffinePartial2D(p[good],b[good],ransacReprojThreshold=1.6)
    if M is None or inl.sum()<10 or inl.mean()<.68:return
    area=cv.contourArea(cv.convexHull(p[good][inl.ravel()>0]))
    if area<.25*norm(q[30]-q[33])**2 or not .85<norm(M[0,:2])<1.18:return
    M[:,2]+=np.array([x,y])-M[:,:2]@[x,y]
    return M
def run(src,k):
    camera(k);install(extent());cap=cv.VideoCapture(src)
    base={int(r[0]):r[1:] for r in np.genfromtxt(k+'66-soft.csv.gz',delimiter=',',skip_header=1)}
    extra={int(r[0]):r[3:] for r in np.genfromtxt(k+'66-retry.csv',delimiter=',',skip_header=1)}
    allp=base|extra;records=[];lat=[]
    prev=None
    for i in range(int(cap.get(7))):
        assert cap.grab()
        if i not in allp:prev=None;continue
        gray=cv.cvtColor(cap.retrieve()[1],cv.COLOR_BGR2GRAY)
        if prev is not None:
            q=m.project(allp[i-1]);now=m.project(allp[i])
            start=time.perf_counter();M=track(prev,gray,q);lat.append((time.perf_counter()-start)*1000)
            if M is not None:
                err=norm(now-(q@M[:,:2].T+M[:,2]),axis=1)
                records.append([i,i in extra,i-1 in extra,err[36],np.median(err[slots]),*M.ravel()])
        prev=gray
    a=np.array(records)
    print(k,len(base),len(extra),len(a),'latency',np.percentile(lat,[50,95]),'motion p50/p95',np.percentile(a[:,3:5],[50,95],axis=0))
    
    np.savetxt(k+'67-local.csv.gz',a,delimiter=',',fmt='%.6f',header='frame,new,prevnew,center,corner,m00,m01,m02,m10,m11,m12',comments='')
if __name__=='__main__':run(*sys.argv[1:])
