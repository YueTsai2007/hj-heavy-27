"""Short, non-authoritative pose propagation. No feedback to the existing tracker."""
from robust69 import *
from local67 import track
from flow69 import recover
import time

def advance(z,old,gray,g,refine):
    q=m.project(z)
    M=track(old,gray,q)
    if M is None and refine==2:M=recover(old,gray,q)
    if M is None:return None
    target=q@M[:,:2].T+M[:,2]
    span=norm(target[30]-target[33])
    # Keep attitude fixed, update camera-frame translation only.
    x=z.copy()
    for _ in range(3):
        uv,J=cv.projectPoints(m.X,x[:3],x[3:],m.K,m.D)
        x[3:]+=np.linalg.lstsq(J[:,3:6],(target-uv[:,0]).ravel(),rcond=None)[0]
    if x[5]<100 or abs(x[5]/z[5]-1)>.08:return None
    p=m.project(x)
    if np.median(norm(p-target,axis=1))>.018*span:return None
    if refine==1:
        axis=np.eye(3)*[.01*span/m.K[0,0],.01*span/m.K[1,1],.014]
        axis[2]=x[3:]/x[5]*.014
        variants=np.tile(x,(7,1))
        variants[1:,3:]+=x[5]*np.vstack([axis,-axis])
        scores=contrast(g,np.array([m.project(v) for v in variants]))
        j=scores.argmax()
        if scores[j]>scores[0]+.12:x=variants[j]
    s=contrast(g,offsets(m.project(x)))
    return x,s[0],s[0]-max(s[1:])

def run(src,k):
    camera(k);install(extent());cv.setNumThreads(1)
    cap=cv.VideoCapture(src)
    a=read(k,'68-final.csv.gz');live=None;sim=None
    rows=[];bench=[];lat=[];prev=None
    for i,r in enumerate(a):
        ok,im=cap.read()
        if not ok:raise ValueError(i)
        gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
        g=cv.max(im[:,:,1],gray)
        if np.isfinite(r[2]):
            live=(i,r[2:8])
            if sim is None or i-sim[0]>3:
                sim=(i,[r[2:8]]*3)
            else:
                first,states=sim
                truth=m.project(r[2:8])
                for j,z in enumerate(states):
                    if z is None:continue
                    start=time.perf_counter()
                    res=advance(z,prev,gray,g,j)
                    lat.append(1000*(time.perf_counter()-start))
                    if res is None:states[j]=None;continue
                    x,s,d=res;states[j]=x
                    err=norm(m.project(x)-truth,axis=1)
                    bench.append([i,j,i-first,s,d,err[36],np.median(err[slots]),norm(truth[30]-truth[33])])
        else:
            sim=None
            if live is not None and i-live[0]<=3:
                first,z=live
                res=advance(z,prev,gray,g,2)
                if res is None:
                    live=None;print('flow rejected',i)
                else:
                    x,s,d=res
                    passed=s>2 and d>-.10
                    live=(first,x) if passed else None
                    rows.append([i,i-first,s,d,int(passed),*x])
                    print('gap',i,round(s,2),round(d,2))
        prev=gray
    assert not cap.grab()
    cap.release()
    np.savetxt(k+'70-gap.csv',rows,delimiter=',',header='frame,age,score,margin,predicted,rx,ry,rz,tx,ty,tz',comments='')
    np.savetxt(k+'70-sim.csv.gz',bench,delimiter=',',header='frame,refine,age,score,margin,center,strip,span',comments='',fmt='%.5f')
    print(k,'ms',np.percentile(lat,[50,95]))
    b=np.array(bench)
    for j in range(3):
        v=b[b[:,1]==j]
        for t in [v,v[(v[:,3]>2)&(v[:,4]>-.1)],v[v[:,7]>140]]:
            if len(t):print(j,len(t),np.percentile(t[:,5:7],[50,95],axis=0).round(3).tolist())
if __name__=='__main__':run(*sys.argv[1:])
