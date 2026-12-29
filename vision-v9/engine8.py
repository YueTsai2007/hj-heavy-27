"""V8 replay-only. Baseline unchanged. No predicted pose is reported as observed."""
from detect8 import *
import time

def robustfit(z,obj,y):
    z=z.copy()
    for _ in range(5):
        q,J=cv.projectPoints(obj,z[:3],z[3:],m.K,m.D)
        r=y-q[:,0];w=np.repeat(1/np.sqrt(1+(norm(r,axis=1)/3)**2),2)
        z+=np.linalg.lstsq(J[:,:6]*w[:,None],r.ravel()*w,rcond=None)[0]
    return z

def candidates(p,o,prior=None):
    ids=np.r_[30:37,slots[list(o)].flatten()]
    obj=m.X[ids];y=np.vstack([p[30:,:2],*o.values()])
    seeds=[]
    for flag,a,b in [(cv.SOLVEPNP_IPPE,obj[:7],y[:7]),(cv.SOLVEPNP_SQPNP,obj,y)]:
        try:
            _,rs,ts,_=cv.solvePnPGeneric(a,b,m.K,m.D,flags=flag)
            seeds.extend(np.r_[r.ravel(),t.ravel()] for r,t in zip(rs,ts))
        except cv.error:pass
    base=m.solve(p,o)
    if base:seeds.append(base[0])
    if prior is not None:seeds.append(prior)
    result=[]
    for z in seeds:
        if not np.isfinite(z).all() or z[5]<100:continue
        z=robustfit(z,obj,y)
        if not np.isfinite(z).all() or norm(z[:3])>1.4 or z[5]<100:continue
        q=m.project(z);err=norm(q[ids]-y,axis=1)
        cost=np.mean(np.log1p((err/3)**2))
        result.append((cost,z))
    return sorted(result,key=lambda t:t[0])

def panel(im,Q):
    # Independent side contrast on central panel. Avoid text, HUD and extreme corners.
    a=Q[:,30:36];v=np.roll(a,-1,1)-a
    mid=a[:,:,None,:]+np.linspace(.17,.83,11)[None,None,:,None]*v[:,:,None,:]
    n=mid-Q[:,36:37,None,:]
    xy=mid[:,:,:,None]+n[:,:,:,None]*np.array([-.08,-.04,.04,.08])[None,None,None,:,None]
    g=cv.remap(im,xy.reshape(-1,4,2).astype('f'),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    l=np.log(6+g.astype(float)).reshape(len(Q),6,11,4)
    s=np.median(l[...,2:].mean(-1)-l[...,:2].mean(-1),axis=2)
    return np.clip(s,-.15,.55).mean(1),(s>.075).sum(1)

def audit(gray,z):
    q=m.project(z);Q=offsets(q);c=contrast(gray,Q);h,n=panel(gray,Q)
    return c[0],c[0]-max(c[1:]),h[0],n[0],h[0]-max(h[1:])

def retry(p,o,previous,g):
    trials=candidates(p,o,previous)
    if not trials:return None,'no_solution',[]
    cost,z=trials[0]
    if any(v-cost<.08 and norm(x[:3]-z[:3])>.14 for v,x in trials[1:]):return None,'ambiguous',[]
    q=m.project(z);span=norm(q[30]-q[33])
    e=max(norm(q[slots[j]]-a,axis=1).mean() for j,a in o.items())
    c,margin,h,n,hm=audit(g,z)
    stats=[cost,e/span,c,margin,h,n,hm]
    if e>max(2.5,.055*span):return None,'corner',stats
    if norm(q[36]-p[36,:2])>max(2.5,.04*span):return None,'center',stats
    if c<2 or margin<-.13 or n<2 or h<.055:return None,'edge',stats
    if len(o)<3 and (n<4 or margin<0):return None,'sparse',stats
    return z,'observed',stats

def replay(k):
    camera(k);install(extent());cv.setNumThreads(1)
    _,obs=load(k);a=read(k,'68-final.csv.gz');g=read(k,'G.csv')
    state=list(csv.DictReader(gzip.open(k+'69.csv.gz','rt')))
    cap=cv.VideoCapture(source(k));last=None;streak=0;age=9
    with gzip.open(k+'8.csv.gz','wt') as f:
        w=csv.writer(f);w.writerow('frame,state,source,reason,rx,ry,rz,tx,ty,tz,slots,ms,contrast,margin,panel,sides,panel_margin'.split(','))
        for i,r in enumerate(a):
            assert cap.grab()
            o=obs.get(i,{})
            z=r[2:8] if np.isfinite(r[2]) else None
            p=g[i,3:].reshape(37,3)
            b=state[i]['evidence']
            reason=b;src='base' if z is not None else 'none'
            stats=['']*5;start=time.perf_counter()
            if z is not None or (len(o)>=2 and g[i,2]>.35 and np.all(p[30:,2]>.5)):
                im=cap.retrieve()[1]
                start=time.perf_counter()
                gray=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
                if z is None:
                    z,reason,details=retry(p,o,last,gray)
                    if details:stats=details[2:]
                    if z is not None:src='recover'
                    print(k,i,reason,np.round(details,3))
                else:stats=audit(gray,z)
            if z is not None:
                age=0
                good=b=='corroborated'
                streak=streak+1 if good else 0
                status='TRACK' if streak>=2 else ('ACQUIRE' if good else 'DEGRADED')
            else:
                age+=1;streak=0
                status='LOST' if age<=3 else 'SEARCH'
            last=z
            w.writerow([i,status,src,reason,*(z if z is not None else ['']*6),len(o),round(1000*(time.perf_counter()-start),4),*stats])
    assert not cap.grab()
    cap.release()
if __name__=='__main__':
    for k in ['f9e','09d']:replay(k)
