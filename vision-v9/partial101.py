"""Bounded rigid fit, with independent holdout of each slot for consistency."""
from fusion94 import run,rot,metrics
from trust93 import classify,project,pct,np,cv,norm,gzip,csv
from time import perf_counter

def rigid(d,z,obs,anchor):
    ids=np.flatnonzero(obs[:,1]==1)
    if len(ids)<3:return None
    # Linearize around the V9.4 solution. A correlated panel prior limits drift.
    q,J=cv.projectPoints(d['X'],z[:3],z[3:],d['K'],None)
    q=q[:,0];J=J[:,:6].reshape(-1,2,6)
    s=norm(q[30]-q[33])
    idx=d['slots'][ids]
    A=J[idx].mean(1)
    r=anchor[idx].mean(1)+obs[ids,2:4]-q[idx].mean(1)
    reg=J[30:]*np.array([.52]*6+[2.])[:,None,None]
    prior=reg.reshape(-1,6)
    H=prior.T@prior+np.diag((max(.7,.009*s)/np.array([.03,.03,.015,10,10,.018*z[5]]))**2)
    w=1/(1+(norm(r,axis=1)/max(1.5,.022*s))**2)
    h=A.transpose(0,2,1)*w[:,None,None]
    B=h@A;v=h@r[:,:,None]
    total=H+B.sum(0);rhs=v.sum(0)
    leave=np.linalg.solve(total-B,rhs-v)
    err=norm((A@leave)[:,:,0]-r,axis=1)
    reliable=err<=max(1.85,.026*s)
    if sum(reliable)<3:return None
    keep=ids[reliable]
    # Consistent shifts can fool the leave-one-out fit. Check common translation and scale.
    radial=anchor[d["slots"][keep]].mean(1)-anchor[36]
    radial/=np.maximum(norm(radial,axis=1,keepdims=True),1e-6)
    shifts=obs[keep,2:4]
    if norm(shifts.mean(0))>.018*s or abs(np.mean(np.sum(radial*shifts,axis=1)))>.018*s:return None
    # Reject severely one-sided triples unless the independent panel is strong.
    step=np.linalg.solve(H+B[reliable].sum(0),v[reliable].sum(0)).ravel()
    candidate=z+step
    new=project(d,candidate)
    drift=norm(new[36]-q[36])
    if drift>max(.55,.005*s) or norm(step[:3])>.03 or abs(step[5])>.016*z[5]:return None
    return candidate,keep,float(np.median(err[reliable])/s),drift

def verify(fit,rim,span):
    if fit is None:return False
    y,keep,err,drift=fit
    if len(keep)>=4:return err<=.022
    sides=(abs(rim[:,0])<=.037)&(rim[:,1]>.18)
    return span>=100 and sides.sum()>=3 and err<.016 and drift/span<.004

def combine(d,o,rim,apply=False):
    base,legacy,logs=run(d)
    state,_=classify(d)
    reset={i for i,status,*_ in logs if status=='reset'}
    out=base.copy();gate=legacy.copy()
    info=np.zeros((len(out),5))
    streak=0
    for i,z in enumerate(base):
        if state[i]!='TRACK' or i in reset:
            streak=0;continue
        start=perf_counter()
        fit=rigid(d,z,o[i],project(d,d['z'][i]))
        if fit is None:
            streak=0;continue
        y,keep,err,drift=fit
        span=d['obs'][i,0]
        mask=sum(1<<int(j) for j in keep)
        clean=verify(fit,rim[i],span)
        streak=streak+1 if clean else 0
        if apply and clean and span>=90:
            out[i]=y
        if streak>=(3 if len(keep)==3 else 2) and d['obs'][i,10]<.008 and d['obs'][i,6]>0:
            old=out[i-1]
            da=norm(rot(rot(out[i,:3])@rot(old[:3]).T))
            dz=abs(np.log(out[i,5]/old[5])+d['obs'][i,15])
            if da<.045 and dz<.022:gate[i]=True
        info[i]=mask,err,drift,streak,(perf_counter()-start)*1000
    return base,legacy,out,gate,info

def bench(k):
    d=dict(np.load(k+'93.npz'));a=np.load(k+'101.npz')
    o=a['obs']
    base,legacy,out,gate,info=combine(d,o,np.load(k+'rim101.npz')['rim'])
    assert not np.any(gate&~np.isfinite(out).all(1))
    print(k,'baseline/new',sum(legacy),sum(gate),'added by reliable count',np.bincount([int(i).bit_count() for i in info[gate&~legacy,0]],minlength=7))
    print('edge ms',pct(a['ms'][a['ms']>0]),'accepted fit ms',pct(info[info[:,0]>0,-1]))
    for z in (base,out):metrics(d,z)
    for g in (legacy,gate):
        waits=[]
        for i in ([260,473,524] if k=='f9e' else [429,432]):
            stop=next((j for j in range(i,len(g)) if not np.isfinite(z[j,0])),len(g))
            ok=np.flatnonzero(g[i:stop])
            waits.append(int(ok[0]) if len(ok) else None)
        runs=np.flatnonzero(np.diff(np.r_[False,g,False])).reshape(-1,2)
        print('wait',waits,'runs',len(runs),'length median/max',np.median(np.diff(runs)),np.max(np.diff(runs)))
    ref=[]
    for i,j,x,y in d['ref']:
        i,j=int(i),int(j)
        if gate[i] and not legacy[i]:
            ref.append([i,*[norm(project(d,t[i])[d['slots'][j]].mean(0)-[x,y]) for t in (base,out)]])
    print('added reviews',len(ref),'worst',sorted(ref,key=lambda r:-r[2])[:3])
    with gzip.open(k+'101.csv.gz','wt') as f:
        w=csv.writer(f);w.writerow('frame legacy candidate visible_mask measured_mask reliable_mask heldout drift streak ms rx ry rz tx ty tz'.split())
        for i,z in enumerate(out):
            masks=[sum(1<<j for j in np.flatnonzero(o[i,:,c]==1)) for c in (0,1)]
            w.writerow([i,int(legacy[i]),int(gate[i]),*masks,*info[i],*z])
if __name__=='__main__':
    for k in ['f9e','09d']:bench(k)
