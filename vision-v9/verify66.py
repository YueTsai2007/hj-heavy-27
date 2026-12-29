from hex66 import *
def camera(k):
    w,h=(1280,592) if k=='f9e' else (960,448)
    m.K=np.array([[.75*w,0,w/2],[0,.75*w,h/2],[0,0,1]])
    m.D=np.zeros(5)
def observe(l,r,cut):
    step=max(1,int(round(16/r)))
    a=l.astype(float)
    slope=a[...,2*step:]-a[...,:-2*step]
    bad=(a[...,2*step:]==255)|(a[...,:-2*step]==255)
    t=np.arange(step,33-step)-16
    s=np.where(bad,-100,np.clip(slope,-20,32))/(1+(t/13)**2)
    ix=s.argmax(-1)
    strength=s.max(-1)
    valid=strength>=cut
    offsets=t[ix]*r/16
    result=np.full(6,np.nan)
    for j in range(6):
        v=offsets[j,valid[j]]
        if len(v)<7:continue
        med=np.median(v)
        if sum(abs(v-med)<max(1.3,.27*r))>=7:result[j]=med
    return result
def fit(q,n,offsets,mode):
    v=q[:6]-q[6]
    A=np.c_[n,(n*v).sum(1)]
    ok=np.isfinite(offsets)
    if ok.sum()<3:return np.zeros(3)
    if mode=='scale':return np.r_[0.,0.,np.clip(np.median(offsets[ok]/A[ok,2]),-.055,.055)]
    B=A[ok];y=offsets[ok]
    w=np.ones(len(y))
    for _ in range(3):
        x=np.linalg.solve((B.T*w)@B+np.diag([.8,.8,3000]),(B.T*w)@y)
        w=1/np.maximum(1,abs(B@x-y)/1.3)
    return np.clip(x,[-2,-2,-.05],[2,2,.05])
def process(k):
    camera(k)
    a=np.genfromtxt(k+'65-combined.csv.gz',delimiter=',',skip_header=1)
    with gzip.open(k+'66.bin.gz') as f:l=np.frombuffer(f.read(),'u1').reshape(len(a),6,16,33)
    rows=[]
    for row,im in zip(a,l):
        q=m.project(row[3:9])[30:]
        v=q[:6];d=np.roll(v,-1,axis=0)-v
        n=d[:,[1,0]]*[1,-1]/norm(d,axis=1)[:,None]
        r=np.clip(norm(v[0]-v[3])*.08,5,18)
        off=observe(im,r,6)
        scores=[]
        for j in np.where(np.isfinite(off))[0]:
            other=off.copy();other[j]=np.nan
            if np.isfinite(other).sum()<3:continue
            pred=[0]
            for mode in ['scale','both']:
                x=fit(q,n,other,mode)
                pred.append(n[j]@(x[:2]+x[2]*(q[j]-q[6])))
            scores.append(abs(np.array(pred)-off[j]))
        rows.append([row[0],*off,*(np.mean(scores,0) if scores else [np.nan]*3)])
    a=np.array(rows)
    print(k,'sides',np.bincount(np.isfinite(a[:,1:7]).sum(1)),'offsets',np.nanmedian(a[:,1:7],0),'error',np.nanpercentile(a[:,7:],[50,95],axis=0))
    np.savetxt(k+'66-hex.csv',a,delimiter=',',header='frame,ul,top,ur,lr,bottom,ll,base,scale,shift_scale',comments='',fmt='%.4f')
if __name__=='__main__':
    for k in ['f9e','09d']:process(k)
