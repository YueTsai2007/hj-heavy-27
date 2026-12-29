"""Error-state filter with left rotation errors, bearing pixels and log depth."""
from trust93 import *
from time import perf_counter

def rot(x):
    return cv.Rodrigues(x)[0].reshape((3,3) if x.size==3 else (3,))

def encode(K,z):
    u=K@z[3:]
    return rot(z[:3]),np.r_[u[:2]/u[2],np.log(u[2])]

def decode(K,R,p):
    return np.r_[rot(R),np.linalg.solve(K,np.r_[p[:2],1])*np.exp(p[2])]

def delta(a,b):
    return np.r_[rot(a[0]@b[0].T),a[1]-b[1]]

def advance(a,d):
    return rot(d[:3])@a[0],a[1]+d[3:]

def consensus(d,i,y):
    # Highly correlated sources. Bound the correction rather than counting extra measurements.
    a,b=d['prior'][i],d['single'][i]
    if not (a[1]==1 and np.isfinite([a,b]).all() and min(a[-1],b[-1])>0):return y,False
    e=np.stack([delta(encode(d['K'],r[3:]),y) for r in (a,b)])
    if np.max(np.abs(e)/[.04,.04,.025,2.,2.,.02])>1 or norm(e[0,3:5]-e[1,3:5])>1:return y,False
    adj=e.mean(0)*.15
    adj[3:5]=0
    return advance(y,adj),True

def run(d,use_m3t=False):
    states,allowed=classify(d)
    K=d['K'];out=d['z'].copy()
    log=[]
    prev=None
    sigma=np.array([.015,.015,.005,.65,.65,.008])
    for i,(z,o) in enumerate(zip(d['z'],d['obs'])):
        start=perf_counter()
        if states[i]!='TRACK':
            prev=None
            continue
        raw=encode(K,z)
        y,used=consensus(d,i,raw) if use_m3t and allowed[i] else (raw,False)
        nis=0.;status='seed'
        if prev is not None:
            # One step per consecutive source frame. Fine supplies image motion.
            step=vel.copy()
            step[2:]=[o[16],o[13],o[14],-o[15]]
            if norm(step[3:5])<.4 and abs(step[5])<.008:
                step[2:]*=.6
            pred=advance(prev,step)
            F=np.eye(12)
            F[:3,:3]=rot(step[:3])
            F[:2,6:8]=np.eye(2)
            F[6:,6:]*=.6
            motion=min(4,norm(step[3:5])*.28+abs(step[5])*35)
            Q=np.diag(np.r_[sigma*(.27+motion),sigma*.22]**2)
            P=F@P@F.T+Q
            V=np.diag((sigma*(1 if allowed[i] else 1.6))**2)
            S=P[:6,:6]+V
            e=delta(y,pred)
            nis=float(e@np.linalg.solve(S,e))
            if nis<=20:
                G=np.linalg.solve(S,P[:6]).T
                corr=G@e
                est=advance(pred,corr[:6])
                diff=delta(est,raw)
                if norm(diff[3:5])<=min(.85,.009*o[0]) and norm(diff[:3])<.025 and abs(diff[-1])<.012:
                    vel=.6*vel+corr[6:]
                    A=np.eye(12);A[:,:6]-=G
                    P=A@P@A.T+G@V@G.T
                    status='update'
                    out[i]=decode(K,*est)
            if status!='update':
                status='reset'
                allowed[i]=False
        if status!='update':
            est=raw
            vel=np.zeros(6);P=np.diag(np.tile(sigma,2)**2)
        prev=est
        log.append((i,status,nis,int(used),1000*(perf_counter()-start)))
    return out,allowed,log

def metrics(d,out):
    valid=np.isfinite(out).all(1)
    q={i:project(d,out[i]) for i in np.flatnonzero(valid)}
    er=[(norm(q[i][d['slots'][int(j)]].mean(0)-[x,y]),int(i)) for i,j,x,y in d['ref'] if i in q]
    still=[];fast=[];angular=[];depth=[]
    for i in q:
        if i-1 not in q or not np.isfinite(d['flow'][i]).all():continue
        p=q[i-1][36];change=q[i][36]-p
        motion=d['flow'][i].reshape(2,3)@np.r_[p,1]-p
        if norm(motion)<.35:
            still.append(norm(change))
            angular.append(np.degrees(norm(rot(rot(out[i,:3])@rot(out[i-1,:3]).T))))
            depth.append(100*abs(out[i,5]/out[i-1,5]-1))
        if norm(motion)>2:fast.append(norm(change-motion))
    print('ref',len(er),pct([x for x,i in er]),'worst',max(er)[1],'still',pct(still),'fast',pct(fast),'angle',pct(angular),'depth%',pct(depth))

def bench(k):
    d=dict(np.load(k+'93.npz'))
    print(k,'base');metrics(d,d['z'])
    for use in [True,False]:
        out,gate,log=run(d,use)
        print('m3t',use,'used',sum(r[3] for r in log),'pose',sum(gate),'reset',sum(r[1]=='reset' for r in log),'ms',pct([r[-1] for r in log]))
        metrics(d,out)
    with gzip.open(k+'94.csv.gz','wt') as f:
        w=csv.writer(f);w.writerow('frame state nis m3t_attempt ms candidate rx ry rz tx ty tz'.split())
        rows={r[0]:r[1:] for r in log}
        for i,z in enumerate(out):
            w.writerow([i,*rows.get(i,['bypass','','','']),int(gate[i]),*z])
if __name__=='__main__':
    for k in ['f9e','09d']:bench(k)
