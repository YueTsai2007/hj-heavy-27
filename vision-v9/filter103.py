"""V9.4 update with per-axis observation standard deviation scaling."""
from fusion94 import np,perf_counter,rot,encode,decode,consensus,advance,delta,classify,norm

def adaptive(d,noise,use_m3t=False):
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
            V=np.diag((sigma*noise[i]*(1 if allowed[i] else 1.6))**2)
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
