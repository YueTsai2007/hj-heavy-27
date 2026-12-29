"""Offline V10.3. Pose alternatives are proposals, never a control authorization."""
from observe103 import *
from scale102 import estimate,pct,csv,gzip
from fusion94 import metrics,project
from filter103 import adaptive

def choose(scores,index=10):
    # A local grid spans ±12° about the supplied hypothesis. Suppress single-slot wins.
    s=scores[index-6:index+7]
    diff=s[:,:6]-s[6,:6]
    robust=np.sort(diff,axis=1)[:,1:5].mean(1)
    gain=robust+.12*(s[:,6]-s[6,6])
    j=int(np.argmax(gain))
    votes=int((diff[j]>.025).sum())
    strong=gain[j]>.035 and votes>=3 and (diff[j]<-.12).sum()<=1
    return (j-6)*2 if strong else 0,gain[j],votes

def correction(s,index=10):
    c=choose(s,index)[0]
    diff=s[index+c//2,:6]-s[index,:6]
    if abs(c)>=4 and sum(diff>.02)>=4 and min(diff)>-.095:return c
    return 0

def guarded_pose(seed,scores,eligible):
    # Never convert a weak or missing observation into a control authorization.
    step=correction(scores) if eligible else 0
    return (yaw(seed,step) if step else seed.copy()),step

def pnp_check(seed,poses,s,K):
    # Judge geometry with image measurements that were not used by solvePnP.
    winners=[]
    for j,p in enumerate(poses):
        if not np.isfinite(p).all():continue
        da=np.degrees(norm(rot(rot(p[:3])@rot(seed[:3]).T)))
        dr=abs(np.log(p[5]/seed[5]))
        uv=K@(p[3:]/p[5]-seed[3:]/seed[5])
        change=s[21+j]-s[10]
        gain=np.sort(change[:6])[1:-1].mean()+.12*change[6]
        if dr<.06 and norm(uv[:2])<4 and gain>.018 and (change[:6]>.02).sum()>=3:
            winners.append((gain,j,da))
    return max(winners,default=(0.,-1,0.))

def analyze(k):
    d,ids,curve,z,fl=inputs(k)
    a=np.load(k+'103.npz')
    assert np.array_equal(ids,a['ids'])
    x,valid,*_=estimate(curve)
    s=a['scores']/10000.
    noise=np.ones_like(z)
    actions=[]
    for j,i in enumerate(ids):
        angle,gain,votes=choose(s[j])
        improve,choice,turn=pnp_check(z[i],a['poses'][j],s[j],d['K'])
        # Local observability: opposing ±8 degree probes must both lose support.
        profile=s[j,:,:6].mean(1)
        gap=profile[10]-max(profile[6],profile[14])
        weak=gap<.05 or abs(angle)>=4 or turn>=4
        o=d['obs'][i]
        inconsistent=not (o[10]<.007 and o[12]<.018)
        uncertainty=1+min(1,abs(x[j])/.014) if valid[j] else 2.
        if o[0]>=90 and not inconsistent and norm(o[13:15])<.35 and abs(o[15])<.005:
            noise[i]=[1.,1.35 if weak else 1.12,1.,1.,1.,min(1.25,uncertainty)]
        actions.append([i,angle,gain,votes,choice,turn,gap,weak,inconsistent,uncertainty])
    filtered,_,log=adaptive(d,noise)
    return d,ids,z,fl,s,np.array(actions),filtered

def forecast(d,z):
    # Use consecutive Fine measurements only. Future observations are evaluation targets.
    motion=d['obs'][:,13:15]
    p=np.full((len(z),2),np.nan)
    for i in np.flatnonzero(np.isfinite(z[:,0])):p[i]=project(d,z[i])[36]
    estimates=p.copy()
    for i in range(4,len(z)):
        v=motion[i];u=motion[i-1]
        if not (d['obs'][i,7]==d['obs'][i-1,7]==1 and np.isfinite([v,u]).all()):continue
        last=np.diff(p[i-4:i+1],axis=0)
        if not np.isfinite(last).all():continue
        drift=last.mean(0)
        if norm(drift)>1 and norm(last,axis=1).sum()<5.2*norm(drift) and v@drift>0:
            estimates[i]+=drift*min(.35,2/norm(drift))
    return p,estimates

def report(k):
    d,ids,z,fl,s,a,out=analyze(k)
    g=fl[:,1]
    print(k,'ms',pct(np.load(k+'103.npz')['ms']),'valid',len(ids),'candidates',sum(g))
    print('weak yaw',int(a[g,7].sum()),'ungated peak proposals',sum(a[g,1]!=0),'PnP preferred by image all/candidates',sum(a[:,4]>=0),sum(a[g,4]>=0))
    for u in [z,out]:metrics(d,u)
    p,y=forecast(d,z)
    for h in [1,2]:
        delta=p[h:]-p[:-h]
        pred=h*(y-p)[:-h]
        ok=np.isfinite(delta).all(1)
        if h==2:ok &= np.isfinite(p[1:-1]).all(1)
        for group in [ok,ok&(norm(delta,axis=1)>2*h),ok&(norm(pred,axis=1)>0)]:
            print('delay',h,sum(group),pct(norm(delta[group],axis=1)),pct(norm((delta-pred)[group],axis=1)))
    for tag,mask in [('legacy',fl[:,0]),('added',g&~fl[:,0])]:
        for delta in [-8,-6,-4,0,4,6,8]:
            corrections=np.array([correction(t,10+delta//2) for t in s[mask]])
            err=abs(delta+corrections)
            print(tag,delta,len(err),'within2',sum(err<=2),'unchanged',sum(corrections==0),'worse',sum(err>abs(delta)),'resid',pct(err))
    with gzip.open(k+'103.csv.gz','wt') as f:
        w=csv.writer(f);w.writerow('frame yaw_proposal gain votes pnp_winner rotation_deg yaw_gap weak_yaw weak_motion depth_noise_factor candidate correction forecast_u forecast_v trial_rx trial_ry trial_rz trial_tx trial_ty trial_tz guarded_rx guarded_ry guarded_rz guarded_tx guarded_ty guarded_tz'.split())
        for j,i in enumerate(ids):
            pose,step=guarded_pose(out[i],s[j],g[j])
            w.writerow([*a[j],int(g[j]),step,*y[i],*out[i],*pose])
if __name__=='__main__':
    for k in ['f9e','09d']:report(k)
