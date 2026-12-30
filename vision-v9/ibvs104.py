"""Offline reference-image servo. Five matched insert centroids in camera pixel coordinates."""
from servo10 import np,cv,goal,centers,project,f,norm,D,render,command,move,ready_depth,deque

def points(im):
    contours=cv.findContours(cv.threshold(im,90,255,cv.THRESH_BINARY)[1],cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    p=[]
    for c in contours:
        m=cv.moments(c)
        if m['m00']<=12:continue
        if c[:,:,1].min()==0:continue
        p.append([m['m10']/m['m00'],m['m01']/m['m00']])
    if len(p) not in (5,6):return
    p=np.array(p)
    u,v=(p-p.mean(0)).T
    order=np.argsort((np.arctan2(v,u)+2*np.pi/3)%(2*np.pi))
    return p[order][-5:]

X=centers[1:]
target=project(goal,X)
eps=np.diag([.1,.1,.0001])
J=np.stack([((project(goal+e,X)-target)/e[i]).ravel() for i,e in enumerate(eps)],1)
pinv=np.linalg.pinv(J)
def reference(frames):
    data=[p for im in frames if (p:=points(im)) is not None]
    if len(data)<5:raise ValueError('insufficient reference samples')
    ref=np.median(data,axis=0)
    if np.percentile(norm(data-ref,axis=2),95)>1.5:raise ValueError('unstable reference')
    return ref

def synth_ref(seed,focal):
    rng=np.random.default_rng(100000+seed)
    return reference(render(goal,rng,focal,rng.uniform(.5,1.35)) for _ in range(7))

def observe(p,ref):
    if p is None or ref is None or p.shape!=(5,2) or not np.isfinite([p,ref]).all():return
    # Estimate magnification and translation for coarse approach.
    a=p-p.mean(0);b=ref-ref.mean(0)
    ratio=norm(a)/norm(b)
    if not .38<ratio<1.25:return
    depth=468*(1/ratio-1)
    shift=(p[:,0].mean()-240)/ratio-(ref[:,0].mean()-240)
    coarse=goal+[depth,shift*468/f,0.]
    # Image Jacobian evaluated at reference, with magnification normalization.
    residual=(p-ref)/ratio
    delta=pinv@residual.ravel()
    if norm(J@delta-residual.ravel())>4.5 or abs(delta[2])>.45:return
    weight=np.clip((ratio-.66)/.20,0,1)
    return (1-weight)*coarse+weight*(goal+delta)

def trial(seed,hybrid=True,available=None,focal_limit=.018,drift=0.,window=False,bearing=None,mix=False,ref_key="sim-fixed",live_key="sim-fixed"):
    rng=np.random.default_rng(seed)
    s=rng.uniform([600,-95,-13*D],[930,95,13*D])
    delay=int(rng.integers(0,4))
    bias=rng.uniform(-focal_limit,focal_limit)
    slip=rng.uniform(.88,1.06,3)
    lost=int(rng.integers(6,20))
    burst=int(rng.integers(23,40))
    if not ref_key or ref_key!=live_key:
        return [seed,delay,bias,"invalid_reference",0,0,0,*abs(s[:2]-goal[:2]),abs(s[2])/D]
    try:ref=synth_ref(seed,f*(1+bias+drift))
    except ValueError:return [seed,delay,bias,"invalid_reference",0,0,0,*abs(s[:2]-goal[:2]),abs(s[2])/D]
    history=deque(maxlen=delay+1);cmds=deque(maxlen=delay)
    yaw_known=False
    last_hit=-10;prev=None;hold=streak=reject=seen=0
    for frame in range(100):
        noise=rng.normal(size=3)
        drop=rng.random()<.07 or lost<=frame<lost+3
        im=render(s,rng,f*(1+bias),rng.uniform(.5,1.35))
        obs=(combined if mix else observe)(points(im),ref)
        strict=available is None or available[frame]
        if drop or (not strict and (bearing is None or not bearing[frame])):obs=None
        if obs is not None and burst<=frame<burst+2:obs=obs+[0,55,7*D]
        if obs is not None and not strict:
            px=project(obs,np.array([[0.,0.,0.],[0.,-73.,0.],[0.,73.,0.]]))
            depth=f*146/(px[2,1]-px[1,1])
            obs=np.array([60+depth,(px[0,0]-240)*depth/f-15,0.])
        history.append((obs,strict))
        z,full=history[0] if len(history)>delay else (None,False)
        u=np.zeros(3)
        if z is not None:
            seen+=1
            if hybrid:
                for old in cmds:z=move(z,old)
                if not full:
                    # Coarse center and apparent span only. Never update yaw or authorize.
                    if prev is not None:z[2]=prev[2]
                    else:z[2]=0
                if prev is not None and np.any(abs(z-prev)>[24,14,4*D if yaw_known else 18*D]):
                    reject+=1;z=None
        if z is None:
            streak=0
            if not window or frame-last_hit>2:hold=0
        else:
            streak+=1
            if not hybrid or streak>=2 or (window and hold>0):
                u=command(z,hybrid)
                if full and np.all(abs(z-goal)<[4,3,1.15*D]) and (
                    not any(np.any(abs(c)>[2,2,.005]) for c in cmds)
                ):
                    hold+=1;last_hit=frame;u[:]=0
                else:
                    hold=0
                    if hybrid and streak<2:u[:]=0
                if hold>=4:break
            if not full:
                hold=0
                if streak>=2:
                    u=np.array([np.clip(.15*(z[0]-525),0,15),np.clip(.18*z[1],-12,12),0])
            prev=move(z,u)
            yaw_known=yaw_known or full
        if z is None:assert not u.any()
        cmds.append(u)
        s=move(s,u*slip)
    err=abs(s-goal)
    good=np.all(err<=[15,10,2*D])
    status=('success' if good else 'false_ready') if hold>=4 else 'timeout'
    return [seed,delay,bias,status,frame+1,seen,reject,*err[:2],err[2]/D]


def combined(p,ref):
    """Use the reference magnification to normalize a planar CAD fit."""
    if p is None or ref is None or p.shape!=(5,2) or not np.isfinite([p,ref]).all():return
    center=np.array([240.,111.])
    ratio=norm(ref-ref.mean(0))/norm(target-target.mean(0))
    if not .90<ratio<1.10 or norm((ref-center)/ratio+center-target)>3:return
    normalized=(p-center)/ratio+center
    start=observe(p,ref)
    if start is None:return
    s=start.copy()
    for _ in range(4):
        q=project(s,X)
        A=np.stack([((project(s+e,X)-q)/e[i]).ravel() for i,e in enumerate(eps)],1)
        dx=np.linalg.lstsq(A,(normalized-q).ravel(),rcond=None)[0]
        s+=dx
        if norm(dx)<.01:break
    if not (350<s[0]<1600 and abs(s[2])<.6 and norm(project(s,X)-normalized)<3):return
    # Blend relative image range near the goal. Preserve geometric sideways/yaw.
    if abs(start[0]-500)<45 and abs(start[0]-s[0])<7:
        s[0]=.65*start[0]+.35*s[0]
    return s
