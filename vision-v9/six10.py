"""Offline planar simulator only. No transport, hardware or live command API.
State [forward mm, camera-right mm, relative yaw rad] from robot base to station.
"""
import numpy as np, cv2 as cv, csv
from numpy.linalg import norm
from collections import deque
cv.setNumThreads(1)
D=np.pi/180
goal=np.array([500.,0.,0.])
# Half-scale example camera from cad_lab/dock.json, 60 forward, 15 left, 50 below.
f=410.
mesh=np.load('front91.npz')['faces'][:,:,:,[0,2,1]]*[1000,-1000,1000]
faces=np.array([np.unique(t.reshape(-1,3),axis=0) for t in mesh])
centers=faces.mean(1)
def project(s,X=centers,focal=f):
    x,y,a=s
    c,b=np.cos(a),np.sin(a)
    l,h,z=X.T
    Z=x-60-b*l+c*z
    return np.column_stack((240+focal*(y+15+c*l+b*z)/Z,111+focal*(h-50)/Z))

def render(s,rng,focal,blur):
    im=np.full((224,480),rng.integers(8,36),np.uint8)
    q=project(s,faces.reshape(-1,3),focal).reshape(6,-1,2)
    for t in q:
        hull=cv.convexHull(np.rint(t*16).astype('i'))
        cv.fillConvexPoly(im,hull,int(rng.integers(135,255)),cv.LINE_AA,4)
    return cv.GaussianBlur(im,(5,5),blur)

def detect(im):
    contours=cv.findContours(cv.threshold(im,90,255,cv.THRESH_BINARY)[1],cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    pts=[]
    for contour in contours:
        m=cv.moments(contour)
        if m['m00']>12:pts.append([m['m10']/m['m00'],m['m01']/m['m00']])
    if len(pts)!=6:return
    p=np.array(pts)
    u,v=(p-p.mean(0)).T
    p=p[np.argsort((np.arctan2(v,u)+2*np.pi/3)%(2*np.pi))]
    # Planar chassis assumption resolves the monocular yaw/scale coupling.
    x=60+f*171/max(np.ptp(p[:,1]),1)-28
    s=np.array([x,(p[:,0].mean()-240)*(x-32)/f-15,0.])
    for _ in range(5):
        q=project(s)
        J=np.stack([(project(s+e)-q).ravel()/e[i] for i,e in enumerate(np.diag([.1,.1,.001]))],1)
        ds=np.linalg.lstsq(J,(p-q).ravel(),rcond=None)[0]
        s+=ds
        if norm(ds)<.01:break
    if 350<s[0]<1600 and abs(s[2])<.6 and norm(project(s)-p)<4:return s

def move(s,u):
    x,y,a=s-u
    c,b=np.cos(u[2]),np.sin(u[2])
    return np.array([c*x+b*y,c*y-b*x,a])

def command(s,hybrid):
    x,y,a=s
    turn=np.clip(.21*a,-1.6*D,1.6*D)
    lateral=.24*y-x*turn
    forward=.18*(x-500)
    if hybrid:
        # Image bearing term and yaw feed-forward, slow closing under misalignment.
        pixel=f*((y+15)/(x-60)-15/440)
        lateral=.16*y+.08*pixel*(x-60)/f-x*turn
        if abs(y)>35 or abs(a)>6*D:forward*=.35
    return np.array([np.clip(forward,-10,25),np.clip(lateral,-24,24),turn])

def trial(seed,image=False,hybrid=True):
    rng=np.random.default_rng(seed)
    s=rng.uniform([600,-95,-13*D],[930,95,13*D])
    delay=int(rng.integers(0,4))
    bias=rng.uniform(-.018,.018)
    slip=rng.uniform(.88,1.06,3)
    lost=int(rng.integers(6,20))
    burst=int(rng.integers(23,40))
    history=deque(maxlen=delay+1);cmds=deque(maxlen=delay)
    prev=None;hold=streak=reject=seen=0
    for frame in range(100):
        noise=rng.normal(size=3)
        drop=rng.random()<.07 or lost<=frame<lost+3
        if image:
            obs=detect(render(s,rng,f*(1+bias),rng.uniform(.5,1.35)))
        else:
            obs=s+noise*[2,1,.45*D]
            obs[0]-=bias*(s[0]-60)
        if drop:obs=None
        if obs is not None and burst<=frame<burst+2:obs=obs+[0,55,7*D]
        history.append(obs)
        z=history[0] if len(history)>delay else None
        u=np.zeros(3)
        if z is not None:
            seen+=1
            if hybrid:
                for old in cmds:z=move(z,old)
                if prev is not None and np.any(abs(z-prev)>[24,14,4*D]):
                    reject+=1;z=None
        if z is None:
            streak=hold=0
        else:
            streak+=1
            if not hybrid or streak>=2:
                u=command(z,hybrid)
                if np.all(abs(z-goal)<[7,5,1.35*D]):
                    hold+=1;u[:]=0
                else:hold=0
                if hold>=4:break
            prev=move(z,u)
        if z is None:assert not u.any()
        cmds.append(u)
        s=move(s,u*slip)
    err=abs(s-goal)
    good=np.all(err<=[15,10,2*D])
    status=('success' if good else 'false_ready') if hold>=4 else 'timeout'
    return [seed,delay,bias,status,frame+1,seen,reject,*err[:2],err[2]/D]

def benchmark(image,hybrid):
    name=('image' if image else 'geometry')+('Guard' if hybrid else 'Base')
    rows=[trial(i,image,hybrid) for i in range(100 if image else 1000)]
    with open(name+'10.csv','w') as out:
        w=csv.writer(out);w.writerow('seed delay focal_bias status frames seen rejected forward right yaw_deg'.split());w.writerows(rows)
    counts=[sum(r[3]==s for r in rows) for s in ('success','false_ready','timeout')]
    print(name,counts,'all frames/mm/mm/deg p50,p95',np.percentile([[r[4],*r[-3:]] for r in rows],[50,95],axis=0).round(2),flush=True)

if __name__=='__main__':
    for image in (False,True):
        for hybrid in (False,True):benchmark(image,hybrid)
