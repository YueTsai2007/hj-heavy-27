"""python dense65.py video.mp4 prefix [camera.json]"""
import joint64 as m
from joint64 import cv,np,sys,json,csv,gzip,Path,X,slots,norm
A=slots.ravel();B=np.roll(slots,-1,1).ravel()
u=np.linspace(.10,.90,13)[None,:,None]
samples=((1-u)*X[A,None]+u*X[B,None]).reshape(-1,3)
slot=np.repeat(np.arange(6),52)
def match(gray,z,radius):
    uv=m.project(z)
    tangent=uv[B]-uv[A]
    lengths=norm(tangent,axis=1)
    n=tangent[:,[1,0]]*[-1,1]/np.maximum(.01,lengths[:,None])
    n*=np.sign(np.sum((uv[A]-uv[slot[::13]*5])*n,axis=1))[:,None]
    n=np.repeat(n,13,0)
    q,J=cv.projectPoints(samples,z[:3],z[3:],m.K,m.D)
    t=np.arange(-radius-1,radius+1.1,.5)
    xy=(q+n[:,None]*t[None,:,None]).astype('f')
    v=cv.remap(gray,xy,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE).astype(float)
    grad=v[:,:-4]-v[:,4:]
    offsets=t[2:-2]
    ix=np.argmax(grad/(1+(offsets/radius)**2),1)
    response=grad[np.arange(len(ix)),ix]
    shift=offsets[ix]
    # Require consistent polarity and displacement over a continuous side.
    median=np.median(shift.reshape(-1,13),axis=1)
    ok=(response>=10)&(abs(shift-np.repeat(median,13))<=1.2)
    ok &= np.repeat((ok.reshape(-1,13).sum(1)>=7)&(lengths>=3),13)
    jac=(J[:,:6].reshape(-1,2,6)*n[:,:,None]).sum(1)
    return jac,shift,ok,response,q[:,0],n
def refine(gray,initial,available):
    z=initial.copy()
    uv=m.project(z);span=norm(uv[30]-uv[33])
    radius=int(np.clip(round(.034*span),2,7))
    mask=np.isin(slot,list(available))
    anchor=cv.projectPoints(X,initial[:3],initial[3:],m.K,m.D)[1][:,:6]
    if isinstance(available,dict):
        local=np.zeros((6,4,2))
        for j,q in available.items():local[j]=q
        boundary=((1-u)*local.reshape(-1,2)[:,None]+u*np.roll(local,-1,axis=1).reshape(-1,2)[:,None]).reshape(-1,2)
    for it in range(4):
        J,d,ok,strength,px,normal=match(gray,z,radius)
        use=ok&mask
        if isinstance(available,dict):
            offset=np.sum((boundary-px)*normal,axis=1)
            use &= abs(offset-d)<max(1.4,.015*span)
        count=np.bincount(slot[use],minlength=6)
        if sum(count>=12)<3:return initial,0,0
        w=np.sqrt(np.clip(strength[use]/32,.35,1)/(1+(d[use]/(radius*.66))**2))
        M=np.vstack([J[use]*w[:,None],anchor*.9])
        rhs=np.r_[d[use]*w,.9*anchor@(initial-z)]
        dz=np.linalg.lstsq(M,rhs,rcond=None)[0]
        z+=dz*.85
        if not np.isfinite(z).all() or norm(z[:3]-initial[:3])>.08 or abs(z[5]/initial[5]-1)>.035:return initial,0,0
        if norm(dz[:3])<.0004 and norm(dz[3:])<.05:break
    if norm(m.project(z)[36]-uv[36])>max(1.5,.02*span):return initial,0,0
    if isinstance(available,dict):
        # Gate on the existing measured corners, never on the held-out slot.
        def errors(pose):
            v=m.project(pose)
            return np.array([norm(v[slots[j]]-q,axis=1).mean() for j,q in available.items()])
        e0,e1=errors(initial),errors(z)
        if (e1<e0).sum()<=len(e1)/2 or e1.mean()>=e0.mean() or e1.max()>e0.max()+.25:
            return initial,0,0
    return z,int(use.sum()),int(sum(count>=12))
def load(k):
    poses={};obs={}
    with gzip.open(k+'64.csv.gz','rt') as f:
        for row in list(csv.reader(f))[1:]:
            i,j=map(int,row[:2])
            if row[2]=='pose':poses[i]=np.array(row[3:9],float)
            if row[2]=='observed':obs.setdefault(i,{})[j]=np.array(row[3:],float).reshape(4,2)
    return poses,obs
def setup(cap,cam=None):
    w,h=cap.get(3),cap.get(4)
    cal=json.loads(Path(cam).read_text()) if cam else dict(K=[[.75*w,0,w/2],[0,.75*w,h/2],[0,0,1]],D=[0]*5)
    m.K,m.D=np.array(cal['K'],float),np.array(cal['D'],float)
def run(src,k,cam=None,suffix=''):
    cap=cv.VideoCapture(src);setup(cap,cam)
    poses,obs=load(k);data=np.genfromtxt(k+'G.csv',delimiter=',',skip_header=1)
    assert len(data)==int(cap.get(7))
    pairs=[];changed=0
    with gzip.open(k+'65'+suffix+'.csv.gz','wt') as out:
        w=csv.writer(out);w.writerow('frame,points,slots,rx,ry,rz,tx,ty,tz,holdout,before,after'.split(','))
        for i,row in enumerate(data):
            assert cap.grab() and i==row[0]
            if i not in poses:continue
            im=cap.retrieve()[1]
            gray=cv.max(cv.cvtColor(im,cv.COLOR_BGR2GRAY),im[:,:,1])
            a=obs.get(i,{})
            z,n,s=refine(gray,poses[i],a)
            changed+=int(n>0)
            test=['']*3
            j=i%6
            if j in a and len(a)>=4:
                seed=m.solve(row[3:].reshape(37,3),a,j)
                if seed:
                    trial=refine(gray,seed[0],{s:q for s,q in a.items() if s!=j})[0]
                    errors=[norm(m.project(v)[slots[j]]-a[j],axis=1).mean() for v in [seed[0],trial]]
                    test=[j,*np.round(errors,4)];pairs.append(errors)
            w.writerow([i,n,s,*z.round(6),*test])
    print(k,len(poses),changed,len(pairs),np.percentile(pairs,[50,95],axis=0) if pairs else '-')
if __name__=='__main__':run(*sys.argv[1:])
