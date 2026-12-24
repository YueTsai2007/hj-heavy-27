"""Camera-frame optimization of three CAD recesses. Coordinates in mm."""
from geometry import *
from v7 import enhance,lut
from station_ekf import PoseEKF,_Pose
import copy
regions,holes=features()
# Equal arc indexing within each region; exclude horizontal lettering band.
parts=[a[::3] for a in regions]
X=np.vstack(parts)
idx=np.repeat(np.arange(3),list(map(len,parts)))
prev=np.concatenate([np.roll(np.where(idx==i)[0],1) for i in range(3)])
nxt=np.concatenate([np.roll(np.where(idx==i)[0],-1) for i in range(3)])
usable=~((X[:,0]>-9)&(np.abs(X[:,1])<10))
mesh=StationMesh({})
def process(g,kind):
    if kind=='raw':return g
    if kind=='gamma':return cv.LUT(g,np.uint8(255*(np.arange(256)/255)**.5))
    if kind=='log':return cv.LUT(g,lut)
    if kind=='clahe':return cv.createCLAHE(2.,(8,8)).apply(g)
    if kind=='retinex':
        a=np.log1p(g.astype('f'))
        return np.uint8(np.clip(120+70*(a-cv.GaussianBlur(a,(0,0),8)),0,255))
    return enhance(g)

def observation(image,seed,kind):
    g=cv.cvtColor(image,6)
    c=seed[6];s=np.linalg.norm(seed[3]-seed[0])
    x,y=np.maximum(0,np.int32(c-.8*s))
    w,h=np.int32(c+.8*s)
    b,gc,r=cv.split(image[y:h,x:w].astype('f'))
    mask=((np.minimum(b,gc)-r>30)&(gc>72))|(gc>240)
    mask=cv.dilate(mask.astype('uint8'),np.ones((5,5),'uint8'))
    raw=g[y:h,x:w]
    gray=cv.GaussianBlur(process(raw,kind),(5,5),1.15)
    return gray,mask,np.array([x,y]),s

def search(obs,r,t,K,radius,vis):
    g,mask,origin,s=obs
    uv,J=cv.projectPoints(X,r,t,K,None)
    uv=uv[:,0]
    tangent=uv[nxt]-uv[prev]
    n=tangent[:,::-1]*[1,-1]/np.maximum(.001,np.linalg.norm(tangent,axis=1)[:,None])
    means=np.stack([uv[idx==i].mean(0) for i in range(3)])
    n*=np.sign((n*(uv-means[idx])).sum(1))[:,None]
    d=np.arange(-radius-3,radius+4)
    pos=(uv[:,None]-origin+n[:,None]*d[None,:,None]).astype('f')
    band=cv.remap(g,pos,None,cv.INTER_LINEAR).astype(float)
    bad=cv.remap(mask,pos,None,cv.INTER_NEAREST,borderValue=1)
    # Signed contrast across recess and rim. Occluders cannot contribute.
    grad=band[:,6:]-band[:,:-6]
    good=(bad[:,6:]+bad[:,:-6]+bad[:,3:-3])==0
    score=np.where(good,np.minimum(grad,32)*np.exp(-.5*(d[3:-3]/(.68*radius))**2),0)
    j=score.argmax(1)
    ok=usable&vis&(score.max(1)>3)&(j>0)&(j<2*radius)
    offset=j-radius
    A=np.einsum('ij,ijk->ik',n,J[:,:6].reshape(-1,2,6))
    return A,offset,ok,score.max(1),uv

def refine(image,seed,K,r,t,kind='full'):
    obs=observation(image,seed,kind)
    s=obs[-1];r=r.copy();t=t.copy()
    dep=mesh.render(image.shape[:2],r,t,K).inverse_depth
    _,vis=visible(X,r,t,K,dep)
    for scale in [.07,.05,.035,.025]:
        A,d,ok,quality,uv=search(obs,r,t,K,max(4,round(scale*s)),vis)
        counts=np.bincount(idx[ok],minlength=3)
        if ok.sum()<23 or sum(counts>=7)<2:return
        weights=np.clip(quality[ok]/16,.15,1)*np.minimum(1,2.5/(abs(d[ok])+.01))
        p,J=cv.projectPoints(hex3,r,t,K,None)
        # Pose prior regularizes the two weak out-of-plane rotations.
        B=np.vstack((A[ok]*weights[:,None]**.5,J[:,:6]*.55))
        z=np.r_[d[ok]*weights**.5,(seed-p[:,0]).ravel()*.55]
        delta=np.linalg.solve(B.T@B+np.diag([700,700,150,.01,.01,.001]),B.T@z)
        r+=np.clip(delta[:3],-.045,.045)
        t+=np.clip(delta[3:],-15,15)
    xy=project(hex3,r,t,K)
    if t[2]<150 or np.linalg.norm(xy[6]-seed[6])>.09*s:return
    return r,t,dict(coverage=counts.tolist(),normal_median=float(np.median(abs(d[ok]))),support=int(ok.sum()),uv=xy.tolist())

def starts(seed,K):
    flip=np.diag([1.,-1.,-1.])
    _,rs,ts,_=cv.solvePnPGeneric(hex3@flip,seed,K,None,flags=cv.SOLVEPNP_IPPE)
    for r,t in zip(rs,ts):
        R=cv.Rodrigues(r)[0]@flip
        if t[2,0]>150 and R[2,2]<-.4 and np.isfinite(t).all():
            yield cv.Rodrigues(R)[0].ravel(),t.ravel()
