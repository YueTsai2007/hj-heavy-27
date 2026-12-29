"""Original-pixel pose hypotheses, without a previous-frame rotation prior."""
from scan102 import edges,cv,np,Path,rot,sys,norm
from scale102 import inputs
from time import perf_counter
ANGLES=np.arange(-20,21,2)
def yaw(z,degrees):
    r=rot(np.array([0.,np.radians(degrees),0.]))@rot(z[:3])
    return np.r_[rot(r),z[3:]]

def solve(d,p):
    poses=np.full((3,6),np.nan)
    for method,flag in enumerate((cv.SOLVEPNP_IPPE,cv.SOLVEPNP_SQPNP)):
        ok=(p[:,2]>.55)&np.isfinite(p).all(1)
        if not method:ok[:30]=False
        if ok.sum()<5:continue
        try:
            _,rs,ts,_=cv.solvePnPGeneric(d['X'][ok],p[ok,:2].copy(),d['K'],None,flags=flag)
        except cv.error:continue
        for j,(r,t) in enumerate(zip(rs,ts)):
            if j>=2-method:break
            if t[2,0]>120:poses[2*method+j]=np.r_[r.ravel(),t.ravel()]
    return poses

def score(gray,d,z,pts,mask):
    R=np.stack([rot(r[:3]) for r in z])
    xyz=pts[None]@R[:,None].transpose(0,1,3,2)+z[:,None,None,3:]
    uv=xyz@d['K'].T
    xy=uv[...,:2]/uv[...,2:]
    e=xy[:,:,8]-xy[:,:,0]
    n=np.stack([-e[:,:,1],e[:,:,0]],2)/np.maximum(norm(e,axis=2,keepdims=True),1e-6)
    centers=np.repeat(xy[:,:24].reshape(len(z),6,36,2).mean(2),4,axis=1)
    center=(z[:,3:]@d['K'].T)[:,:2]/z[:,5,None]
    centers=np.concatenate([centers,np.repeat(center[:,None],6,axis=1)],axis=1)
    n*=np.sign(((xy[:,:,4]-centers)*n).sum(2,keepdims=True))
    width=norm(xy[10,24,4]-xy[10,27,4])
    dist=np.clip(width*.009,1.1,2.4)
    sample=xy[:,:,:,None,:]+n[:,:,None,None,:]*np.array([-dist,dist])[:,None]
    valid=((sample>0)&(sample<np.array(gray.shape[::-1])-1)).all((3,4))&mask
    v=cv.remap(gray,sample.reshape(-1,2,2).astype('f'),None,cv.INTER_LINEAR).reshape(len(z),30,9,2)
    v=np.log(9+v.astype('f'))
    diff=v[...,0]-v[...,1]
    diff[:,24:]*=-1
    diff=np.clip(diff,-.4,1)*valid
    return np.column_stack([diff[:,:24].reshape(len(z),6,-1).mean(2),diff[:,24:].mean((1,2))])

def extract(k,root):
    d,ids,_,z,_=inputs(k)
    g=np.genfromtxt(k+'G.csv',delimiter=',',skip_header=1)
    assert np.array_equal(g[:,0],np.arange(len(z)))
    masks=np.load(k+'102.npz')['vis'][1]
    pts=edges(d)
    cap=cv.VideoCapture(str(next(Path(root).glob('*/'+k+'*.mp4'))))
    scores=[];poses=[];ms=[]
    for i,r in enumerate(z):
        assert cap.grab()
        if not np.isfinite(r).all():continue
        im=cap.retrieve()[1]
        start=perf_counter()
        gray=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
        p=solve(d,g[i,3:].reshape(-1,3))
        poses.append(p)
        hypotheses=np.vstack([*[yaw(r,a) for a in ANGLES],np.where(np.isfinite(p).all(1)[:,None],p,r)])
        scores.append(score(gray,d,hypotheses,pts,masks[len(scores)]))
        ms.append((perf_counter()-start)*1000)
    cap.release()
    np.savez_compressed(k+'103.npz',ids=ids,poses=poses,scores=np.round(np.array(scores)*10000).astype('i2'),ms=ms)
if __name__=='__main__':
    cv.setNumThreads(1)
    for k in ['f9e','09d']:extract(k,sys.argv[1])
