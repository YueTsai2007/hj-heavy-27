"""python joint64.py input.mp4 prefix [camera.json]"""
from inlay63 import recover
from inlay62 import order
import cv2 as cv,numpy as np,sys,csv,json,gzip
from pathlib import Path
X=np.array(json.loads(Path(__file__).with_name('cad37.json').read_text())['xyz'])*[1.,-1.,-1.]
slots=np.arange(6)[:,None]*5+order
norm=np.linalg.norm
def project(z):
    return cv.projectPoints(X,z[:3],z[3:],K,D)[0][:,0]
def solve(p,obs,exclude=-1):
    ids=list(np.where(p[30:,2]>=.5)[0]+30)
    if len(ids)<5:return
    y=p[:,:2].copy()
    for j,q in obs.items():
        if j!=exclude:
            ids.extend(slots[j]);y[slots[j]]=q
    if len(ids)<13:return
    a,b=X[ids],y[ids]
    tol=max(2.8,.055*norm(y[30]-y[33]))
    h=np.array([u for u in ids if u>=30])
    _,rs,ts,_=cv.solvePnPGeneric(X[h],y[h],K,D,flags=cv.SOLVEPNP_IPPE)
    options=list(zip(rs,ts))
    ok,r,t,_=cv.solvePnPRansac(a,b,K,D,iterationsCount=40,reprojectionError=tol,flags=cv.SOLVEPNP_EPNP)
    if ok:options.append((r,t))
    best=None
    for r,t in options:
        z=np.r_[r.ravel(),t.ravel()]
        if not np.isfinite(z).all() or norm(r)>1.42 or t[2,0]<100:continue
        e=norm(project(z)[ids]-b,axis=1)
        score=np.log1p((e/tol)**2).sum()
        if best is None or score<best[0]:best=score,z
    if best is None:return
    z=best[1]
    for _ in range(5):
        uv,J=cv.projectPoints(a,z[:3],z[3:],K,D)
        residual=b-uv[:,0]
        wt=1/(1+(norm(residual,axis=1)/tol)**2)
        wt[:len(h)]*=1.6
        scale=np.repeat(np.sqrt(wt),2)
        z+=np.linalg.lstsq(J[:,:6]*scale[:,None],residual.ravel()*scale,rcond=None)[0]
        if not np.isfinite(z).all() or norm(z[:3])>1.42 or z[5]<100:return
    e=norm(project(z)[ids]-b,axis=1)
    keep=np.flatnonzero(e<tol)
    good=np.array(ids)[keep]
    if len(good)<max(10,len(ids)*.63) or sum(good>=30)<4 or len(set(good[good<30]//5))<2:return
    return z,np.median(e[keep]),len(keep)
def run(src,k,cam=None):
    global K,D
    cap=cv.VideoCapture(src);w,h=cap.get(3),cap.get(4)
    cal=json.loads(Path(cam).read_text()) if cam else dict(K=[[.75*w,0,w/2],[0,.75*w,h/2],[0,0,1]],D=[0]*5)
    K,D=np.array(cal['K'],float),np.array(cal['D'],float)
    read=lambda s:np.genfromtxt(k+s+'.csv',delimiter=',',skip_header=1)
    a=read('G');assert len(a)==cap.get(7)
    frames=[{} for r in a]
    for r in np.vstack([read('-edges'),read('-extra')]):
        frames[int(r[0])][int(r[1])]=r[3:].reshape(4,2)
    stats=[];valid=added=full=0
    with gzip.open(k+'64.csv.gz','wt') as f:
        out=csv.writer(f);out.writerow('frame,slot,source,x1,y1,x2,y2,x4,y4,x3,y3'.split(','))
        for i,row in enumerate(a):
            assert cap.grab() and i==row[0]
            obs=frames[i];p=row[3:].reshape(37,3)
            if row[2]<.35:continue
            base=solve(p,obs)
            extra={}
            if base:
                uv=project(base[0])
                if len(obs)<6:
                    im=cap.retrieve()[1];g=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
                    for j,idx in enumerate(slots):
                        if j in obs:continue
                        seed=p[5*j:5*j+5].copy()
                        if seed[0,2]<.4 or norm(seed[0,:2]-uv[j*5])>.28*norm(uv[idx[1]]-uv[idx[0]]):continue
                        seed[:,:2]=uv[5*j:5*j+5];seed[:,2]=1
                        res=recover(g,seed)
                        if res and res[1]>=12:extra[j]=res[0]
                if extra:
                    final=solve(p,obs|extra)
                    if final and norm(final[0][:3]-base[0][:3])<.12:
                        uv=project(final[0])
                        extra={j:q for j,q in extra.items() if norm(uv[slots[j]]-q,axis=1).max()<max(2.2,.03*norm(uv[30]-uv[33]))}
                        updated=solve(p,obs|extra)
                        if updated:base=updated
                        else:extra={}
                    else:extra={}
                valid+=1;added+=len(extra)
                # Exclude a rotating measured slot from both fits. No recovered edges enter this check.
                j=i%6
                if j in obs and len(obs)>=3:
                    old=solve(p,{s:p[slots[s],:2] for s in obs},j)
                    new=solve(p,obs,j)
                    if old and new:stats.append([i,j,*[norm(project(m[0])[slots[j]]-obs[j],axis=1).mean() for m in (old,new)]])
                uv=project(base[0])
                out.writerow([i,-1,'pose',*base[0].round(6),round(base[1],3),base[2]])
                out.writerow([i,-2,'hex1',*uv[30:34].ravel().round(2)]);out.writerow([i,-3,'hex2',*uv[34:].ravel().round(2),'',''])
            full+=len(obs)+len(extra)==6
            for j in range(6):
                if j in obs:q,source=obs[j],'observed'
                elif j in extra:q,source=extra[j],'edge'
                elif base:q,source=uv[slots[j]],'cad'
                else:continue
                out.writerow([i,j,source,*q.ravel().round(3)])
    np.savetxt(k+'64-check.csv',stats,delimiter=',',fmt='%.4f',header='frame,slot,raw_px,refined_px',comments='')
    print(k,valid,added,full,len(stats),np.percentile(np.array(stats)[:,2:],[50,95],axis=0) if stats else '-')
if __name__=='__main__':run(*sys.argv[1:])
