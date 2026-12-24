"""Independent signed edge measurements in original pixels."""
import numpy as np
import cv2 as cv
from station_precision import XYZ

def fields(f):
    g=cv.cvtColor(f,cv.COLOR_BGR2GRAY)
    # Compress highlights and retain the low contrast black-to-grey transitions.
    b=cv.bilateralFilter(np.minimum(g,36),5,5,2)
    b=cv.GaussianBlur(b,(5,5),1.05)
    gx=cv.Scharr(b,cv.CV_32F,1,0,scale=1/32)
    gy=cv.Scharr(b,cv.CV_32F,0,1,scale=1/32)
    blue,green,red=cv.split(f.astype('f'))
    hud=(np.minimum(blue,green)-red>32)&(green>75)
    bad=cv.dilate((hud|(g>95)).astype('uint8'),np.ones((5,5),'uint8'))
    return b,gx,gy,bad

def side(data,a,b,span,i):
    axis=b-a
    length=np.linalg.norm(axis)
    t=axis/length
    n=t[::-1]*[1,-1]
    # Sample across individual sides, leaving rounded corners out of the fit.
    x=np.linspace(-.36,.36,47)*length
    y=np.arange(-round(.215*span),round(.065*span)+1,dtype=float)
    mid=(a+b)/2
    grid=mid+x[:,None,None]*t+y[None,:,None]*n
    lum,dx,dy,bad=[cv.remap(z,grid.astype('f'),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE) for z in data]
    grad=dx*n[0]+dy*n[1]
    tang=dx*t[0]+dy*t[1]
    step=max(2,round(span*.022))
    inner=np.roll(lum,step,axis=1).astype(float)
    outer=np.roll(lum,-step,axis=1).astype(float)
    valid=(grad>.36)&(abs(tang)<grad*.85)&(inner<16)&(outer-inner>3)&(bad==0)
    valid[:,:step]=False
    valid[:,-step:]=False
    valid&=(grad>=np.roll(grad,1,1))&(grad>np.roll(grad,-1,1))
    score=np.where(valid,np.minimum(grad,2.)*np.exp(-.5*((y+.09*span)/(.072*span))**2),0)
    j=score.argmax(1)
    ids=np.where(score.max(1)>.15)[0]
    hold=ids[ids%4==2]
    ids=ids[ids%4!=2]
    if len(ids)<8:return None
    k=j[ids]
    l,m,r=(grad[ids,k+shift] for shift in (-1,0,1))
    Y=y[k]+np.clip(.5*(r-l)/np.maximum(.001,2*m-l-r),-.5,.5)
    X=x[ids]
    # Deterministic RANSAC, exhaustive pairs over at most 47 rays.
    u,v=np.triu_indices(len(ids),1)
    slopes=(Y[v]-Y[u])/(X[v]-X[u])
    good=(abs(slopes)<.23)&(X[v]-X[u]>.22*length)
    if not good.any():return None
    slopes=slopes[good];u=u[good]
    offsets=Y[u]-X[u]*slopes
    err=abs(X*slopes[:,None]+offsets[:,None]-Y)
    tol=max(1.3,span*.012)
    vote=np.maximum(0,1-(err/tol)**2).sum(1)/(1+9*slopes**2)
    keep=err[vote.argmax()]<tol
    if keep.sum()<8 or np.ptp(X[keep])<.31*length:return None
    slope,off=np.polyfit(X[keep],Y[keep],1)
    if abs(slope)>.23:return None
    pts=mid+X[keep,None]*t+Y[keep,None]*n
    normal=n-slope*t
    line=np.r_[normal,-normal@mid-off]/np.linalg.norm(normal)
    return dict(line=line,check=mid+x[hold,None]*t+y[j[hold],None]*n,points=pts,support=float(keep.sum()/35),offset=float(off))

def measure(f,p):
    roi=np.maximum(0,np.floor(p[:6].min(0)-32).astype(int))
    x,y=roi
    w,h=np.ceil(p[:6].max(0)+32).astype(int)
    data=fields(f[y:h,x:w])
    span=np.linalg.norm(p[3]-p[0])
    out=[]
    for i in range(6):
        e=side(data,p[i]-roi,p[(i+1)%6]-roi,span,i)
        if e:
            e['points']+=roi
            e["check"]+=roi
            e['line'][2]-=e['line'][:2]@roi
        out.append(e)
    return out

def intersect(sides):
    raw=[]
    for i,e in enumerate(sides):
        prev=sides[i-1]
        if not e or not prev:
            raw.append(None)
            continue
        h=np.cross(prev['line'],e['line'])
        raw.append(h[:2]/h[2] if abs(h[2])>.4 else None)
    return raw

def fit(p,sides):
    # Normalized projective least squares: one line constraint per sample,
    # limiting contributions from interrupted or spurious edge segments.
    raw=intersect(sides)
    center=p[6]
    span=np.linalg.norm(p[3]-p[0])
    base=(p[:6]-center)/span
    ratio=51/63.5
    prior=base*ratio
    M=[];values=[];weights=[]
    def add(src,n,value,weight):
        x,y=src
        a,b=n
        M.append([a*x,a*y,a,b*x,b*y,b,-value*x,-value*y])
        values.append(value)
        weights.append(weight)
    for i,e in enumerate(sides):
        for n in np.eye(2):
            add(prior[i],n,prior[i]@n,.25)
            if raw[i] is not None:
                add(prior[i],n,((raw[i]-center)/span)@n,.16)
        if e:
            n=e['line'][:2]
            value=-(n@center+e['line'][2])/span
            for t in (.22,.5,.78):
                add((1-t)*prior[i]+t*prior[(i+1)%6],n,value,e['support']*2)
    for n in np.eye(2):add([0,0],n,0,2)
    A=np.array(M);b=np.array(values)
    prior_h=np.eye(3).flatten()[:8]
    z=prior_h
    R=np.diag([.035,.09,0,.09,.035,0,.032,.032])
    for _ in range(6):
        w=weights*np.minimum(1,.024/np.maximum(abs(A@z-b),1e-8))
        z=np.linalg.solve(A.T@(w[:,None]*A)+R,A.T@(w*b)+R@prior_h)
    H=np.r_[z,1].reshape(3,3)
    q=cv.perspectiveTransform(np.vstack([prior,[0.,0.]])[None],H)[0]*span+center
    if not cv.isContourConvex(q[:6].astype('f')) or np.max(np.linalg.norm((q[:6]-center)/span-prior,axis=1))>.14:
        return None,raw
    return q,raw

def residual(q,i,points):
    d=q[(i+1)%6]-q[i]
    n=d[::-1]*[1,-1]/np.linalg.norm(d)
    return abs((points-q[i])@n)

def register(frame,p):
    sides=measure(frame,p)
    if sum(bool(e) for e in sides)<3:return
    q,raw=fit(p,sides)
    if q is None:return
    for i,e in enumerate(sides):
        if e and np.median(residual(q,i,e['points']))>max(3,.036*np.linalg.norm(p[0]-p[3])):
            sides[i]=None
    if sum(bool(e) for e in sides)<3:return
    q,raw=fit(p,sides)
    if q is None:return
    # Keep separate CAD outer dimensions for metric pose. Using inner pixel
    # corners as 146.7 mm landmarks would systematically inflate distance.
    H=cv.findHomography(XYZ[:6,:2]*(51/63.5),q[:6])[0]
    model=cv.perspectiveTransform(XYZ[None,:,:2],H)[0]
    return q,model,sides,raw

def slant_center(frame,model):
    # The horizontal strip is not observed. Only the two inclined ridges
    # can vote for an intersection; weak support means no correction.
    center=model[6]
    span=np.linalg.norm(model[0]-model[3])
    s=span/200
    M=np.c_[np.eye(2)*s,center-120*s]
    roi=cv.warpAffine(frame,M,(241,241),flags=cv.WARP_INVERSE_MAP|cv.INTER_LINEAR)
    g=cv.cvtColor(roi,6)
    u=cv.GaussianBlur(np.minimum(g,38),(5,5),1.2).astype('f')
    lines=[]
    for tip in model[8:10]:
        length=np.linalg.norm(tip-center)/s
        t=(tip-center)/s/length
        n=t[::-1]*[1,-1]
        pos=np.linspace(.41,.91,32)*length
        grid=120+pos[:,None,None]*t+np.arange(-22,23)[:,None]*n
        bands=cv.remap(u,grid.astype('f'),None,cv.INTER_LINEAR)
        clean=cv.remap(g,grid.astype('f'),None,cv.INTER_LINEAR)<60
        score=bands[:,12:-12]-.5*(bands[:,:-24]+bands[:,24:])
        score[~(clean[:,12:-12]&clean[:,:-24]&clean[:,24:])]=-10
        k=score.argmax(1)
        valid=score.max(1)>2
        if valid.sum()<13 or np.ptp(pos[valid])<.22*length:return None
        offsets=k[valid]-10
        med=np.median(offsets)
        if np.median(abs(offsets-med))>4:return None
        lines.append((n,med))
    delta=np.linalg.solve(np.array([a for a,b in lines]),[b for a,b in lines])
    if np.linalg.norm(delta)>11:return None
    return center+delta*s
