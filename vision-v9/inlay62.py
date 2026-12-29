"""python inlay62.py input.mp4 f9e   (requires f9eG.csv)"""
import numpy as np,cv2 as cv,csv,sys
cv.setNumThreads(1)
norm=np.linalg.norm
order=np.array([1,2,4,3])
def refine(g,q):
    # Search for an outward intensity drop, then intersect robust fitted lines.
    center=q.mean(0);lines=[];support=[]
    for a,b in zip(q,np.roll(q,-1,0)):
        v=b-a;length=norm(v)
        if length<2.4:return
        n=np.array([-v[1],v[0]])/length
        if (center-a)@n>0:n=-n
        p=a+np.linspace(.16,.84,11)[:,None]*v
        t=np.arange(-3,3.1,.5)
        xy=(p[:,None,:]+t[None,:,None]*n).astype('f')
        z=cv.remap(g,xy,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE).astype(float)
        grad=z[:,:-4]-z[:,4:]
        idx=(grad-3*abs(t[2:-2])).argmax(1)
        score=grad[np.arange(len(p)),idx]
        ok=score>12
        if ok.sum()<6:return
        pts=p[ok]+t[idx[ok]+2,None]*n
        vx,vy,x,y=cv.fitLine(pts.astype('f'),cv.DIST_HUBER,0,.01,.01).ravel()
        if length<6:
            vx,vy=v/length;x,y=np.median(pts,axis=0)
        if abs(n@[vx,vy])>.45:return
        lines.append([-vy,vx,vy*x-vx*y]);support.append(np.median(score))
    h=np.cross(np.roll(lines,1,0),lines)
    if min(abs(h[:,2]))<.32:return
    out=h[:,:2]/h[:,2:]
    if norm(out-q,axis=1).max()>max(4,.14*max(norm(q-np.roll(q,1,0),axis=1))) or not cv.isContourConvex(out.astype('f')):return
    return out,min(support)
def detect(im,p):
    if not np.isfinite(p).all() or p[0,2]<.45 or min(p[1:,2])<.30:return
    prior=p[order,:2];center=p[0,:2]
    area=cv.contourArea(prior.astype('f'))
    length=max(norm(prior-np.roll(prior,1,0),axis=1))
    if area<20 or length<8:return
    lo=np.maximum(0,np.floor(prior.min(0)-.48*length).astype(int))
    x,y=lo;X,Y=np.ceil(prior.max(0)+.48*length).astype(int)
    if X<=x or Y<=y:return
    roi=im[y:Y,x:X]
    if not roi.size:return
    g=cv.GaussianBlur(cv.max(cv.cvtColor(roi,cv.COLOR_BGR2GRAY),roi[:,:,1]),(3,3),.65)
    prior=prior-lo;center=center-lo
    rect=np.zeros_like(g);cv.fillConvexPoly(rect,np.rint(prior).astype('i'),1)
    inside=g[rect>0]
    if len(inside)<10:return
    high=np.percentile(inside,85);low=np.percentile(g,35)
    if high-low<26:return
    candidates=[]
    for f in (.55,.72,.4,.86,.94,1.,1.06):
        mask=cv.threshold(g,low+(high-low)*f,255,cv.THRESH_BINARY)[1]
        for c in cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
            ratio=cv.contourArea(c)/area
            if not .48<ratio<1.95:continue
            hull=cv.convexHull(c);per=cv.arcLength(hull,True)
            for eps in (.025,.045,.065):
                poly=cv.approxPolyDP(hull,eps*per,True)
                if len(poly)<=4:break
            if len(poly)!=4:continue
            pts=poly[:,0].astype(float)
            if np.any(pts<=0) or np.any(pts>=np.array(g.shape[::-1])-1):continue
            if cv.contourArea(pts.astype('f'),True)*cv.contourArea(prior.astype('f'),True)<0:pts=pts[::-1]
            q=min([np.roll(pts,i,0) for i in range(4)],key=lambda t:norm(t-prior))
            shift=norm(q.mean(0)-center)/length
            shape=norm((q-prior)-(q-prior).mean(0))/(2*length)
            if shift>.41 or shape>.28:continue
            value=shift+.95*shape+.16*abs(np.log(ratio))+.18*abs(f-.55)
            candidates.append((value,q))
    for _,candidate in sorted(candidates,key=lambda r:r[0])[:4]:
        res=refine(g,candidate)
        if res is None:continue
        q,edge=res
        if .52<cv.contourArea(q.astype("f"))/area<1.85:return q+lo,edge
def run(src,k):
    cap=cv.VideoCapture(src)
    data=np.genfromtxt(k+'G.csv',delimiter=',',skip_header=1)
    assert len(data)==int(cap.get(7))
    with open(k+'-edges.csv','w') as file:
        w=csv.writer(file);w.writerow('frame,slot,min_edge,x1,y1,x2,y2,x4,y4,x3,y3'.split(','))
        for i,r in enumerate(data):
            assert cap.grab() and r[0]==i
            if r[2]<.35:continue
            im=cap.retrieve()[1]
            for j,p in enumerate(r[3:93].reshape(6,5,3)):
                result=detect(im,p)
                if result is not None:
                    q,score=result;w.writerow([i,j,score,*q.ravel().round(3)])
if __name__=='__main__':run(*sys.argv[1:])
