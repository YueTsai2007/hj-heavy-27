"""python inlay63.py input.mp4 prefix. Additional contours only."""
import cv2 as cv, numpy as np,sys,csv
from inlay62 import order,norm
def recover(g,p):
    if not np.isfinite(p).all() or p[0,2]<.68 or min(p[1:,2])<.5:return
    q=p[order,:2]
    if not cv.isContourConvex(q.astype('f')):return
    lengths=norm(np.roll(q,-1,0)-q,axis=1)
    L=lengths.max();W=cv.contourArea(q.astype('f'))/L
    if W<2 or L<8 or L>110:return
    # Each side votes for an offset; clipped median response rejects HUD lines.
    d=np.roll(q,-1,0)-q
    n=d[:,[1,0]]*[1,-1]/lengths[:,None]
    n*=np.sign(((q-q.mean(0))*n).sum(1))[:,None]
    base=q[:,None,:]+np.linspace(.18,.82,13)[None,:,None]*d[:,None,:]
    radius=np.clip(.48*W,2,7)
    t=np.arange(-np.ceil(radius*2),np.ceil(radius*2)+1)*.5
    step=np.clip(.36*W,1.1,2.5)
    xy=base[:,:,None,None,:]+n[:,None,None,None,:]*(t[:,None]+np.array([-step,step]))[:,:,None]
    z=cv.remap(g,xy.reshape(-1,2,2).astype('f'),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE).reshape(4,13,-1,2).astype(float)
    contrast=z[:,:,:,0]-z[:,:,:,1]
    response=np.median(contrast,axis=1)
    idx=(response/(1+.6*(t/radius)**2)).argmax(1)
    scores=response[np.arange(4),idx]
    support=(contrast[np.arange(4),:,idx]>7).mean(1)
    if scores.min()<9 or np.median(scores)<16 or support.min()<.60:return
    line=np.c_[n,-(q*n).sum(1)-t[idx]]
    h=np.cross(np.roll(line,1,0),line)
    if min(abs(h[:,2]))<.45:return
    out=h[:,:2]/h[:,2:]
    if not cv.isContourConvex(out.astype('f')):return
    ratio=norm(np.roll(out,-1,0)-out,axis=1)/lengths
    if min(ratio)<.55 or max(ratio)>1.65 or norm(out.mean(0)-q.mean(0))>.6*W:return
    if (out<0).any() or (out>=g.shape[::-1]).any():return
    return out,scores.min()
def run(src,k):
    a=np.genfromtxt(k+'G.csv',delimiter=',',skip_header=1)
    known={(int(r[0]),int(r[1])) for r in np.genfromtxt(k+'-edges.csv',delimiter=',',skip_header=1)}
    cap=cv.VideoCapture(src);assert len(a)==cap.get(7)
    with open(k+'-extra.csv','w') as f:
        w=csv.writer(f);w.writerow('frame,slot,min_edge,x1,y1,x2,y2,x4,y4,x3,y3'.split(','))
        for i,r in enumerate(a):
            assert cap.grab() and r[0]==i
            if r[2]<.35:continue
            im=cap.retrieve()[1]
            g=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
            for j,p in enumerate(r[3:93].reshape(6,5,3)):
                if (i,j) in known:continue
                res=recover(g,p)
                if res is not None:
                    q,score=res;w.writerow([i,j,score,*q.ravel().round(3)])
if __name__=='__main__':run(*sys.argv[1:])
