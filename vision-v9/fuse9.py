"""Near-view auxiliary fit. Primary 8.1 pose and confidence are never overwritten."""
from apply81 import *
import os
variant=os.environ.get("M3T_VARIANT","9")
if variant not in ("9","91"):raise ValueError(variant)
import time
def blend(k):
 camera(k);install(extent());cv.setNumThreads(1)
 modes=[{int(r[0]):r for r in read(k,variant+s+'.csv.gz')} for s in ('single','prior')]
 a=read(k,'8final.csv.gz');v=cv.VideoCapture(source(k))
 tags=list(csv.DictReader(gzip.open(k+'81final.csv.gz','rt')))
 out=[];cost=[]
 for i,r in enumerate(a):
  assert v.grab()
  z=r[4:10];tag=tags[i]['state'];label='base'
  y=z.copy();elapsed=0.
  if np.isfinite(z).all():
   q=m.project(z);span=norm(q[30]-q[33])
   if span>=100 and modes[0][i][2]>0:
    im=v.retrieve()[1];start=time.perf_counter()
    gray=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
    opts=[('base',z,q)]
    for name,mode in zip(['single','prior'],modes):
     x=mode[i][4:];p=m.project(x)
     if norm(x[:3]-z[:3])>.065 or abs(x[5]/z[5]-1)>.02:continue
     if norm(p[36]-q[36])>.019*span:continue
     opts.append((name,x,p))
    Q=np.stack([o[2] for o in opts])
    c=contrast(gray,Q);h,n=panel(gray,Q)
    b=evidence(gray,Q)
    score=b+.03*c+.10*h
    score[(n<n[0]-1)|(c<c[0]-.12)]=-100
    score[0]+=.005
    label,y,_=opts[score.argmax()]
    if label!='base' and tag=='TRACK' and not check(gray,m.project(y)):
     label='veto';y=z
    elapsed=1000*(time.perf_counter()-start)+sum(mo[i][3] for mo in modes)
    cost.append(elapsed)
  else:label='missing'
  out.append([i,tag,label,elapsed,*y])
 with gzip.open(k+variant+'fit.csv.gz','wt') as f:
  w=csv.writer(f);w.writerow('frame,state,fit,ms,rx,ry,rz,tx,ty,tz'.split(','));w.writerows(out)
 print(k,'ms',np.percentile(cost,[50,95]) if cost else 'inactive')
if __name__=='__main__':
 for k in ['f9e','09d']:blend(k)
