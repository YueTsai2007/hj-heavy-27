"""Keep camera bearing fixed. Filter local rotation and relative scale residuals."""
from engine8 import *
import os
variant=os.environ.get("M3T_VARIANT","9")
if variant not in ("9","91"):raise ValueError(variant)
for k in ['f9e','09d']:
 camera(k);install(extent());a=read(k,'8final.csv.gz');b=read(k,variant+'fit.csv.gz')
 flow={int(r[0]):r[5:].reshape(2,3) for r in read(k,"67-local.csv.gz")}
 prev=None
 with gzip.open(k+variant+'lock.csv.gz','wt') as f:
  w=csv.writer(f);w.writerow('frame,valid,delta_deg,depth_ratio,rx,ry,rz,tx,ty,tz'.split(','))
  for i,(r,t) in enumerate(zip(a,b)):
   z=r[4:10];y=t[4:10]
   if not np.isfinite(z).all():
    prev=None;w.writerow([i,0,*['']*8]);continue
   R=cv.Rodrigues(z[:3])[0];rel=cv.Rodrigues(cv.Rodrigues(y[:3])[0]@R.T)[0].ravel()
   d=np.r_[rel,np.log(y[5]/z[5])]
   if prev is not None and norm(z[:3]-old[:3])<.12 and abs(z[5]/old[5]-1)<.07:
    alpha=.25
    if i in flow:
     p=m.project(old)[36]
     if norm(flow[i]@np.r_[p,1]-p)<.35:alpha=.02
    d=(1-alpha)*prev+alpha*d
   else:d*=.25
   prev=d;old=z
   x=z.copy()
   if norm(d)>1e-6:
    x[:3]=cv.Rodrigues(cv.Rodrigues(d[:3])[0]@R)[0].ravel()
    x[3:]*=np.exp(d[3])
   assert norm(m.project(z)[36]-m.project(x)[36])<.00001
   w.writerow([i,1,np.rad2deg(norm(d[:3])),np.exp(d[3]),*x])
