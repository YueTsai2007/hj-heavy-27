from engine8 import *
import os
variant=os.environ.get("M3T_VARIANT","9")
if variant not in ("9","91"):raise ValueError(variant)
for k in ['f9e','09d']:
 camera(k);install(extent())
 a,b,c=[read(k,s+'.csv.gz') for s in ('8final',variant+'fit',variant+'lock')]
 rows=[]
 for r in read(k,'67-local.csv.gz'):
  i=int(r[0]);M=r[5:].reshape(2,3)
  if not np.isfinite(a[i-1:i+1,4]).all():continue
  p=m.project(a[i-1,4:10])[36]
  if norm(M@np.r_[p,1]-p)>=.35:continue
  vals=[]
  for d in (a,b,c):
   z,y=d[i-1,4:10],d[i,4:10]
   e=norm(m.project(z)[slots]-m.project(y)[slots],axis=2)
   theta=norm(cv.Rodrigues(cv.Rodrigues(z[:3])[0]@cv.Rodrigues(y[:3])[0].T)[0])
   vals.extend([np.median(e),np.rad2deg(theta),abs(y[5]/z[5]-1)*100])
  rows.append(vals)
 print(k,len(rows),'strip,deg,depth_pct',np.percentile(rows,[50,95],axis=0).round(4))
 t=read(k,variant+'prior.csv.gz');print('gap trials',t[~np.isfinite(a[t[:,0].astype(int),4]),0].astype(int))
