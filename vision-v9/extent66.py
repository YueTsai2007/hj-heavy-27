"""Anisotropic effective plate boundary from first video only."""
from dimensions66 import *
import dense65 as d
def extent(long=1.319,thick=1.026):
 model=X.copy()
 for idx in slots:
  q=X[idx];mid=np.repeat([q[:2].mean(0),q[2:].mean(0)],2,axis=0)
  center=q.mean(0)
  model[idx]=center+(mid-center)*thick+(q-mid)*long
 return model
def install(x):
 d.X=m.X=x
 d.samples=((1-d.u)*x[d.A,None]+d.u*x[d.B,None]).reshape(-1,3)
def test(k):
 camera(k);poses,obs=load(k)
 a=np.genfromtxt(k+'G.csv',delimiter=',',skip_header=1)
 models=[scaled(factor),extent(),extent(1.319,1.),extent(1.,1.026)]
 cache=[]
 for i in poses:
  j=i%6
  if j not in obs[i] or len(obs[i])<4:continue
  row=[i,j]
  for x in models:
   m.X=x
   trial=m.solve(a[i,3:].reshape(37,3),obs[i],j)
   if not trial:row.extend([np.nan]*2);continue
   error=m.project(trial[0])[slots[j]]-obs[i][j]
   row.extend([norm(error,axis=1).mean(),norm(error.mean(0))])
  cache.append(row)
 t=np.array(cache)
 print(k,len(t),np.isfinite(t[:,2::2]).sum(0))
 print(np.percentile(t[np.isfinite(t).all(1),2:],[50,95],axis=0).round(4))
 np.savetxt(k+'66-ablation.csv.gz',t,delimiter=',',fmt='%.5f',header='frame,slot,iso,iso_center,both,both_center,long,long_center,thick,thick_center',comments='')
if __name__=='__main__':
 for k in ['f9e','09d']:test(k)
