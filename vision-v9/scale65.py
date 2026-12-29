"""Diagnostic using cached observations and the original replay intrinsics only."""
from dense65 import *
def camera(k):
 w,h=(1280,592) if k=='f9e' else (960,448)
 m.K=np.array([[.75*w,0,w/2],[0,.75*w,h/2],[0,0,1]])
 m.D=np.zeros(5)
def scaled(factor):
 model=X.copy()
 for idx in slots:
  a=X[idx]
  model[idx]=a.mean(0)+(a-a.mean(0))*factor
 return model
def estimate():
 camera('f9e');poses,obs=load('f9e');ratios=[]
 for i,z in poses.items():
  uv=m.project(z)
  for j,q in obs[i].items():
   ratios.append(cv.contourArea(q.astype('f'))/max(.1,cv.contourArea(uv[slots[j]].astype('f'))))
 return float(np.sqrt(np.median(ratios)))
def evaluate(k,f):
 camera(k);poses,obs=load(k)
 data=np.genfromtxt(k+'G.csv',delimiter=',',skip_header=1)
 rows=[];alternative=scaled(f)
 for i in poses:
  j=i%6;a=obs[i]
  if j not in a or len(a)<4:continue
  row=[i,j]
  for model in (X,alternative):
   m.X=model
   fit=m.solve(data[i,3:].reshape(37,3),a,j)
   if fit is None:row.extend([np.nan]*2);continue
   uv=m.project(fit[0])[slots[j]]
   row.extend([norm(uv-a[j],axis=1).mean(),norm(uv.mean(0)-a[j].mean(0))])
  rows.append(row)
 m.X=X
 t=np.array(rows);valid=t[np.isfinite(t).all(1)]
 print(k,f,len(t),np.isfinite(t[:,[2,4]]).sum(0),len(valid),np.percentile(valid[:,2:],[50,95],axis=0))
 np.savetxt(k+'65-scale.csv',t,delimiter=',',fmt='%.5f',header='frame,slot,corner64,center64,cornerScaled,centerScaled',comments='')
if __name__=='__main__':
 f=estimate()
 for k in ['f9e','09d']:evaluate(k,f)
