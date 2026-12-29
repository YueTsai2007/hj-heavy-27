"""Separate display/measurement contours. No pose feedback."""
from engine8 import *
def measure(gray,q):
 p=q[slots];e=np.roll(p,-1,1)-p
 l=norm(e,axis=2)
 n=e[:,:,[1,0]]*[1.,-1.]/np.maximum(l[:,:,None],.01)
 n*=np.sign(((p-p.mean(1,keepdims=True))*n).sum(2,keepdims=True))
 span=norm(q[30]-q[33]);R=max(3,min(10,round(.05*span)))
 t=np.arange(-R-1,R+1.1,.5)
 u=np.linspace(.2,.8,9)[None,None,:,None]
 xy=(p[:,:,None]+u*e[:,:,None])[:,:,:,None]+n[:,:,None,None,:]*t[None,None,None,:,None]
 profile=cv.remap(gray,xy.reshape(-1,len(t),2).astype('f'),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE).astype(float)
 grad=profile[:,:-4]-profile[:,4:]
 idx=(grad/(1+(t[2:-2]/R)**2)).argmax(1)
 rows=np.arange(len(idx));idx=np.clip(idx,1,grad.shape[1]-2)
 a,b,c=[grad[rows,idx+j] for j in (-1,0,1)]
 delta=t[idx+2]+.25*np.clip((c-a)/np.maximum(2*b-a-c,.2),-1,1)
 delta=delta.reshape(6,4,9);d=np.median(delta,2)
 good=(((abs(delta-d[:,:,None])<1.5)&(b.reshape(delta.shape)>12)).sum(2)>=5)&(l>3)
 result={}
 for j in np.flatnonzero(good.all(1)):
  A=n[j];B=(p[j]*A).sum(1)+d[j]
  M=np.stack((A,np.roll(A,1,0)),axis=1)
  if min(abs(np.linalg.det(M)))<.35:continue
  corners=np.linalg.solve(M,np.stack((B,np.roll(B,1)),axis=1)[...,None])[:,:,0]
  if not cv.isContourConvex(corners.astype('f')) or max(norm(corners-p[j],axis=1))>1.65*R:continue
  result[j]=corners
 return result
def run(k):
 camera(k);install(extent())
 data=read(k,'8final.csv.gz');v=cv.VideoCapture(source(k))
 with gzip.open(k+'8contours.csv.gz','wt') as f:
  w=csv.writer(f);w.writerow(['frame','slot','ms']+[s+str(i) for i in range(4) for s in 'xy'])
  for i,r in enumerate(data):
   assert v.grab()
   if not np.isfinite(r[4]):continue
   im=v.retrieve()[1];g=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
   start=time.perf_counter();obs=measure(g,m.project(r[4:10]));ms=1000*(time.perf_counter()-start)
   for j,t in obs.items():w.writerow([i,j,ms,*t.ravel()])
if __name__=='__main__':
 for k in ['f9e','09d']:run(k)
