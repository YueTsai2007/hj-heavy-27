"""Hide measured inlay sets, never replace a missing pose with an extrapolation."""
from engine8 import *
for k in ['f9e','09d']:
 camera(k);install(extent());_,obs=load(k)
 a=read(k,'68-final.csv.gz');g=read(k,'G.csv');v=cv.VideoCapture(source(k));cv.setNumThreads(1)
 logs={}
 for i,r in enumerate(a):
  assert v.grab()
  if not np.isfinite(r[2]) or len(obs.get(i,{}))<5 or i%7:continue
  im=v.retrieve()[1];q=m.project(r[2:8]);span=norm(q[30]-q[33])
  p=g[i,3:].reshape(37,3)
  for mode in range(8):
   img=im.copy();o=obs[i].copy();z=r[2:8].copy()
   if mode in range(1,5):
    for j in [(i+j)%6 for j in range(mode)]:
     o.pop(j,None);cv.fillConvexPoly(img,np.rint(q[slots[j]]).astype('i'),(8,8,8))
   if mode==5:img=cv.blur(img,(11,1))
   if mode==6:img=(img*.35).astype('uint8')
   if mode==7:img=cv.convertScaleAbs(img,alpha=1.65,beta=20)
   gray=cv.max(img[:,:,1],cv.cvtColor(img,cv.COLOR_BGR2GRAY))
   t=retry(p,o,None,gray)[0] if len(o)>=2 else None
   logs.setdefault(mode,[]).append(norm(m.project(t)[36]-q[36])/span if t is not None else np.nan)
 for mode,rows in logs.items():
  x=np.array(rows);print(k,mode,len(x),np.isfinite(x).sum(),sum(x>.03))
