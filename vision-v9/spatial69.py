from contrast69 import *
import time
def offsets(q):
 ctr=q[36];d=.025*norm(q[30]-q[33]);out=[q]
 for sign in [-1,1]:
  T=cv.getRotationMatrix2D(tuple(ctr),4*sign,1.)
  out.extend([q+[sign*d,0],q+[0,sign*d],ctr+(q-ctr)*(1+.04*sign),q@T[:,:2].T+T[:,2]])
 return np.array(out)
def run(src,k):
 camera(k);install(extent());cap=cv.VideoCapture(src)
 a=read(k,'68-final.csv.gz');rows=[];lat=[]
 for i,r in enumerate(a):
  assert cap.grab()
  if not np.isfinite(r[2]):continue
  im=cap.retrieve()[1];g=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
  q=m.project(r[2:8]);measures=[]
  for v in offsets(q)[[0,5,6,7,8]]:
   start=time.perf_counter();scores=contrast(g,offsets(v))
   lat.append(1000*(time.perf_counter()-start))
   measures.extend([scores[0],scores[0]-max(scores[1:])])
  rows.append([i,*measures])
 assert cap.get(7)==len(a)
 np.savetxt(k+'69-spatial.csv.gz',rows,delimiter=',',fmt='%.6f',header='frame,score,margin,dx,mx,dy,my,scale,ms,roll,mr',comments='')
 x=np.array(rows);print(k,'ms',np.percentile(lat,[50,95]),'best',np.sum(x[:,2::2]>0,axis=0))
if __name__=='__main__':run(*sys.argv[1:])
