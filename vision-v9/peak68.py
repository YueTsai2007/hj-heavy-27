from strict67 import *
import time
def score(im,q):
 v=q[:,:6];d=np.roll(v,-1,axis=1)-v
 n=d[:,:,[1,0]]*[1,-1]/np.maximum(norm(d,axis=2)[:,:,None],1)
 span=norm(v[:,0]-v[:,3],axis=1)
 mid=v[:,:,None,:]+np.linspace(.18,.82,15)[None,:,None]*d[:,:,None,:]
 step=np.clip(span*.028,2.2,7)
 x=mid[:,:,:,None,:]+n[:,:,None,None,:]*step[:,None,None,None,None]*np.array([-2,-1,-.5,.5,1,2])[None,None,None,:,None]
 bgr=cv.remap(im,x.astype('f').reshape(-1,6,2),None,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT,borderValue=(255,255,255))
 b,g,r=cv.split(bgr)
 bad=((g>130)&(b>130)&(r<g*.75))|((b==255)&(r==255)&(g==255))
 lum=cv.cvtColor(bgr,cv.COLOR_BGR2GRAY).reshape(len(q),6,15,6).astype(float)
 valid=~bad.reshape(lum.shape).any(-1)
 inside=np.median(lum[:,:,:,:3],axis=3)
 outer=np.median(lum[:,:,:,3:],axis=3)
 contrast=(outer-inside)/np.sqrt(inside+10)
 near=(lum[:,:,:,3]-lum[:,:,:,2])/np.sqrt(inside+10)
 inner=(lum[:,:,:,1]-lum[:,:,:,0])/np.sqrt(inside+10)
 outerrise=(lum[:,:,:,5]-lum[:,:,:,4])/np.sqrt(inside+10)
 score=np.clip(near,0,2.5) - .45*np.clip(inner,0,2.5) - .45*np.clip(outerrise,0,2.5)
 strength=score*valid*(inside<55)
 return strength.mean(2), (valid&(contrast>1)&(near>0)).mean(2)
def run(src,k):
 camera(k);install(extent());cap=cv.VideoCapture(src)
 data=read(k,'67-strict.csv.gz')
 old={int(r[0]):r[3:9] for r in read(k,'65-combined.csv.gz')}
 retry={int(r[0]):r[3:] for r in read(k,'66-retry.csv')}
 rows=[];times=[]
 for i,r in enumerate(data):
  assert cap.grab()
  accepted=np.isfinite(r[2])
  if not accepted and i not in retry:continue
  im=cap.retrieve()[1]
  z=r[2:] if accepted else retry[i]
  uv=m.project(z)[30:];span=norm(uv[0]-uv[3])
  cand=[uv,m.project(old[i])[30:] if i in old else uv]
  for axis in range(2):
   for sign in [-1,1]:cand.append(uv+np.eye(2)[axis]*span*.10*sign)
  for s in [.86,1.14]:cand.append(uv[6]+(uv-uv[6])*s)
  start=time.perf_counter()
  quality,support=score(im,np.array(cand))
  times.append((time.perf_counter()-start)*1e3)
  rows.append([i,int(accepted),int(i in old),*quality.ravel(),*support.ravel()])
 assert len(data)==int(cap.get(7))
 np.savetxt(k+'68-peak.csv.gz',rows,delimiter=',',fmt='%.4f')
 print(k,len(data),len(rows),'eight candidates ms',np.percentile(times,[50,95]))
if __name__=='__main__':run(*sys.argv[1:])
