from signature68 import *
def feature(im,q):
 # Rectify the canonical six sides using the projection of the front face.
 v=X[30:36,:2];d=np.roll(v,-1,axis=0)-v
 n=d[:,[1,0]]*[1,-1]/norm(d,axis=1)[:,None]
 mid=v[:,None,:]+np.linspace(.18,.82,13)[None,:,None]*d[:,None,:]
 x=mid[:,:,None,:]+n[:,None,None,:]*norm(v[0]-v[3])*np.linspace(-.10,.15,21)[None,None,:,None]
 pts=x.reshape(1,-1,2).astype('f')
 x=np.array([cv.perspectiveTransform(pts,cv.getPerspectiveTransform(v[[0,1,3,4]].astype('f'),t[[0,1,3,4]].astype('f'))) for t in q])
 bgr=cv.remap(im,x.astype('f').reshape(-1,21,2),None,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT,borderValue=(255,255,255))
 lum=cv.cvtColor(bgr,cv.COLOR_BGR2GRAY).reshape(len(q),6,13,21)
 # Use peripheral strips only. Robust across the edge; cap white highlights.
 y=np.log(8+np.median(lum,axis=2))
 y-=y.mean(axis=2,keepdims=True)
 return y/np.maximum(norm(y,axis=2,keepdims=True),.5)
def run(src,k):
 camera(k);install(extent());cap=cv.VideoCapture(src)
 data=read(k,'67-strict.csv.gz')
 old={int(r[0]):r[3:9] for r in read(k,'65-combined.csv.gz')}
 retry={int(r[0]):r[3:] for r in read(k,'66-retry.csv')}
 rows=[];times=[];features=[]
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
  start=time.perf_counter();features.append(feature(im,np.array(cand)))
  times.append((time.perf_counter()-start)*1e3)
  rows.append([i,int(accepted),int(i in old)])
 assert len(data)==int(cap.get(7))
 a=np.asarray(rows);features=np.asarray(features)
 default=np.loadtxt('recttemplate68.csv',delimiter=',')
 template=default.copy()
 scores=[];last=-10
 for (i,accepted,old),f in zip(a,features):
  if i-last>3:template=default.copy()
  scores.append((f*template).sum(2))
  if old:
   template=.83*template+.17*f[0]
   template/=np.maximum(norm(template,axis=1,keepdims=True),1e-6)
   last=i
 scores=np.asarray(scores)
 np.savetxt(k+'68-online.csv.gz',np.c_[a,scores.reshape(len(a),-1)],delimiter=',',fmt='%.4f')
 print(k,len(data),len(rows),'eight candidates ms',np.percentile(times,[50,95]))
 for label,sel in [('eval',(a[:,2]>0)&((k=='09d')|(a[:,0]<300)|(a[:,0]>=380))),('reject',a[:,1]==0),('retry',(a[:,1]>0)&(a[:,2]==0))]:
  if not sel.any():continue
  x=scores[sel].mean(2)
  print(label,len(x),x.mean(0).round(3),'wins',np.mean(x[:,:1]>x[:,2:],0).round(3),'best',np.mean(x[:,0]>x[:,2:].max(1)))
if __name__=='__main__':run(*sys.argv[1:])
