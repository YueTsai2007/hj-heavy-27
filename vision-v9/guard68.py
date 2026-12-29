from detail68 import *
from collections import deque
class Motion:
 def __init__(self):self.history=deque(maxlen=24)
 def check(self,q,M):
  if M is None:self.history.clear()
  else:
   for j,v in enumerate(self.history):self.history[j]=v@M[:,:2].T+M[:,2]
  delta=np.nan
  if len(self.history)>=4:
   predicted=np.median(np.array(self.history),axis=0)
   delta=np.median(norm(predicted-q,axis=1))/norm(q[0]-q[3])
   radius=lambda v:np.median(norm(v[:6]-v[6],axis=1))
   drift=abs(np.log(radius(q)/radius(predicted)))
   checked=max(delta,.80*drift)
  if not np.isfinite(delta) or delta<.016:self.history.append(q.copy())
  return checked if np.isfinite(delta) else delta
def run(src,k):
 camera(k);install(extent());cap=cv.VideoCapture(src)
 retries=set(read(k,"66-retry.csv")[:,0])
 data=read(k,'67-strict.csv.gz')
 flow={int(r[0]):r[5:].reshape(2,3) for r in read(k,'67-local.csv.gz')}
 tracker=PanelAudit();motion=Motion();adversary=Motion();test=PanelAudit()
 stats=[];phase=0;results=[];lat=[]
 for i,r in enumerate(data):
  assert cap.grab()
  if not np.isfinite(r[2]):
   phase=0;test=PanelAudit();adversary=Motion();motion=Motion()
   results.append([i,'lost',np.nan,np.nan]);continue
  im=cap.retrieve()[1];uv=m.project(r[2:])[30:]
  start=time.perf_counter()
  flag,s=tracker.step(i,im,uv,i not in retries)
  delta=motion.check(uv,flow.get(i))
  status='consistent' if flag=='supported' and delta<.016 else 'unverified'
  lat.append((time.perf_counter()-start)*1e3)
  results.append([i,status,s[0],delta])
  if phase==0:test=PanelAudit();adversary=Motion()
  wrong=uv+[max(0,min(1,(phase-9)/8))*.025*norm(uv[0]-uv[3]),0.]
  state,_=test.step(i,im,wrong,True)
  gap=adversary.check(wrong,flow.get(i))
  if phase>=17:stats.append([i,state=='supported',gap<.016,state=='supported' and gap<.016,np.isfinite(gap)])
  phase=(phase+1)%30
 assert cap.get(7)==len(results)
 with gzip.open(k+'68-guard.csv.gz','wt') as f:
  w=csv.writer(f);w.writerow(['frame','panel','similarity','motion_ratio']);w.writerows(results)
 print(k,'lat',np.percentile(lat,[50,95]),'verified',sum(x[1]=='consistent' for x in results),'test',len(stats),np.sum(np.array(stats)[:,1:],axis=0))
if __name__=='__main__':
 k=sys.argv[2]
 run(sys.argv[1],k)
