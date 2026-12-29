from guard68 import *
class History:
 def __init__(self):self.history=[]
 def update(self,q,M):
  if M is None:self.history=[]
  else:self.history=[x@M[:,:2].T+M[:,2] for x in self.history[-10:]]
  good=False
  if len(self.history)>=2:
   dev=norm(np.array(self.history)-q,axis=2)
   good=np.median(dev)/norm(q[0]-q[3])<.012
  self.history.append(q)
  return good
def check(k):
 camera(k);install(extent())
 a=read(k,'68-final.csv.gz')
 flow={int(r[0]):r[5:].reshape(2,3) for r in read(k,'67-local.csv.gz')}
 phase=0; tests=['clean','dx','dy','scale','roll']
 with gzip.open(k+'68-guarddrift.csv.gz','rt') as f:
  recorded={(int(r['frame']),r['test']):r for r in csv.DictReader(f)}
 scores={key:[] for key in tests}
 for i,r in enumerate(a):
  if not np.isfinite(r[2]):phase=0;continue
  if phase==0:bank=[History() for key in tests]
  q=m.project(r[2:8])[30:]
  mag=np.clip((phase-9)/8,0,1);offset=.025*mag*norm(q[0]-q[3])
  mat=cv.getRotationMatrix2D(tuple(q[6]),4*mag,1)
  trials=[q,q+[offset,0],q+[0,offset],q[6]+(q-q[6])*(1+.04*mag),q@mat[:,:2].T+mat[:,2]]
  for key,v,h in zip(tests,trials,bank):
   passed=h.update(v,flow.get(i))
   if phase>=17:
    b=recorded[i,key]
    scores[key].append([int(b['both']),int(b['panel'])*passed])
  phase=(phase+1)%30
 for key,rows in scores.items():print(k,key,len(rows),np.sum(rows,axis=0))
if __name__=='__main__':
 for k in ['f9e','09d']:check(k)
