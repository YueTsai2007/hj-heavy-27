"""Causal residual filter. Apply bounded translation correction only."""
from engine8 import *
def fuse(k,mode):
 camera(k);install(extent());a=read(k,'8.csv.gz')
 flow={int(r[0]):r[5:].reshape(2,3) for r in read(k,'67-local.csv.gz')}
 past=[];prev=None;res=[];timing=[]
 for i,r in enumerate(a):
  z=r[4:10].copy();M=flow.get(i)
  if not np.isfinite(z).all():
   past=[];prev=None;res.append(z);continue
  start=time.perf_counter();q=m.project(z);span=norm(q[30]-q[33])
  if prev is None or M is None:
   past=[];P=np.eye(3)*.25
  else:
   past=[v@M[:,:2].T+M[:,2] for v in past[-5:]]
   center=q[36];pred=past[-1];delta=pred[36]-center
   err=np.median(norm(pred-q,axis=1))/span
   if err<.024 and norm(delta)<max(1.2,.025*span):
    bound=min(.95,.009*span)
    if mode=='window':
     shift=np.median([v[36]-center for v in past]+[np.zeros(2)],axis=0)
    elif mode=='ekf':
     # observation h(t)=(fx*tx/tz+cx, fy*ty/tz+cy)
     H=cv.projectPoints(m.X[36:],z[:3],z[3:],m.K,m.D)[1][:,3:6]
     unit=z[5]/m.K[0,0]
     P+=np.diag([1,1,.01])*(unit*(.14+15*err))**2
     R=np.eye(2)*(.38+.001*span)**2
     K=P@H.T@np.linalg.inv(H@P@H.T+R)
     L=np.eye(3)-K@H;P=L@P@L.T+K@R@K.T
     shift=delta-H@K@delta
    else:shift=np.zeros(2)
    shift*=min(1,bound/max(norm(shift),1e-6))
    z[3:5]+=shift*z[5]/np.diag(m.K)[:2]
   else:past=[];P=np.eye(3)*.25
  prev=m.project(z);past.append(prev if mode=='ekf' else q)
  timing.append((time.perf_counter()-start)*1000);res.append(z)
 return np.array(res),np.percentile(timing,[50,95])

def report(k,split,save=False):
 states=list(csv.DictReader(gzip.open(k+'8.csv.gz','rt')))
 labels=list(csv.DictReader(open(k+'8labels.csv')))
 data=read(k,'8.csv.gz');flow=read(k,'67-local.csv.gz')
 for mode in ['raw','window','ekf']:
  z,ms=fuse(k,mode)
  uv=np.array([m.project(t) for t in z])
  errors=[];st=[];fast=[]
  for row in labels:
   if row['split']!=split or int(row['masks'])<2:continue
   i=int(row['frame']);j=int(row['slot'])
   if not np.isfinite(z[i]).all():continue
   y=np.array([row['x'],row['y']],float)
   errors.append(norm(uv[i,slots[j]].mean(0)-y))
  for r in flow:
   i=int(r[0]);M=r[5:].reshape(2,3);delta=uv[i,36]-uv[i-1,36]
   movement=M@np.r_[uv[i-1,36],1]-uv[i-1,36]
   if not np.isfinite(delta).all():continue
   if norm(movement)<.35:st.append(norm(delta))
   if norm(movement)>2:fast.append(norm(delta-movement))
  print(k,mode,split,len(errors),'label,still,fast,ms',np.round([np.percentile(e,[50,95]) for e in [errors,st,fast]]+[ms],3).tolist())
  if save and mode=='ekf':
   with gzip.open(k+'8final.csv.gz','wt') as f:
    w=csv.DictWriter(f,fieldnames=states[0].keys());w.writeheader()
    for row,t in zip(states,z):
     if np.isfinite(t).all():row.update(zip('rx ry rz tx ty tz'.split(),t))
     w.writerow(row)
if __name__=='__main__':
 for k in ['f9e','09d']:report(k,sys.argv[1],len(sys.argv)>2)
