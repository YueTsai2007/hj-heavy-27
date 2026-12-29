"""Replay V6.4 observations through V6.6 solve, V6.7 reacquisition and V6.8 validation."""
from rotation66 import Angle
from strict67 import pose_gate
from guard68 import Motion,PanelAudit
from local67 import track
from extent66 import *
import time
def retry(p,obs,last,M):
 if last is None or M is None or len(obs)<4:return
 fit=m.solve(p,obs)
 if not fit:return
 z=fit[0];uv=m.project(z);span=norm(uv[30]-uv[33])
 if not pose_gate(last,z):return
 diffs=[norm(uv[slots[j]]-q,axis=1).mean() for j,q in obs.items()]
 if sum(e<max(3,.04*span) for e in diffs)<3 or np.median(diffs)>=max(2,.025*span):return
 shifted=m.project(last)@M[:,:2].T+M[:,2]
 e=norm(uv-shifted,axis=1)
 if e[36]>=max(1.5,.015*span) or np.median(e[slots])>=max(1.6,.02*span):return
 for j,q in obs.items():
  held=m.solve(p,obs,j)
  if not held or norm(m.project(held[0])[slots[j]]-q,axis=1).mean()>max(3,.06*span):return
 return z
def run(src,k):
 cap=cv.VideoCapture(src);setup(cap);install(extent())
 poses,obs=load(k);a=np.genfromtxt(k+'G.csv',delimiter=',',skip_header=1)
 assert cap.get(7)==len(a)
 rot=Angle('soft');flow=Motion();panel=PanelAudit()
 previous=last=None;lat=[];counts={}
 with gzip.open(k+'68-rebuilt.csv.gz','wt') as out:
  writer=csv.writer(out);writer.writerow('frame,source,rx,ry,rz,tx,ty,tz,panel'.split(','))
  for i,row in enumerate(a):
   assert i==row[0] and cap.grab()
   slots_i=obs.get(i,{});z=None
   if i in poses or (len(slots_i)>=4 and last is not None and row[2]>=.35):
    im=cap.retrieve()[1];start=time.perf_counter()
    gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
    M=None if last is None else track(previous,gray,m.project(last))
    p=row[3:].reshape(37,3)
    if i in poses:
     seed=m.solve(p,slots_i)
     if seed:
      raw=d.refine(cv.max(gray,im[:,:,1]),seed[0],slots_i)[0]
      z=rot.update(i,raw.round(6)).round(6);source='base'
    else:
     z=retry(p,slots_i,last,M);source='retry'
    if z is not None:
     z=z.round(6);q=m.project(z)[30:]
     flag,_=panel.step(i,im,q,source=='base')
     gap=flow.check(q,M)
     state='consistent' if flag=='supported' and gap<.016 else 'unverified'
     counts[source]=counts.get(source,0)+1
     writer.writerow([i,source,*z,state]);previous=gray
    lat.append(1000*(time.perf_counter()-start))
   if z is None:
    writer.writerow([i,'lost']+['']*6+['lost']);flow=Motion()
   last=z
 print(k,counts,'cached-observation postprocessing ms',np.percentile(lat,[50,95]))
if __name__=='__main__':run(*sys.argv[1:])
