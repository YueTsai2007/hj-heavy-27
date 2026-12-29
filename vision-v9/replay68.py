"""Replay recorded V6.7 poses with live V6.8 image checks. No actuation."""
from guard68 import Motion,PanelAudit
from local67 import track
from extent66 import *
from collections import Counter
import time
def run(src,k):
 camera(k);install(extent());cap=cv.VideoCapture(src)
 with gzip.open(k+'67-strict.csv.gz','rt') as f:base=list(csv.DictReader(f))
 assert len(base)==int(cap.get(7)) and cap.isOpened()
 flow=Motion();panel=PanelAudit();old=None;elapsed=[];count=Counter()
 with gzip.open(k+'68-final.csv.gz','wt') as f:
  writer=csv.writer(f)
  writer.writerow(['frame','source','rx','ry','rz','tx','ty','tz','panel','similarity','margin','history_error'])
  for i,r in enumerate(base):
   assert cap.grab() and i==int(r['frame'])
   if not r['rx']:
    old=None;flow=Motion()
    writer.writerow([i,r['status']]+['']*6+['lost','','',''])
    count['lost']+=1;continue
   im=cap.retrieve()[1];start=time.perf_counter()
   z=np.array([float(r[name]) for name in ('rx','ry','rz','tx','ty','tz')])
   uv=m.project(z)
   gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
   M=None if old is None else track(old,gray,prev)
   old,prev=gray,uv
   flag,s=panel.step(i,im,uv[30:],r['status']=='base')
   err=flow.check(uv[30:],M)
   status='consistent' if flag=='supported' and err<.016 else 'unverified'
   elapsed.append(1000*(time.perf_counter()-start))
   count[status]+=1
   writer.writerow([i,r['status'],*z,status,*np.round([s[0],s[0]-max(s[1:]),err],6)])
 print(k,count,'postprocess P50/P95 ms',np.percentile(elapsed,[50,95]).round(3))
if __name__=='__main__':run(*sys.argv[1:])
