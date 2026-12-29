from radius68 import *
def main(src,k):
 camera(k);install(extent())
 data=read(k,'67-strict.csv.gz')
 flow={int(r[0]):r[5:].reshape(2,3) for r in read(k,'67-local.csv.gz')}
 cap=cv.VideoCapture(src);records=[];phase=0
 names=['clean','dx','dy','scale','roll']
 for i,r in enumerate(data):
  assert cap.grab()
  if not np.isfinite(r[2]):phase=0;continue
  if phase==0:
   panels=[PanelAudit() for _ in names];motions=[Motion() for _ in names]
  q=m.project(r[2:])[30:]
  mag=np.clip((phase-9)/8,0,1)
  im=cap.retrieve()[1];span=norm(q[0]-q[3]);offset=.025*mag*span
  mat=cv.getRotationMatrix2D(tuple(q[6]),4*mag,1)
  trials=[q,q+[offset,0],q+[0,offset],q[6]+(q-q[6])*(1+.04*mag),q@mat[:,:2].T+mat[:,2]]
  for name,v,p,h in zip(names,trials,panels,motions):
   status,_=p.step(i,im,v,True)
   delta=h.check(v,flow.get(i))
   if phase>=17:records.append([i,name,int(status=='supported'),int(delta<.016),int(status=='supported' and delta<.016)])
  phase=(phase+1)%30
 assert len(data)==cap.get(7)
 for name in names:
  res=np.array([r[2:] for r in records if r[1]==name])
  print(k,name,len(res),res.sum(0))
 with gzip.open(k+'68-radiusdrift.csv.gz','wt') as f:
  w=csv.writer(f);w.writerow(['frame','test','panel','flow','both']);w.writerows(records)
if __name__=='__main__':main(*sys.argv[1:])
