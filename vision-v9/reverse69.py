from robust69 import *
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
  q=m.project(r[2:])
  mag=np.clip((phase-9)/8,0,1)
  im=cap.retrieve()[1];span=norm(q[30]-q[33]);offset=-.035*mag*span
  mat=cv.getRotationMatrix2D(tuple(q[36]),-5*mag,1)
  trials=[q,q+[offset,0],q+[0,offset],q[36]+(q-q[36])*(1-.06*mag),q@mat[:,:2].T+mat[:,2]]
  for name,trial,p,h in zip(names,trials,panels,motions):
   v=trial[30:]
   status,_=p.step(i,im,v,True)
   delta=h.check(v,flow.get(i))
   if phase>=17:
    g=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
    scores=contrast(g,offsets(trial))
    old=status=='supported' and delta<.016
    label=grade(status=='supported',old,scores[0],scores[0]-max(scores[1:]))
    records.append([i,name,int(old),int(label=='corroborated'),int(label=='visual_only')])
  phase=(phase+1)%30
 assert len(data)==cap.get(7)
 for name in names:
  res=np.array([r[2:] for r in records if r[1]==name])
  print(k,name,len(res),res.sum(0))
 with gzip.open(k+'69-reverse.csv.gz','wt') as f:
  w=csv.writer(f);w.writerow(['frame','test','base','corroborated','visual_only']);w.writerows(records)
if __name__=='__main__':main(*sys.argv[1:])
