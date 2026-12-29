from anchor68 import *
def run(src,k):
 camera(k);install(extent());cap=cv.VideoCapture(src)
 data=read(k,'67-strict.csv.gz');tracker=PanelAudit()
 rows=[];frozen=None;phase=0
 for i,r in enumerate(data):
  assert cap.grab()
  if not np.isfinite(r[2]):
   phase=0;tracker=PanelAudit();continue
  im=cap.retrieve()[1];uv=m.project(r[2:])[30:]
  if phase==10:frozen=tracker.template.copy() if tracker.template is not None else None
  if phase>=10 and frozen is not None:
   drift=min(1,(phase-9)/8)
   uv=uv+[.025*drift*norm(uv[0]-uv[3]),0.]
   fixed=PanelAudit();fixed.last=i-1;fixed.template=frozen.copy();fixed.anchor=frozen.copy();fixed.anchor_size=norm(uv[0]-uv[3])
   flag0,_=fixed.step(i,im,uv,False)
   flag,_=tracker.step(i,im,uv,True)
   rows.append([i,phase,flag=='supported',flag0=='supported',flag=='cold'])
  else:tracker.step(i,im,uv,True)
  phase=(phase+1)%30
  if phase==0:tracker=PanelAudit()
 x=np.array(rows);y=x[x[:,1]>=17]
 print(k,'drift plateau frames, online, frozen supported, cold',len(y),y[:,2:].sum(0))
if __name__=='__main__':run(*sys.argv[1:])
