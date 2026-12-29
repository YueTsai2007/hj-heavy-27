from engine8 import *
for k,n in [('f9e',603),('09d',3710)]:
 a=read(k,'68-final.csv.gz');b=read(k,'8final.csv.gz')
 assert len(a)==len(b)==n and (b[:,0]==np.arange(n)).all()
 flags=np.isfinite(a[:,2]);valid=np.isfinite(b[:,4])
 assert valid[flags].all()
 old=list(csv.DictReader(gzip.open(k+'69.csv.gz','rt')))
 new=list(csv.DictReader(gzip.open(k+'8final.csv.gz','rt')))
 for i,r in enumerate(new):
  assert (r['source']!='none')==valid[i]
  if r['state']=='TRACK':
   assert i>0 and old[i]['evidence']==old[i-1]['evidence']=='corroborated'
   assert r['source']=='base'
  if r['source']=='recover':assert r['state']=='DEGRADED'
 camera(k);install(extent())
 delta=[norm(m.project(a[i,2:8])[36]-m.project(b[i,4:10])[36]) for i in np.where(flags)[0]]
 assert max(delta)<.951
 print(k,'max shift',max(delta),'recovered',np.flatnonzero(valid&~flags))
