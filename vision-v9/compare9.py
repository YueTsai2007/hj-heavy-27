from engine8 import *
def run(k,suffix):
 camera(k);install(extent())
 base=read(k,'8final.csv.gz')
 raw=read(k,suffix+'.csv.gz');labels={}
 for j,r in enumerate(csv.DictReader(open(k+'8review.csv'))):
  if k=='f9e' and j<2:continue
  prefix='review_' if int(r['valid']) else ''
  if not prefix and int(r['masks'])<2:continue
  labels[int(r['frame'])]=int(r['slot']),np.array([r[prefix+'x'],r[prefix+'y']],float)
 records=[];patch=[];worst=[]
 for row in raw:
  i,tag,age=map(int,row[:3])
  if not age:continue
  if not np.isfinite(base[i,4]):continue
  q=m.project(row[4:]);b=m.project(base[i,4:10]);span=norm(b[30]-b[33])
  err=norm(q[36]-b[36]);drift=np.median(norm(q[slots]-b[slots],axis=2))
  records.append([i,age,row[3],err,drift,err/span,tag])
  if i in labels:
   j,y=labels[i];patch.append([norm(a[slots[j]].mean(0)-y) for a in [b,q]])
 a=np.array(records)
 print(k,suffix,len(a),'latency,center,strip,over3%',np.round(np.percentile(a[:,2:5],[50,95],axis=0),3).tolist(),sum(a[:,5]>.03),'worst',a[a[:,5].argsort()[-5:],0].astype(int))
 print('label',len(patch),np.round(np.percentile(patch,[50,95],axis=0),2).tolist())
for k in ['f9e','09d']:
 for s in sys.argv[1:]:run(k,s)
