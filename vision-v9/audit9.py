from engine8 import *
import os
variant=os.environ.get("M3T_VARIANT","9")
if variant not in ("9","91"):raise ValueError(variant)
from collections import Counter
for k in ['f9e','09d']:
 camera(k);install(extent())
 a=read(k,'8final.csv.gz');b=read(k,sys.argv[1]+'.csv.gz')
 assert np.array_equal(np.isfinite(a[:,4]),np.isfinite(b[:,4]))
 tags=list(csv.DictReader(gzip.open(k+variant+'fit.csv.gz','rt')))
 print(k,Counter(t['fit'] for t in tags))
 q,p=[np.array([m.project(r[4:10]) for r in d]) for d in (a,b)]
 labels=[]
 for j,r in enumerate(csv.DictReader(open(k+'8review.csv'))):
  if k=='f9e' and j<2:continue
  prefix='review_' if int(r['valid']) else ''
  if not prefix and int(r['masks'])<2:continue
  i=int(r['frame'])
  if not np.isfinite(q[i]).all():continue
  y=np.array([r[prefix+'x'],r[prefix+'y']],float)
  labels.append([i,*[norm(t[i,slots[int(r['slot'])]].mean(0)-y) for t in (q,p)]])
 l=np.array(labels)
 print('visible inlay',len(l),np.percentile(l[:,1:],[50,95],axis=0).round(3),'better/worse',sum(l[:,2]<l[:,1]),sum(l[:,2]>l[:,1]))
 st=[];mov=[]
 for row in read(k,'67-local.csv.gz'):
  i=int(row[0]);M=row[5:].reshape(2,3)
  if not np.isfinite(q[i-1:i+1]).all():continue
  delta=M@np.r_[q[i-1,36],1]-q[i-1,36]
  if norm(delta)<.35:st.append([norm(t[i,36]-t[i-1,36]) for t in (q,p)])
  if norm(delta)>2:mov.append([norm(t[i,36]-t[i-1,36]-delta) for t in (q,p)])
 print('still,fast',np.percentile(st,[50,95],axis=0).round(3),np.percentile(mov,[50,95],axis=0).round(3))
 print('worst regressions',l[(l[:,2]-l[:,1]).argsort()[-4:]].round(2))
