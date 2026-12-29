from engine8 import *
for k in ['f9e','09d']:
 camera(k);install(extent())
 a=read(k,'68-final.csv.gz');b=read(k,'8final.csv.gz')
 c={int(r[0]):r[3:9] for r in read(k,'65-combined.csv.gz')}
 stats=[];extra=[]
 for j,r in enumerate(csv.DictReader(open(k+'8review.csv'))):
  i=int(r['frame']);idx=slots[int(r['slot'])]
  if (k=='f9e' and j<2) or not np.isfinite(b[i,4]):continue
  field='review_' if int(r['valid']) else ''
  if not field and int(r['masks'])<2:continue
  y=np.array([r[field+'x'],r[field+'y']],float)
  def err(z):return norm(m.project(z)[idx].mean(0)-y)
  if np.isfinite(a[i,2]):stats.append([err(c[i]) if i in c else np.nan,err(a[i,2:8]),err(b[i,4:10])])
  else:extra.append(err(b[i,4:10]))
 print(k,len(stats),'V65 V69 V8',np.nanpercentile(stats,[50,95],axis=0).round(3),'extra',len(extra),np.percentile(extra,[50,95]) if extra else '-')
