from strict67 import *
def get(k,name):
 with gzip.open(k+name+'.csv.gz','rt') as f:return list(csv.DictReader(f))
for k in ('f9e','09d'):
 old=get(k,'67-strict')
 data=read(k,'66-check.csv.gz')
 byframe={int(i):np.mean(data[data[:,0]==i,6]) for i in np.unique(data[:,0])}
 for s in ('68-sections','68-motion','68-lag','68-reset','68-guard','68-radius'):
  a=get(k,s);assert len(a)==len(old)
  group=np.array([x['panel'] in ['consistent','supported'] for x in a])
  available=np.array([bool(x['rx']) for x in old])
  err=np.array([byframe.get(i,np.nan) for i in range(len(a))])
  print(k,s,group.sum(),sum(available))
  for ok in [group,~group&available]:
   v=err[ok&np.isfinite(err)]
   print(len(v),np.percentile(v,[50,95]).round(3))
