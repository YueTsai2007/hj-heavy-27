import csv,gzip,numpy as np
for k,n in [('f9e',603),('09d',3710)]:
 def load(s):
  with gzip.open(k+s+'.csv.gz','rt') as f:return list(csv.DictReader(f))
 a,b,c=map(load,['67-strict','68-final','68-rebuilt'])
 assert len(a)==len(b)==len(c)==n
 for i,(x,y,z) in enumerate(zip(a,b,c)):
  assert int(x['frame'])==int(y['frame'])==int(z['frame'])==i
  assert y['panel']==z['panel'],i
  for t in ['rx','ry','rz','tx','ty','tz']:
   if not x[t]:assert not y[t] and not z[t]
   else:assert float(x[t])==float(y[t]) and abs(float(y[t])-float(z[t]))<.00001,(i,t)
 print(k,n,'all poses and flags verified')
