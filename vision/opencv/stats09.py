import csv,numpy as np,itertools,collections
a=list(csv.DictReader(open('field09.csv')))
b=list(csv.DictReader(open('template09.csv')))
for l,r in [(0,330),(360,1800),(1830,3710)]:
 rows=a[l:r]
 print(l,r,len(rows),collections.Counter(x['source'] for x in rows),sum(bool(x['candidate_x']) for x in rows))
def gaps(rows,valid):
 return sorted([(len(z),z[0]['frame'],z[-1]['frame']) for ok,g in itertools.groupby(rows,valid) if not ok and (z:=list(g))],reverse=True)[:4]
print('pose gaps',gaps(a[360:1800],lambda x:x['source']!='LOST'))
print('template',len(b),sum(bool(x['x']) for x in b[30:1470]),gaps(b[30:1470],lambda x:bool(x['x'])))
for k in ['candidate_','filtered_']:
 d=[]
 for u,v in zip(a[360:1800],b[30:1470]):
    if u[k+'x'] and v['x']:d.append(np.linalg.norm([float(u[k+t])-float(v[t]) for t in 'xy']))
 if d:print(k,len(d),np.percentile(d,[50,95,100]))
