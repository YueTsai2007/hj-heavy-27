import csv,numpy as np,collections
a=list(csv.DictReader(open('final3.csv')))
b=list(csv.DictReader(open('template09.csv')))
for l,r in [(0,330),(360,1800),(900,1650),(1860,3710)]:
 print(l,r,collections.Counter(x['status'] for x in a[l:r]))
for name in ['measured','predict','panel']:
 d=[]
 for u,v in zip(a[360:1800],b[30:1470]):
    if u['status']==name and v['x']:
        x,y=('panel_x','panel_y') if name=='panel' else ('u','v')
        d.append((np.hypot(float(u[x])-float(v['x']),float(u[y])-float(v['y'])),u['frame']))
 if d:print(name,len(d),np.percentile([x for x,i in d],[50,95,100]),max(d))
