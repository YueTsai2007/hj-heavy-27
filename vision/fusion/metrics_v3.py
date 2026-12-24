import csv,numpy as np
for tag,old in [('f9e','previous'),('09d','previous09d')]:
    pairs=np.loadtxt(tag+'.pairs')
    idx=pairs[:,0].astype(int)
    for name in (old,tag):
        with open(name+'.csv') as f:rows=list(csv.DictReader(f))
        p=np.array([[float(r[k+'6'] or 'nan') for k in 'xy'] for r in rows])
        residual=np.linalg.norm(p[idx]-p[idx-1]-pairs[:,1:],axis=1)
        still=np.all(pairs[:,1:]==0,axis=1)
        print(name,'valid pairs',np.isfinite(residual).sum(),'near static median/P95',np.nanpercentile(residual[still],[50,95]),'all median/P95',np.nanpercentile(residual,[50,95]))
