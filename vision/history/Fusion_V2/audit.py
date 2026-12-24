"""Recompute temporal and pixel metrics using only included CSVs."""
import csv
import numpy as np
from verify import *
for tag,old in [('f9e','previous'),('09d','previous09d')]:
    pairs=np.loadtxt(tag+'.pairs')
    idx=pairs[:,0].astype(int)
    for name in (old,tag):
        with open(name+'.csv') as f: rows=list(csv.DictReader(f))
        p=np.array([[float(r[k+'6'] or 'nan') for k in 'xy'] for r in rows])
        delta=p[idx]-p[idx-1]
        still=np.all(pairs[:,1:]==0,axis=1)
        err=np.linalg.norm(delta-pairs[:,1:],axis=1)
        print(name,len(rows),'output',np.isfinite(p[:,0]).sum(),'confirmed',sum(int(r['confirmed']) for r in rows))
        print('near static pairs',still.sum(),'median/P95',np.percentile(err[still],[50,95]))
        print('all matched pairs',len(idx),'median/P95',np.percentile(err,[50,95]))
        print('d2 center median/P95',np.nanpercentile(np.linalg.norm(np.diff(p,2,axis=0),axis=1),[50,95]))
for name in ('oldtime','newtime'):
    x=np.loadtxt(name+'.txt')
    print(name,'confirmed',int(x[:,1].sum()),'ms median/P95',np.percentile(x[5:,0],[50,95]))
