import numpy as np
from trust93 import classify
for k in ('f9e','09d'):
    d=dict(np.load(k+'93.npz'))
    rows=np.loadtxt(k+'103.csv.gz',delimiter=',',skiprows=1)
    ids=rows[:,0].astype(int)
    strict=np.zeros(len(d['z']),bool)
    strict[ids]=rows[:,10]==1
    bearing=classify(d)[0]=='TRACK'
    starts=np.linspace(ids[0],ids[-1]-99,100).astype(int)
    assert np.all(~strict|bearing)
    np.savez_compressed(k+'trace104.npz',strict=strict,bearing=bearing,starts=starts)
