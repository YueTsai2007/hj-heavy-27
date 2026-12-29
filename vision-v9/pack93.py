"""Freeze indexed replay inputs without images, personal paths or model weights."""
from evidence93 import *
from engine8 import slots

def pack(k):
    camera(k);install(extent())
    z=read(k,'9lock.csv.gz')[:,4:]
    n=len(z)
    def dense(name):
        v=read(k,name+'.csv.gz')
        a=np.full((n,v.shape[1]-1),np.nan)
        assert len(np.unique(v[:,0]))==len(v)
        a[v[:,0].astype(int)]=v[:,1:]
        return a
    rows=list(csv.DictReader(gzip.open(k+'81final.csv.gz','rt')))
    ref=[]
    for j,r in enumerate(csv.DictReader(open(k+'8review.csv'))):
        if k=='f9e' and j<2:continue
        prefix='review_' if int(r['valid']) else ''
        if not prefix and int(r['masks'])<2:continue
        ref.append([int(r['frame']),int(r['slot']),float(r[prefix+'x']),float(r[prefix+'y'])])
    np.savez_compressed(k+'93.npz',K=m.K,X=m.X,slots=slots,z=z,obs=dense('93obs'),
        prior=dense('91prior'),single=dense('91single'),flow=dense('67-local')[:,4:],
        ref=ref,base=[r['state']=='TRACK' for r in rows],reason=[r['reason'] for r in rows],
        count=[int(r['slots']) for r in rows])
if __name__=='__main__':
    for k in ['f9e','09d']:pack(k)
