"""Summarize signed gradient by slot. Opposite slot sets are kept separate."""
from scan102 import *

def aggregate(raw,mask):
    valid=np.isfinite(raw).all(1)&mask
    y=np.clip(np.nan_to_num(raw),-.4,1.)*valid[:,None]
    curves=[]
    for sl in [slice(j*4,j*4+4) for j in range(6)]+[slice(24,30)]:
        count=valid[:,sl].sum((1,2))
        curves.append(y[:,:,sl].sum((2,3))/np.maximum(count[:,None],20))
    return np.rint(np.stack(curves,2)*10000).astype('i2')

def pack(k):
    a=np.load('/dev/shm/'+k+'raw102.npz')
    v=a['vis'].astype(bool)
    raw=a['data'].astype('f')
    np.savez_compressed(k+'102.npz',ids=a['ids'],scores=aggregate(raw,v[1]),
        vis=v,ms=a['ms'])
    print(k,'empty/full',v[:,:,:24].mean((1,2,3)), 'different samples',np.sum(v[0]!=v[1]),'scan ms',pct(a['ms']))

if __name__=='__main__':
    for k in ['f9e','09d']:pack(k)
