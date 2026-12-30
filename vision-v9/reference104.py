"""Reference feature library. Never infer a mechanically valid goal from a recording."""
import json
import numpy as np
from actual104 import compare

def profile(camera,size,crop,optics,mount):
    if not all(isinstance(t,str) and t.strip() for t in (camera,optics,mount)):
        raise ValueError('camera, optics and mounting identifiers required')
    w,h=size
    x,y,cw,ch=crop
    if min(w,h,cw,ch)<=0 or min(x,y)<0 or x+cw>w or y+ch>h:
        raise ValueError('invalid sensor size or crop')
    return json.dumps([camera,list(size),list(crop),optics,mount],allow_nan=False)

def capture(path,features,key,verified=False):
    if not verified or not key:raise ValueError('goal and profile must be confirmed')
    a=np.asarray(features,float)
    if a.ndim!=3 or a.shape[1:]!=(13,2) or len(a)<7 or not np.isfinite(a[:,:7]).all():
        raise ValueError('need seven or more observations of all seven panel points')
    keep=np.isfinite(a).all(2).sum(0)>=.8*len(a)
    if sum(keep[7:])<3:raise ValueError('insufficient stable inserts')
    med=np.full((13,2),np.nan)
    med[keep]=np.nanmedian(a[:,keep],axis=0)
    span=np.linalg.norm(med[0]-med[3])
    if span<40 or np.nanpercentile(np.linalg.norm(a-med,axis=2),95)>max(1.,span*.012):
        raise ValueError('reference too small or unstable')
    np.savez_compressed(path,features=med,key=key)

def evaluate(path,frame,key):
    with np.load(path,allow_pickle=False) as d:
        if not key or key!=d['key'].item():return None
        return compare(np.asarray(frame),d['features'])
