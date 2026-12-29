"""Collect image evidence at V6.5 front panel edges, without wordmark."""
from dense65 import *
import time
def profiles(im,q):
    v=q[:6];d=np.roll(v,-1,0)-v
    n=d[:,[1,0]]*[1,-1]/norm(d,axis=1)[:,None]
    radius=np.clip(norm(v[0]-v[3])*.08,5,18)
    xy=v[:,None,None,:]+d[:,None,None,:]*np.linspace(.14,.86,16)[None,:,None,None]+n[:,None,None,:]*np.linspace(-radius,radius,33)[None,None,:,None]
    h,w=im.shape[:2]
    oob=(xy[...,0]<1)|(xy[...,0]>=w-1)|(xy[...,1]<1)|(xy[...,1]>=h-1)
    vals=cv.remap(im,xy.astype('f').reshape(-1,33,2),None,cv.INTER_LINEAR).reshape(6,16,33,3)
    b,g,r=cv.split(vals.reshape(-1,33,3))
    # Censor near-saturated cyan status overlay.
    bad=oob|((g>135)&(b>130)&(r.astype(float)<g*.76)).reshape(oob.shape)
    l=cv.cvtColor(vals.reshape(-1,33,3),cv.COLOR_BGR2GRAY).reshape(oob.shape)
    l[bad]=255
    return l,radius,n
def run(src,k):
    cap=cv.VideoCapture(src);setup(cap)
    a=np.genfromtxt(k+'65-combined.csv.gz',delimiter=',',skip_header=1)
    poses={int(r[0]):r[3:9] for r in a}
    lat=[]
    with gzip.open(k+'66.bin.gz','wb',compresslevel=2) as f:
        for i in range(int(cap.get(7))):
            assert cap.grab()
            if i not in poses:continue
            im=cap.retrieve()[1]
            start=time.perf_counter()
            l,_,_=profiles(im,m.project(poses[i])[30:])
            lat.append(time.perf_counter()-start)
            f.write(l.tobytes())
    print(k,i+1,len(a),np.percentile(lat,[50,95])*1000)
if __name__=='__main__':run(*sys.argv[1:])
