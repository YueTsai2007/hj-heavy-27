"""Evaluate the outer hexagon only, including in short Fine gaps. No text features."""
from match101 import *
from fusion94 import advance,decode,encode

def rim(gray,q):
    a=q[30:36];e=np.roll(a,-1,axis=0)-a
    n=np.stack([e[:,1],-e[:,0]],1)/norm(e,axis=1)[:,None]
    p=a[:,None,:]+np.linspace(.15,.85,15)[None,:,None]*e[:,None,:]
    width=norm(a[0]-a[3])
    grid=np.linspace(-.09,.09,31)
    xy=p[:,:,None,:]+width*n[:,None,None,:]*grid[None,None,:,None]
    v=cv.remap(gray,xy.reshape(-1,31,2).astype('f'),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    lum=np.log(6+v.astype('f')).reshape(6,15,-1)
    diff=np.median(lum[:,:,4:]-lum[:,:,:-4],axis=1)
    idx=diff.argmax(1)
    return np.stack([grid[idx+2],diff.max(1)],1)

def collect(k,root):
    d=dict(np.load(k+'93.npz'))
    cap=cv.VideoCapture(str(next(Path(root).glob('*/'+k+'*.mp4'))))
    rows=np.full((len(d['z']),6,2),np.nan)
    for i,z in enumerate(d['z']):
        assert cap.grab()
        if not np.isfinite(z).all():
            o=d['obs'][i]
            if not (o[7]<=3 and o[8]>=.72 and o[9]>=.1):continue
            start=i-int(o[7])
            z=decode(d['K'],*advance(encode(d['K'],d['z'][start]),np.r_[0.,0.,o[16],o[13],o[14],-o[15]]))
        im=cap.retrieve()[1]
        gray=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
        q=project(d,z)
        rows[i]=rim(gray,q)
        if not np.isfinite(d['z'][i]).all():
            m=measure(gray,q[d['slots']],norm(q[30]-q[33]))
            print(k,i,'prediction only',m[:,1].astype(int),'rim',rows[i].round(3).tolist())
    cap.release()
    np.savez_compressed(k+'rim101.npz',rim=rows)
if __name__=='__main__':
    for k in ('f9e','09d'):collect(k,sys.argv[1])
