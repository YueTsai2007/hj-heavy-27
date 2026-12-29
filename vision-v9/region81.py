"""Independent local foreground/background likelihood check on projected inlays.
Inspired by region trackers. Not an implementation of M3T."""
from engine8 import *

def evidence(im,poses):
    # Each side owns a locally normalised signed intensity profile.
    p=poses[:,slots];edge=np.roll(p,-1,2)-p
    n=edge[...,[1,0]]*[1,-1]/np.maximum(1,norm(edge,axis=-1)[...,None])
    n*=np.sign(((p-p.mean(2,keepdims=True))*n).sum(-1,keepdims=True))
    mid=p[...,None,:]+np.linspace(.2,.8,5)[None,None,None,:,None]*edge[...,None,:]
    scale=np.clip(norm(poses[:,30]-poses[:,33],axis=1)*.009,.6,2.5)
    pts=mid[...,None,:]+n[...,None,None,:]*scale[:,None,None,None,None,None]*np.arange(-6.,7.)[None,None,None,None,:,None]
    a=cv.remap(im,pts.reshape(-1,13,2).astype('f'),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    a=np.median(a.reshape(len(p),6,4,5,13),axis=3)
    # Determine a distribution over possible boundary locations.
    fg=a[...,:3].mean(-1);bg=a[...,-3:].mean(-1)
    prob=np.clip(.5+(a[...,2:-2]-(fg+bg)[...,None]/2)/np.maximum(12,fg-bg)[...,None],.08,.92)
    logodds=np.log(prob/(1-prob))
    lik=np.cumsum(logodds,axis=-1)[...,:-1]
    lik=np.exp(.7*(lik-lik.max(-1,keepdims=True)))
    lik/=lik.sum(-1,keepdims=True)
    quality=(lik[...,3:5].sum(-1)-.25)*np.clip((fg-bg)/38,0,1)
    return np.sort(quality.mean(2),axis=1)[:,2:].mean(1)

def run(k):
    camera(k);install(extent());cap=cv.VideoCapture(source(k));cv.setNumThreads(1)
    a=read(k,'8final.csv.gz');ref=read(k,'8stress.csv.gz');ids=set(ref[:,0].astype(int))
    rows=[];times=[]
    for i,r in enumerate(a):
        assert cap.grab()
        if i not in ids:continue
        im=cap.retrieve()[1];gray=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
        q=m.project(r[4:10]);span=norm(q[30]-q[33]);Q=offsets(q)
        Q=np.concatenate([Q,q[None]+[[[.04*span,.03*span]]],(q[36]+(q-q[36])*1.075)[None]])
        start=time.perf_counter();base=evidence(gray,offsets(q))
        times.append(1000*(time.perf_counter()-start))
        others=evidence(gray,np.vstack([offsets(v) for v in Q[1:]])).reshape(-1,9)
        vals=np.vstack([base,others])
        rows.append([i,*(vals[:,0]-vals[:,1:].max(1))])
    assert not cap.grab()
    np.savetxt(k+'81.csv.gz',rows,fmt='%.8f',delimiter=',',comments='',header='frame,clean,left,up,smaller,ccw,right,down,larger,cw,diag,zoom')
    print(k,np.percentile(times,[50,95]))
if __name__=='__main__':
    for k in ['f9e','09d']:run(k)
