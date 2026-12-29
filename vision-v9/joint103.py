"""Compensate small translation/scale errors while scoring yaw proposals."""
from observe103 import *
from pose103 import correction

def joint(gray,d,seed,pts,mask):
    width=norm((pts[24,4]-pts[27,4]))*d['K'][0,0]/seed[5]
    turns=np.stack([yaw(seed,h) for h in np.arange(-12,13,2)])
    batch=[]
    for dx in [0,-.01,.01]:
        for scale in [0,-.012,.012]:
            p=turns.copy()
            p[:,3:]/=1+scale
            p[:,3]+=p[:,5]*width*dx/d['K'][0,0]
            batch.extend(p)
    s=score(gray,d,np.array(batch),pts,mask).reshape(9,13,7)
    # A common nuisance correction for all slots at each yaw.
    rank=s[:,:,:6].mean(2)+.12*s[:,:,6]
    rank[1:]-=.005
    sel=rank.argmax(0)
    best=s[sel,np.arange(13)]
    return correction(best,6)

def test(k,root):
    d,ids,_,z,fl=inputs(k)
    v=cv.VideoCapture(str(next(Path(root).glob('*/'+k+'*.mp4'))))
    pts=edges(d);rows=[]
    pool={i:j for j,i in enumerate(ids) if fl[j,1] and not fl[j,0]}
    vis=np.load(k+'102.npz')['vis'][1]
    for i in range(len(z)):
        assert v.grab()
        if i not in pool:continue
        im=v.retrieve()[1]
        gray=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
        for delta in (0,-7,7):
            for mixed in range(1+int(delta!=0)):
                seed=yaw(z[i],delta)
                if mixed:
                    seed[3:]/=1.012
                    seed[3]+=seed[5]*d['obs'][i,0]*.009/d['K'][0,0]
                start=perf_counter()
                c=joint(gray,d,seed,pts,vis[pool[i]])
                rows.append([i,delta,mixed,c,abs(delta+c),1000*(perf_counter()-start)])
    v.release()
    np.savetxt(k+'joint103.csv',rows,delimiter=',',fmt=['%d']*5+['%.4f'],header='frame,yaw,mixed,correction,error,ms',comments='')
    a=np.array(rows)
    for m in [a[:,1]==0,(a[:,1]!=0)&(a[:,2]==0),a[:,2]==1]:
        e=a[m,4];print(k,len(e),sum(e<=2),sum(e==7),sum(e>7),np.percentile(a[m,-1],[50,95]),flush=True)
if __name__=='__main__':
    cv.setNumThreads(1)
    for k in ['f9e','09d']:test(k,sys.argv[1])
