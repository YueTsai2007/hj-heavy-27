"""Off-grid yaw stress directly on pixels, with and without translation bias."""
from observe103 import *
from pose103 import correction

def probe(k,root):
    d,ids,_,z,fl=inputs(k)
    a=np.load(k+'102.npz')['vis'][1]
    v=cv.VideoCapture(str(next(Path(root).glob('*/'+k+'*.mp4'))))
    pts=edges(d);rows=[]
    pool={i:j for j,i in enumerate(ids) if fl[j,1] and not fl[j,0]}
    for i in range(len(z)):
        assert v.grab()
        if i not in pool:continue
        gray=v.retrieve()[1]
        gray=cv.max(gray[:,:,1],cv.cvtColor(gray,cv.COLOR_BGR2GRAY))
        for delta in (-7,7):
            for mixed in [0,1]:
                seed=yaw(z[i],delta)
                if mixed:
                    seed[3:]/=1.012
                    seed[3]+=seed[5]*d['obs'][i,0]*.009/d['K'][0,0]
                poses=np.stack([yaw(seed,h) for h in ANGLES])
                s=score(gray,d,poses,pts,a[pool[i]])
                c=correction(s)
                rows.append([i,delta,mixed,c,abs(delta+c)])
    v.release()
    np.savetxt(k+'probe103.csv',rows,delimiter=',',fmt='%d',header='frame,yaw,mixed,correction,error',comments='')
    for mixed in [0,1]:
        e=np.array([r[-1] for r in rows if r[2]==mixed])
        print(k,mixed,len(e),sum(e<=2),sum(e==7),sum(e>7),flush=True)
if __name__=='__main__':
    cv.setNumThreads(1)
    for k in ['f9e','09d']:probe(k,sys.argv[1])
