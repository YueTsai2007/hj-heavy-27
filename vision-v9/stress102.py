"""Rescan original images at perturbed V10.1 seeds. Visibility frozen at the original view."""
from scale102 import inputs,decision
from pack102 import aggregate
from scan102 import *
from match101 import measure
from panel101 import rim
from partial101 import rigid,verify

def summarize(rows):
    # retained by local geometry / by joint policy / inconclusive among local passes
    for j in range(3):
        t=rows[rows[:,1]==j]
        print(j,len(t),t[:,2:5].sum(0).astype(int), 'survivors',t[t[:,3]==1,0].astype(int)[:8])

def stress(k,root,control=False):
    d,ids,s,z,flags=inputs(k)
    points=edges(d)
    vis=np.load(k+'102.npz')['vis'][1]
    cap=cv.VideoCapture(str(next(Path(root).glob('*/'+k+'*.mp4'))))
    if control:pool={i:j for j,i in enumerate(ids) if flags[j,0] and i%4==0}
    else:pool={i:j for j,i in enumerate(ids) if flags[j,1] and not flags[j,0]}
    rows=[]
    for i in range(len(z)):
        assert cap.grab()
        if i not in pool:continue
        im=cap.retrieve()[1]
        gray=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
        for j,shift in enumerate([0,.035,-.035]):
            seed=d['z'][i].copy();seed[3:]/=1+shift
            b=z[i]+seed-d['z'][i]
            a=project(d,seed);span=norm(a[30]-a[33])
            obs=measure(gray,a[d['slots']],span)
            ok=verify(rigid(d,b,obs,a),rim(gray,a),span)
            raw=profiles(gray,d,b,points).astype('f2').astype('f')
            x,v,warning=decision(aggregate(raw[None],vis[pool[i]][None])/10000.)
            rows.append([i,j,int(ok),int(ok and not warning[0]),int(ok and not v[0]),x[0]])
    cap.release()
    summarize(np.array(rows))
    np.savetxt(k+("control102.csv" if control else "stress102.csv"),rows,delimiter=',',fmt=['%d']*5+['%.8f'],header='frame,case,local,joint,uncertain,scale',comments='')
if __name__=='__main__':
    cv.setNumThreads(1)
    for k in ['f9e','09d']:stress(k,sys.argv[1],"--control" in sys.argv)
