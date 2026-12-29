"""Inject contiguous real candidate availability, not recorded robot motion."""
from servo10 import trial,csv,np
from fusion94 import run,classify

def report(name,rows):
    print(name,len(rows),{s:sum(r[3]==s for r in rows) for s in ('success','false_ready','timeout')})
    with open(name+'10.csv','w') as f:
        w=csv.writer(f);w.writerow('seed delay focal_bias status frames seen rejected forward right yaw_deg'.split())
        w.writerows(rows)

if __name__=='__main__':
    report('focalNoGuard',[trial(i,focal_limit=.05,guard_depth=False) for i in range(1000)])
    report('focalStress',[trial(i,focal_limit=.05) for i in range(1000)])
    for k in ['f9e','09d']:
        d=dict(np.load(k+'93.npz'))
        ids=np.flatnonzero(np.isfinite(d['z'][:,0]))
        starts=np.linspace(ids[0],ids[-1]-99,100).astype(int)
        _,gate,_=run(d)
        report(k+"window",[trial(i,available=gate[i:i+100],window=True) for i in starts])
        b=classify(d)[0]=="TRACK"
        report(k+"coarse",[trial(i,available=gate[i:i+100],window=True,bearing=b[i:i+100]) for i in starts])
        for label,mask in [('strict',gate),('legacy',d['base']),('bearing',classify(d)[0]=='TRACK')]:
            report(k+label,[trial(i,available=mask[i:i+100]) for i in starts])
