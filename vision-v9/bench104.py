import csv,sys
import servo10 as old
from ibvs104 import trial,np

def run(name,fn,seeds):
    rows=[fn(int(i)) for i in seeds]
    with open(name+'104.csv','w') as f:
        w=csv.writer(f);w.writerow('seed delay bias status frames seen rejected forward lateral yaw_deg'.split());w.writerows(rows)
    print(name,[sum(r[3]==t for r in rows) for t in ('success','timeout','false_ready','invalid_reference')],
          np.round(np.percentile([[r[4],*r[-3:]] for r in rows],[50,95],axis=0),3).tolist(),flush=True)

if __name__=='__main__':
    if 'base' in sys.argv:
        for bias in [.018,.05]:
            run('base'+str(int(bias*1000)),lambda i:old.trial(i,image=True,focal_limit=bias),range(100))
    else:
        for bias in [.018,.05]:
            run('ref'+str(int(bias*1000)),lambda i:trial(i,focal_limit=bias),range(100))
        run('mixdrift',lambda i:trial(i,focal_limit=.05,drift=.05,mix=True),range(100))
        run('drift',lambda i:trial(i,focal_limit=.05,drift=.05),range(100))
        for k in ['f9e','09d']:
            d=np.load(k+'trace104.npz')
            for method in ['base','ref']:
                def simulate(i):
                    opts=dict(available=d['strict'][i:i+100],bearing=d['bearing'][i:i+100],window=True)
                    return old.trial(i,image=True,**opts) if method=='base' else trial(i,**opts)
                run(k+method,simulate,d['starts'])
