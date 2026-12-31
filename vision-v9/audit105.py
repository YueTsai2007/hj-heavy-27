"""Validate closed-loop state transitions and grade separately from vision."""
from pathlib import Path
import numpy as np,csv,sys
D=np.pi/180
def check(j):
    rows=list(csv.DictReader(open('case%02d_105.csv'%j)))
    assert rows
    for i,r in enumerate(rows):
        assert int(r['frame'])==i and int(r['seed'])==j
        if r['state'] in ('HOLD','READY','ACQUIRE','LOST'):
            assert all(float(r[k])==0 for k in ('u_forward','u_side','u_turn'))
        if i and rows[i-1]['state']=='LOST':assert r['state'] in ('LOST','ACQUIRE')
        if r['state']=='READY':
            assert i==len(rows)-1 and i>=3
            assert all(t['state']=='HOLD' for t in rows[i-3:i])
            assert all(int(t['inserts'])>=3 for t in rows[i-3:i+1])
    end=rows[-1]
    error=np.abs([float(end['forward'])-500,float(end['side']),float(end['yaw'])/D])
    result='timeout' if end['state']!='READY' else ('success' if np.all(error<=[15,10,2]) else 'false_ready')
    assert end['status']==result
    if j%4==3:assert all(r['state']=='LOST' for r in rows[14:18])
    print('%02d %s frames %d lost %d final mm/mm/deg'%(j,result,len(rows),sum(r['state']=='LOST' for r in rows)),error.round(3))
    return result,error,[float(t['ms']) for t in rows]

def freeze():
    store={}
    for j in range(12):
        rows=list(csv.DictReader(open('case%02d_105.csv'%j)))
        p=np.full((len(rows),37,3),np.nan,dtype='f')
        for i in range(len(rows)):
            path=Path('/dev/shm/scene105/%02d_%03d.npy'%(j,i))
            if path.exists():p[i]=np.load(path)
        store[str(j)]=p
    np.savez_compressed('detections105.npz',**store)

if __name__=='__main__':
    if '--freeze' in sys.argv:freeze()
    result=[check(i) for i in range(12)]
    for label,sub in [('matched',result[:8]),('shared',result[8:10]),('drift',result[10:])]:
        print(label,'median/max',np.percentile([r[1] for r in sub],[50,100],axis=0).round(3))
    times=np.concatenate([r[2] for r in result])
    print('frames',len(times),'CPU observation ms p50/p95',np.percentile(times,[50,95]).round(1))
    for a,b in [(0,10),(10,12)]:
        rows=[r for j in range(a,b) for r in csv.DictReader(open('case%02d_105.csv'%j))]
        for label,states in [('accepted',('APPROACH','ALIGN','HOLD','READY')),('rechecking',('ACQUIRE',))]:
            err=[[abs(float(r['obs_'+col])-float(r[col]))*scale for col,scale in [('forward',1),('side',1),('yaw',1/D)]] for r in rows if r['state'] in states]
            if err:print(a,b,label,len(err),'p50/95 pose residual mm/mm/deg',np.percentile(err,[50,95],axis=0).round(3))
