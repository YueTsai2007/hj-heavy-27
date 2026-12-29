"""Replay regression, negative tests and paired availability-only servo simulation."""
from partial101 import *
from servo10 import trial
from match101 import measure

def check(k):
    d=dict(np.load(k+'93.npz'))
    o=np.load(k+'101.npz')['obs']
    p=np.load(k+'rim101.npz')['rim']
    b,l,y,g,a=combine(d,o,p)
    np.testing.assert_equal(b,y)
    assert np.all(g[l])
    states=classify(d)[0]
    assert (states[g]=='TRACK').all()
    assert (a[g&~l,3]>=2).all()
    assert (o[g&~l,:,1].sum(1)>=3).all()
    q=project(d,y[np.flatnonzero(g)[0]])
    for gray in (np.zeros((600,1280),np.uint8),np.full((600,1280),255,np.uint8)):
        assert not measure(gray,q[d['slots']],norm(q[30]-q[33]))[:,1].any()
    assert not measure(gray,q[d['slots']]-[2000,0],100)[:,0].any()
    # Drop all local observations. Never produce extra authorizations.
    missing=o.copy();missing[:,:,1]=0
    np.testing.assert_equal(combine(d,missing,p)[3],l)
    n=500
    short={j:v[:n] if len(v)==len(y) else v for j,v in d.items()}
    np.testing.assert_equal(combine(short,o[:n],p[:n])[3],g[:n])
    ids=np.flatnonzero(np.isfinite(b[:,0]))
    starts=np.linspace(ids[0],ids[-1]-99,100).astype(int)
    with open(k+'servo101.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['start','version','status','frames','dx','dy','yaw_deg'])
        for version,mask in [('94',l),('101',g)]:
            rows=[trial(i,available=mask[i:i+100],window=True,bearing=states[i:i+100]=='TRACK') for i in starts]
            for r in rows:w.writerow([r[0],version,r[3],r[4],*r[-3:]])
            print(k,version,{s:sum(r[3]==s for r in rows) for s in ('success','timeout','false_ready')})
    old,new=[np.loadtxt(k+s+'101.csv',skiprows=1,delimiter=',',dtype=int) for s in ('pre','stress')]
    np.testing.assert_equal(old[:,0],new[:,0])
    print('stress pre/post',old[:,1:].sum(0),new[:,1:].sum(0),'fail frames',new[new[:,2:].any(1),0])
    print('survivors not in old pool',len(set(np.flatnonzero(g&~l))-set(new[:,0])))
if __name__=='__main__':
    for k in ['f9e','09d']:check(k)
