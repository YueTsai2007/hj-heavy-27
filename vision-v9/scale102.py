"""Compare independent slot triplets and central rim before any scale correction."""
from scan102 import GRID,np,cv,project,norm,gzip,csv,pct
from fusion94 import metrics

def peak(c):
    j=np.clip(c.argmax(1),1,len(GRID)-2)
    i=np.arange(len(j))
    a,b,d=[c[i,j+r] for r in (-1,0,1)]
    u=GRID[j]+.005*np.clip(.5*(d-a)/np.maximum(2*b-a-d,1e-6),-.5,.5)
    contrast=b-np.maximum(c[i,np.maximum(j-6,0)],c[i,np.minimum(j+6,len(GRID)-1)])
    return u,contrast

def inputs(k):
    data=dict(np.load(k+'93.npz'))
    a=np.load(k+'102.npz')
    rows=np.loadtxt(k+'101.csv.gz',delimiter=',',skiprows=1)
    assert np.array_equal(rows[:,0],np.arange(len(rows)))
    ids=a['ids'];z=rows[:,-6:]
    assert np.array_equal(ids,np.flatnonzero(np.isfinite(z[:,0])))
    return data,ids,a['scores']/10000.,z,rows[ids,1:3].astype(bool)

def estimate(s):
    # Disjoint alternating inlays; gradients on panel may come from a different depth.
    left,lc=peak(s[:,:,[0,2,4]].mean(2))
    right,rc=peak(s[:,:,[1,3,5]].mean(2))
    rim,rq=peak(s[:,:,6])
    scale,quality=peak(s[:,:,:6].mean(2))
    valid=(quality>.035)&(abs(left-right)<.035)&(lc>.01)&(rc>.01)
    use_rim=(rq>.035)&(abs(rim-scale)<.012)
    best=scale+np.where(use_rim,.12*(rim-scale),0.)
    return best,valid,left,right,rim,quality

def decision(scores):
    x,v,*_=estimate(scores)
    return x,v,v&(abs(x)>.024)

def smooth(ids,x,good,rate):
    result=np.zeros(len(ids))
    for i in range(len(ids)):
        last=result[i-1] if i and ids[i]==ids[i-1]+1 else 0.
        target=np.clip(x[i],-.012,.012) if good[i] else 0.
        result[i]=last+rate*(target-last)
    return result

def bench(k):
    d,ids,s,z,flags=inputs(k)
    x,v,l,r,p,q=estimate(s)
    legacy,g=flags.T
    print(k,'frames',len(z),'valid',len(ids),'candidate',g.sum(),'agreement',sum(g&v))
    print('inlay/rim scale % 5/50/95',np.round(np.percentile([100*x[g],100*p[g]],[5,50,95],axis=1),2))
    for lim in [.018,.02,.022,.024]:
        for shift in [0,.035,-.035]:
            disagree=v&(abs((1+x)/(1+shift)-1)>lim)
            print(lim,shift,'flag all/add',sum(g&disagree),sum(g&~legacy&disagree))
    for method,rate in [('base',0),('instant',1),('causal',.08)]:
        h=smooth(ids,x,v,rate)
        est=z.copy();est[ids,3:]/=1+h[:,None]
        print(method,end=' ');metrics(d,est)
        print('triplet residual %',pct(100*abs(r[g]-smooth(ids,l,v,rate)[g])))
    _,_,warning=decision(s)
    with gzip.open(k+'102.csv.gz','wt') as f:
        w=csv.writer(f);w.writerow('frame candidate scale left right rim quality reliable warning trial_scale retained'.split())
        w.writerows(zip(ids,g.astype(int),x,l,r,p,q,v.astype(int),warning.astype(int),h,(g&~warning).astype(int)))
if __name__=='__main__':
    for k in ['f9e','09d']:bench(k)
