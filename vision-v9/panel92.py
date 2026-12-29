"""Short range re-localization from the previous panel rim, no current detector input."""
from engine8 import *

def crop(im,center,width,n):
    s=width/n
    xy=np.array([[s,0,center[0]-s*(n-1)/2],[0,s,center[1]-s*(n-1)/2]])
    patch=cv.warpAffine(im,xy,(n,n),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
    # Limit bright HUD influence. No central text or white insert templates.
    lum=np.log1p(cv.cvtColor(patch,cv.COLOR_BGR2GRAY).astype('f'))
    return cv.GaussianBlur(lum,(3,3),.7)

def peak(a):
    _,score,_,(x,y)=cv.minMaxLoc(a)
    if min(x,y,a.shape[1]-1-x,a.shape[0]-1-y)<1:return None
    def sub(p,q):return .5*np.clip((q-p)/max(2*score-p-q,1e-6),-1,1)
    loc=np.array([x+sub(a[y,x-1],a[y,x+1]),y+sub(a[y-1,x],a[y+1,x])])
    return score,loc

class Rim:
    def __init__(self,im,q):
        self.q=q.copy()
        self.span=norm(q[0]-q[3])
        self.center=q[6]
        self.s=self.span/60
        self.template=crop(im,self.center,80*self.s,80)
        mask=np.zeros((80,80),'uint8')
        for f,c in [(1.08,255),(.79,0)]:
            cv.fillConvexPoly(mask,np.rint(39.5+f*(q[:6]-self.center)/self.s).astype('i'),c)
        self.mask=mask
        self.pos=self.center
    def measure(self,im):
        if (self.pos<.62*self.span).any() or (self.pos>np.array(im.shape[1::-1])-.62*self.span).any():return
        search=crop(im,self.pos,144*self.s,144)
        scores=[];best=None
        for n in (80,76,84):
            t=cv.resize(self.template,(n,n))
            mask=cv.resize(self.mask,(n,n),interpolation=cv.INTER_NEAREST)
            a=cv.matchTemplate(search,t,cv.TM_CCOEFF_NORMED,mask=mask)
            a=np.nan_to_num(a,nan=-1,posinf=-1,neginf=-1)
            a[(a>1.001)|(a< -1)]=-1
            k=peak(a)
            if k is None:continue
            score,loc=k
            shift=loc-(144-n)/2
            scores.append((a,n))
            if best is None or score>best[0]:best=score,shift,n
        if best is None:return
        score,shift,n=best;runner=-1
        for a,m0 in scores:
            cv.circle(a,tuple(np.rint(shift+(144-m0)/2).astype(int)),6,-1,-1)
            runner=max(runner,float(a.max()))
        if score<.66 or score-runner<.09:return
        self.pos=self.pos+shift*self.s
        return self.pos+(self.q-self.center)*(n/80),score,score-runner

def run(k,name='rim',tracker=Rim):
    camera(k);install(extent());cv.setNumThreads(1)
    base=read(k,'9lock.csv.gz');v=cv.VideoCapture(source(k))
    proposals={int(r[0]):r[4:] for r in read(k,'91prior.csv.gz')}
    sim=None;live=None;cache=[];ms=[];counts=[0,0]
    for i,r in enumerate(base):
        assert v.grab()
        if np.isfinite(r[4]):
            im=v.retrieve()[1];q=m.project(r[4:10])[30:]
            live=(i,im,q)
            if sim is None or i-sim[0]>=4:sim=(i,tracker(im,q));continue
            start,track=sim;counts[0]+=1
            if track is None:continue
            t=time.perf_counter();result=track.measure(im);ms.append((time.perf_counter()-t)*1000)
            if result is None:sim=(start,None);continue
            counts[1]+=1;pred,s,d=result
            cache.append([i,i-start,0,s,d,*pred[6],norm(pred[6]-q[6]),np.median(norm(pred-q,axis=1)),norm(q[0]-q[3])])
        else:
            sim=None
            if not live or i-live[0]>3:continue
            start,prev,ref=live
            track=tracker(prev,ref) if prev is not None else ref
            im=v.retrieve()[1];result=track.measure(im)
            if result is None:live=None;continue
            pred,s,d=result;live=(start,None,track)
            q=m.project(proposals[i])[30:] if i in proposals else np.full_like(pred,np.nan)
            cache.append([i,i-start,1,s,d,*pred[6],norm(pred[6]-q[6]),np.median(norm(pred-q,axis=1)),norm(pred[0]-pred[3])])
    assert not v.grab()
    a=np.array(cache)
    print(k,counts,'ms',np.percentile(ms,[50,95]).round(2))
    print('sim center/rim',np.percentile(a[a[:,2]==0,7:9],[50,95],axis=0).round(3))
    print('gap vs M3T',a[a[:,2]==1][:,[0,3,4,7,8,9]].round(2))
    np.savetxt(k+'92'+name+'.csv.gz',a,delimiter=',',fmt='%.6f',header='frame,age,gap,score,margin,x,y,center_delta,rim_delta,span',comments='')
if __name__=='__main__':
    for k in ['f9e','09d']:run(k)
