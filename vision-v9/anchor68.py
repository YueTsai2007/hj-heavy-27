"""V6.8 pose-preserving temporal panel audit. Input RGB frames are supplied via OpenCV BGR."""
from sections68 import feature
from strict67 import *
import time
class PanelAudit:
    def __init__(self):
        self.template=None;self.last=-10;self.anchor=None
    def step(self,i,im,uv,base):
        if i-self.last>3:self.template=None
        size=norm(uv[0]-uv[3])
        cand=[uv]
        for axis in np.eye(2):
            for sign in [-1,1]:cand.append(uv+axis*size*.025*sign)
        for s in [.96,1.04]:cand.append(uv[6]+(uv-uv[6])*s)
        for deg in [-4,4]:
            rot=cv.getRotationMatrix2D(tuple(uv[6]),deg,1.)
            cand.append(uv@rot[:,:2].T+rot[:,2])
        features=feature(im,np.array(cand))
        if self.template is None:
            if base:
                self.template=features[0].copy()
                self.anchor=self.template.copy();self.anchor_size=size
                self.last=i
            return 'cold',np.full(len(cand),np.nan)
        scores=np.mean(np.sum(features*self.template,axis=2),axis=1)
        anchor=np.mean(np.sum(features*self.anchor,axis=2),axis=1)
        if abs(size/self.anchor_size-1)>.16 and base and scores[0]>.8 and scores[0]>max(scores[1:]):
            self.anchor=self.template.copy();self.anchor_size=size
        scores=.65*anchor+.35*scores
        margin=scores[0]-max(scores[1:])
        if base and scores[0]>.65 and margin>-.03:
            self.template=.83*self.template+.17*features[0]
            self.template/=np.maximum(norm(self.template,axis=1,keepdims=True),1e-6)
            self.last=i
        state='supported' if margin>0 and scores[0]>.65 else 'uncertain'
        return state,scores
def run(src,k):
    camera(k);install(extent());cap=cv.VideoCapture(src)
    with gzip.open(k+'67-strict.csv.gz','rt') as f:data=list(csv.reader(f))[1:]
    assert len(data)==cap.get(7)
    tracker=PanelAudit();lat=[];stats=[]
    with gzip.open(k+'68-anchor.csv.gz','wt') as f:
        w=csv.writer(f);w.writerow('frame,status,rx,ry,rz,tx,ty,tz,panel,score,dxMinus,dxPlus,dyMinus,dyPlus,small,large,ccwMinus,ccwPlus'.split(','))
        for i,row in enumerate(data):
            assert i==int(row[0]) and cap.grab()
            if not row[2]:
                w.writerow(row+['no_pose']+['']*9);continue
            im=cap.retrieve()[1]
            t=time.perf_counter()
            name,s=tracker.step(i,im,m.project(np.array(row[2:],float))[30:],row[1]=='base')
            lat.append((time.perf_counter()-t)*1000)
            w.writerow(row+[name]+list(np.round(s,6)))
            stats.append([i,name=='supported',name=='cold',row[1]=='retry',*s])
    r=np.array(stats);meas=r[r[:,2]==0]
    print(k,len(r),'supported/cold/retry',r[:,1:4].sum(0),'strong retry',sum(r[:,1]*r[:,3]),'ms',np.percentile(lat,[50,95]))
    print('beats each',np.sum(meas[:,4:5]>meas[:,5:],axis=0),'of',len(meas),'worst',meas[(meas[:,4]-meas[:,5:].max(1)).argsort()[:6],0])
if __name__=='__main__':run(*sys.argv[1:])
