from stabilize import *
S=160
def transform(p):
    s=86/np.ptp(p[:,0])
    return np.array([[s,0,S/2-s*p[6,0]],[0,s,S/2-s*p[6,1]]],np.float32)
def extract(im,M):
    a=cv.warpAffine(im,M,(S,S))
    return cv.GaussianBlur(cv.cvtColor(a,cv.COLOR_BGR2GRAY),(5,5),1.2)
def make(im,p,name):
    M=transform(p)
    ref=extract(im,M)
    q=cv.transform(p[None],M)[0]
    mask=np.zeros_like(ref)
    for k,v in [(1.67,255),(.91,0)]:cv.fillConvexPoly(mask,np.int32(80+k*(q[:6]-80)),v)
    ref[mask==0]=0
    np.savez(name,ref=ref,q=q,mask=mask)
class Align:
 def __init__(self,name):
    data=np.load(Path(__file__).with_name(name))
    self.ref,self.mask,self.q=[data[k] for k in ('ref','mask','q')]
    self.kernels=[cv.dft(cv.copyMakeBorder(x.astype('f'),0,40,0,40,cv.BORDER_CONSTANT)) for x in (self.ref,self.mask/255.)]
    self.norm=cv.norm(self.ref)
 def measure(self,a,M,spectra,p):
    score=-1
    W=None
    for scale,frame,squared in spectra:
        # Only fully overlapping positions are retained, so circular wrap is excluded.
        def corr(f,k):
            return cv.idft(cv.mulSpectrums(f,k,0,conjB=True),flags=cv.DFT_SCALE)[:41,:41]
        scores=corr(frame,self.kernels[0])/(self.norm*np.sqrt(np.maximum(1.,corr(squared,self.kernels[1]))))
        _,s,_,xy=cv.minMaxLoc(scores)
        if np.isfinite(s) and s>score:
            score=s
            dx,dy=(np.array(xy)-20)*scale+80*(1-scale)
            W=np.float32([[scale,0,dx],[0,scale,dy]])
    if W is None or score<.8:return None
    mask=cv.warpAffine(self.mask,W,(S,S))
    mask=cv.erode(mask,np.ones((9,9),np.uint8))
    try:
        val,W=cv.findTransformECC(self.ref,a,W,cv.MOTION_AFFINE,(3,15,.0002),mask,5)
    except cv.error:return None
    q=cv.transform(cv.transform(self.q[None],W),cv.invertAffineTransform(M))[0]
    if not np.isfinite(W).all():return None
    sv=np.linalg.svd(W[:,:2],compute_uv=False)
    if val<.5 or sv[0]>1.4 or sv[1]<.77 or np.linalg.norm(q-p,axis=1).max()>.4*np.ptp(p[:,0]):return None
    return q,val,score

class Precision:
    def __init__(self,fps=30):
        self.bank=[Align(n+'.npz') for n in ('354','450')]
        self.rate=1-.75**(30/fps)
        self.shift=None
    def step(self,im,p):
        if p is None:
            self.shift=None
            return None
        w=np.ptp(p[:,0])
        if w<48:
            self.shift=None
            return p
        if self.shift is None or abs(w/self.width-1)>.23 or np.linalg.norm(p[6]-self.center)>.44*w:
            self.shift=np.zeros_like(p)
        self.width=w
        self.center=p[6]
        delta=np.zeros_like(p)
        if w>=60:
            M=transform(p)
            a=extract(im,M)
            spectra=[]
            for scale in (.87,.96,1.05,1.14):
                b=cv.warpAffine(a,np.float32([[1/scale,0,100-80/scale],[0,1/scale,100-80/scale]]),(200,200)).astype('f')
                spectra.append((scale,cv.dft(b),cv.dft(b*b)))
            matches=[r for m in self.bank if (r:=m.measure(a,M,spectra,p)) is not None and r[1]>.84 and r[2]>.8]
            if matches:
                q,v,s=max(matches,key=lambda r:r[1]+r[2])
                diff=(q-p)/w
                if np.linalg.norm(diff[6])<.19 and np.max(np.linalg.norm(diff,axis=1))<.29:
                    delta=(.58*diff[6]+.42*diff)*np.clip((v-.84)/.06,0,1)
        self.shift+=(delta-self.shift)*(self.rate if delta.any() else self.rate*.33)
        fixed=fit(p+self.shift*w)
        return p if fixed is None else fixed
