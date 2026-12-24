import cv2 as cv,numpy as np
from stabilize import fit,Path
from enhanced import rectify
class Joint:
    def __init__(self):
        bank=np.load(Path(__file__).with_name('bank.npz'))
        self.templates=bank['q'].astype(float)
        self.norm=(self.templates-self.templates[:,6:])/np.ptp(self.templates[:,:,0],axis=1)[:,None,None]
        self.visible=bank['visible']
        self.codes=bank['codes']
    def step(self,im,p):
        w=np.ptp(p[:,0])
        if w<65:return p
        r=(p-p[6])/w
        costs=np.linalg.norm(self.norm-r,axis=2).mean(1)
        gray=cv.cvtColor(im,6)
        x,y=np.maximum(0,np.int32(p[6]-w))
        area=np.s_[y:y+int(w*2),x:x+int(w*2)]
        hsv=cv.cvtColor(im[area],cv.COLOR_BGR2HSV)
        mask=(hsv[:,:,1]<105)|(hsv[:,:,2]<145)
        res=rectify(gray[area],p[:6]-[x,y],mask)
        if res is None:return p
        edge,n=res
        edge+=[x,y]
        if np.max(np.linalg.norm(edge-p,axis=1))>.105*w:return p
        # Compare projected fixed housing boundaries with visible gradients.
        d=cv.distanceTransform(255-cv.Canny(gray[area],24,66),cv.DIST_L2,3)
        options=[]
        for i in np.argsort(costs)[:5]:
            if costs[i]>.09:continue
            shape=(self.codes[i]==1).astype('uint8')
            yy,xx=np.where(cv.morphologyEx(shape,cv.MORPH_GRADIENT,np.ones((3,3),'uint8')))
            uv=np.rint((np.c_[xx,yy]-self.templates[i,6])*w/np.ptp(self.templates[i,:,0])+p[6]-[x,y]).astype(int)
            keep=np.all((uv>=0)&(uv<[d.shape[1],d.shape[0]]),1)
            if keep.sum()<30:continue
            z=uv[keep]
            dist=np.minimum(d[z[:,1],z[:,0]],.08*w).mean()/w
            options.append((dist+costs[i],i))
        priors=[p,edge]
        weights=[np.ones(7),np.full(7,.06*n)]
        if options:
            score,i=min(options)
            priors.append(self.norm[i]*w+p[6])
            weights.append(.18*self.visible[i]*np.exp(-10*score))
        q=p
        for _ in range(3):
            a=np.array(weights)/(1+(np.linalg.norm(np.array(priors)-q,axis=2)/(.045*w))**2)
            q=fit((a[:,:,None]*priors).sum(0)/a.sum(0)[:,None])
            if q is None:return p
        return q
