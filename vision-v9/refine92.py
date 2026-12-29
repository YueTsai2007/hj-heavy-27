from panel92 import *
class Fine(Rim):
    def __init__(self,im,q):
        super().__init__(im,q)
        self.y,self.x=np.nonzero(self.mask)
        self.p=np.stack((self.x,self.y),1).astype('f')-39.5
        t=self.template
        self.a=t[self.y,self.x]
        dx=cv.Sobel(t,cv.CV_32F,1,0,scale=.125)[self.y,self.x]
        dy=cv.Sobel(t,cv.CV_32F,0,1,scale=.125)[self.y,self.x]
        u,v=self.p.T
        self.J=np.stack([dx,dy,(dx*u+dy*v)/30,(dy*u-dx*v)/30,np.ones_like(dx)],axis=1)
    def measure(self,im):
        if (self.pos<.62*self.span).any() or (self.pos>np.array(im.shape[1::-1])-.62*self.span).any():return
        search=crop(im,self.pos,144*self.s,144)
        a=cv.matchTemplate(search,self.template,cv.TM_CCOEFF_NORMED,mask=self.mask)
        a[~np.isfinite(a)|(a>1.001)]=-1
        k=peak(a)
        if k is None:return
        score,loc=k
        cv.circle(a,tuple(np.rint(loc).astype(int)),6,-1,-1)
        margin=score-float(a.max())
        if score<.66 or margin<.09:return
        params=np.r_[loc-32.,0.,0.,0.]
        def transform():
            w,r=params[2:4]/30
            return np.array([[1+w,r],[-r,1+w]],'f')
        for _ in range(5):
            xy=self.p@transform()+(71.5+params[:2]).astype('f')
            y=cv.remap(search,xy[:,None,:],None,cv.INTER_LINEAR)[:,0]
            residual=(self.a-y)-params[4]
            W=self.J.T*(1/(1+(residual/.25)**2))
            h=W@self.J+np.diag([.02,.02,.5,.5,.1])
            step=np.linalg.solve(h,W@residual)
            params+=step
            if norm(step)<.025:break
        if norm(params[:2]-loc+32)>3 or norm(params[2:4])>3:return
        self.pos=self.pos+params[:2]*self.s
        return self.pos+(self.q-self.center)@transform(),score,margin
if __name__=='__main__':
    for k in ['f9e','09d']:run(k,'fine',Fine)
