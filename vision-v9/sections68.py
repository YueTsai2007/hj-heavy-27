from signature68 import *
def feature(im,q):
 # Rectify the canonical six sides using the projection of the front face.
 v=X[30:36,:2];d=np.roll(v,-1,axis=0)-v
 n=d[:,[1,0]]*[1,-1]/norm(d,axis=1)[:,None]
 mid=v[:,None,:]+np.linspace(.10,.90,15)[None,:,None]*d[:,None,:]
 x=mid[:,:,None,:]+n[:,None,None,:]*norm(v[0]-v[3])*np.linspace(-.10,.15,21)[None,None,:,None]
 pts=x.reshape(1,-1,2).astype('f')
 x=np.array([cv.perspectiveTransform(pts,cv.getPerspectiveTransform(v[[0,1,3,4]].astype('f'),t[[0,1,3,4]].astype('f'))) for t in q])
 bgr=cv.remap(im,x.astype('f').reshape(-1,21,2),None,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT,borderValue=(255,255,255))
 lum=cv.cvtColor(bgr,cv.COLOR_BGR2GRAY).reshape(len(q),18,5,21)
 # Use peripheral strips only. Robust across the edge; cap white highlights.
 y=np.log(8+np.median(lum,axis=2))
 y-=y.mean(axis=2,keepdims=True)
 return y/np.maximum(norm(y,axis=2,keepdims=True),.5)
