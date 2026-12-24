from base import *
from scipy.optimize import least_squares
A=matrices()
def patch(i):
 im=c.warpAffine(ims[i],A[i][:2],(300,300),flags=c.INTER_LINEAR|c.WARP_INVERSE_MAP)
 a=c.cvtColor(im,c.COLOR_BGR2GRAY).astype('f')
 b,g,r=c.split(im.astype('f'))
 hud=(b>110)&(g>110)&(r<135)&(g>r+42)
 return a,c.dilate(hud.astype('uint8'),np.ones((5,5),'uint8'))
def scan(a,hud,origin,theta,lo=24,hi=67):
 # sample transverse strips at 2 px intervals
 along=np.arange(lo,hi,2);offset=np.arange(-40,41)
 uv=np.array([np.cos(theta),np.sin(theta)]);n=uv[::-1]*[-1,1]
 xy=(origin+along[:,None,None]*uv+offset[None,:,None]*n).astype('f')
 b=c.remap(a,xy,None,c.INTER_LINEAR)
 mask=c.remap(hud,xy,None,c.INTER_NEAREST)>0
 b[mask]=np.nan
 return b,along,uv,n
angles=np.arctan2(-tips[:,1],tips[:,0])
if __name__=='__main__':
 for i in [0,36,63,81,99,107]:
  a,hud=patch(i)
  print(i)
  for t in angles:
   b,*_=scan(a,hud,[150,150],t);print(np.round(np.nanmedian(b,axis=0)[::4]).astype(int))

def ribfit(a,hud,variant=0):
 center=np.array([150.,150.])
 normals=[];ds=[];quality=[]
 for j,t in enumerate(angles):
  b,along,u,n=scan(a,hud,center,t,22+variant*4,65+variant*3)
  # search for a pair of parallel transitions around a flat or lettered rib
  b=np.clip(b,0,26 if not j else 15)
  b=c.GaussianBlur(b,(7,3),1.4)
  offsets=np.arange(-21,22);ww=np.arange(9,17,2)
  p=40+offsets[:,None]
  def sample(dx):return b[:,p+dx]
  l=sample(-ww+4)-sample(-ww-4)
  r=sample(ww-4)-sample(ww+4)
  score=(l+r)*.5+.45*np.minimum(l,r)-.004*offsets[None,:,None]**2
  score=np.nan_to_num(score,nan=-50).max(2)
  best=score.max(1);ok=best>(4 if j==0 else 1.4)
  idx=score.argmax(1);z=offsets[idx]
  def fun(v):return np.r_[z[ok]-v[0]-v[1]*along[ok],np.repeat(v[1]*32,5)]
  fit=least_squares(fun,[0,0],loss='soft_l1',f_scale=2.5)
  d,slope=fit.x
  normals.append(n-u*slope);ds.append(d)
  quality.append(int((ok & (abs(z-d-slope*along)<5)).sum()))
 N=np.array(normals);weights=np.clip(np.array(quality)/10,0,1);weights[0]*=2
 delta=np.linalg.lstsq(N*weights[:,None],np.array(ds)*weights,rcond=None)[0]
 return center+delta,N,np.array(ds),quality
