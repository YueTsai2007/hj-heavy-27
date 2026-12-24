import cv2 as cv,numpy as np
from station_precision import XYZ
def peaks(g,p):
    h=cv.findHomography(XYZ[:6,:2],p[:6])[0]
    model=np.array([[-45.83,36.54],[45.37,38.38]])
    expected=cv.perspectiveTransform(model[None],h)[0]
    scale=np.linalg.norm(p[0]-p[3])/146.7
    out=[]
    for point in expected:
        M=np.c_[np.eye(2)*scale/2,point-14*scale]
        b=cv.warpAffine(g,M,(57,57),flags=cv.WARP_INVERSE_MAP|cv.INTER_LINEAR).astype('f')
        response=cv.GaussianBlur(b,(5,5),1)-cv.GaussianBlur(b,(21,21),4)
        y,x=np.indices(b.shape)
        mask=((x-28)**2+(y-28)**2<23**2)&(b>40)
        r=response*mask
        y,x=np.unravel_index(r.argmax(),r.shape)
        if r[y,x]<14:continue
        out.append((point+(np.array([x-28,y-28])*np.float64(scale/2)),point))
    return out
def register(g,p):
    m=peaks(g,p)
    if len(m)!=2:return
    (a,l),(b,r)=m
    width=np.linalg.norm(p[0]-p[3])
    if abs(np.linalg.norm(b-a)/np.linalg.norm(r-l)-1)>.105 or abs(b[1]-a[1])>.072*width:return
    # constrain horizontal scale and shear using upper pair; retain lower rim prior
    delta=(a-l+b-r)*.5
    change=(b-r-a+l)/91.2
    q=p.copy()
    q+=XYZ[:len(p),0,None]*change*.75
    q+=delta*np.clip(.18+XYZ[:len(p),1,None]/52,0,1)
    H=cv.findHomography(XYZ[:,:2],q)[0]
    return cv.perspectiveTransform(XYZ[None,:,:2],H)[0]

def rim(g,p):
    # Fit the two horizontal boundaries independently; use a plane
    # homography so every predicted point follows the same mapping.
    H=cv.findHomography(XYZ[:6,:2],p[:6])[0]
    x,y=np.meshgrid(np.linspace(-19,19,39),np.arange(-88,89,dtype=float))
    maps=cv.perspectiveTransform(np.stack([x,y],axis=2),H)
    z=cv.remap(g,maps.astype('f'),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    profile=np.median(z,axis=1)
    top=np.arange(140,165)
    t=top[np.argmax((profile[top+3]-profile[top-3])*np.exp(-.5*((top-154)/9)**2))]
    if profile[t+3]-profile[t-3]<32:return p
    upper=t-88-2
    # From inside towards the lower housing, stop at the first sustained
    # dark-to-grey transition, before the reflective insert.
    levels=profile[43:4:-1]
    low=np.percentile(levels[:11],25)
    idx=np.flatnonzero(np.convolve((levels>max(17,low+7)).astype(int),np.ones(4),'valid')>=3)
    if not len(idx):return p
    lower=np.clip(45+idx[0]+3,51,70)
    if not 50<upper<78:return p
    D=63.5
    # Fractional linear vertical map fixing the origin
    k=(lower-upper)/(D*(lower+upper))
    a=2*lower*upper/((lower+upper)*D)
    C=np.array([[1,0,0],[0,a,0],[0,k,1]])
    ideal=cv.perspectiveTransform(XYZ[None,:,:2],H@C)[0]
    return ideal
