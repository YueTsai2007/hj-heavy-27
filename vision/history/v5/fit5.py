from fusion import *
from station_precision import POINTS
def fit(g,p):
    span=size(p)
    scale=span/160
    M=np.c_[np.eye(2)*scale,p[6]-130*scale]
    b=cv.warpAffine(g,M,(261,261),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
    b=cv.GaussianBlur(b,(5,5),1.3).astype('f')
    # top shoulder falling edge
    ys=np.arange(30,90)
    prof=np.median(b[:,106:155],1)
    t=ys[np.argmax((prof[ys-4]-prof[ys+4])*np.exp(-((ys-60)/26)**2))]
    if prof[t-4]-prof[t+4]<42:return
    edge=[]
    for x in range(58,203):
        v=np.arange(t-8,t+9)
        y=v[np.argmax(b[v-3,x]-b[v+3,x])]
        if b[y-3,x]-b[y+3,x]>50 and b[y+3,x]<58:edge.append((x,y))
    if len(edge)<40:return
    xs,ys=np.array(edge).T
    shift=np.polyfit(xs,ys,1)[0]
    u=(xs.min()+xs.max())/2
    # lower rim
    ys=np.arange(176,231)
    prof=np.median(b[:,111:150],1)
    y=ys[np.argmax((np.minimum(prof[ys+5],20)-np.minimum(prof[ys-5],20))*np.exp(-((ys-196)/23)**2))]
    roll=np.clip(shift,-.08,.08)*.55
    top=t+4
    bot=.55*y+.45*(260-top)
    bot=min(bot,197)
    cy=.5*(top+bot)
    cx=.5*(130+u-roll*(cy-top))
    D=(bot-top)/.85
    # robust front model dimensions, slight depth foreshortening
    W=D
    H=bot-top
    R=np.array([[1,roll],[-roll,1]])
    return ((POINTS/[146.8,127]*[W,H])@R+[cx,cy])*scale+M[:,2]

def chamfer(g,p):
    span=size(p)
    scale=span/160
    M=np.c_[np.eye(2)*scale,p[6]-120*scale]
    b=cv.warpAffine(g,M,(241,241),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
    # preserve dim moulding and suppress bright HUD lines
    b=cv.GaussianBlur(np.minimum(b,45).astype('f'),(7,7),1.6)
    dx=cv.Sobel(b,5,1,0)/8
    dy=cv.Sobel(b,5,0,1)/8
    mag=cv.magnitude(dx,dy)
    h=cv.findHomography(POINTS[:6],(p[:6]-M[:,2])/scale)[0]
    pts=cv.perspectiveTransform(POINTS[None],h)[0]
    features=[]
    for i in range(9):
        a,c=(pts[i],pts[(i+1)%6]) if i<6 else (pts[6],pts[i+1])
        v=c-a
        n=np.array([v[1],-v[0]])/np.linalg.norm(v)
        samples=a+v*np.linspace(.15,.85,17)[:,None]
        field=dx*n[0]+dy*n[1]
        if i<6:
            high=(field>.75)&(field>.83*mag)
            features.append((samples+4*n,high,1.))
        else:
            for sign in [-1,1]:
                high=(field*sign<-.55)&(abs(field)>.87*mag)
                features.append((samples+sign*6*n,high,.34))
    src=[];dist=[];weights=[]
    for points,mask,weight in features:
        local=cv.dilate(mask.astype('uint8'),np.ones((3,3),'uint8'))
        if local.sum()<10:continue
        D=cv.distanceTransform((~mask).astype('uint8'),cv.DIST_L2,5)
        src.append(points-120);dist.append(D);weights.append(weight)
    if len(src)<4:return p
    src=np.array(src)
    state=np.zeros(4)
    for step in [2,1,.5]:
        choices=state+(np.indices((5,5,5,3)).reshape(4,-1).T-[2,2,2,1])*step
        x,y,s,r=choices.T
        mat=np.array([[80+s,r],[-r,80+s]]).transpose(2,0,1)/80
        xy=src.reshape(-1,2)@mat+choices[:,None,:2]+120
        xy=xy.astype('f').reshape(len(x),-1,17,2)
        score=np.zeros(len(x))
        for j,D in enumerate(dist):
            d=cv.remap(D,xy[:,j],None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
            score+=weights[j]*np.exp(-.5*(d/3.4)**2).mean(1)
        score-=.02*(x*x+y*y+s*s+2*r*r)
        k=score.argmax()
        state=choices[k]
    return ((pts-120)@mat[k]+state[:2]+120)*scale+M[:,2]
