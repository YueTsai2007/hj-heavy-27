from engine import *
import zipfile,sys
cv2.setNumThreads(1)
out=Path('.')
r=Renderer(Path('.'))
base=r.energy.copy()
def generate(i):
    rng=np.random.default_rng(58120+i)
    u=rng.uniform
    yaw,pitch,roll=u([-46,-27,-14],[46,27,14]) if i%3==1 else u([-21,-16,-8],[21,16,8])
    a,b,c=np.deg2rad([yaw,pitch,roll])
    z=np.array([np.sin(a)*np.cos(b),-np.cos(a)*np.cos(b),np.sin(b)])
    x=np.array([np.cos(a),np.sin(a),0]);y=np.cross(z,x)
    f=u(620,1060); span=u(*[(78,157),(155,235),(210,285),(260,364),(153,262)][i%5])
    d=.147*f/span
    M=np.eye(4);M[:3,:3]=[x*np.cos(c)+y*np.sin(c),y*np.cos(c)-x*np.sin(c),z]
    offsets=u(-1,1,2)*max(25,(390-span)*.39)
    M[:3,3]=[offsets[0]*d/f,offsets[1]*d/f,-d]
    powers=u(.6,1.38,6);r.energy=base.copy()
    e=u(-.94,.05)
    mode=rng.choice(['cool','side','green','dark','neutral'],p=[.24,.14,.26,.11,.25])
    if mode=='cool':r.energy*= [.71,.92,1.18]
    if mode=='side':powers[rng.choice([2,4])]*=3;powers[1]*=.45
    if mode=='green':powers[3]*=2.5;powers[4]*=.45
    if mode=='dark':e-=1.25
    if mode=='neutral':r.energy[3]=base[3,1]*np.array([.7,.81,.95])
    installed=rng.choice(np.arange(1,7),int(rng.choice([0,1,2,3,4,5,6,6,6,6])),replace=False).tolist()
    v=dict(yaw=yaw,pitch=pitch,roll=roll,distance=d,focal=f,world_to_camera=M.tolist(),installed=installed,powers=powers.tolist(),exposure=e,profile=mode)
    im,mask=r.render(v)
    assert mask.max()<=6
    im=np.clip((im.astype('f')-u(1,7))*u(.85,1.05),0,255).astype('uint8')
    if u()<.22:
        size=int(rng.choice([3,5,7,9,11]))
        k=np.zeros((size,size),'f');m=size//2;dy=int(u(-m,m))
        cv2.line(k,(0,m-dy),(size-1,m+dy),1)
        im=cv2.filter2D(im,-1,k/k.sum())
    im=cv2.GaussianBlur(im,(9,9),u(.75,1.96))
    if u()<.4:
        roi=im.copy()
        col=(int(u(176,244)),int(u(178,255)),int(u(30,118)))
        pts=np.int32([[u(0,130),448],[u(40,157),u(152,355)],[u(168,276),u(152,355)],[u(249,377),448]])
        pts[2,1]=pts[1,1]
        cv2.polylines(roi,[pts],False,col,int(u(1,4)),cv2.LINE_AA)
        cv2.drawMarker(roi,(int(u(76,345)),int(u(112,385))),col,0,22,1)
        im=cv2.addWeighted(im,.23,roi,.77,0)
    im=np.clip(im.astype('f')+rng.normal(0,u(.3,2.6),(448,448,1)),0,255).astype('uint8')
    labels=[];polys=[];ids=[]
    for j in range(1,7):
        pix=(mask==j).astype('uint8')
        xx,yy,w,h=cv2.boundingRect(pix)
        if pix.sum()<22 or min(w,h)<3:continue
        contours=cv2.findContours(pix,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        shape=cv2.approxPolyDP(max(contours,key=cv2.contourArea),.85,True).reshape(-1,2)
        if len(shape)<3:continue
        labels.append('0 '+' '.join('%.7f'%(k/448) for k in (xx+w/2,yy+h/2,w,h)))
        polys.append('0 '+' '.join('%.7f'%((k+.5)/448) for k in shape.ravel()))
        ids.append(j)
    v['ids']=ids
    return im,labels,polys,v
if __name__=='__main__':
 tiles=[]
 for i in range(12):
    a,l,p,v=generate(i)
    print(i,len(l),v['profile'],round(v['yaw']),a.mean().round(1))
    tiles.append(cv2.resize(a,(224,224)))
 cv2.imwrite('check.jpg',np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,12,4)]))
