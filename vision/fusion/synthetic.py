"""Metric rasterization and reproducible sampling. No text or HUD in CAD templates."""
from station_mesh import StationMesh
import cv2 as cv,numpy as np,json,sys
from pathlib import Path
from functools import lru_cache
from stabilize import XY
root=Path(__file__).resolve().parent
units=json.loads((root/'placements.json').read_text())['teams']['blue']['units']
xyz=np.c_[XY,np.zeros(7)]
@lru_cache(4)
def mesh(bits):
    return StationMesh({u['slot']:np.array(u['unit_part_to_station_landmark']) for u in units if bits & (1<<(u['slot']-1))})
def sample(angles,z,span,bits,n,c):
    y,p,r=np.deg2rad(angles)
    R=cv.Rodrigues(np.array([0.,0.,r]))[0]@cv.Rodrigues(np.array([p,y,0.]))[0]@np.diag([1.,-1.,-1.])
    rv=cv.Rodrigues(R)[0].ravel()
    K=np.array([[span*z/147,0,c[0]],[0,span*z/147,c[1]],[0,0,1.]])
    t=np.array([0.,0.,z])
    a=mesh(bits).render((n,n),rv,t,K)
    q=cv.projectPoints(xyz,rv,t,K,None)[0][:,0]
    depth=np.divide(1,a.inverse_depth,out=np.zeros_like(a.inverse_depth),where=a.inverse_depth>0)
    d=(xyz@R.T+t)[:,2]
    ix=np.clip(np.rint(q-.5).astype(int),0,n-1)
    actual=depth[ix[:,1],ix[:,0]]
    visible=(actual>0)&(actual>=d-7)&np.all((q>=0)&(q<n),1)
    return a.codes,depth,q,visible
def bank():
    views=np.array([[y,p,r] for y in np.linspace(-70,70,15) for p in np.linspace(-40,40,9) for r in np.linspace(-25,25,7)])
    data=[]
    for ang in views:
        codes,d,q,v=sample(ang,650.,35,63,96,(48,48))
        hub=(codes==1).astype('uint8')
        edge=cv.morphologyEx(hub,cv.MORPH_GRADIENT,np.ones((3,3),np.uint8))
        gx,gy=[cv.Sobel(hub,cv.CV_32F,*a) for a in [(1,0),(0,1)]]
        orient=np.where(edge,(cv.phase(gx,gy)*8/np.pi).astype(int)%8+1,0)
        data.append((codes,np.rint(d).astype('uint16'),q.astype('f'),v,orient.astype('uint8')))
    np.savez_compressed('bank.npz',angles=views,**dict(zip(['codes','depth_mm','q','visible','orientation'],map(np.array,zip(*data)))))
def generate(count):
    out=Path('pilot')
    out.mkdir(exist_ok=True)
    labels=[]
    for i in range(count):
        rng=np.random.default_rng(73001+i)
        u=rng.uniform
        ang=u([-62,-36,-24],[62,36,24])
        bits=int(rng.integers(64))
        z=u(340,1200)
        span=u(82,178)
        codes,d,q,v=sample(ang,z,span,bits,256,u(105,151,2))
        yy,xx=np.indices(d.shape)
        gray=cv.resize(rng.normal(23,12,(8,8)),(256,256),interpolation=cv.INTER_CUBIC)
        gray[codes==1]=u(4,21)
        gray[codes==2]=u(10,50)
        gray[codes>3]=u(12,38)
        gray[(codes>3)&(codes%4==2)]=u(85,186)
        # Diffuse directional shading on depth derivatives, no specular term.
        gy,gx=np.gradient(cv.GaussianBlur(d,(3,3),.7))
        shade=(gx*u(-1,1)+gy*u(.4,1.6))/np.sqrt(gx*gx+gy*gy+1)
        gray*=np.clip(1+.65*shade,.25,1.5)
        for k in range(6):
            a=q[k];b=q[(k+1)%6];center=q[6]
            strip=np.array([center+(a+(b-a)*t-center)*s for s,t in [(1.18,.15),(1.18,.85),(1.34,.8),(1.34,.2)]])
            if v[k] and v[(k+1)%6]:cv.fillConvexPoly(gray,strip.astype('i'),float(u(50,200)))
        im=np.repeat(gray[:,:,None],3,2)*np.array([1.06,1.03,.98])
        im*=u(.38,1.6)*np.clip(.9+u(-.65,.65)*(yy-128)/128,.2,1.7)[:,:,None]
        im[:,:,1]+=np.maximum(yy-125,0)*.002*gray
        if i%4==0:
            cv.line(im,(0,int(u(0,256))),(255,int(u(0,256))),(188,230,62),int(u(1,4)))
        if i%3==0:
            kernel=np.zeros((13,13),'f');end=rng.integers(-6,7,2)
            cv.line(kernel,tuple(6-end),tuple(6+end),1)
            im=cv.filter2D(im,-1,kernel/kernel.sum())
        im=np.clip(im+rng.normal(0,u(1,6),im.shape),0,255).astype('uint8')
        name=f'{i:05}.jpg'
        assert cv.imwrite(str(out/name),im,[cv.IMWRITE_JPEG_QUALITY,int(u(51,94))])
        labels.append(dict(file=name,split='val' if i%5==0 else 'train',q=q.tolist(),visible=v.tolist(),bits=bits,angles=ang.tolist(),z=z,span=span))
    (out/'labels.json').write_text(json.dumps(labels))
if __name__=='__main__':
    cv.setNumThreads(1)
    if sys.argv[1]=='bank':bank()
    else:generate(int(sys.argv[1]))
