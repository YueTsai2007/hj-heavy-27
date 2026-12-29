"""Separate stress cases. Wrong direction/depth near the acceptance boundary."""
from stress101 import *

def probe(k,root):
    d=dict(np.load(k+'93.npz'))
    o=np.load(k+'101.npz')['obs']
    p=np.load(k+'rim101.npz')['rim']
    b,l,_,g,_=combine(d,o,p)
    v=cv.VideoCapture(str(next(Path(root).glob('*/'+k+'*.mp4'))))
    rows=[]
    for i in range(len(b)):
        assert v.grab()
        if not g[i] or l[i]: continue
        im=v.retrieve()[1]
        gray=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
        s=d['obs'][i,0]
        results=[]
        for dx,dy,zoom,yaw in [(.014,.014,0,0),(-.014,-.014,0,0),(0,0,.035,0),(0,0,-.035,0),(0,0,0,.14),(0,0,0,-.14)]:
            z=d['z'][i].copy()
            z[3:5]+=s*z[5]*np.array([dx,dy])/d['K'][0,0]
            z[3:]/=1+zoom
            z[:3]=rot(rot(np.array([0.,yaw,0.]))@rot(z[:3]))
            a=project(d,z);span=norm(a[30]-a[33])
            obs=measure(gray,a[d['slots']],span)
            fit=rigid(d,b[i]+z-d['z'][i],obs,a)
            results.append(int(verify(fit,rim(gray,a),span)))
        rows.append([i,*results])
    v.release()
    print(k,len(rows),np.array(rows)[:,1:].sum(0),flush=True)
    np.savetxt(k+'probe101.csv',rows,fmt='%d',delimiter=',',header='frame,se,nw,larger,smaller,yaw_plus,yaw_minus',comments='')
if __name__=='__main__':
    cv.setNumThreads(1)
    for k in ['f9e','09d']:probe(k,sys.argv[1])
