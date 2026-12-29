"""Perturb prior on real pixels. Test the local verifier independently of temporal gates."""
from partial101 import *
from panel101 import rim,measure,Path,sys

def stress(k,root):
    d=dict(np.load(k+'93.npz'))
    o=np.load(k+'101.npz')['obs']
    p=np.load(k+'rim101.npz')['rim']
    b,l,_,g,info=combine(d,o,p)
    pool=set(np.loadtxt(k+"pre101.csv",skiprows=1,delimiter=",")[:,0].astype(int))
    v=cv.VideoCapture(str(next(Path(root).glob('*/'+k+'*.mp4'))))
    rows=[]
    for i in range(len(b)):
        assert v.grab()
        if i not in pool:continue
        im=v.retrieve()[1]
        gray=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
        q=project(d,d['z'][i])
        s=norm(q[30]-q[33])
        results=[]
        for dx,dy,zoom in [(0,0,0),(.04,0,0),(-.04,0,0),(0,.04,0),(0,-.04,0),(0,0,.075),(0,0,-.075)]:
            z=d['z'][i].copy()
            z[3:5]+=s*z[5]*np.array([dx,dy])/d['K'][0,0]
            z[3:]/=1+zoom
            a=project(d,z);span=norm(a[30]-a[33])
            obs=measure(gray,a[d['slots']],span)
            fit=rigid(d,b[i]+z-d['z'][i],obs,a)
            results.append(int(verify(fit,rim(gray,a),span)))
        rows.append([i,*results])
    v.release()
    print(k,len(rows),np.array(rows)[:,1:].sum(0),flush=True)
    np.savetxt(k+'stress101.csv',rows,fmt='%d',delimiter=',',header='frame,clean,right,left,down,up,larger,smaller',comments='')
if __name__=='__main__':
    cv.setNumThreads(1)
    for k in ['f9e','09d']:stress(k,sys.argv[1])
