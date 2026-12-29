"""Isolated bad proposals on recorded images. Preserve the clean previous template."""
from evidence93 import *
from engine8 import contrast,panel
from trust93 import classify,gates
def stress(k):
    camera(k);install(extent());cv.setNumThreads(1)
    cap=cv.VideoCapture(source(k))
    d=dict(np.load(k+'93.npz'))
    ids=np.flatnonzero(classify(d)[0]=='TRACK')[::5]
    rows=[]
    for i,z in enumerate(d['z']):
        assert cap.grab()
        if i+1 in ids:prev=cap.retrieve()[1]
        if i not in ids:continue
        im=cap.retrieve()[1]
        gray=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
        p,_,_=Fine(prev,m.project(d['z'][i-1])[30:]).measure(im)
        q=m.project(z);s=norm(q[30]-q[33])
        Q=np.array([q,q+[.04*s,0],q-[0,.04*s],q[36]+1.075*(q-q[36]),q[36]+.925*(q-q[36]),q+[.018*s,0],q-[0,.018*s],q[36]+1.035*(q-q[36]),q[36]+.965*(q-q[36])])
        trials=np.vstack([offsets(t) for t in Q])
        c=contrast(gray,trials).reshape(len(Q),-1)
        h,n=panel(gray,Q)
        r=evidence(gray,trials).reshape(len(Q),-1)
        for j,t in enumerate(Q):
            o=d['obs'][i].copy()
            o[1:5]=c[j,0],c[j,0]-max(c[j,1:]),h[j],n[j]
            o[6]=r[j,0]-max(r[j,1:])
            span=norm(t[30]-t[33])
            o[10:13]=norm(p[6]-t[36])/span,abs(np.log(norm(p[0]-p[3])/span)),np.max(norm(p-t[30:],axis=1))/span
            a,b=gates(o)
            rows.append([i,j,int(a),int(a and b)])
    cap.release()
    np.savetxt(k+'93stress.csv',rows,fmt='%d',delimiter=',',header='frame,case,image,combined',comments='')
    print(k,len(ids),np.array(rows).reshape(-1,9,4)[:,:,2:].sum(0))
if __name__=='__main__':
    for k in ['f9e','09d']:stress(k)
