"""Independent known transforms and wrong-scene matches, no pose updates."""
from refine92 import *
def run_stress(k):
    camera(k);install(extent());cv.setNumThreads(1)
    a=read(k,'9lock.csv.gz');cap=cv.VideoCapture(source(k))
    # Background sampled before approach. These frames are not labelled as negatives.
    bank=[];tests=[]
    for i,r in enumerate(a):
        assert cap.grab()
        if i in range(0,201,20):bank.append(cap.retrieve()[1])
        if not np.isfinite(r[4]) or i%5:continue
        q=m.project(r[4:10])[30:];im=cap.retrieve()[1]
        span=norm(q[0]-q[3]);angle=i*2.39996
        M=cv.getRotationMatrix2D(tuple(q[6]),3*np.sin(angle),1+.035*np.cos(angle))
        M[:,2]+=span*.18*np.array([np.sin(angle),np.cos(angle)])
        expected=q@M[:,:2].T+M[:,2]
        pos=cv.warpAffine(im,M,im.shape[1::-1])
        partial=pos.copy()
        cv.fillConvexPoly(partial,np.rint(expected[[0,1,2,6]]).astype('i'),(28,30,31))
        hud=pos.copy();cv.line(hud,tuple(np.int32(expected[1])),tuple(np.int32(expected[4])),(245,235,45),max(1,round(span*.025)))
        for name,img in [('warp',pos),('dim',cv.convertScaleAbs(pos,alpha=.55,beta=4)),('partial',partial),('hud',hud),('other',bank[(i//5)%len(bank)])]:
            track=Fine(im,q);res=track.measure(img)
            e=norm(res[0][6]-expected[6]) if res is not None and name!='other' else np.nan
            tests.append([i,name,int(res is not None),e,e/span])
    with gzip.open(k+'92test.csv.gz','wt') as f:
        w=csv.writer(f);w.writerow(['frame','case','found','px','relative']);w.writerows(tests)
    for name in ['warp','dim','partial','hud','other']:
        x=np.array([r[2:] for r in tests if r[1]==name])
        print(k,name,len(x),int(sum(x[:,0])),np.nanpercentile(x[:,1],[50,95]).round(3) if np.isfinite(x[:,1]).any() else '-',sum(x[:,2]>.03))
if __name__=='__main__':
    for k in ['f9e','09d']:run_stress(k)
