from panel_v3 import Tracker,project,cv,np
import sys,csv
cv.setNumThreads(1)
cap=cv.VideoCapture(sys.argv[1])
w,h,fps=[cap.get(i) for i in (3,4,5)]
K=np.array([[1.14*w,0,w/2],[0,1.14*w,h/2],[0,0,1.]])
tr=Tracker(K)
with open('final3.csv','w') as fp:
    out=csv.writer(fp)
    out.writerow('frame status panel_x panel_y fit_px x y z rx ry rz u v'.split())
    i=0
    while True:
        ok,f=cap.read()
        if not ok:break
        state,p,b,r=tr.step(cv.cvtColor(f,cv.COLOR_BGR2GRAY),1/fps)
        out.writerow([i,state,*(b[:2] if b is not None else ['']*2),r,*(np.r_[p.translation,p.rotation,project(p,K)[6]] if p else ['']*8)])
        if i%300==0:fp.flush();print(i,flush=True)
        i+=1
