import cv2,numpy as np,sys,csv
from station_precision import XYZ
cv2.setNumThreads(1)
cap=cv2.VideoCapture(sys.argv[1])
cap.set(1,690)
g=cv2.cvtColor(cap.read()[1],cv2.COLOR_BGR2GRAY)
ref=g[143:233,438:528]
cap.release()
cap=cv2.VideoCapture(sys.argv[1])
out=cv2.VideoWriter('/tmp/temp09.mp4',cv2.VideoWriter_fourcc(*'mp4v'),30,(600,400))
log=open('template09.csv','w')
w=csv.writer(log);w.writerow(['frame','x','y','score','side'])
last=None
for i in range(1830):
    if i<330:cap.grab();continue
    f=cap.read()[1][72:272,330:630].copy()
    g=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
    candidates=[]
    for s in range(48,109,6):
        _,v,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(g,cv2.resize(ref,(s,s)),cv2.TM_CCOEFF_NORMED))
        candidates.append((v,x+s/2,y+s/2,s))
    v,x,y,s=max(candidates)
    if v>=.60:
        a=np.array([x,y,s])
        if last is not None and np.linalg.norm(a-last)<10:a=.55*a+.45*last
        last=a
        x,y,s=a
        p=np.rint(XYZ[:,:2]*[.46,-.46]*s/90+[x,y]).astype(np.int32)
        cv2.polylines(f,[p[:6]],True,(0,210,255),1,16)
        for q in p[7:]:cv2.line(f,p[6],q,(0,255,0),1,16)
        w.writerow([i,x+330,y+72,v,s])
    else:
        last=None
        w.writerow([i,'','',v,''])
    cv2.putText(f,f'{i/30:.2f}s   NCC {v:.2f}   '+('2D' if last is not None else 'LOST'),(6,190),0,.45,(255,255,255),1,16)
    out.write(cv2.resize(f,(600,400)))
log.close();out.release()
