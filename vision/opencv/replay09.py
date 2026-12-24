from station_precision import ShoulderLocator,verified_face,correspond,strips,INSERTS,XYZ
from docking import Dock
from panel_flow import PanelFlow,recover
import cv2,numpy as np,json,sys,csv
cv2.setNumThreads(1)
cfg=json.load(open('dock.json'))
cfg['K']=[[1094.,0,480],[0,1094.,224],[0,0,1]]
ctrl,probe,panel=Dock(cfg),Dock(cfg),PanelFlow()
cap=cv2.VideoCapture(sys.argv[1])
out=cv2.VideoWriter('/tmp/out09.mp4',cv2.VideoWriter_fourcc(*'mp4v'),30,(960,448))
log=open('field09.csv','w')
w=csv.writer(log)
w.writerow(['frame','time','candidate_x','candidate_y','source','filtered_x','filtered_y','fit_px'])
dt=1/30
for i in range(3710):
    ok,f=cap.read()
    if not ok:break
    g=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
    pts=obs3=None
    for sigma in (0,1.5,2.4):
        b=cv2.GaussianBlur(g,(0,0),sigma) if sigma else g
        obs=ShoulderLocator().locate(b,ctrl.K)
        if obs is None:continue
        ids,m=correspond(strips(b))
        obs3=INSERTS[ids],m[:,:2]
        pts=verified_face(b,obs[0])[0]
        if probe.solve(pts,obs3) is not None:break
    raw=['',''] if pts is None else list(pts[6])
    c=cv2.convertScaleAbs(g,alpha=5)
    flow=panel.track(c,dt)
    if flow is not None and (pts is None or probe.solve(pts,obs3) is None):
        r=recover(g,flow,ctrl)
        if r is not None:pts,obs3=flow,r
    ctrl.motion=np.eye(4)
    state,_,info=ctrl.step(pts,dt,obs3,flow)
    absolute=info is not None and info['source']=='absolute'
    panel.update(c,pts if absolute else flow if info else None,dt,absolute)
    src='LOST'
    vals=['']*3
    color=(175,175,175)
    if info:
        src=info['source']
        C=np.linalg.inv(ctrl.mount)@np.array(info['B_T_S'])
        xy=cv2.projectPoints(XYZ,cv2.Rodrigues(C[:3,:3])[0],C[:3,3],ctrl.K,None)[0][:,0]
        vals=[*xy[6],info['rms']]
        p=np.rint(xy).astype(np.int32)
        color=(60,255,70) if absolute else (0,190,255)
        cv2.polylines(f,[p[:6]],True,color,1,16)
        for q in p[7:]:cv2.line(f,p[6],q,color,2,16)
    elif raw[0]!='':
        cv2.circle(f,tuple(np.rint(raw).astype(int)),5,(255,160,0),1)
    w.writerow([i,i*dt,*raw,src,*vals])
    cv2.rectangle(f,(0,420),(330,447),(12,12,12),-1)
    cv2.putText(f,f'{i/30:06.2f}s  {i:04d}  {src}',(8,440),0,.55,color,1,16)
    out.write(f)
    if i%200==0:log.flush();print(i,flush=True)
log.close();out.release()
