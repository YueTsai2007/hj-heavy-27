import csv,sys
from panel_v3 import cv,np,project,_Pose
cv.setNumThreads(1)
a=list(csv.DictReader(open('final3.csv')))
c=cv.VideoCapture(sys.argv[1])
old=cv.VideoCapture(sys.argv[2])
K=np.array([[1094.4,0,480],[0,1094.4,224],[0,0,1.]])
out=cv.VideoWriter('/tmp/v3view.mp4',cv.VideoWriter_fourcc(*'mp4v'),30,(1200,444))
for cap in [c,old]:cap.set(1,330)
for i in range(330,1830):
    r=a[i]
    f=c.read()[1]
    state=r['status']
    col=dict(measured=(65,255,90),predict=(0,180,255),panel=(255,200,0),lost=(150,150,180),confirm=(255,200,0))[state]
    if r['z']:
        p=_Pose(np.array([float(r[k]) for k in ('rx','ry','rz')]),np.array([float(r[k]) for k in 'xyz']))
        q=np.rint(project(p,K)).astype(np.int32)
        cv.polylines(f,[q[:6]],True,col,1,16)
        for t in q[7:]:cv.line(f,q[6],t,col,1,16)
    elif r['panel_x']:
        cv.circle(f,tuple(round(float(r[k])) for k in ('panel_x','panel_y')),6,col,1,16)
    tile=np.hstack([cv.resize(b[80:280,330:630],(600,400)) for b in (old.read()[1],f)])
    tile=cv.copyMakeBorder(tile,44,0,0,0,cv.BORDER_CONSTANT,value=(26,23,20))
    for x,title,color in [(18,f'V2   ground constrained      {i/30:.2f}s    #{i}',(245,240,235)),(620,'V3   camera relative    '+state.upper(),col)]:
        cv.putText(tile,title,(x,30),0,.72,color,2,16)
    out.write(tile)
out.release()
