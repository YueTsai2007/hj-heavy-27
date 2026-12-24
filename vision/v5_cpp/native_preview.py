"""Render native C++ results using the matching camera model, without any cached observations."""
import argparse
from pathlib import Path
import subprocess
import json
import numpy as np
import cv2 as cv

parser=argparse.ArgumentParser()
parser.add_argument('video')
parser.add_argument('log')
parser.add_argument('output')
parser.add_argument('--camera',type=Path)
parser.add_argument('--geometry',type=Path,default=Path(__file__).resolve().parents[1]/'v4/station_geometry.json')
args=parser.parse_args()
cv.setNumThreads(1)
model=json.loads(args.geometry.read_text())
polys=[np.array(model['front_hex_corners_mm'],float)]+[np.array(lamp['polygon_mm'],float) for lamp in model['inlays']]
cap=cv.VideoCapture(args.video)
w,h,n=[int(cap.get(k)) for k in (3,4,7)]
fps=cap.get(5)
if args.camera:
    width,height,fx,fy,cx,cy,*d=map(float,args.camera.read_text().split())
    assert (width,height)==(w,h)
else:
    fx=fy=.9*w
    cx,cy=w/2,h/2
    d=[0.]*5
K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
size=(800,2*round(400*h/w))
proc=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{size[0]}x{size[1]+40}',
                       '-r',str(fps),'-i','-','-c:v','libx264','-threads','2','-preset','veryfast','-crf','22',
                       '-maxrate','800k','-bufsize','1350k','-pix_fmt','yuv420p','-movflags','+faststart',args.output],
                      stdin=subprocess.PIPE)
times=[]
poses=0
with open(args.log) as f:
    for i,line in enumerate(f):
        ok,im=cap.read()
        a=np.fromstring(line,sep=' ')
        assert ok and len(a) in (7,15) and a[0]==i and bool(a[3])==(args.camera is None)
        times.append(a[1:3])
        status='SEARCH' if a[5]==0 else 'REJECT'
        if len(a)==15:
            poses+=1
            status=f'PnP  {a[6]:.2f}' if not a[8] else f'FIT {int(a[8])}   {a[6]:.2f}'
            def project(xyz):
                return cv.projectPoints(xyz,a[12:15],a[9:12],K,np.asarray(d))[0][:,0]
            for j,xyz in enumerate(polys):
                pts=np.rint(project(xyz)*16).astype('i')
                cv.polylines(im,[pts],True,(80,240,120) if not j else (30,205,255),2,cv.LINE_AA,4)
            center=project(np.array([model['rib_junction_mm']],float))[0]
            cv.circle(im,tuple(np.rint(center).astype(int)),3,(80,240,120),-1)
        bar=np.full((40,size[0],3),23,np.uint8)
        text=f'V5 C++   #{i:04d}    {status}    {a[1]:.1f} ms    '+('K estimated' if a[3] else 'K supplied')
        cv.putText(bar,text,(12,27),0,.58,(230,235,240),1,cv.LINE_AA)
        proc.stdin.write(bar.tobytes())
        proc.stdin.write(cv.resize(im,size).tobytes())
proc.stdin.close()
assert proc.wait()==0 and len(times)==n
cap.release()
print('total, pose, P50/P95 [processing, detection] ms',n,poses,np.percentile(times,[50,95],axis=0))
