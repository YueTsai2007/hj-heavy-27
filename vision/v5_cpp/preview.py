"""Paired crops, both centered and scaled using the original PnP projection."""
from pathlib import Path
import subprocess
import sys
import cv2 as cv
import numpy as np
from vision.v4.cad_model import load_station_geometry

cv.setNumThreads(1)
model=load_station_geometry()
proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24',
                       '-s','880x490','-r','30','-i','-','-c:v','libx264','-threads','2',
                       '-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags',
                       '+faststart','v5-window.mp4'],stdin=subprocess.PIPE)
for path in sys.argv[1:]:
    tag=Path(path).stem[:3]
    fx,fy,x,y,*d=map(float,open(tag+'.obs').readline().split())
    K=np.array([[fx,0,x],[0,fy,y],[0,0,1]])
    data=open(tag+'.dat').readlines()
    start,end={'f9e':(275,540),'09d':(1540,1760)}[tag]
    cap=cv.VideoCapture(path)
    cap.set(1,start)
    for i in range(start,end):
        ok,im=cap.read()
        assert ok
        a=np.fromstring(data[i],sep=' ')
        frame=np.full((490,880,3),20,np.uint8)
        for side,col in enumerate([(255,170,60),(95,245,150)]):
            label='PnP' if not side else 'Window'
            if len(a)==18:
                pose=a[6+side*6:12+side*6]
                def project(xyz):
                    return cv.projectPoints(xyz,pose[3:],pose[:3],K,np.array(d))[0][:,0]
                p=project(model.keypoints7_mm)
                if not side:
                    scale=235/np.linalg.norm(p[3]-p[0])
                    shift=220-p[6]*scale
                    crop=cv.warpAffine(im,np.column_stack([np.eye(2)*scale,shift]),(440,440))
                panel=crop.copy()
                for poly in [p[:6]]+[project(lamp.polygon_mm) for lamp in model.inlays.values()]:
                    cv.polylines(panel,[np.rint((poly*scale+shift)*16).astype('i')],True,col,1,cv.LINE_AA,4)
                cv.circle(panel,tuple(np.rint(p[6]*scale+shift).astype(int)),3,col,-1)
                if side:
                    label=f'Window {int(a[2])}  LK {int(a[5])}' if a[2] else 'PnP fallback'
            else:
                label='No observation'
                panel=cv.resize(im,(440,round(440*im.shape[0]/im.shape[1])))
            frame[50:50+len(panel),440*side:440*(side+1)]=panel
            cv.putText(frame,f'{tag} #{i}   {label}',(440*side+14,32),0,.65,col,1,cv.LINE_AA)
        proc.stdin.write(frame.tobytes())
    cap.release()
proc.stdin.close()
assert proc.wait()==0
