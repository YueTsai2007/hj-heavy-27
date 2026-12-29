from engine8 import *
import subprocess
k='f9e';camera(k);install(extent());v=cv.VideoCapture(source(k))
a,b=[read(k,s+'.csv.gz') for s in ('8final','9lock')]
with subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-s','768x416','-pix_fmt','bgr24','-framerate','30','-i','-','-an','-c:v','libx264','-threads','2','-preset','fast','-pix_fmt','yuv420p','-b:v','320k','-movflags','+faststart','near9.mp4'],stdin=subprocess.PIPE) as proc:
 for i,r in enumerate(a):
  ok,im=v.read();assert ok
  if not 249<=i<=556:continue
  frame=np.zeros((416,768,3),np.uint8)
  if np.isfinite(r[4]):
   q=m.project(r[4:10]);center=tuple(q[36]);size=round(norm(q[30]-q[33])*2.1)
  for j,arr in enumerate([a,b]):
   out=im.copy();title=['V8.1','V9   fixed center'][j];color=[(55,210,245),(255,220,55)][j]
   if np.isfinite(r[4]):
    p=m.project(arr[i,4:10]);crop=cv.resize(cv.getRectSubPix(out,(size,size),center),(384,384))
    pts=np.rint((p-center)*384/size+191.5).astype('i')
    for ids in [*slots,np.arange(30,36)]:cv.polylines(crop,[pts[ids]],True,color,1,cv.LINE_AA)
    cv.circle(crop,tuple(pts[36]),3,color,-1,cv.LINE_AA)
    frame[32:,384*j:384*(j+1)]=crop
   else:title+='   LOST'
   cv.putText(frame,title+'    #'+str(i),(384*j+10,23),0,.59,color,1,cv.LINE_AA)
  proc.stdin.write(frame.tobytes())
 proc.stdin.close();assert proc.wait()==0
assert cv.VideoCapture('near9.mp4').get(7)==308
