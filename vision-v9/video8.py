from engine8 import *
import subprocess
def overlay(im,z,label):
 out=im.copy()
 if np.isfinite(z).all():
  q=m.project(z);pts=np.rint(q).astype('i')
  color=(92,240,105) if label=='TRACK' else (30,208,254)
  for idx in slots:cv.polylines(out,[pts[idx]],True,color,2,cv.LINE_AA)
  cv.polylines(out,[pts[30:36]],True,color,2,cv.LINE_AA)
  for j in [1,3,5]:cv.line(out,pts[36],tuple(np.rint(.4*q[36]+.6*q[30+j]).astype(int)),color,2,cv.LINE_AA)
 return out
def run(k):
 camera(k);install(extent());a=read(k,'68-final.csv.gz');b=read(k,'8final.csv.gz')
 v=cv.VideoCapture(source(k))
 old=list(csv.DictReader(gzip.open(k+'69.csv.gz','rt')))
 new=list(csv.DictReader(gzip.open(k+'8final.csv.gz','rt')))
 with subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-s','1024x272','-pix_fmt','bgr24','-framerate',str(v.get(5)),'-i','-','-an','-c:v','libx264','-threads','2','-preset','veryfast','-pix_fmt','yuv420p','-b:v','350k','-movflags','+faststart',k+'8.mp4'],stdin=subprocess.PIPE) as proc:
  for i,row in enumerate(new):
   ok,im=v.read();assert ok
   state=row['state']
   canv=np.zeros((272,1024,3),np.uint8)
   coords=[(a[i,2:8],'TRACK' if old[i]['evidence']=='corroborated' else 'OTHER','V6.9   '+old[i]['evidence']),(b[i,4:10],state,'V8   '+state+'   '+row['source'])]
   for j,(z,s,title) in enumerate(coords):
    pic=overlay(im,z,s)
    canv[28:268,j*512:(j+1)*512]=cv.resize(pic,(512,240))
    cv.putText(canv,title+'   #'+str(i),(j*512+12,20),0,.55,(245,245,245),1,cv.LINE_AA)
   proc.stdin.write(canv.tobytes())
  proc.stdin.close()
  assert proc.wait()==0
 out=cv.VideoCapture(k+'8.mp4');assert out.get(7)==len(new);print(k,len(new))
if __name__=='__main__':
 for k in ['f9e','09d']:run(k)
