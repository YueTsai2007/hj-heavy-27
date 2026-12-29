from robust69 import *
import glob
def source(k):
 return glob.glob(sys.argv[1]+'/*/'+k+'*.mp4')[0]
def detect(k,net):
 cap=cv.VideoCapture(source(k));a=read(k,'68-final.csv.gz');g=read(k,'G.csv')
 with gzip.open(k+'8roi.csv.gz','wt') as f:
  w=csv.writer(f);w.writerow(['frame','score','ms']+[str(i)+s for i in range(37) for s in 'xyp'])
  last=-100
  for i,r in enumerate(a):
   assert cap.grab()
   if np.isfinite(r[2]):last=i;continue
   if g[i,2]<.05 and i-last>5:continue
   p=g[i if g[i,2]>=.05 else last,3:].reshape(37,3)
   if not np.isfinite(p).all():continue
   im=cap.retrieve()[1];h,b=im.shape[:2]
   size=min(h,max(200,int(2.7*norm(p[30,:2]-p[33,:2]))))
   x,y=np.clip(p[36,:2].astype(int)-size//2,0,[b-size,h-size])
   import time
   t=time.perf_counter()
   res=net.predict(im[y:y+size,x:x+size],imgsz=640,conf=.05,device='cpu',max_det=1,verbose=False)[0]
   ms=1000*(time.perf_counter()-t)
   if len(res.boxes):
    q=res.keypoints.data[0].cpu().numpy().copy();q[:,:2]+=[x,y]
    w.writerow([i,float(res.boxes.conf[0]),ms,*q.flatten()])
   else:w.writerow([i,0,ms,*([np.nan]*111)])
if __name__=='__main__':
 import torch
 from ultralytics import YOLO
 torch.set_num_threads(2);cv.setNumThreads(1)
 net=YOLO(sys.argv[2])
 for k in ['f9e','09d']:detect(k,net)
