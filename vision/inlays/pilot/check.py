from ultralytics import YOLO
import csv,cv2,glob,numpy as np,torch,json,sys
from pathlib import Path
torch.set_num_threads(2)
cv2.setNumThreads(1)
out=Path(__file__).resolve().parent
model=YOLO(out/'inlay_seg.pt')
ds=Path(sys.argv[1]).resolve()
res=model.val(data=str(ds/'data.yaml'),split='test',imgsz=192,device='cpu',batch=8,workers=0,plots=False,project=str(ds/'checks'),name='test')
(out/'test.json').write_text(json.dumps(res.results_dict,indent=2,default=float))
base=Path(sys.argv[2])
grid=[]
for k in ['09d','f9e']:
 rows={int(r['frame']):r for r in csv.DictReader(open(base/'steady'/(k+'.csv'))) if r['stable_x0']}
 cap=cv2.VideoCapture(str(next((base/'attachments').glob('*/'+k+'*.mp4'))))
 images=[]
 for i in range(max(rows)+1):
  if not cap.grab():raise ValueError(i)
  if i not in rows:continue
  r=rows[i]
  _,im=cap.retrieve()
  pts=np.array([[float(r['stable_x'+str(j)]),float(r['stable_y'+str(j)])] for j in range(7)])
  side=round(np.linalg.norm(pts[3]-pts[0])*2.5)
  crop=cv2.getRectSubPix(im,(side,side),tuple(pts[6].astype('float32')))
  images.append(cv2.resize(crop,(256,256)))
 cap.release()
 samples=[]
 with open(out/(k+'_counts.csv'),'w') as f:
  w=csv.writer(f);w.writerow(['frame','count_025','count_050','confidences'])
  for b in range(0,len(images),8):
   for j,p in enumerate(model.predict(images[b:b+8],imgsz=192,conf=.25,verbose=False,device='cpu')):
    n=b+j
    i=list(rows)[n]
    c=p.boxes.conf.tolist()
    w.writerow([i,len(c),sum(x>=.5 for x in c),c])
    if n in np.linspace(0,len(images)-1,5,dtype=int):
     im=images[n].copy()
     if p.masks is not None:
      for a in p.masks.xy:cv2.polylines(im,[a.astype(np.int32)],True,(0,230,255),1,cv2.LINE_AA)
     cv2.putText(im,f'{k} #{i}   n={len(c)}',(5,20),0,.54,(255,255,255),1,cv2.LINE_AA)
     samples.append(im)
 grid.append(np.hstack(samples))
cv2.imwrite(str(out/'real.jpg'),np.vstack(grid))
