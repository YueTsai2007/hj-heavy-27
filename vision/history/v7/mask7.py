import cv2 as cv,json,numpy as np
from ultralytics import YOLO
import torch
torch.set_num_threads(2)
cv.setNumThreads(1)
model=YOLO('best.pt')
cap=cv.VideoCapture('test.mp4')
out=[]
for row in json.load(open('best.json')):
    f=cap.read()[1]
    p=np.array(row[0]['pts'])[:,:2]
    x,y=p[6]
    s=np.linalg.norm(p[3]-p[0])
    cv.rectangle(f,(int(x-.18*s),int(y-.12*s)),(int(x+.57*s),int(y+.13*s)),(10,10,10),-1)
    r=model.predict(f,imgsz=512,conf=.25,max_det=5,verbose=False)[0]
    out.append([dict(score=float(b[4]),pts=k.tolist()) for b,k in zip(r.boxes.data,r.keypoints.data)])
json.dump(out,open('masked7.json','w'))
print(sum(bool(x) for x in out))
