import cv2 as cv,numpy as np,glob
from pathlib import Path
cv.setNumThreads(1)
cap=cv.VideoCapture(glob.glob('../attachments/*/09d*.mp4')[0]);Path('bg').mkdir(exist_ok=True)
tiles=[]
for i in range(2630):
 if not cap.grab():break
 if not (70<=i<=278 or 1960<=i<2630):continue
 f=cap.retrieve()[1]
 if i%25==0:
  im=cv.resize(f,(180,84));cv.putText(im,str(i),(0,15),0,.43,(0,255,255),1);tiles.append(im)
 cv.imwrite(f'bg/{i}.jpg',f,[1,96])
while len(tiles)%5:tiles.append(tiles[-1])
cv.imwrite('/tmp/bgs.jpg',np.vstack([np.hstack(tiles[k:k+5]) for k in range(0,len(tiles),5)]))
