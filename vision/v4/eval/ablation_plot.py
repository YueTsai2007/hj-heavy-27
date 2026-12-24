"""Signed center drift on the lateral pass, using only the offline CSV."""
import csv
from pathlib import Path
import sys
import cv2 as cv
import numpy as np

out = Path(sys.argv[1])
with (out/'frames.csv').open() as f:
    data = [r for r in csv.DictReader(f) if r['scene']=='crossing']
canvas = np.full((560,1200,3),250,np.uint8)
ink = (62,44,25)


def label(s, x, y, size=.6):
    cv.putText(canvas,s,(x,y),cv.FONT_HERSHEY_DUPLEX,size,ink,1,cv.LINE_AA)


def point(i, dx):
    return round(84 + i*15), round(412 - dx*14)


label('Lateral pass   /   Predicted x minus CAD x (px)', 65, 46, .93)
for dx in range(-5,21,5):
    y = point(0,dx)[1]
    cv.line(canvas,(84,y),(1149,y),(213,210,204) if dx else ink,1,cv.LINE_AA)
    label(str(dx),38,y+6)
for i in range(0,71,10):
    label(str(i),point(i,0)[0]-10,516)
label('Frame at 30 fps',513,547)
for j,(mode,name,color) in enumerate(zip(['base','guard','lk','both','adaptive'],
        ['Baseline','Guard only','LK only','Guard + LK','Adaptive'],
        [(160,75,36),(22,138,205),(49,57,199),(172,79,119),(103,135,0)])):
    xy = [point(int(r['frame']),float(r['dx'])) for r in data if r['mode']==mode]
    assert len(xy)==72
    cv.polylines(canvas,[np.int32(xy)],False,color,3 if j==4 else 2,cv.LINE_AA)
    x = 86 + 216*j
    cv.line(canvas,(x,86),(x+30,86),color,4,cv.LINE_AA)
    label(name,x+42,92)
assert cv.imwrite(str(out/'drift.png'),canvas)
