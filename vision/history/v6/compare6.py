from fusion import *
from station_precision import POINTS
cap=cv.VideoCapture('test.mp4')
out=cv.VideoWriter('side6.mp4',cv.VideoWriter_fourcc(*'mp4v'),30,(1320,486))
shots=[]
for i,(a,b) in enumerate(zip(json.load(open('v5.json')),json.load(open('res6.json')))):
    f=cap.read()[1]
    x,y=np.rint(a['pts'][6]).astype(int)
    d=165
    img=cv.getRectSubPix(f,(330,330),(int(x),int(y)))
    tiles=[]
    for row,title in [(None,'Original'),(a,'V5'),(b,'V6   Rib registration')]:
        tile=cv.resize(img,(440,440),interpolation=cv.INTER_CUBIC)
        if row:
            p=np.array(row['pts'])
            H=cv.findHomography(POINTS[:6],p[:6])[0]
            tips=np.array(row['tips']) if 'tips' in row else cv.perspectiveTransform(POINTS[None,7:],H)[0]
            q=np.int32(np.rint((np.vstack([p,tips])-[x,y]+165)*4/3))
            cv.polylines(tile,[q[:6]],True,(0,220,250),1,cv.LINE_AA)
            for j in q[7:]:cv.line(tile,q[6],j,(40,245,70),1,cv.LINE_AA)
            cv.circle(tile,q[6],2,(60,255,110),-1,16)
        tile=cv.copyMakeBorder(tile,46,0,0,0,cv.BORDER_CONSTANT,value=(25,21,19))
        cv.putText(tile,title+(f'    #{i:03d}' if not row else ''),(16,31),0,.75,(240,245,245),2,16)
        tiles.append(tile)
    view=np.hstack(tiles)
    out.write(view)
    if i in [0,60,96]:shots.append(view)
cv.imwrite('frames6.jpg',np.vstack(shots))
out.release()
