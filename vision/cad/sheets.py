from track import *
a=json.load(open('live.json'))
cap=cv.VideoCapture('test.mp4')
tiles=[]
for i,d in enumerate(a['frames']):
    f=cap.read()[1];c=np.array(d['points'][6]);s=np.linalg.norm(np.diff(np.array(d['points'])[[0,3]],axis=0))
    im=cv.cvtColor(cv.cvtColor(f,6),cv.COLOR_GRAY2BGR)
    im=np.uint8(np.clip((im.astype(float)-4)*7,0,255))
    f=draw(im,d,np.array(a['K']))
    tile=cv.resize(cv.getRectSubPix(f,(int(s*1.35),)*2,tuple(c)),(132,132))
    cv.putText(tile,str(i),(4,14),0,.43,(20,30,250),1,16)
    tiles.append(tile)
    if len(tiles)==36:
        cv.imwrite(f'review{i//36}.jpg',np.vstack([np.hstack(tiles[j:j+6]) for j in range(0,36,6)]))
        tiles=[]
