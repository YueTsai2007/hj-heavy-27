from arena import *
tiles=[];both=[]
for i in [5,2,8,7,1,4,43,13,31]:
    a,l,p,v=generate(i)
    a=cv2.imdecode(cv2.imencode('.jpg',a,[cv2.IMWRITE_JPEG_QUALITY,83-i%8])[1],1)
    tiles.append(cv2.resize(a,(300,300),interpolation=cv2.INTER_AREA))
    if i in [8,7,1]:
        b=a.copy()
        for path in p:
            pts=np.array(path.split()[1:],float).reshape(-1,2)*448
            cv2.polylines(b,[np.int32(pts)],True,(0,210,255),2,cv2.LINE_AA)
        both.append(np.hstack([a,b]))
cv2.imwrite(str(out/'arena_inlay_preview.jpg'),np.vstack([np.hstack(tiles[i:i+3]) for i in (0,3,6)]))
cv2.imwrite(str(out/'arena_inlay_labels.jpg'),np.vstack(both))
