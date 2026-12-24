from track import *
cap=cv.VideoCapture('test.mp4')
out=cv.VideoWriter('compare.mp4',cv.VideoWriter_fourcc(*'mp4v'),30,(1260,470))
ref=json.load(open('res8.json'))
a=json.load(open('match.json'))
K=np.array(a['K'])
tiles=[]
for i,row in enumerate(a['frames']):
    f=cap.read()[1]
    old=f.copy()
    p=np.int32(np.rint(ref[i]['pts']))
    cv.polylines(old,[p[:6]],True,(20,210,255),1,16)
    for t in ref[i]['tips']:cv.line(old,p[6],np.int32(t),(30,245,80),1,16)
    center=tuple(map(float,p[6]))
    strip=[]
    for label,frame in [(f'Original   #{i:03}','original'),('V8   inner hexagon','baseline'),('CAD   '+row['state'],'cad')]:
        img=f if frame=='original' else old if frame=='baseline' else draw(f.copy(),row,K)
        b=cv.resize(cv.getRectSubPix(img,(336,336),center),(420,420))
        b=cv.copyMakeBorder(b,50,0,0,0,cv.BORDER_CONSTANT,value=(28,23,21))
        cv.putText(b,label,(15,33),0,.78,(249,249,249),1,16)
        strip.append(b)
    tiles.append(np.hstack(strip))
    out.write(tiles[-1])
out.release()
cv.imwrite('comparison.jpg',np.vstack([tiles[i] for i in [0,60,96]]))
