from v7 import *
cap=cv.VideoCapture('test.mp4')
out=cv.VideoWriter('view7.mp4',cv.VideoWriter_fourcc(*'mp4v'),30,(1440,404))
orig,masked,boxes=[json.load(open(n+'.json')) for n in ['full','masked_results','best']]
shots=[]
for i,(a,b,r) in enumerate(zip(orig,masked,boxes)):
    f=cap.read()[1]
    q=np.array(r[0]['pts'])[:,:2]
    x,y=q[6];s=np.linalg.norm(q[3]-q[0])
    hidden=f.copy()
    cv.rectangle(hidden,(int(x-.18*s),int(y-.12*s)),(int(x+.57*s),int(y+.13*s)),(10,10,10),-1)
    tiles=[]
    for j,(source,title,row) in enumerate([(f,'Original  #'+str(i),None),(f,'Shadow enhancement',None),(f,'V7  geometry',a),(hidden,'V7  masked input',b)]):
        tile=cv.getRectSubPix(source,(360,360),tuple(q[6]))
        if j==1:tile=cv.cvtColor(enhance(cv.cvtColor(tile,6)),cv.COLOR_GRAY2BGR)
        if row and 'pts' in row:
            p=np.int32(np.rint(np.array(row['pts']+row['tips'])-q[6]+179.5))
            cv.polylines(tile,[p[:6]],True,(0,208,246),1,16)
            for tip in p[7:]:cv.line(tile,p[6],tip,(60,255,90),1,16)
            cv.circle(tile,p[6],2,(60,255,90),-1,16)
        tile=cv.copyMakeBorder(tile,44,0,0,0,cv.BORDER_CONSTANT,value=(26,22,20))
        cv.putText(tile,title,(16,30),0,.68,(245,245,245),1,16)
        tiles.append(tile)
    frame=np.hstack(tiles)
    out.write(frame)
    if i in [0,60,96]:shots.append(frame)
out.release()
cv.imwrite('frames7.jpg',np.vstack(shots))
