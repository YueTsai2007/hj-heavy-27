from v8 import *
def point(x):return tuple(np.rint(x).astype(int))
def draw(frame,row,mode):
    p=np.array(row['pts'])
    origin=np.rint(p[6]).astype(int)
    tile=cv.getRectSubPix(frame,(340,340),tuple(origin.astype(float)))
    tile=cv.resize(tile,(440,440),interpolation=cv.INTER_CUBIC)
    def xy(q):return (np.array(q)-origin)*440/340+219.5
    if mode==0:return tile
    if mode==1:
        cv.polylines(tile,[np.int32(np.rint(xy(row['seed'][:6])))],True,(0,210,255),1,16)
        return tile
    if mode==2:
        tile=cv.cvtColor(cv.LUT(cv.cvtColor(tile,6),np.uint8(255*np.log1p(np.arange(256)/3)/np.log1p(255/3))),8)
    for i,e in enumerate(row['sides']):
        a,b=xy(p[[i,(i+1)%6]])
        if e and mode==2:
            n=np.array(e['line'][:2])
            ends=p[[i,(i+1)%6]]
            line=xy(ends-(ends@n+e['line'][2])[:,None]*n)
            cv.line(tile,point(line[0]),point(line[1]),(255,94,22),2,16)
            for pt in xy(e['points']):cv.circle(tile,point(pt),1,(255,255,0),-1,16)
        elif not e:
            for t in np.arange(0,1,.14):cv.line(tile,point(a+t*(b-a)),point(a+(t+.07)*(b-a)),(0,204,255),2,16)
        else:cv.line(tile,point(a),point(b),(250,250,250),1,16)
    if mode==2:
        for pt in row['intersections']:
            if pt is not None:cv.circle(tile,point(xy(pt)),3,(30,30,255),-1,16)
    else:
        for tip in xy(row['tips']):cv.line(tile,point(xy(p[6])),point(tip),(30,255,80),1,16)
    return tile
cap=cv.VideoCapture('test.mp4')
out=cv.VideoWriter('display8.mp4',cv.VideoWriter_fourcc(*'mp4v'),30,(1760,490))
shots=[]
for i,row in enumerate(json.load(open('res8.json'))):
    f=cap.read()[1]
    if 'pts' not in row:
        out.write(cv.resize(f,(1760,490)))
        continue
    n=sum(bool(e) for e in row['sides'])
    tiles=[]
    for j,title in enumerate([f'Original    #{i:03d}','V7   outer estimate',f'V8   measured   {n}/6','V8   dark panel']):
        t=cv.copyMakeBorder(draw(f,row,j),50,0,0,0,cv.BORDER_CONSTANT,value=(28,23,21))
        cv.putText(t,title,(16,34),0,.8,(245,245,245),1,16)
        tiles.append(t)
    view=np.hstack(tiles)
    out.write(view)
    if i in [0,48,96,107]:shots.append(view)
out.release()
cv.imwrite('frames8.png',np.vstack(shots))
