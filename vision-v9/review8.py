from engine8 import *
for k in ['f9e','09d']:
 rows=list(csv.DictReader(open(k+'8labels.csv')))
 v=cv.VideoCapture(source(k));index={int(r['frame']):r for r in rows};tiles=[]
 for i in range(max(index)+1):
  assert v.grab()
  if i not in index:continue
  r=index[i];im=v.retrieve()[1];idx=len(tiles)
  _,x,y,s=np.loadtxt(k+'8map.csv',delimiter=',')[idx]
  u,w=map(float,(r['x'],r['y']))
  side=int(s*.6);patch=cv.getRectSubPix(im,(side,side),(u,w))
  gray=cv.cvtColor(patch,cv.COLOR_BGR2GRAY)
  peak=np.percentile(gray,98.5);pts=[]
  for level in [.88,.92,.95]:
   _,cc,stats,ct=cv.connectedComponentsWithStats((gray>=peak*level).astype('uint8'))
   candidates=[]
   for bb,center in zip(stats[1:],ct[1:]):
    if min(bb[:2])<1 or max(bb[:2]+bb[2:4])>=side:continue
    if not .003*s*s<bb[-1]<.038*s*s:continue
    distance=norm(center-(side-1)/2)
    if distance<.09*s:candidates.append((distance,center))
   if candidates:pts.append(min(candidates,key=lambda z:z[0])[1])
  pt=np.median(pts,axis=0) if pts else np.full(2,(side-1)/2)
  r['review_x'],r['review_y']=pt-(side-1)/2+[u,w]
  r['valid']=int(len(pts)==3 and np.ptp(pts,0).max()<.02*s)
  cv.circle(patch,tuple(np.rint(pt).astype(int)),max(2,side//30),(0,245,0) if r['valid'] else (0,0,255),1)
  tiles.append(cv.resize(patch,(76,76)))
 with open(k+'8review.csv','w') as f:
  out=csv.DictWriter(f,fieldnames=rows[0].keys());out.writeheader();out.writerows(rows)
 cv.imwrite(k+'8review.jpg',np.vstack([np.hstack(tiles[i:i+10]) for i in range(0,90,10)]))
