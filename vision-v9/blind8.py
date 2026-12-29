from detect8 import *
for k,ids in [('f9e',list(range(260,510,5))+list(range(518,558))),('09d',list(range(380,1820,16)))]:
 v=cv.VideoCapture(source(k));g=read(k,'G.csv');tiles=[];rows=[]
 rng=np.random.default_rng(86)
 for i in range(ids[-1]+1):
  assert v.grab()
  if i not in ids:continue
  p=g[i,3:].reshape(37,3)
  if not np.isfinite(p).all():p=g[i-1,3:].reshape(37,3)
  s=max(35,round(norm(p[30,:2]-p[33,:2])*2))
  x,y=np.round(p[36,:2]+s*rng.uniform(-.065,.065,2)).astype(int)
  im=cv.getRectSubPix(v.retrieve()[1],(s,s),(int(x),int(y)))
  tile=cv.resize(im,(100,100));tile[:,0]=80;tile[0]=80
  tiles.append(tile);rows.append([i,x,y,s])
 cv.imwrite(k+'blind.jpg',np.vstack([np.hstack(tiles[j:j+10]) for j in range(0,90,10)]),[1,96])
 np.savetxt(k+'8map.csv',rows,fmt='%d',delimiter=',')
