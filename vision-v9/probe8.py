from detect8 import *
for k in ['f9e','09d']:
 camera(k);install(extent());_,o=load(k);g=read(k,'G.csv');v=cv.VideoCapture(source(k));a=read(k,'68-final.csv.gz')
 tiles=[]
 for i in ([472,518,521,524,527,531,532,547] if k=='f9e' else [428,430,431,1206]):
  v.set(1,i);im=v.read()[1];p=g[i,3:].reshape(37,3)
  z=m.solve(p,o[i])
  if not z:continue
  q=m.project(z[0]);span=norm(q[30]-q[33]);gray=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
  s=contrast(gray,offsets(q));print(k,i,round(s[0],2),round(s[0]-max(s[1:]),2),round(z[1],2),np.round([norm(q[slots[j]]-o[i][j],axis=1).mean() for j in o[i]],1))
  im=cv.resize(cv.getRectSubPix(im,(int(2*span),)*2,tuple(q[36])),(270,270))
  pts=np.rint((q-q[36])*135/span+135).astype('i')
  for ids in [*slots,np.arange(30,36)]:cv.polylines(im,[pts[ids]],True,(50,225,247),1,cv.LINE_AA)
  tiles.append(im)
 cv.imwrite(k+'probe.jpg',np.hstack(tiles))
