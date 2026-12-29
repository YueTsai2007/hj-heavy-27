from extent66 import *
rows=[]
for k,src,ids in [('f9e',sys.argv[1],[264,300,414,524]),('09d',sys.argv[2],[760,1061,1068,1713])]:
 camera(k);cap=cv.VideoCapture(src);poses,obs=load(k)
 old={int(r[0]):r[3:9] for r in np.genfromtxt(k+'65-combined.csv.gz',delimiter=',',skip_header=1)}
 data=list(csv.reader(gzip.open(k+'68-rebuilt.csv.gz','rt')))[1:]
 raw=np.genfromtxt(k+'G.csv',delimiter=',',skip_header=1)
 for i in ids:
  cap.set(1,i);ok,im=cap.read();assert ok
  p=raw[i,3:].reshape(37,3);x,y=np.rint(p[36,:2]).astype(int)
  radius=round(.90*norm(p[30,:2]-p[33,:2]))
  roi=cv.copyMakeBorder(im,radius,radius,radius,radius,0)[y:y+2*radius,x:x+2*radius]
  tile=cv.resize(roi,(270,270));r=data[i];cells=[]
  for index,(label,z,model) in enumerate([(k+' #'+str(i),None,X),('V6.5' if i in old else 'V6.5 | lost',old.get(i),scaled(factor)),('V6.8 | '+r[-1],np.array(r[2:8],float) if r[2] else None,extent())]):
   t=tile.copy()
   if z is not None:
    uv=cv.projectPoints(model,z[:3],z[3:],m.K,m.D)[0][:,0]
    pts=np.rint((uv-[x,y]+radius+.5)*135/radius-.5).astype('i')
    for j in obs[i]:cv.polylines(t,[pts[slots[j]]],True,(0,210,255),1,cv.LINE_AA)
    cv.polylines(t,[pts[30:36]],True,(255,200,50),1,cv.LINE_AA)
   t[:24]=18
   cv.putText(t,label,(7,17),0,.51,(100,230,120) if index==2 and r[-1]=='consistent' else (235,235,235),1,cv.LINE_AA)
   cells.append(t)
  rows.append(np.hstack(cells))
cv.imwrite('audit68.jpg',np.vstack(rows),[1,86])
