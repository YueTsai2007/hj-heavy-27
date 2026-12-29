"""Refine manually selected visible patches, independent of pose fitting."""
from detect8 import *
marks=np.loadtxt('marks8.txt',dtype=str).ravel()
for n,k in enumerate(['f9e','09d']):
 grid=cv.imread(k+'blind.jpg')
 rows=[];thumb=[]
 for j,(i,x,y,s) in enumerate(np.loadtxt(k+'8map.csv',delimiter=',')):
  tile=grid[j//10*100:j//10*100+100,j%10*100:j%10*100+100].copy()
  key=marks[j+n*90];u,v=int(key[:2]),int(key[2:])
  slot=5 if n==0 and j>=50 else 0
  gray=cv.cvtColor(tile,cv.COLOR_BGR2GRAY)
  pts=[]
  for t in [.52,.64,.76]:
   level=np.percentile(gray[max(0,v-3):v+4,max(0,u-3):u+4],85)*t
   _,cc,stats,ct=cv.connectedComponentsWithStats((gray>=max(44,level)).astype('uint8'))
   a=cc[v,u]
   if a and 40<stats[a,4]<470 and norm(ct[a]-[u,v])<6 and min(stats[a,:2])>0:pts.append(ct[a])
  pt=np.median(pts,0) if len(pts)>1 else np.array([u,v])
  unc=max(1.5,norm(pt-[u,v]),np.ptp(pts,0).max() if pts else 4)
  if len(pts)<2:unc=max(unc,4)
  split='test' if (n==0 and 30<=j<50 or n==1 and j>=65) else 'val' if (n==0 and j>=70 or n==1 and 40<=j<65) else 'dev'
  rows.append([int(i),split,slot,*([x,y]+(pt-49.5)*s/100),unc*s/100,len(pts)])
  cv.circle(tile,tuple(np.rint(pt).astype(int)),3,(0,255,0) if len(pts)>1 else (0,0,255),1)
  thumb.append(cv.resize(tile,(62,62)))
 with open(k+'8labels.csv','w') as f:
  w=csv.writer(f);w.writerow(['frame','split','slot','x','y','uncertainty','masks']);w.writerows(rows)
 cv.imwrite(k+'review.jpg',np.vstack([np.hstack(thumb[i:i+10]) for i in range(0,90,10)]))
