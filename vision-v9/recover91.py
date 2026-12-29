"""Review gap-only proposals. Preserve main estimates and never grant confirmation."""
from apply81 import *
from mesh91 import extract
from collections import Counter
def boundaries(path):
 polys=[]
 for v,f in extract(path):
  edges=[(a,b) for tri in f[:16] for a,b in zip(tri,np.roll(tri,-1))]
  out={a:b for a,b in edges if (b,a) not in edges}
  ids=[0]
  while len(ids)<len(out):ids.append(out[ids[-1]])
  assert len(set(ids))==18 and out[ids[-1]]==ids[0]
  polys.append(v[ids]*1000)
 return np.array(polys)
def run(k,mesh):
 camera(k);install(extent());v=cv.VideoCapture(source(k))
 base=read(k,'9lock.csv.gz');g=read(k,'G.csv')
 cand={int(r[0]):r for r in read(k,'91prior.csv.gz') if not np.isfinite(base[int(r[0]),4])}
 labels={int(r['frame']):r for r in csv.DictReader(open(k+'8review.csv'))}
 rows=[];tiles=[];last=-10
 for i in range(len(base)):
  assert v.grab()
  if i not in cand:continue
  im=v.retrieve()[1];gray=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
  r=cand[i];z=r[4:];q=m.project(z);span=norm(q[30]-q[33])
  c,d,h,n,_=audit(gray,z)
  photo=c>=2 and d>=-.13 and h>=.055 and n>=2 and check(gray,q)
  p=g[i,3:].reshape(37,3)[30:]
  e=norm(p[:,:2]-q[30:],axis=1)
  delta=np.median(e)/span
  ok=photo and g[i,2]>=.35 and (p[:,2]>.5).sum()>=5 and delta<.065 and (np.isfinite(base[i-1,4]) or last==i-1)
  if ok:last=i
  err=np.nan
  if i in labels:
   l=labels[i]
   if int(l['masks'])>=2:
    err=norm(q[slots[int(l['slot'])]].mean(0)-np.array([l['x'],l['y']],float))
  rows.append([i,int(photo),int(ok),g[i,2],delta,err,*z])
  if photo:
   print(k,i,'median delta',round(delta,3),'review',round(err,2),'proposed',bool(ok))
   center=tuple(q[36]);size=round(span*2.25)
   pic=cv.resize(cv.getRectSubPix(im,(size,size),center),(236,236))
   overlay=pic.copy()
   proj=cv.projectPoints(mesh.reshape(-1,3),z[:3],z[3:],m.K,m.D)[0].reshape(6,18,2)
   for edge in [*proj,q[30:36]]:
    pts=np.rint((edge-center)*236/size+117.5).astype('i')
    cv.polylines(overlay,[pts],True,(20,201,255),1,cv.LINE_AA)
   tile=np.hstack([pic,overlay]);tile[:22]=19
   cv.putText(tile,f'{k} #{i}   '+('prediction' if ok else 'rejected'),(8,16),0,.52,(40,207,255),1,cv.LINE_AA)
   tiles.append(tile)
 with open(k+'91review.csv','w') as f:
  w=csv.writer(f);w.writerow('frame,image_gate,proposal,score,median_ratio,patch_error,rx,ry,rz,tx,ty,tz'.split(','));w.writerows(rows)
 return tiles
if __name__=='__main__':
 mesh=boundaries(sys.argv[2])
 a=run('f9e',mesh);b=run('09d',mesh)
 assert cv.imwrite('review91.jpg',np.hstack([np.vstack(a),np.vstack(b+[np.zeros_like(a[0])]*(len(a)-len(b)))]),[1,86])
