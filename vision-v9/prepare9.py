"""Write M3T input in metres, camera convention x right, y down, z forward."""
from engine8 import *
import pathlib
out=pathlib.Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
install(extent())
with (out/'inlays.obj').open('w') as f:
 for j,ids in enumerate(slots):
  a=m.X[ids].copy()
  n=np.cross(a[1]-a[0],a[2]-a[0]);n/=norm(n)
  if n[2]>0:a=a[::-1];n=-n
  for v in np.vstack([a,a-n*1.0]):print('v',*(v/1000),file=f)
  for face in [[0,1,2,3],[7,6,5,4]]+[[i,i+4,(i+1)%4+4,(i+1)%4] for i in range(4)]:
   for tri in [face[:3],[face[0],*face[2:]]]:print('f',*(np.array(tri)+1+j*8),file=f)
for k in ['f9e','09d']:
 a=read(k,'8final.csv.gz')
 states=list(csv.DictReader(gzip.open(k+'81final.csv.gz','rt')))
 with (out/(k+'.txt')).open('w') as f:
  for i,r in enumerate(a):
   z=r[4:10]
   print(i,int(states[i]['state']=='TRACK'),int(np.isfinite(z).all()),*np.nan_to_num(z),file=f)
