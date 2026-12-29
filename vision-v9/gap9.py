from apply81 import *
import os
variant=os.environ.get("M3T_VARIANT","9")
if variant not in ("9","91"):raise ValueError(variant)
for k in ['f9e','09d']:
 camera(k);install(extent());v=cv.VideoCapture(source(k))
 base=read(k,'8final.csv.gz');pred={int(r[0]):r for r in read(k,variant+'prior.csv.gz') if not np.isfinite(base[int(r[0]),4])}
 for i in range(len(base)):
  assert v.grab()
  if i not in pred:continue
  im=v.retrieve()[1];g=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
  z=pred[i][4:];c,d,h,n,_=audit(g,z)
  print(k,i,round(c,2),round(d,2),round(h,2),n,check(g,m.project(z)),bool(c>=2 and d>=-.13 and h>=.055 and n>=2 and check(g,m.project(z))))
