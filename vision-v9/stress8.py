from engine8 import *
def test(k):
 camera(k);install(extent());v=cv.VideoCapture(source(k))
 a=read(k,'8final.csv.gz')
 states=list(csv.DictReader(gzip.open(k+'8final.csv.gz','rt')))
 data=[]
 for i,r in enumerate(a):
  assert v.grab()
  if states[i]['state']!='TRACK' and states[i]['source']!='recover':continue
  im=v.retrieve()[1];gray=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
  q=m.project(r[4:10]);Q=offsets(q);span=norm(q[30]-q[33])
  Q=np.concatenate([Q,q[None]+[[[.04*span,.03*span]]],(q[36]+(q-q[36])*1.075)[None]])
  trials=np.vstack([offsets(t) for t in Q])
  c=contrast(gray,trials).reshape(len(Q),9)
  h,n=panel(gray,Q)
  margin=c[:,0]-c[:,1:].max(1)
  data.append([i,int(states[i]['source']=='recover'),*((c[:,0]>=2)&(margin>=-.13)&(h>=.055)&(n>=2)).astype(int)])
 x=np.array(data)
 for group in [0,1]:
  t=x[x[:,1]==group];print(k,group,len(t),t[:,2:].sum(0))
 np.savetxt(k+'8stress.csv.gz',x,delimiter=',',fmt='%d',header='frame,recovered,clean,left,up,smaller,ccw,right,down,larger,cw,diag,zoom',comments='')
if __name__=='__main__':
 for k in ['f9e','09d']:test(k)
