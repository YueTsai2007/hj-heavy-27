from region81 import *
def run(k):
 camera(k);install(extent());cap=cv.VideoCapture(source(k));cv.setNumThreads(1)
 a=read(k,'8final.csv.gz');ref=read(k,'8stress.csv.gz')
 ids=set(ref[ref[:,1]==0,0].astype(int))
 rows=[]
 for i,r in enumerate(a):
  assert cap.grab()
  if i not in ids:continue
  im=cap.retrieve()[1];gray=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
  z=r[4:10];q=m.project(z);span=norm(q[30]-q[33])
  angle=(i*2.39996)%(2*np.pi)
  Q=[]
  for dx,dy,dz in [(0,0,0),(.031*np.cos(angle),.031*np.sin(angle),0),(0,0,-.052),(0,0,.052),(.012,-.015,-.019)]:
   trial=z.copy();trial[3:]*=1+dz
   trial[3:5]+=np.array([dx,dy])*trial[5]*span/np.diag(m.K)[:2]
   Q.append(m.project(trial))
  Q=np.stack(Q);trials=np.vstack([offsets(v) for v in Q])
  c=contrast(gray,trials).reshape(len(Q),9)
  h,n=panel(gray,Q)
  old=(c[:,0]>=2)&(c[:,0]-c[:,1:].max(1)>=-.13)&(h>=.055)&(n>=2)
  score=evidence(gray,trials).reshape(len(Q),9)
  new=old&(score[:,0]-score[:,1:].max(1)>=-.01608293)
  rows.append([i,*old,*new])
 x=np.array(rows)
 print(k,len(x),x[:,1:].sum(0))
 np.savetxt(k+'81pose.csv.gz',x,delimiter=',',fmt='%d',comments='',header='frame,base,xy,near,far,mix,checked,checked_xy,checked_near,checked_far,checked_mix')
if __name__=='__main__':
 for k in ['f9e','09d']:run(k)
