from stabilize import *
from collections import Counter
cv.setNumThreads(1)
a=json.load(open('best.json'))
cap=cv.VideoCapture('test.mp4');t=Tracker();raw=[];out=[];states=[]
for row in a:
 p=np.array(row[0]['pts'])[:,:2];raw.append(p);out.append(t.step(cap.read()[1],p));states.append(t.state)
print(Counter(states))
marks=json.load(open('manual.json'))
refs={}
for i,d in marks.items():
 p=np.array(d['manual_pixels'][:6]);H=cv.findHomography(XY[:6],p)[0]
 refs[int(i)]=np.vstack([p,cv.perspectiveTransform(XY[None],H)[0,6]])
for x in [np.array(raw),np.array(out)]:
 d=np.linalg.norm(np.diff(x,2,axis=0),axis=2)
 errors=np.array([np.linalg.norm(x[i]-r,axis=1) for i,r in refs.items()])
 print('center/outer d2 median,p95',np.percentile(d[:,6],[50,95]),np.percentile(d[:,:6],[50,95]),'center/outer err',np.median(errors[:,6]),np.median(errors[:,:6]),'max',errors[:,6].max())
 print('lag sweep',[(k,round(np.mean([np.linalg.norm(x[i+k,6]-r[6]) for i,r in refs.items() if i>0]),2)) for k in range(-2,3)])
# Independent translation estimate from the upper white housing.
cap=cv.VideoCapture('test.mp4')
offset=[];indices=[];prev=cv.cvtColor(cap.read()[1],6)
for j,p in enumerate(raw[:-1]):
 gray=cv.cvtColor(cap.read()[1],6)
 width=np.ptp(p[:,0])
 x,y=np.int32(p[6]-[.35*width,.84*width]);w,h=round(.7*width),round(.37*width)
 if min(x,y)>32 and y+h+32<gray.shape[0]:
  score=cv.matchTemplate(gray[y-32:y+h+32,x-32:x+w+32],prev[y:y+h,x:x+w],cv.TM_CCOEFF_NORMED)
  _,v,_,pt=cv.minMaxLoc(score)
  if v>.82 and max(abs(np.array(pt)-32))<31:
   offset.append(np.array(pt)-32);indices.append(j)
 prev=gray
print('template pairs',len(indices))
for seq in [raw,out]:
 delta=np.diff(np.array(seq)[:,6],axis=0)
 e=np.linalg.norm(delta[indices]-offset,axis=1)
 print('motion residual median p95',np.percentile(e,[50,95]))
 print('velocity correlation at lags -2..2', [round(float(np.corrcoef(np.array(offset)[2:-2].flatten(),delta[np.array(indices[2:-2])+k].flatten())[0,1]),3) for k in range(-2,3)])
