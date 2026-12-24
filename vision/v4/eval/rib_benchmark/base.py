import cv2 as c,numpy as np,json,pathlib
D=pathlib.Path(__file__).parent
v=c.VideoCapture('vision/fusion/benchmark.mp4')
ims=[v.read()[1] for i in range(108)]
cad=json.load(open('vision/fusion/visual_landmarks.json'))
hexagon=np.array(json.load(open('vision/v4/station_geometry.json'))['front_hex_corners_mm'])[:,:2].copy()
tips=np.array(cad['rib_display_tips'])[:,:2]
anchors={0:(803,173,105),9:(752,162,105),18:(723,192,107),27:(708,217,109),36:(708,240,114),45:(738,268,126),54:(745,285,137),63:(730,304,156),72:(730,310,177),81:(733,321,196),90:(754,357,212),99:(770,385,226),107:(772,395,232)}
if __name__=='__main__':
 tiles=[]
 for i,(x,y,w) in anchors.items():
  s=200/w;M=np.array([[s,0,150-s*x],[0,s,150-s*y]])
  a=c.warpAffine(ims[i],M,(300,300))
  a=np.uint8(np.clip((c.cvtColor(a,c.COLOR_BGR2GRAY)/65)**.67*215,0,255))
  a=c.cvtColor(a,c.COLOR_GRAY2BGR)
  for j in range(0,300,25):
   for k in range(0,300,25):c.circle(a,(j,k),1,(50,160,255),-1)
  c.putText(a,str(i),(8,24),0,.65,(0,255,255),2);tiles.append(a)
 c.imwrite('/tmp/tiles.png',np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,12,4)]));c.imwrite('/tmp/last.png',tiles[-1])
c.setNumThreads(1)
def matrices():
 gray=[c.cvtColor(im,c.COLOR_BGR2GRAY) for im in ims];A={}
 for i,(x,y,w) in anchors.items():
  A[i]=np.array([[w/200,0,x-.75*w],[0,w/200,y-.75*w],[0,0,1.]])
 def follow(start,end):
  d=1 if end>start else -1
  T=A[start].copy()
  for i in range(start,end,d):
   mask=np.zeros_like(gray[i]);x,y=np.int32((T@[150,150,1])[:2]);c.circle(mask,(x,y),int(T[0,0]*138),255,-1)
   p=c.goodFeaturesToTrack(gray[i],160,.002,4,mask=mask)
   q,s,_=c.calcOpticalFlowPyrLK(gray[i],gray[i+d],p,None)
   m,_=c.estimateAffinePartial2D(p[s[:,0]>0],q[s[:,0]>0],ransacReprojThreshold=2.)
   T=np.vstack([m,[0,0,1]])@T
   yield T
 for i,j in zip(anchors,list(anchors)[1:]):
  f=list(follow(i,j));b=list(follow(j,i))
  for k in range(i+1,j):A[k]=((j-k)*f[k-i-1]+(k-i)*b[j-k-1])/(j-i)
 return A
