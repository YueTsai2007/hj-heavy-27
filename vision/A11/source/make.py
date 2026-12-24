import numpy as np,cv2 as cv,json,time
from pathlib import Path
cv.setNumThreads(1)
out=Path('data')
for s in ['train','val','test']:
 for d in ['images','labels']:(out/d/s).mkdir(parents=True,exist_ok=True)
records=[];sigs=np.empty((6000,32),'uint8')
def scene(r,s):
 # Separate source time windows, leaving gaps between splits.
 n=int(r.integers(*{'train':(1965,2410),'val':(2460,2590),'test':(80,271)}[s]))
 b=cv.imread('bg/%d.jpg'%n)
 x=int(r.integers(0,220));y=int(r.integers(0,97))
 w=int(r.integers(600,min(960-x,(448-y)*2.16)))
 b=cv.resize(b[y:y+round(w/2.162),x:x+w],(960,444))
 if r.random()<.4:b=cv.flip(b,1)
 b=cv.convertScaleAbs(b,alpha=r.uniform(.42,1.02))
 return b,n
def ring(im,r,q=None,poly=False):
 rad=int(r.integers(27,58))
 x=int(r.integers(730,885));y=int(r.integers(168,365))
 if q is not None and x-rad<q[:,0].max()+12:
  x=int(r.integers(78,183))
  if x+rad>=q[:,0].min()-10:return
 color=tuple(int(c) for c in r.choice([[66,186,210],[56,155,183],[58,206,219],[113,217,227]]))
 if poly:
  a=np.arange(6)*np.pi/3+r.uniform(-.27,.27)
  cv.polylines(im,[np.int32(np.c_[np.cos(a),np.sin(a)]*rad+[x,y])],True,color,2,16)
 else:cv.circle(im,(x,y),rad,color,int(r.integers(1,3)),16)
 cv.putText(im,'LEG    MODE',(x-46,y-rad-36),0,.4,(178,181,182),1,16)
 cv.putText(im,'DOWN',(x-42,y-rad-13),0,.78,(178,197,76),1,16)
def lines(im,r,q):
 mask=np.zeros((444,960),'uint8')
 if q is None:x,y=r.integers(250,590),r.integers(165,385)
 else:
  width=np.ptp(q[:,0]);x,y=q[6]+[r.uniform(-.56,.27)*width,r.uniform(-.28,.36)*width]
  x,y=int(x),int(y)
 a=int(r.integers(84,208));d=int(r.integers(60,145))
 cv.polylines(mask,[np.int32([[x-a-d,444],[x-a,y],[x,y],[x+d,444]])],False,255,int(r.integers(1,4)),16)
 cv.line(mask,(x-a//2,y+13),(x-a//2-50,444),200,1,16)
 clr=np.array([r.integers(175,231),r.integers(194,250),r.integers(70,150)])
 yy,xx=np.where(mask>0);alpha=mask[yy,xx,None]/280
 im[yy,xx]=im[yy,xx]*(1-alpha)+clr*alpha
 return mask
def save(v,im,r,q,mask):
 i=v['index'];s=v['split'];txt=''
 if q is not None:
  vis=np.full(7,2)
  if mask is not None:
   xy=np.rint(q).astype(int)
   vis[cv.dilate(mask,np.ones((3,3),'uint8'))[xy[:,1],xy[:,0]]>80]=1
  if (vis==1).sum()>2:return False
  p=q/[960,444];a=p.min(0);b=p.max(0)
  z=np.r_[0,(a+b)/2,b-a,np.c_[p,vis].flatten()]
  v['hidden']=np.where(vis==1)[0].tolist()
  txt=' '.join('%.10g'%x for x in z)+'\n'
 jpg=cv.imencode('.jpg',im,[1,int(r.integers(76,95))])[1]
 g=cv.imdecode(jpg,0)
 sig=cv.resize(g,(16,16),interpolation=cv.INTER_AREA)
 sig=np.packbits(sig>np.median(sig))
 n=len(records)
 if n and cv.batchDistance(sig[None],sigs[:n],cv.CV_32S,normType=cv.NORM_HAMMING,K=1)[0][0,0]<10:return False
 sigs[n]=sig
 (out/'images'/s/(str(i)+'.jpg')).write_bytes(jpg)
 (out/'labels'/s/(str(i)+'.txt')).write_text(txt)
 records.append(v)
 return True
def split(j):return ['val','test'][j%2] if j%10<2 else 'train'
def old():
 rows=json.load(open('../arena10/data/audit.json'))
 for v in sorted(rows,key=lambda v:v['split']=='train'):
  if len(records)==3100:break
  i=v['index'];r=np.random.default_rng(117000+i);s=v['split']
  im=cv.imread(f'../arena10/data/images/{s}/{i}.jpg')
  q=np.array([p['pixel'] for p in v['points']])
  v['group']='cad';v['cyan']=bool(r.random()<.24)
  if r.random()<.54:ring(im,r,q)
  mask=lines(im,r,q) if v['cyan'] else None
  save(v,im,r,q,mask)
 print('cad',len(records),flush=True)
def neg():
 for j in range(800):
  i=j+6000;r=np.random.default_rng(7711+i);s=split(j)
  for _ in range(200):
   im,n=scene(r,s)
   if j>=500 or r.random()<.38:ring(im,r,poly=j>=500 and j%3==1)
   if r.random()<.5:lines(im,r,None)
   if save(dict(index=i,split=s,group='empty' if j<500 else 'hard_negative',bg=n),im,r,None,None):break
  else:raise RuntimeError(j)
 print('negative',len(records),flush=True)
def fresh(folder,target):
 j=0
 for k in range(920):
  if j>=target:break
  file=Path(f'{folder}/{k}.json')
  while not file.exists():time.sleep(.5)
  time.sleep(.001)
  v=json.loads(file.read_text());i=v['index'];s=split(j)
  r=np.random.default_rng(61400+i)
  q=np.array([p['pixel'] for p in v['points']])
  im=cv.imread(f'{folder}/{k}.jpg')
  v.update(split=s,group='composite' if folder=='cut' else 'close' if k<810 else 'arena')
  if folder=='cut':
   bg,n=scene(r,s);v['bg']=n
   m=cv.imread(f'cut/{k}.png',0)
   bg=cv.GaussianBlur(bg,(5,5),1.2)
   cv.copyTo(im,m,bg);im=bg
  gamma=r.uniform(1.05,1.39)
  im=cv.LUT(im,np.clip(255*(np.arange(256)/255)**gamma+3,0,255).astype('uint8'))
  im=cv.GaussianBlur(im,(5,5),r.uniform(.58,1.23))
  length=min(int(r.choice([0,0,0,2,4,6,8,12])),2*int(np.ptp(q[:,0])*.027))
  v['blur_px']=length
  if length:
   a=r.uniform(0,np.pi);d=np.rint(length/2*np.array([np.cos(a),np.sin(a)])).astype(int)
   b=np.zeros((length+1,)*2,'f');cv.line(b,length//2-d,length//2+d,1)
   im=cv.filter2D(im,-1,b/b.sum())
  if r.random()<.82:ring(im,r,q)
  v['cyan']=bool(r.random()<.57)
  mask=lines(im,r,q) if v['cyan'] else None
  if save(v,im,r,q,mask):j+=1
  if j%200==0:print(folder,j,flush=True)
 print(folder,j,len(records),flush=True)
old();neg();fresh('raw',900);fresh('cut',5700-len(records))
(out/'audit.json').write_text(json.dumps(records))
(out/'data.yaml').write_text('train: images/train\nval: images/val\ntest: images/test\nnames: [station_front_face]\nkpt_shape: [7, 3]\n')
