import sys,pathlib,json,cv2 as cv,torch
D=pathlib.Path(__file__).parent
sys.path.insert(0,str(pathlib.Path('vision/fusion').resolve()))
def audit(event,args):
 if event=='open' and str(args[0]).endswith(('354.npz','450.npz')):raise AssertionError('static template')
sys.addaudithook(audit)
import post
post.Precision=lambda fps:None
from run import StationTracker
cv.setNumThreads(1);torch.set_num_threads(4)
for path in ['fusion/benchmark','fusion/sample','cad/empty']:
 cap=cv.VideoCapture('vision/'+path+'.mp4')
 t=StationTracker((int(cap.get(3)),int(cap.get(4))),cap.get(5),mode='realtime')
 with open(D/('v3-'+path.split('/')[1]+'.jsonl'),'w') as out:
  for i in range(int(cap.get(7))):
   ok,im=cap.read();assert ok
   r=t.step(im,i/cap.get(5))
   print(json.dumps({k:r[k] for k in ['points','confirmed','observed']},default=lambda v:v.tolist()),file=out)
