from base import *
import csv,hashlib
assert hashlib.sha256((D/'labels.json').read_bytes()).hexdigest()==(D/'LOCK').read_text().split()[0]
rows=json.loads((D/'labels.json').read_text())
gt=np.array([r['points'] for r in rows])
good=np.array([r['primary'] for r in rows])
cadcenter=np.array([c.perspectiveTransform(np.zeros((1,1,2)),c.findHomography(hexagon,p[:6])[0])[0,0] for p in gt])
old=json.load(open('vision/A11/manual.json'))
for k,val in old.items():
 p=np.float64(val['manual_pixels'][:6]);center=c.perspectiveTransform(np.zeros((1,1,2)),c.findHomography(hexagon,p)[0])[0,0]
 print(k,good[int(k)],np.round(gt[int(k),6]-center,1))
def preds(name):
 files=[D/f'v3-{name}.jsonl']+[D/model/f'{name}-hybrid-1.jsonl' for model in ['v4-real','v4-fixed']]
 return [[json.loads(l) for l in f.read_text().splitlines()] for f in files]
s=c.VideoCapture('vision/fusion/sample.mp4')
for i in range(20):
 im=s.read()[1];dist=[c.norm(im,b,c.NORM_L1)/im.size for b in ims];assert np.argmin(dist)==36+i and min(dist)<3
with open(D/'scores.csv','w') as out,open(D/'frames.csv','w') as detail:
 w=csv.writer(out);w.writerow('video split model N valid observed confirmed center_med center_p95 outer_med outer_p95 dx dy cad_center_med'.split())
 z=csv.writer(detail);z.writerow('video frame model primary observed confirmed center outer dx dy'.split())
 for name in ['benchmark','sample','empty']:
  runs=preds(name);count={'benchmark':108,'sample':20,'empty':92}[name]
  for model,run in zip(['V3-RT','V4','V4-fixed'],runs):
   assert len(run)==count
   obs=np.array([r['observed'] for r in run]);conf=np.array([r['confirmed'] for r in run])
   if name=='empty':
    w.writerow([name,'negative',model,count,'',obs.sum(),conf.sum()]);print(name,model,obs.sum(),conf.sum());continue
   idx=np.arange(count)+(36 if name=='sample' else 0)
   p=np.array([r['points'] if r['points'] is not None else np.full((7,2),np.nan) for r in run])
   d=p-gt[idx];err=np.linalg.norm(d,axis=2);outer=np.median(err[:,:6],1)
   dc=np.linalg.norm(p[:,6]-cadcenter[idx],axis=1)
   for i,j in enumerate(idx):z.writerow([name,i,model,good[j],obs[i],conf[i],err[i,6],outer[i],*d[i,6]])
   for split,mask in [('all',idx>=0),('A',good[idx]),('B',~good[idx]),('held7',np.isin(idx,range(12,85,12))),('late',idx>=60)]:
    if not mask.any():continue
    m=mask&np.isfinite(err[:,6])
    stats=np.round([*np.percentile(err[m,6],[50,95]),*np.percentile(outer[m],[50,95]),*np.median(d[m,6],0),np.median(dc[m])],3)
    w.writerow([name,split,model,mask.sum(),m.sum(),obs[mask].sum(),conf[mask].sum(),*stats])
    if split in ['A','all','late']:print(name,split,model,m.sum(),stats)
print('A in last 48',good[60:].sum())
