from engine8 import *
for k in ['f9e','09d']:
 camera(k);install(extent())
 a=read(k,'68-final.csv.gz');b=read(k,'8final.csv.gz');c=read(k,'8contours.csv.gz')
 obs={(int(t[0]),int(t[1])):t[3:].reshape(4,2) for t in c}
 print(k,'pose',np.isfinite(a[:,2]).sum(),np.isfinite(b[:,4]).sum(),'ms',np.percentile(b[np.isfinite(b[:,4]),11],[50,95]),'observed contours',len(obs))
 old=list(csv.DictReader(gzip.open(k+'69.csv.gz','rt')))
 new=list(csv.DictReader(gzip.open(k+'8final.csv.gz','rt')))
 flags=np.array([r['evidence']=='corroborated' for r in old])
 print('confirmed V69, V69(two), V8',sum(flags),sum(flags[1:]&flags[:-1]),sum(r['state']=='TRACK' for r in new))
 for split in ['dev','val','test']:
  results=[];recovered=[]
  for r in csv.DictReader(open(k+'8labels.csv')):
   if r['split']!=split or int(r['masks'])<2:continue
   i=int(r['frame']);j=int(r['slot']);y=np.array([r['x'],r['y']],float)
   if not np.isfinite(b[i,4]):continue
   q=m.project(b[i,4:10]);fit=norm(q[slots[j]].mean(0)-y)
   if not np.isfinite(a[i,2]):recovered.append(fit);continue
   results.append([norm(m.project(a[i,2:8])[slots[j]].mean(0)-y),fit,norm(obs.get((i,j),q[slots[j]]).mean(0)-y),float(r['uncertainty']),(i,j) in obs])
  x=np.array(results)
  print(split,len(x),'local',int(x[:,4].sum()),'baseline,ekf,measured_or_ekf,uncertainty',np.percentile(x[:,:4],[50,95],axis=0).round(3).tolist(),'recovered',len(recovered),np.round(recovered,2))
