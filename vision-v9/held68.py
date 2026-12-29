from rotation66 import *
for k in ['f9e','09d']:
 camera(k);install(extent())
 _,obs=load(k)
 base={}
 for j in range(6):
  for r in np.genfromtxt(k+'66-phase%d.csv.gz'%j,delimiter=',',skip_header=1):base[(int(r[0]),j)]=r[2]
 bank=[Angle('soft') for _ in range(6)]
 status=list(csv.DictReader(gzip.open(k+'68-final.csv.gz','rt')))
 results=[]
 for r in np.genfromtxt(k+'66-trace.csv.gz',delimiter=','):
  i,j=map(int,r[:2])
  if j<0:continue
  z=bank[j].update(i,r[2:])
  if (i,j) not in base:continue
  err=norm(m.project(z)[slots[j]]-obs[i][j],axis=1).mean()
  results.append([i,j,base[i,j],err,int(status[i]['panel']=='consistent')])
 a=np.array(results)
 assert len(a)==len(base)
 print(k,len(a),'p50 p95',np.percentile(a[:,2:4],[50,95],axis=0),'improved',sum(a[:,3]<a[:,2]))
 for val in [0,1]:
  v=a[a[:,4]==val,3];print(val,len(v),np.percentile(v,[50,95]))
 np.savetxt(k+'68-held.csv.gz',a,delimiter=',',fmt='%.5f',header='frame,slot,v65_px,v66soft_px,consistent',comments='')
