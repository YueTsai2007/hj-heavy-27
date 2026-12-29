"""Causal recovery using measured support and previous accepted frames only."""
from flow67 import *
def pose_gate(last,z):
 rot=cv.Rodrigues(z[:3])[0]@cv.Rodrigues(last[:3])[0].T
 return norm(cv.Rodrigues(rot)[0])<np.deg2rad(5) and abs(z[5]/last[5]-1)<.03
def read(k,s):return np.genfromtxt(k+s,delimiter=',',skip_header=1)
def test(k):
 camera(k);install(extent())
 old={int(r[0]):r[1:] for r in read(k,'66-soft.csv.gz')}
 retry={int(r[0]):r[3:] for r in read(k,'66-retry.csv')}
 flow={int(r[0]):r for r in read(k,'67-demand.csv.gz')}
 _,obs=load(k);a=read(k,'G.csv')
 accepted=old.copy();reason={};out=[];stats=[]
 for i,z in retry.items():
  p=a[i,3:].reshape(37,3);uv=m.project(z);span=norm(uv[30]-uv[33])
  errors=[]
  for j,v in obs[i].items():
   fit=m.solve(p,obs[i],j)
   errors.append(norm(m.project(fit[0])[slots[j]]-v,axis=1).mean() if fit else np.inf)
  reason[i]='geometry'
  if max(errors)>max(3.,.06*span) or len(errors)<4:continue
  reason[i]='unlinked'
  if i-1 not in accepted or i not in flow:continue
  M=flow[i][5:].reshape(2,3)
  projected=m.project(accepted[i-1])@M[:,:2].T+M[:,2]
  def passes(q):
   err=norm(q-projected,axis=1)
   return err[36]<max(1.5,.015*span) and np.median(err[slots])<max(1.6,.02*span)
  reason[i]='motion'
  if not passes(uv):continue
  if not pose_gate(accepted[i-1],z):reason[i]='pose_jump';continue
  if np.median([norm(uv[slots[j]]-q,axis=1).mean() for j,q in obs[i].items()])>=max(2.,.025*span):reason[i]='residual';continue
  accepted[i]=z;reason[i]='retry'
  for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]:
   stats.append(passes(uv+max(4,.06*span)*np.array([dx,dy])))
 for i in range(len(a)):
  out.append([i,'base' if i in old else reason.get(i,'lost'),*accepted.get(i,['']*6)])
 with gzip.open(k+'67-strict.csv.gz','wt') as f:
  w=csv.writer(f);w.writerow('frame,status,rx,ry,rz,tx,ty,tz'.split(','));w.writerows(out)
 print(k,len(old),len(accepted),'injected shifts accepted',sum(stats),'of',len(stats))
 print(reason)
if __name__=='__main__':
 for k in ['f9e','09d']:test(k)
