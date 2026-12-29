from engine8 import *
def check(k):
 camera(k);install(extent());_,obs=load(k);g=read(k,'G.csv')
 K=m.K.copy()
 print('model mm',np.round(norm(np.roll(X[30:36],1,axis=0)-X[30:36],axis=1),2))
 for rot in [[0.,0,0],[.2,-.6,.07],[-.45,.36,.1]]:
  z=np.r_[rot,40.,-45.,550.]
  uv=m.project(z);p=np.c_[uv,np.ones(37)]
  trials=candidates(p,{j:uv[idx] for j,idx in enumerate(slots)})
  assert trials and norm(trials[0][1]-z)<1e-5
 labels=list(csv.DictReader(open(k+'8labels.csv')))
 for factor,dist in [(1,0),(.8,0),(1.2,0),(1,-.1),(1,.1)]:
  m.K=K.copy();m.K[0,0]*=factor;m.K[1,1]*=factor;m.D[0]=dist
  errors=[]
  for row in labels:
   i=int(row['frame']);j=int(row['slot'])
   if row['split']=='test' or j not in obs.get(i,{}) or len(obs[i])<3:continue
   trial=m.solve(g[i,3:].reshape(37,3),obs[i],j)
   if trial:errors.append(norm(m.project(trial[0])[slots[j]]-obs[i][j],axis=1).mean())
  print(k,factor,dist,len(errors),np.round(np.percentile(errors,[50,95]),3))
if __name__=='__main__':
 for k in ['f9e','09d']:check(k)
