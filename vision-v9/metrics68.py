import numpy as np
for k in ['f9e','09d']:
 a=np.loadtxt(k+'68-panel.csv.gz',delimiter=',')
 q=a[:,3:51].reshape(-1,8,6);v=a[:,51:].reshape(-1,8,6)
 for group,idx in [('existing',a[:,2]==1),('retry',(a[:,2]==0)&(a[:,1]>0)),('rejected',a[:,1]==0)]:
  if not sum(idx):continue
  x=q[idx].mean(2);s=(v[idx]>.45).sum(2)
  print(k,group,len(x),'means',x.mean(0).round(2),'win',np.mean(x[:,:1]>x[:,2:],0).round(3),'3+ sides',np.sum(s>=3,0))
  print('support',np.median(v[idx,0],axis=0).round(2))
