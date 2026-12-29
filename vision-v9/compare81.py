from engine8 import *
def data(k):
 old=read(k,'8stress.csv.gz')
 new=read(k,'81.csv.gz')
 assert np.array_equal(old[:,0],new[:,0])
 return old[:,1],old[:,2:].astype(bool),new[:,1:]
tags,_,margins=data('f9e')
cut=np.quantile(margins[tags==0,0],.05,method='lower')
print('threshold',cut)
for k in ['f9e','09d']:
 group,old,margin=data(k)
 for j in [0,1]:
  base=old[group==j];combo=base&(margin[group==j]>=cut)
  for name,x in [('V8',base),('V81',combo)]:
   print(k,j,name,x.sum(0),x[:,1:].sum())
