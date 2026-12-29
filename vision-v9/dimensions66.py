from scale65 import *
from combined65 import factor
def ratios(k):
 camera(k);poses,obs=load(k);out=[]
 for i,z in poses.items():
  uv=m.project(z)
  for j,q in obs[i].items():
   def sides(v):
    a,b,c,d=v
    return [norm(a-b),norm(c-d),norm((a+b-c-d)/2)]
   out.append([j,*np.divide(sides(q),sides(uv[slots[j]]))])
 return np.array(out)
if __name__=='__main__':
 for k in ['f9e','09d']:
  a=ratios(k)
  print(k,np.median(a[:,1:],0))
  print(np.array([np.median(a[a[:,0]==j,1:],0) for j in range(6)]).round(3))
