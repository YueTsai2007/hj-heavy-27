from grade69 import *
def contrast(im,q):
    p=q[:,slots];v=np.roll(p,-1,axis=2)-p
    c=p.mean(axis=2,keepdims=True)
    n=v[:,:,:,[1,0]]*[1,-1]/np.maximum(norm(v,axis=3)[:,:,:,None],1)
    n*=np.sign(((p-c)*n).sum(3,keepdims=True))
    scale=np.clip(norm(q[:,30]-q[:,33],axis=1)*.018,1.1,4)
    m=p[:,:,:,None,:]+np.linspace(.2,.8,7)[None,None,None,:,None]*v[:,:,:,None,:]
    pts=m[:,:,:,:,None,:]+n[:,:,:,None,None,:]*scale[:,None,None,None,None,None]*np.array([-1.,1.])[None,None,None,None,:,None]
    z=cv.remap(im,pts.astype('f').reshape(-1,2,2),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE).astype(float).reshape(len(q),6,4,7,2)
    diff=(z[...,0]-z[...,1])/np.sqrt(15+z.mean(-1))
    s=np.median(np.clip(diff,-1,4),axis=-1)
    return np.sort(s.mean(2),axis=1)[:,2:].mean(1)
def run(src,k):
 camera(k);install(extent());cap=cv.VideoCapture(src)
 a=read(k,'68-final.csv.gz');rows=[]
 for i,r in enumerate(a):
  assert cap.grab()
  if not np.isfinite(r[2]):continue
  im=cap.retrieve()[1];g=cv.max(im[:,:,1],cv.cvtColor(im,cv.COLOR_BGR2GRAY))
  q=m.project(r[2:8]);ctr=q[36];offset=.025*norm(q[30]-q[33])
  mat=cv.getRotationMatrix2D(tuple(ctr),4,1)
  cand=[q,q+[offset,0],q+[0,offset],ctr+(q-ctr)*1.04,q@mat[:,:2].T+mat[:,2]]
  rows.append([i,*contrast(g,np.array(cand))])
 assert cap.get(7)==len(a)
 np.savetxt(k+'69-contrast.csv.gz',rows,delimiter=',',fmt='%.5f',header='frame,clean,dx,dy,scale,roll',comments='')
 x=np.array(rows);print(k,np.percentile(x[:,1:],[25,50,75],axis=0).round(2))
if __name__=='__main__':run(*sys.argv[1:])
