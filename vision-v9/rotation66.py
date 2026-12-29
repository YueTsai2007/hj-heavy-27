from extent66 import *
from pose66 import Filter
class Angle:
    def __init__(self,mode):
        self.mode=mode;self.t=-2;self.filter=Filter('split')
    def update(self,i,z):
        p=self.filter.update(i,z)[0].copy()
        if self.t+1==i and self.mode!='split':
            old=self.state
            R=cv.Rodrigues(z[:3])[0];B=cv.Rodrigues(old[:3])[0]
            dr=cv.Rodrigues(R@B.T)[0].ravel()
            # Use bearing and scale change as evidence for genuine fast motion.
            rate=norm(z[3:5]/z[5]-old[3:5]/old[5])
            depth=abs(z[5]/old[5]-1)
            gain=min(1.,.23+rate*22+depth*4)
            if self.mode=='soft':gain=max(gain,1-.07/max(.0001,norm(dr)))
            if self.mode=='consensus':
                confirmed=norm(self.previous-z[:3])<norm(dr)*.45
                if confirmed:gain=max(gain,.65)
                gain=max(gain,1-.12/max(.0001,norm(dr)))
            p[:3]=cv.Rodrigues(cv.Rodrigues(dr*gain)[0]@B)[0].ravel()
        self.state=p;self.t=i;self.previous=z[:3].copy()
        return p
def assess(k):
    camera(k);install(extent());poses,obs=load(k)
    traces=np.genfromtxt(k+'66-trace.csv.gz',delimiter=',')
    names=['split','soft','bearing','consensus']
    bank=[[Angle(name) for name in names] for _ in range(7)]
    output=[];checks=[]
    for row in traces:
        i,j=map(int,row[:2]);z=row[2:]
        y=[f.update(i,z) for f in bank[j]]
        if j==-1:output.append([i,*np.ravel(y)])
        elif j in obs[i]:
            checks.append([i,j,*[norm(m.project(t)[slots[j]]-obs[i][j],axis=1).mean() for t in y]])
    errors=np.array(checks)[:,2:]
    print(k,names,len(errors),np.percentile(errors,[50,95,99],axis=0).round(3))
    o=np.array(output);ok=np.diff(o[:,0])==1
    for h,name in enumerate(names):
        z=o[:,1+h*6:7+h*6]
        R=np.array([cv.Rodrigues(p[:3])[0] for p in z])
        step=R[1:]@R[:-1].transpose(0,2,1)
        acc=np.degrees(np.arccos(np.clip((np.sum(step[1:]*step[:-1],axis=(1,2))-1)/2,-1,1)))
        angle=np.degrees(norm(z[:,:3]-o[:,1:4],axis=1))
        print(name,'rot accel',np.percentile(acc[ok[1:]&ok[:-1]],[50,95,99]).round(3),'shift',np.percentile(angle,[95,100]).round(2),'degrade>1',sum(errors[:,h]-errors[:,0]>1))
    np.savetxt(k+'66-rot.csv.gz',o,delimiter=',',fmt='%.6f')
if __name__=='__main__':
    for k in sys.argv[1:]:assess(k)
