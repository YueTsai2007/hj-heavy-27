from vision105 import *
import csv,sys

class Controller:
    """Accept camera observations only. Truth and scoring live in trial()."""
    def __init__(self,target):
        self.target=target
        self.prev=None
        self.hold=0

    def step(self,z):
        prev,hold,target=self.prev,self.hold,self.target
        u=np.zeros(3);state='LOST'
        if z is None:prev=None;hold=0
        else:
            z=z-target+goal
            if prev is None or np.any(abs(z-prev)>[36,22,6*D]):
                state='ACQUIRE';hold=0
            else:
                z=.72*z+.28*prev
                state='APPROACH' if z[0]>585 else 'ALIGN'
                u=command(z,True)
                if np.all(abs(z-goal)<[5,4,1.05*D]):
                    u[:]=0;hold+=1;state='HOLD'
                else:hold=0
                if hold>=4:state='READY'
            prev=move(z,u)
        self.prev,self.hold=prev,hold
        return z,u,state

def trial(r,net,j,limit=55,record=False):
    rng=np.random.default_rng(10500+j)
    mode=j%4; slots=rng.permutation(6)[:[6,4,3,6,2,0,5,1][j%8]]+1
    s=rng.uniform([675,-94,-12*D],[880,94,12*D])
    exposure=[-.7,-1.7,-.5,-1.15][mode]
    power=rng.uniform(.7,1.35,6)
    slip=rng.uniform(.87,1.04,3)
    ref=[]
    for i in range(3):
        im=frame(r,goal,slots,exposure+i*.09,power=power) if j<8 else frame(r,goal,range(1,7),-.7+i*.09)
        z=estimate(refine(im,predict(net,im)))
        if z is not None:ref.append(z)
    rows=[];velocity=np.zeros(3)
    if len(ref)<2:return [],'invalid_ref'
    controller=Controller(np.median(ref,axis=0))
    for i in range(limit):
        focal={10:728,11:672}.get(j,700)
        im=frame(r,s,slots,exposure+.15*np.sin(i*.5),power=power,focal=focal)
        im=effects(im,rng,i,mode)
        start=time.perf_counter()
        p=predict(net,im)
        data=refine(im,p)
        z=estimate(data)
        ms=1000*(time.perf_counter()-start)
        z,u,state=controller.step(z)
        rows.append([j,i,state,*s,*(z if z is not None else [np.nan]*3),*u,ms,len(slots),len(data[0])-7 if data is not None else 0])
        if record:
            cv.imwrite('/dev/shm/scene105/%02d_%03d.jpg'%(j,i),im)
            path=Path('/dev/shm/scene105/%02d_%03d.npy'%(j,i))
            if p is not None:np.save(path,p)
            else:path.unlink(missing_ok=True)
        if state=='READY':break
        velocity=.18*velocity+.82*u*slip
        s=move(s,velocity)
    return rows,('success' if np.all(abs(s-goal)<[15,10,2*D]) else 'false_ready') if state=='READY' else 'timeout'

def run(start,end):
    cv.setNumThreads(1)
    Path('/dev/shm/scene105').mkdir(exist_ok=True)
    r=Renderer(Path('/dev/shm/mesh'));net=model('../best.pt')
    for j in range(start,end):
        rows,status=trial(r,net,j,record=True)
        with open('case%02d_105.csv'%j,'w') as f:
            w=csv.writer(f);w.writerow('seed frame state forward side yaw obs_forward obs_side obs_yaw u_forward u_side u_turn ms units inserts status'.split())
            for row in rows:w.writerow([*row,status])
        print(j,status,len(rows),np.round(rows[-1][3:6],4) if rows else None,flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
