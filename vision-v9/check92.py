from engine8 import *
def check_pair(k):
    camera(k);install(extent())
    base=read(k,'9lock.csv.gz')
    m3t={int(r[0]):r for r in read(k,'91free.csv.gz') if r[2]>0}
    fine=read(k,'92fine.csv.gz');coarse=read(k,'92rim.csv.gz')
    left={int(r[0]):r for r in coarse if not r[2]}
    shared=[];gaps={}
    for r in fine:
        i=int(r[0])
        if r[2]:gaps[i]=r;continue
        assert int(m3t[i][2])==int(r[1])
        if i not in left:continue
        q=m.project(base[i,4:10])
        diff=norm(m.project(m3t[i][4:])[36]-q[36])
        shared.append([diff,left[i][7],r[7],r[9]])
    s=np.array(shared)
    print(k,'paired frames',len(s),'M3T,coarse,fine center P50/P95',np.percentile(s[:,:3],[50,95],axis=0).round(3).tolist(),'over3%',(s[:,:3]>.03*s[:,3:]).sum(0))
    cases=read(k,'91review.csv');ok=[]
    for t in cases:
        i=int(t[0]);r=gaps.get(i)
        if r is not None and t[2] and r[3]>.75 and r[7]<.025*r[9] and r[8]<.03*r[9]:ok.append(i)
    print(k,'independent agreement on V9.1 proposals',ok)
    print('high deviation frames',fine[(fine[:,2]==0)&(fine[:,7]>.03*fine[:,9]),0].astype(int))
for k in ['f9e','09d']:check_pair(k)
