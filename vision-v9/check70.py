from bridge70 import *
for k in ['f9e','09d']:
    camera(k);install(extent())
    a=read(k,'68-final.csv.gz')
    b=read(k,'70-sim.csv.gz')
    v=b[b[:,1]==2]
    eligible=age=0
    for r in a:
        if not np.isfinite(r[2]):age=0
        elif age==0 or age==4:age=1
        else:eligible+=1;age+=1
    passed=[];last=-1
    for r in v:
        if r[2]>1 and last!=r[0]-1:continue
        if r[3]>2 and r[4]>-.10:
            passed.append(r);last=r[0]
    print(k,'eligible',eligible,'predicted',len(passed),'p50/p95',np.percentile(np.array(passed)[:,5:7],[50,95],axis=0).round(3))
    for r in np.atleast_2d(read(k,'70-gap.csv')):
        if not r[4]:continue
        i=int(r[0]);print('prediction',i)
        if i+1<len(a) and np.isfinite(a[i+1,2]):
            print('next frame center displacement px (includes motion)',round(norm(m.project(r[5:])[36]-m.project(a[i+1,2:8])[36]),3))
