"""Offline only. A TRACK is a bearing observation, never permission to actuate."""
import numpy as np, cv2 as cv, csv, gzip
from numpy.linalg import norm

def project(d,z):
    return cv.projectPoints(d['X'],z[:3],z[3:],d['K'],None)[0][:,0]

def gates(o):
    span,c,d,h,sides,hm,region,age,score,margin,center,scale,shape=o[:13]
    visual=c>=2 and d>=-.13 and h>=.055 and sides>=2 and region>=-.01608293
    match=age==1 and score>=.72 and margin>=.10 and center<=.015 and scale<=.03 and shape<=.035
    return visual,match

def classify(d,mode='combined'):
    n=len(d['z'])
    out=np.full(n,'LOST',dtype='U12')
    pose=np.zeros(n,bool)
    streak=0
    for i,(o,z) in enumerate(zip(d['obs'],d['z'])):
        if not np.isfinite(z).all() or z[5]<=0:
            streak=0
            if o[7]<=3 and o[8]>=.72 and o[9]>=.10:out[i]='PREDICT'
            continue
        visual,match=gates(o)
        if mode=='legacy':
            out[i]='TRACK' if d['base'][i] else 'DEGRADED'
            continue
        clean=visual and d['reason'][i]!='conflict' and d['count'][i]>=2
        if not clean:
            streak=0;out[i]='DEGRADED';continue
        streak=streak+1 if match or mode=='image' else 1
        out[i]='TRACK' if streak>=2 else 'ACQUIRE'
        if streak>=3 and d['count'][i]>=3 and o[6]>.02 and o[10]<.008:
            old=d['z'][i-1]
            if np.isfinite(old).all():
                r=cv.Rodrigues(z[:3])[0]@cv.Rodrigues(old[:3])[0].T
                pose[i]=norm(cv.Rodrigues(r)[0])<.045 and abs(np.log(z[5]/old[5]))<.025 and d['base'][i]
    return out,pose

def pct(a):
    return np.round(np.percentile(a,[50,95]),3).tolist() if len(a) else []

def check(k,d):
    z=d['z'];valid=np.isfinite(z).all(1)
    assert len(z)=={'f9e':603,'09d':3710}[k]
    print(k,'frames',len(z),'solved',sum(valid),'added ms (active)',pct(d['obs'][valid,-1]))
    ref=[(int(i),norm(project(d,z[int(i)])[d['slots'][int(j)]].mean(0)-[x,y]))
         for i,j,x,y in d['ref'] if valid[int(i)]]
    for mode in ['legacy','image','combined']:
        states,pose=classify(d,mode)
        t=states=='TRACK'
        assert not np.any((pose&~t)|(t&~valid))
        edges=np.flatnonzero(np.diff(np.r_[False,t,False])).reshape(-1,2)
        waits=[]
        for i in ([260,473,524] if k=='f9e' else [429,432]):
            stop=next((j for j in range(i,len(t)) if not valid[j]),len(t))
            js=np.flatnonzero(t[i:stop])
            waits.append(int(js[0]) if len(js) else None)
        err=[e for i,e in ref if t[i]]
        print(mode,'track',sum(t),'pose',sum(pose),'runs',len(edges),'median length',np.median(edges[:,1]-edges[:,0]),'wait',waits,'review n,px',len(err),pct(err),'added/lost',sum(t&~d['base']),sum(~t&d['base']))
    with gzip.open(k+'93state.csv.gz','wt') as f:
        w=csv.writer(f);w.writerow(['frame','legacy','state','pose_candidate','reason'])
        w.writerows(zip(range(len(z)),d['base'].astype(int),states,pose.astype(int),d['reason']))
if __name__=='__main__':
    for k in ['f9e','09d']:check(k,dict(np.load(k+'93.npz')))
