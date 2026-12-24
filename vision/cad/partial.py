"""Controlled occlusion with frozen YOLO proposals. Drift vs unmasked, not ground truth."""
from track import *
a=json.load(open('match.json'))
rows=json.load(open('best.json'))
for frac in [.3,.5]:
    cap=cv.VideoCapture('test.mp4')
    tr=Tracker(np.array(a['K']),1/30)
    errors=[];states=[];after=[]
    for i,d in enumerate(a['frames']):
        f=cap.read()[1]
        p=np.array(d['points'])
        l,r=p[:6,0].min(),p[:6,0].max()
        if 40<=i<70:
            f[:,int(l):int(l+frac*(r-l))]=20
        out=tr.step(f,rows[i])
        if 40<=i<70:
            states.append(out['state'])
            if out['measured']:errors.append(np.linalg.norm(p[6]-out['points'][6]))
        if 70<=i<75:after.append(out['state'])
        if i==74:break
    print(frac,Counter(states),len(errors),np.percentile(errors,[50,95]) if errors else None,after)
