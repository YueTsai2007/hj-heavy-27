from fusion import *
from collections import Counter
a=json.load(open('fused.json'))
print(Counter(x['mode'] for x in a),sum(bool(x['pose']) for x in a))
for rows in [[x[0] for x in json.load(open('best.json'))],a]:
    e=[]
    for i,m in json.load(open('manual.json')).items():
        b=np.array(m['manual_pixels'][:6])
        c=cv.perspectiveTransform(np.zeros((1,1,2)),cv.findHomography(XYZ[:6,:2],b)[0])[0,0]
        e.append(np.linalg.norm(np.array(rows[int(i)]['pts'])[:,:2]-np.vstack([b,c]),axis=1))
    e=np.array(e)
    print(e[:,6].round(2),np.median(e[:,6]),np.median(e[:,:6]))
    xy=np.array([r['pts'][6][:2] for r in rows])
    print('jumps',np.percentile(np.linalg.norm(np.diff(xy,axis=0),axis=1),[50,95,100]))
