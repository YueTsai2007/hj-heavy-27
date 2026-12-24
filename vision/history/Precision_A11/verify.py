from stabilize import XY,cv,np,json
import csv
for name in ['previous.csv','f9e.csv']:
    rows=list(csv.DictReader(open(name)))
    errors=[]
    for frame,h in json.load(open('reference.json')).items():
        if frame in ('354','450'):continue
        H=cv.findHomography(XY[:6],np.array(h))[0]
        ref=np.vstack([h,cv.perspectiveTransform(XY[None],H)[0,6]])
        p=np.array([[float(rows[int(frame)][axis+str(j)]) for axis in 'xy'] for j in range(7)])
        errors.append(np.linalg.norm(p-ref,axis=1))
    e=np.array(errors)
    print(name,'center / corners median px',np.median(e[:,6]),np.median(e[:,:6]))
