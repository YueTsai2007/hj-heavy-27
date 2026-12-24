import cv2 as cv,numpy as np,json
from station_precision import XYZ
def evidence(g,p):
    s=np.linalg.norm(p[0]-p[3])/146.7
    vals=[]
    for tip in p[7:10]:
        v=tip-p[6]
        n=np.array([-v[1],v[0]])/np.linalg.norm(v)
        pts=p[6]+v*np.linspace(.21,.84,32)[:,None,None]+n*s*np.array([-14,-10,-3,0,3,10,14])[None,:,None]
        b=np.minimum(cv.remap(g,pts.astype('f'),None,cv.INTER_LINEAR),45).astype(float)
        vals.append(np.median(b[:,2:5].mean(1)-b[:,[0,1,5,6]].mean(1)))
    return np.round(vals,2)
def evaluate(rows):
    cap=cv.VideoCapture('test.mp4')
    scores=[]
    for row in rows:
        g=cv.cvtColor(cap.read()[1],6)
        p=np.array(row['pts'])
        H=cv.findHomography(XYZ[:6,:2],p[:6])[0]
        tips=cv.perspectiveTransform(XYZ[None,7:,:2],H)[0]
        scores.append(evidence(g,np.vstack([p[:7],tips])))
    print('contrast',np.median(scores,axis=0),'two ribs',sum((np.array(scores)>1).sum(1)>=2))
if __name__=='__main__':
    for path in ('v5.json','res6.json'):
        print(path)
        evaluate(json.load(open(path)))
