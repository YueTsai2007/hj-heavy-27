from v7 import detect,cv,np,Path,sys,json,Fusion
from edges8 import register,slant_center

def serialize(x):
    if isinstance(x,np.ndarray):return x.tolist()
    return float(x)
def run(src,cache=None,output='res8.json',mask=False,method='full'):
    cap=cv.VideoCapture(src)
    if not cap.isOpened():raise FileNotFoundError(src)
    tracker=Fusion(*[cap.get(i) for i in (3,4,5)])
    if cache:cached=json.load(open(cache))
    else:
        from ultralytics import YOLO
        import torch
        torch.set_num_threads(2)
        detector=YOLO(Path(__file__).with_name('best.pt'))
    if mask:boxes=json.load(open('best.json'))
    results=[]
    while True:
        ok,f=cap.read()
        if not ok:break
        i=len(results)
        if mask:
            q=np.array(boxes[i][0]['pts'])[:,:2]
            x,y=q[6];s=np.linalg.norm(q[3]-q[0])
            cv.rectangle(f,(int(x-.18*s),int(y-.12*s)),(int(x+.57*s),int(y+.13*s)),(10,10,10),-1)
        if cache:rows=cached[i]
        else:
            r=detector.predict(f,imgsz=512,conf=.25,max_det=5,verbose=False)[0]
            rows=[dict(score=float(b[4]),pts=k.tolist()) for b,k in zip(r.boxes.data,r.keypoints.data)]
        g=cv.cvtColor(f,6)
        for row in rows:
            if row['score']<.25:continue
            obs=detect(g,np.array(row['pts'])[:,:2],method)
            if obs is None:continue
            p,t=obs
            answer=register(f,p)
            if answer is None:continue
            q,model,sides,raw=answer
            junction=slant_center(f,model)
            if junction is not None:
                q[6]=.65*q[6]+.35*junction
                model[6]=q[6]
            pose=tracker.pose(model[:7].copy())
            results.append(dict(pts=q,slant_junction=junction,outer=model[:7],tips=model[7:],sides=sides,intersections=raw,seed=p[:7],pose=pose))
            break
        else:
            tracker.pose(None)
            results.append(dict(pose=None))
    Path(output).write_text(json.dumps(results,default=serialize))
    print(src,method,len(results),sum('pts' in r for r in results),sum(bool(r['pose']) for r in results))
if __name__=='__main__':run(*sys.argv[1:])
