from stabilize import Tracker
import argparse,csv,json,cv2 as cv,numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
def draw(im,p,color):
    if p is not None:
        q=np.int32(np.rint(p*16))
        cv.polylines(im,[q[:6]],True,color,2,cv.LINE_AA,4)
        for j,x in enumerate(q):
            cv.circle(im,x,48 if j!=6 else 64,color if j!=6 else (34,255,95),-1,cv.LINE_AA,4)
    return im

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--video',type=Path,default=root/'test.mp4')
    ap.add_argument('--weights',type=Path,default=root/'best.pt')
    ap.add_argument('--imgsz',type=int,default=768)
    ap.add_argument('--conf',type=float,default=.25)
    ap.add_argument('--replay',action='store_true',help='Only for bundled original clip')
    ap.add_argument('--out',type=Path,default=root/'output')
    a=ap.parse_args()
    cv.setNumThreads(1)
    if a.replay:
        if a.video.resolve()!=root/'test.mp4':ap.error('Replay only supports the bundled clip')
        rows=json.loads((root/'best.json').read_text())
    else:
        from ultralytics import YOLO
        import torch
        torch.set_num_threads(2)
        net=YOLO(str(a.weights))
        if list(net.model.model[-1].kpt_shape)!=[7,3]:raise ValueError('Expected 7 points')
    cap=cv.VideoCapture(str(a.video))
    ok,im=cap.read()
    if not ok:raise OSError(a.video)
    fps=cap.get(5) or 30
    h,w=im.shape[:2]
    a.out.mkdir(exist_ok=True,parents=True)
    def writer(name,size):
        stream=cv.VideoWriter(str(a.out/(name+'.mp4')),cv.VideoWriter_fourcc(*'mp4v'),fps,size)
        if not stream.isOpened():raise OSError(name)
        return stream
    full=writer('stable',(w,h));comp=writer('compare',(1320,486))
    tr=Tracker(fps);n=0;crop=None
    with (a.out/'points.csv').open('w',newline='') as fp:
        log=csv.writer(fp)
        log.writerow(['frame','state','score']+[f'{name}_{axis}{i}' for name in ['raw','stable'] for i in range(7) for axis in 'xy'])
        while ok:
            score=0;p=None
            if a.replay:
                if rows[n]:
                    score=rows[n][0]['score']
                    if score>=a.conf:p=np.array(rows[n][0]['pts'])[:,:2]
            else:
                r=net.predict(im,imgsz=a.imgsz,conf=a.conf,max_det=5,verbose=False)[0]
                if len(r):
                    score=float(r.boxes.conf[0]);p=r.keypoints.xy[0].cpu().numpy().astype(float)
            q=tr.step(im,p)
            log.writerow([n,tr.state,score]+[x for arr in [p,q] for x in (arr.flatten() if arr is not None else ['']*14)])
            if q is not None:
                if crop is None or tr.state=='INIT':crop=q[6].copy()
                crop+=.13*(q[6]-crop)
            center=crop if crop is not None else np.array([w/2,h/2])
            fixed=draw(im.copy(),q,(0,207,255))
            raw=draw(im.copy(),p,(0,207,255))
            panels=[]
            for label,img,c in [('YOLO',raw,center),('FLOW + CAD',fixed,center),('CENTERED VIEW',fixed,q[6] if q is not None else center)]:
                side=min(400,h,w)
                tile=cv.resize(cv.getRectSubPix(img,(side,side),tuple(c)),(440,440))
                tile=cv.copyMakeBorder(tile,46,0,0,0,0,value=(31,25,20))
                cv.putText(tile,f'{label}    #{n}',(14,30),0,.68,(251,247,238),1,16)
                panels.append(tile)
            cv.putText(fixed,f'#{n}   {tr.state}',(12,28),0,.68,(30,255,240),2,16)
            full.write(fixed);comp.write(np.hstack(panels))
            ok,im=cap.read();n+=1
    cap.release();full.release();comp.release()
    print('frames',n)
if __name__=='__main__':main()
