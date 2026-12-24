"""Video verification. No tracking or smoothing is applied."""
from pathlib import Path
import argparse,csv,json
from datetime import datetime
import cv2 as cv
import numpy as np
import torch
from ultralytics import YOLO

ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--video',type=Path,default=ROOT/'test.mp4')
    parser.add_argument('--imgsz',type=int,default=768)
    parser.add_argument('--conf',type=float,default=.25)
    parser.add_argument('--device',default='0' if torch.cuda.is_available() else 'cpu')
    args=parser.parse_args()
    latest=ROOT/'latest.txt'
    weights=args.weights or (ROOT/latest.read_text(encoding='utf8').strip() if latest.exists() else ROOT/'stage2.pt')
    if not weights.is_file():
        raise FileNotFoundError(weights)
    print('Weights:',weights)
    net=YOLO(str(weights))
    if net.task!='pose' or list(net.model.model[-1].kpt_shape)!=[7,3]:
        raise ValueError('Expected a seven-keypoint pose model.')
    cap=cv.VideoCapture(str(args.video))
    ok,frame=cap.read()
    if not ok:
        raise ValueError(f'Cannot read {args.video}')
    h,w=frame.shape[:2]
    fps=cap.get(cv.CAP_PROP_FPS) or 30
    out=ROOT/'checks'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    writer=cv.VideoWriter(str(out/'result.mp4'),cv.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    if not writer.isOpened():
        raise RuntimeError('Cannot create MP4 video')
    marks={}
    if args.video.resolve()==ROOT/'test.mp4' and (w,h)==(1280,592):
        marks=json.loads((ROOT/'manual.json').read_text())
    xyz=np.array([x['xyz_mm'][:2] for x in json.loads((ROOT/'keypoints.json').read_text())])
    n=hits=0
    errors=[]
    try:
        with (out/'points.csv').open('w',newline='',encoding='utf8') as f:
            rows=csv.writer(f)
            rows.writerow(['frame','seconds','score']+[f'{k}{i}' for i in range(7) for k in ('x','y','conf')])
            while ok:
                result=net.predict(frame,imgsz=args.imgsz,device=args.device,conf=args.conf,max_det=5,verbose=False)[0]
                text=f'#{n}  LOST'
                if len(result):
                    j=int(result.boxes.conf.argmax().item())
                    score=float(result.boxes.conf[j])
                    pts=result.keypoints.data[j].cpu().numpy()
                    rows.writerow([n,n/fps,score,*pts.flatten()])
                    hits+=1
                    xy=pts[:,:2]
                    if str(n) in marks:
                        corners=np.array(marks[str(n)]['manual_pixels'][:6],float)
                        H=cv.findHomography(xyz[:6],corners)[0]
                        ref=cv.perspectiveTransform(xyz[None],H)[0]
                        ref[:6]=corners
                        errors.append(np.linalg.norm(xy-ref,axis=1))
                    q=np.rint(xy).astype(np.int32)
                    cv.polylines(frame,[q[:6]],True,(0,195,255),1,cv.LINE_AA)
                    for i,pt in enumerate(q):
                        cv.circle(frame,pt,4,(0,255,80) if i==6 else (0,230,255),-1,cv.LINE_AA)
                    text=f'#{n}  {score:.2f}  center {q[6,0]}, {q[6,1]}'
                else:
                    rows.writerow([n,n/fps,0]+['']*21)
                cv.putText(frame,text,(10,28),0,.7,(30,255,220),2,cv.LINE_AA)
                writer.write(frame)
                n+=1
                ok,frame=cap.read()
    finally:
        writer.release()
        cap.release()
    stats=dict(weights=str(weights),video=str(args.video),imgsz=args.imgsz,conf=args.conf,
               frames=n,hits=hits,misses=n-hits,reference_frames=len(marks),matched=len(errors))
    if errors:
        e=np.array(errors)
        stats.update(derived_center_median_px=float(np.median(e[:,6])),corners_median_px=float(np.median(e[:,:6])))
    (out/'summary.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    print(stats,out)

if __name__=='__main__':
    main()
