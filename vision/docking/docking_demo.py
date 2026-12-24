"""Reference capture or dry-run command log. No hardware writes."""
import argparse,json,time
from pathlib import Path
from dock import Dock,teach
from stream import track
from run import cv,StationTracker

def playback(path,camera):
    cap=cv.VideoCapture(str(path))
    fps=cap.get(5)
    tracker=StationTracker((int(cap.get(3)),int(cap.get(4))),fps,camera=camera)
    try:
        i=0
        while True:
            ok,im=cap.read()
            if not ok:break
            stamp=i/fps
            yield stamp,stamp,tracker.step(im,timestamp=stamp)
            i+=1
    finally:cap.release()

def live(index,camera):
    for r in track(index,calibration=camera):
        now=time.monotonic()
        yield r['captured_at'],now,r

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--camera',type=Path,required=True)
    parser.add_argument('--goal',type=Path,required=True)
    parser.add_argument('--teach',action='store_true')
    parser.add_argument('--video',type=Path)
    parser.add_argument('--index',type=int,default=0)
    args=parser.parse_args()
    cfg=json.loads(args.camera.read_text())
    if 'T_base_camera' not in cfg:parser.error('Provide measured camera-to-base extrinsics')
    if args.teach:
        if args.goal.exists():parser.error('Choose a new reference file')
        samples=[]
    else:
        spec=json.loads(args.goal.read_text())
        if spec['camera']!=cfg:parser.error('Reference and camera calibration differ')
        controller=Dock(cfg,spec['T_goal_station'])
    source=playback(args.video,cfg) if args.video else live(args.index,cfg)
    for stamp,now,r in source:
        if args.teach:
            if r['observed'] and r['confirmed'] and r['pose'] is not None and now-stamp<=.15:
                samples.append(r['T_base_station'])
            else:samples.clear()
            if len(samples)==30:
                goal=teach(samples)
                with args.goal.open('x') as f:json.dump(dict(camera=cfg,T_goal_station=goal.tolist()),f,indent=2)
                return
        else:
            print(json.dumps(dict(stamp=stamp,**controller.step(r,stamp,now)),allow_nan=False),flush=True)
    if args.teach:raise ValueError('Not enough consecutive valid reference frames')
if __name__=='__main__':main()
