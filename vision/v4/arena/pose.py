"""Test the calibrated V4 path using only the camera intrinsics at inference time."""
import csv
import json
from pathlib import Path
import sys
import cv2 as cv
import numpy as np
import torch
from vision.v4.arena.render import W,H,N,K,SCENES
from vision.v4.tracker import StationTrackerV4

cv.setNumThreads(1)
torch.set_num_threads(4)
out = Path(sys.argv[1])
camera = dict(size=[W,H],K=K.tolist(),distortion=[0.]*5)
with (out/'pose.csv').open('w') as f:
    writer = csv.writer(f)
    writer.writerow(['scene','frame','center_px','outer_px','translation_mm','rotation_deg'])
    for name in SCENES:
        tracker = StationTrackerV4((W,H),fps=30,camera=camera,mode='hybrid',mask_hud=True,device='cpu')
        cap = cv.VideoCapture(str(out/f'{name}.mp4'))
        predictions = []
        for i in range(N):
            ok,im = cap.read()
            assert ok
            r = tracker.step(im,timestamp=i/30.)
            predictions.append((r['points'],r['pose']))
        cap.release()
        truth = [json.loads(line) for line in (out/f'{name}.jsonl').read_text().splitlines()]
        errors = []
        for i,(p,pose) in enumerate(predictions):
            gt = truth[i]
            row = [np.nan]*4
            if p is not None:
                e = np.linalg.norm(p-gt['points'],axis=1)
                row[:2] = [e[6],np.median(e[:6])]
            if pose is not None:
                R = cv.Rodrigues(np.array(pose[3:6]))[0]
                rel = R @ np.array(gt['R']).T
                row[2:] = [np.linalg.norm(np.array(pose[:3])-gt['t_mm']),
                           np.degrees(np.arccos(np.clip((rel.trace()-1)/2,-1,1)))]
            writer.writerow([name,i,*row])
            errors.append(row)
        print(name,'counts',np.isfinite(errors).sum(0),'medians',np.nanmedian(errors,0),flush=True)
