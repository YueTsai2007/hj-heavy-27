from post import Post
"""Re-run only the post-detection stages on the exact original video."""
import argparse
import json
import time
from pathlib import Path
import cv2 as cv
import numpy as np
from align import Precision
from fusion import Fusion
from stats import analyze

def replay(src):
    tag=src.stem[:3]
    if tag not in ('f9e','09d'):
        raise ValueError('Use the original filename')
    cap=cv.VideoCapture(str(src))
    if not cap.isOpened():raise ValueError(src)
    fps=cap.get(5)
    tracker=Post(fps)
    stem='replayed_'+tag
    with open('live/'+tag+'.jsonl') as data,open(stem+'.jsonl','w') as out:
        for line in data:
            ok,f=cap.read()
            if not ok:raise ValueError('Input is too short')
            row=json.loads(line)
            start=time.perf_counter()
            # Elapsed time below excludes detector and recovery.
            p=np.array(row[2]) if row[2] else None
            q,row[0],_=tracker.step(f,p,row[0],row[1])
            b=tracker.fusion
            row[2]=q.tolist() if q is not None else None
            row[5]=(time.perf_counter()-start)*1000
            row.extend([b.edges,b.weight,None])
            print(json.dumps(row),file=out)
        if cap.read()[0]:raise ValueError('Input is too long')
    cap.release()
    analyze(stem,fps)

if __name__=='__main__':
    cv.setNumThreads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument('video',type=Path)
    replay(parser.parse_args().video)
