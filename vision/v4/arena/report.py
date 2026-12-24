"""Compare decoded-frame predictions. Never replace missing detections with truth."""
import csv
import subprocess
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from vision.v4.arena.render import SCENES, N, encode

out = Path(sys.argv[1])
models = ['v3','original','current']
titles = ['V3 realtime','V4 original','V4 current']
colors = [(255,199,40),(50,165,255),(142,242,65)]


def read(name):
    rows = [json.loads(line) for line in (out/f'{name}.jsonl').read_text().splitlines()]
    assert len(rows)==N
    return rows


def metrics(r, gt):
    if r['points'] is None:
        return [np.nan]*3
    q = np.asarray(r['points'])
    assert q.shape==(7,2) and np.isfinite(q).all()
    err = np.linalg.norm(q-gt,axis=1)
    return [err[6], np.median(err[:6]), np.ptp(q[:6,0])-np.ptp(gt[:6,0])]


def draw(im, gt, r, idx):
    x,y = gt[6]
    tile = cv.getRectSubPix(im,(424,424),(float(x),float(y)))
    for points,col in [(gt,(228,79,255)),(r['points'],colors[idx])]:
        if points is None:
            continue
        q = np.int32(np.rint(np.array(points)-gt[6]+211.5))
        cv.polylines(tile,[q[:6]],True,col,1,cv.LINE_AA)
        cv.drawMarker(tile,q[6],col,cv.MARKER_CROSS,14,2)
    return tile


def text(canvas, label, x, y, color=(235,232,230), scale=.62):
    cv.putText(canvas,label,(x,y),cv.FONT_HERSHEY_DUPLEX,scale,color,1,cv.LINE_AA)


def main():
    review = encode(out/'comparison.mp4')
    # Concatenate the evaluated bitstreams without introducing a second lossy encode.
    (out/'clips.txt').write_text("".join(f"file '{name}.mp4'\n" for name in SCENES))
    subprocess.run(['ffmpeg','-loglevel','error','-y','-f','concat','-i','clips.txt',
                    '-c','copy','-movflags','faststart','arena.mp4'],cwd=out,check=True)
    records = []
    stills = []
    for scene in SCENES:
        cap = cv.VideoCapture(str(out/f'{scene}.mp4'))
        runs = [read(f'{scene}-{m}') for m in models]
        for i,row in enumerate(read(scene)):
            ok,im = cap.read()
            assert ok
            gt = np.array(row['points'])
            frame = np.full_like(im,[27,21,17])
            text(frame,scene.upper() + f'   /   {i+1:02d} of {N}',20,34)
            text(frame,'CAD reference',1037,34,(228,79,255))
            common = all(run[i]['points'] is not None for run in runs)
            for j,run in enumerate(runs):
                r = run[i]
                m = metrics(r,gt)
                records.append([scene,i,models[j],r['observed'],r['confirmed'],common,*m])
                x = 2+426*j
                frame[94:518,x:x+424] = draw(im,gt,r,j)
                text(frame,titles[j],x+15,75,colors[j],.78)
                state = 'CONFIRMED' if r['confirmed'] else ('OBSERVED' if r['observed'] else 'NO OBS')
                text(frame,state,x+278,73,colors[j],.5)
                if np.isfinite(m[0]):
                    text(frame,f'Center {m[0]:.1f} px    Corners {m[1]:.1f} px',x+16,557)
                else:
                    text(frame,'No prediction',x+16,557)
            review.stdin.write(frame.tobytes())
            if i==46:
                stills.append(frame)
        cap.release()
    review.stdin.close()
    assert review.wait()==0
    cv.imwrite(str(out/'review.jpg'),np.vstack(stills))
    with (out/'frames.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow('scene frame model observed confirmed common center outer width_bias'.split())
        w.writerows(records)
    with (out/'summary.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow('scene model subset frames observed confirmed scored center50 center95 outer50 outer95 width_bias50'.split())
        for scene in (*SCENES,'all'):
            for model in models:
                rows = [r for r in records if (scene=='all' or r[0]==scene) and r[2]==model]
                for key in ('available','common','confirmed'):
                    a = np.array([r[6:] for r in rows if np.isfinite(r[6]) and
                                  (key=='available' or r[5 if key=='common' else 4])])
                    stats = [np.nan]*5
                    if len(a):
                        stats = np.round([*np.percentile(a[:,0],[50,95]),
                                          *np.percentile(a[:,1],[50,95]), np.median(a[:,2])],3)
                    w.writerow([scene,model,key,len(rows),sum(r[3] for r in rows),
                                sum(r[4] for r in rows),len(a),*stats])


if __name__=='__main__':
    main()
