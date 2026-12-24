"""Offline five-way comparison with a shared crop. No crops are used for detection."""
from pathlib import Path
import subprocess
import sys

import cv2 as cv
import numpy as np

from vision.v4.eval.ablation_report import load, measure, references

MODES = ['base', 'guard', 'lk', 'both', 'adaptive']
TITLES = ['Original V4', 'Seven-point guard', 'Legacy LK', 'Guard + LK', 'Adaptive center']
COLORS = [(250,197,89), (70,210,254), (89,120,255), (50,154,244), (128,242,71)]


def text(im, s, x, y, color=(235,235,235), size=.53):
    cv.putText(im, s, (x,y), cv.FONT_HERSHEY_DUPLEX, size, color, 1, cv.LINE_AA)


def video(out, arena, name, labels):
    real = name in ('sample','benchmark','empty')
    src = Path('vision/cad' if name == 'empty' else 'vision/fusion') if real else arena
    cap = cv.VideoCapture(str(src/f'{name}.mp4'))
    runs = [load(out/f'{name}-{key}.jsonl') for key in MODES]
    proc = subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24',
        '-s','1600x480','-r',str(cap.get(5)),'-i','-','-an','-c:v','libx264','-threads','2',
        '-crf','16','-pix_fmt','yuv420p','-movflags','faststart',str(out/f'{name}.mp4')],stdin=subprocess.PIPE)
    for i, ref in enumerate(labels):
        ok, im = cap.read()
        assert ok
        canvas = np.full((480,1600,3),[29,22,17],np.uint8)
        text(canvas, f'{name.upper()}    {i+1:03d} / {len(labels):03d}',14,30,size=.7)
        label = 'CAD projection'
        if real:
            label = ('Real reference A' if ref['primary'] else 'Real reference B') if ref else 'Negative clip'
        text(canvas,label,1320,30,(248,110,247),.65)
        center = np.array(ref['points'][6] if ref else [im.shape[1]/2,im.shape[0]/2])
        side = 352 if ref else im.shape[1]
        crop = cv.getRectSubPix(im,(side,side),tuple(map(float,center)))
        if not ref:
            crop = np.zeros_like(crop)
            offset = (side-im.shape[0])//2
            crop[offset:offset+im.shape[0]] = im
        for j,run in enumerate(runs):
            x = j*320
            r = run[i]
            tile = cv.resize(crop,(318,318),interpolation=cv.INTER_AREA)
            for p,col in [(ref['points'] if ref else None,(248,110,247)),(r['points'],COLORS[j])]:
                if p is None:
                    continue
                q = np.int32(np.rint((np.array(p)-center)*318/side+158.5))
                cv.polylines(tile,[q[:6]],True,col,1,cv.LINE_AA)
                cv.drawMarker(tile,q[6],col,cv.MARKER_CROSS,13,1)
            canvas[85:403,x+1:x+319] = tile
            text(canvas,TITLES[j],x+12,68,COLORS[j],.65)
            text(canvas,r['tracking_state'],x+12,432,COLORS[j])
            if ref and r['points'] is not None:
                c,o = measure(r,ref)[:2]
                text(canvas,f'Center {c:.1f}   Outer {o:.1f} px',x+12,460)
        proc.stdin.write(canvas.tobytes())
        if (name,i) in [('crossing',43),('benchmark',96)]:
            cv.imwrite(str(out/f'{name}.jpg'),canvas)
    cap.release()
    proc.stdin.close()
    assert proc.wait()==0


if __name__ == '__main__':
    out, arena = map(Path,sys.argv[1:])
    for name, labels in references(arena).items():
        video(out,arena,name,labels)
