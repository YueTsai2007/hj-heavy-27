"""Photometric sanity check at similar object scales. No image patch enters inference."""
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

out = Path(sys.argv[1])
real = cv.VideoCapture('vision/fusion/benchmark.mp4')
synth = cv.VideoCapture(str(out/'approach.mp4'))
refs = json.loads(Path('vision/v4/eval/rib_benchmark/labels.json').read_text())
labels = [json.loads(line) for line in (out/'approach.jsonl').read_text().splitlines()]
tiles = []
stats = []
for i,j in [(0,0),(54,41),(96,70)]:
    for cap,idx,rows in [(real,i,refs),(synth,j,labels)]:
        cap.set(cv.CAP_PROP_POS_FRAMES,idx)
        ok,im = cap.read()
        assert ok
        points = np.array(rows[idx]['points'])
        width = round(np.ptp(points[:6,0])*1.98)
        patch = cv.getRectSubPix(im,(width,width),tuple(map(float,points[6])))
        tile = cv.resize(patch,(330,330))
        tiles.append(tile)
        gray = cv.cvtColor(tile,cv.COLOR_BGR2GRAY)
        stats.append(dict(source='real' if cap is real else 'render', frame=idx,
                          panel_gray_median=float(np.median(gray[112:218,112:218])),
                          crop_gray_p95=float(np.percentile(gray,95))))
cv.imwrite(str(out/'material.jpg'),np.vstack([np.hstack(tiles[::2]),np.hstack(tiles[1::2])]))
(out/'appearance.json').write_text(json.dumps(stats, indent=2))
