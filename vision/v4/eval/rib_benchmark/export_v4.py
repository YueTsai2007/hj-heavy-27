"""Run from each V4 checkout, providing an output directory for that version."""
import sys, pathlib, json
import cv2 as cv
import torch
sys.path.insert(0, str(pathlib.Path.cwd()))
from vision.v4.tracker import StationTrackerV4

outdir = pathlib.Path(sys.argv[1])
outdir.mkdir(parents=True, exist_ok=True)
cv.setNumThreads(1)
torch.set_num_threads(4)
for path in ['fusion/benchmark', 'fusion/sample', 'cad/empty']:
    cap = cv.VideoCapture('vision/' + path + '.mp4')
    fps = cap.get(5)
    tracker = StationTrackerV4((int(cap.get(3)), int(cap.get(4))), fps=fps,
                               mode='hybrid', mask_hud=True, device='cpu')
    with (outdir / (path.split('/')[1] + '-hybrid-1.jsonl')).open('w') as out:
        for i in range(int(cap.get(7))):
            ok, image = cap.read()
            assert ok
            result = tracker.step(image, timestamp=i/fps)
            print(json.dumps({k:result[k] for k in ['points','confirmed','observed']},
                             default=lambda x:x.tolist()), file=out)
    cap.release()
