"""Run from the checkout to evaluate. No access to reference coordinates."""
import json
import sys
from pathlib import Path
import cv2 as cv
import torch

out = Path(sys.argv[1]).resolve()
model = sys.argv[2]
cv.setNumThreads(1)
torch.set_num_threads(4)
sys.path.insert(0, str(Path.cwd()))
if model == 'v3':
    sys.path.insert(0, str(Path('vision/fusion').resolve()))
    import post
    # Realtime never calls Precision.step. Skip the template-loading constructor.
    post.Precision = lambda fps: None
    from run import StationTracker
else:
    from vision.v4.tracker import StationTrackerV4

for name in ['approach','crossing','glare']:
    cap = cv.VideoCapture(str(out/f'{name}.mp4'))
    assert cap.isOpened()
    size = (int(cap.get(3)),int(cap.get(4)))
    fps = cap.get(5)
    if model == 'v3':
        tracker = StationTracker(size,fps,mode='realtime')
    else:
        # 'current' in arena v1 refers to bcd116ac, before the default was restored.
        options = dict(protect_seed=True, fusion='legacy') if model == 'current' else {}
        tracker = StationTrackerV4(size,fps=fps,mode='hybrid',mask_hud=True,device='cpu', **options)
    with (out/f'{name}-{model}.jsonl').open('w') as f:
        for i in range(int(cap.get(7))):
            ok,im = cap.read()
            assert ok
            result = tracker.step(im,timestamp=i/fps)
            print(json.dumps({k:result[k] for k in ('points','confirmed','observed','ms')},
                             default=lambda v:v.tolist()),file=f)
    cap.release()
    print(name,model,flush=True)
