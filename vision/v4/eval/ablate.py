"""Run frozen V4 weights on videos only. No annotations enter the tracker."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from vision.v4.tracker import StationTrackerV4

MODES = {
    'base': {},
    'adaptive': dict(fusion='adaptive'),
    'guard': dict(protect_seed=True),
    'lk': dict(fusion='legacy'),
    'both': dict(protect_seed=True, fusion='legacy'),
}
FIELDS = 'points raw_coarse_points measurement flow_pts flow_weight observed confirmed tracking_state'.split()


def run(out, arena, mode):
    root = Path(__file__).resolve().parents[2]
    paths = [arena / (name + '.mp4') for name in ('crossing', 'approach', 'glare')]
    paths += [root / name for name in ('fusion/benchmark.mp4', 'fusion/sample.mp4', 'cad/empty.mp4')]
    out.mkdir(exist_ok=True, parents=True)
    for path in paths:
        cap = cv.VideoCapture(str(path))
        if not cap.isOpened():
            raise FileNotFoundError(path)
        fps = cap.get(5)
        tracker = StationTrackerV4((int(cap.get(3)), int(cap.get(4))), fps=fps, mask_hud=True,
                                   device='cpu', **MODES[mode])
        with (out / f'{path.stem}-{mode}.jsonl').open('w') as f:
            for i in range(int(cap.get(7))):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError((path, i))
                result = tracker.step(frame, timestamp=i / fps)
                print(json.dumps({k: result[k] for k in FIELDS}, default=lambda v: v.tolist()), file=f)
        cap.release()
        print(mode, path.stem, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('arena', type=Path)
    parser.add_argument('modes', nargs='+', choices=MODES)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    for variant in args.modes:
        run(args.out, args.arena, variant)
