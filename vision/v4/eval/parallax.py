"""Controlled test with identical camera motion and noiseless rings at different depths."""
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from vision.v4.eval.ablation_report import load


def depth_control(rows, depth):
    angles = np.arange(24) * (np.pi / 12)
    points = np.column_stack([80*np.cos(angles), 80*np.sin(angles), np.full(24, depth)])

    def project(row):
        camera = points @ np.array(row['R']).T + row['t_mm']
        pixels = camera @ np.array(row['K']).T
        return pixels[:, :2] / pixels[:, 2:]

    errors = []
    for a, b in zip(rows, rows[1:]):
        transform, _ = cv.estimateAffinePartial2D(project(a), project(b), ransacReprojThreshold=10)
        errors.append(transform @ np.r_[a['points'][6], 1] - b['points'][6])
    return np.asarray(errors)


def diagnose(out, arena):
    rows = load(arena/'crossing.jsonl')
    gt = np.array([r['points'][6] for r in rows])
    print('depth mm, median increment error xy (px), mean xy steps 25-48')
    for depth in (0, -28, -50, -100):
        err = depth_control(rows, depth)
        print(depth, np.median(err, axis=0), err[24:48].mean(axis=0))
    for mode in ('base','guard','lk','both','adaptive'):
        pred = load(out/f'crossing-{mode}.jsonl')
        assert len(pred) == len(gt)
        # Remove previous output error to isolate single-step transport bias.
        shift = []
        weights = []
        for i in range(1,len(rows)):
            flow = pred[i]['flow_pts']
            key = 'measurement' if mode == 'adaptive' else 'points'
            prev = pred[i-1][key]
            if flow is not None and prev is not None:
                shift.append(np.subtract(flow[6],prev[6]) - (gt[i]-gt[i-1]))
                weights.append(pred[i]['flow_weight'])
        print(mode, len(shift), 'median dx,dy', np.median(shift,axis=0),
              'median LK weight', np.median(weights))


if __name__ == '__main__':
    diagnose(Path(sys.argv[1]),Path(sys.argv[2]))
