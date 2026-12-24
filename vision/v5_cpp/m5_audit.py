"""Summarize detector workload and stratify real footage by annotation quality."""
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from filter_eval import V4, read


def audit(folder):
    refs = json.loads((V4/'eval/rib_benchmark/labels.json').read_text())
    geo = json.loads((V4/'station_geometry.json').read_text())
    keys = np.array(geo['front_hex_corners_mm']+[geo['rib_junction_mm']], float)
    camera = np.array([[1152., 0, 640], [0, 1152., 296], [0, 0, 1]])
    with (folder/'search.csv').open('w') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow(['scene','mode','frames','detector_calls','extra','peak','search_ms95'])
        for path in sorted(folder.glob('*.search')):
            stats = [line.split() for line in path.read_text().splitlines() if line.startswith('search ')]
            log = read(path.with_suffix('.dat'), len(stats))
            assert all(int(line[1]) == i for i,line in enumerate(stats))
            calls = [int(line[2]) for line in stats]
            out.writerow([*path.stem.split('-'), len(log), sum(calls), sum(calls)-len(log),
                          max(calls), round(np.percentile([row[2] for row in log],95),3)])
    with (folder/'corners.csv').open('w') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow(['mode','landmark','median','p95','bias_x','bias_y'])
        for mode in ('m4','m5'):
            log = read(folder/f'benchmark-{mode}.dat', len(refs))
            residuals = []
            for ref,row in zip(refs, log):
                if len(row)==15:
                    xy = cv2.projectPoints(keys, np.array(row[12:]), np.array(row[9:12]),
                                           camera, None)[0].reshape(7, 2)
                    residuals.append(xy-np.array(ref['points']))
            for name, residual in zip(geo['front_hex_order']+['center'],np.array(residuals).transpose(1,0,2)):
                e = np.linalg.norm(residual, axis=1)
                out.writerow([mode,name,*np.round([np.median(e),np.percentile(e,95),
                                                   *np.median(residual,axis=0)],4)])
    with (folder/'quality.csv').open('w') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow(['mode','grade','poses','outer50','outer95','width_bias','center50'])
        for mode in ('m4','m5'):
            log = read(folder/f'benchmark-{mode}.dat', len(refs))
            for grade, primary in [('A', True), ('B', False)]:
                errors = []
                for ref,row in zip(refs, log):
                    if ref['primary'] != primary or len(row) != 15:
                        continue
                    t, r = np.array(row[9:12]), np.array(row[12:])
                    xy = cv2.projectPoints(keys, r, t, camera, None)[0].reshape(7, 2)
                    gt = np.array(ref['points'])
                    err = np.linalg.norm(xy-gt, axis=1)
                    width = np.linalg.norm(xy[3]-xy[0])-np.linalg.norm(gt[3]-gt[0])
                    errors.append([np.median(err[:6]), width, err[6]])
                outer, bias, center = np.array(errors).T
                out.writerow([mode, grade, len(errors), *np.round(
                    [np.median(outer),np.percentile(outer,95),np.median(bias),np.median(center)],4)])


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
