"""Offline scoring against signed-off references; never imported by inference."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def load(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def references(arena):
    folder = Path(__file__).parent / 'rib_benchmark'
    data = (folder / 'labels.json').read_bytes()
    assert hashlib.sha256(data).hexdigest() == (folder / 'LOCK').read_text().split()[0]
    real = json.loads(data)
    refs = {s: load(arena / f'{s}.jsonl') for s in ('approach', 'crossing', 'glare')}
    refs.update(benchmark=real, sample=real[36:56], empty=[None]*92)
    return refs


def measure(pred, ref):
    if ref is None or pred['points'] is None:
        return [np.nan]*6
    gt = np.array(ref['points'])
    p = np.array(pred['points'])
    delta = p - gt
    err = np.linalg.norm(delta, axis=1)
    assert np.isfinite(err).all()
    current = pred['measurement']
    single = np.linalg.norm(current[6]-gt[6]) if current is not None else np.nan
    return [err[6], np.median(err[:6]), *delta[6], np.ptp(p[:6,0])-np.ptp(gt[:6,0]), single]


def score(out, arena, modes):
    refs = references(arena)
    with (out/'frames.csv').open('w') as f, (out/'summary.csv').open('w') as g:
        detail, summary = csv.writer(f), csv.writer(g)
        detail.writerow('scene mode frame observed confirmed flow_weight center outer dx dy width_bias measurement_err'.split())
        summary.writerow('scene mode frames observed confirmed scored c50 c95 outer50 outer95 dx50 dy50 width50 measurement50'.split())
        for mode in modes:
            groups = {'synthetic': [], 'real_A': [], 'real_B': []}
            for name, labels in refs.items():
                run = load(out/f'{name}-{mode}.jsonl')
                assert len(run) == len(labels)
                groups[name] = []
                for i, (r, ref) in enumerate(zip(run, labels)):
                    row = [r['observed'], r['confirmed'], r['flow_weight'], *measure(r, ref)]
                    detail.writerow([name, mode, i, *row])
                    groups[name].append(row)
                    if name in ('approach','crossing','glare'):
                        groups['synthetic'].append(row)
                    elif name == 'benchmark':
                        groups['real_A' if ref['primary'] else 'real_B'].append(row)
            for name, rows in groups.items():
                a = np.array(rows, dtype=float)
                b = a[np.isfinite(a[:,3])]
                stats = [np.nan]*8
                if len(b):
                    stats = np.round([*np.percentile(b[:,3],[50,95]), *np.percentile(b[:,4],[50,95]),
                                      *np.nanmedian(b[:,5:],axis=0)],3)
                summary.writerow([name,mode,len(a),*a[:,:2].sum(0).astype(int),len(b),*stats])


if __name__ == '__main__':
    score(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
