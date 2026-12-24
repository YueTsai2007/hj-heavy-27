"""Render the exact frames used in the native M3/M4 evaluation."""
import json
from pathlib import Path
import subprocess
import sys

import cv2 as cv
import numpy as np

from filter_eval import V4, read


def panel(frame, row, ref, keys, name, color):
    image = frame.copy()
    message = 'NO POSE'
    if ref:
        gt = np.array(ref['points'])
        for point in gt:
            cv.circle(image, tuple(np.rint(point).astype(int)), 5, (245, 90, 240), 2, cv.LINE_AA)
    if len(row) == 15:
        if ref is None:
            raise ValueError('Unexpected pose in negative control')
        K = np.array(ref.get('K', [[1152., 0, 640], [0, 1152., 296], [0, 0, 1]]))
        points = cv.projectPoints(keys, np.array(row[12:]), np.array(row[9:12]), K, None)[0].reshape(7, 2)
        xy = np.rint(points).astype(np.int32)
        cv.polylines(image, [xy[:6]], True, color, 2, cv.LINE_AA)
        for point in xy:
            cv.drawMarker(image, tuple(point), color, cv.MARKER_CROSS, 11, 2, cv.LINE_AA)
        message = f'center {np.linalg.norm(points[6]-gt[6]):.2f} px'
    result = cv.resize(image, (960, 444), interpolation=cv.INTER_AREA)
    result = cv.copyMakeBorder(result, 48, 0, 0, 0, cv.BORDER_CONSTANT, value=(26, 22, 20))
    cv.putText(result, f'{name}   {int(row[0]):03d}    {message}', (18, 32),
               cv.FONT_HERSHEY_SIMPLEX, .78, color, 2, cv.LINE_AA)
    cv.putText(result, 'CAD GT' if ref and 'R' in ref else ('rib reference' if ref else 'empty'),
               (730, 32), cv.FONT_HERSHEY_SIMPLEX, .7, (245, 90, 240), 2, cv.LINE_AA)
    return result


def render(arena, logs, name, modes):
    geo = json.loads((V4/'station_geometry.json').read_text())
    keys = np.array(geo['front_hex_corners_mm']+[geo['rib_junction_mm']], float)
    real = json.loads((V4/'eval/rib_benchmark/labels.json').read_text())
    refs = {'benchmark': real, 'sample': real[36:56], 'empty': [None]*92}.get(name)
    if refs is None:
        source = 'crossing' if name == 'fast' else name
        refs = list(map(json.loads, (arena/f'{source}.jsonl').read_text().splitlines()))
        if name == 'fast':
            refs = refs[::2]
        path = logs/'fast.mkv' if name == 'fast' else arena/f'{name}.mp4'
    else:
        path = V4.parent/('cad' if name == 'empty' else 'fusion')/f'{name}.mp4'
    cap = cv.VideoCapture(str(path))
    runs = [read(logs/f'{name}-{mode}.dat', len(refs)) for mode in modes]
    dest = logs/f'{name}.mp4'
    if dest.resolve() == path.resolve():
        dest = logs/f'{name}-compare.mp4'
    with subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                           '-s', '1920x492', '-r', str(cap.get(cv.CAP_PROP_FPS)), '-i', '-',
                           '-c:v', 'libx264', '-threads', '2', '-preset', 'veryfast', '-crf', '18',
                           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(dest)],
                          stdin=subprocess.PIPE) as enc:
        for a, b, ref in zip(*runs, refs):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f'Truncated video {path}')
            left = panel(frame, a, ref, keys, modes[0].upper(), (40, 190, 255))
            right = panel(frame, b, ref, keys, modes[1].upper(), (120, 255, 70))
            enc.stdin.write(np.hstack((left, right)).tobytes())
        if cap.read()[0]:
            raise ValueError(f'Extra frames in {path}')
    cap.release()
    check = cv.VideoCapture(str(dest))
    count = 0
    while check.read()[0]:
        count += 1
    check.release()
    if enc.returncode or count != len(refs):
        raise ValueError(f'Invalid output {dest}')
    print(name, count, flush=True)


if __name__ == '__main__':
    cv.setNumThreads(1)
    modes = ('m3', 'm4')
    if '--m5' in sys.argv:
        modes = ('m4', 'm5')
        sys.argv.remove('--m5')
    for scene in sys.argv[3:]:
        render(Path(sys.argv[1]), Path(sys.argv[2]), scene, modes)
