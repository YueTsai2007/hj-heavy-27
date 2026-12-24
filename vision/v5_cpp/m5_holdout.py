"""Post-freeze stress test. Run from the repository root via python -m."""
import json
from pathlib import Path
import subprocess
import sys

import cv2 as cv
import numpy as np

from vision.v4.arena.render import Arena, F, N, encode, smooth


def view(scene, t):
    u = smooth(t)
    phase = 2*np.pi*t
    if scene == 0:
        # Approach, pause and back away while passing through frontal incidence.
        distance = 1.25 - .59*np.sin(np.pi*u)**2
        yaw, pitch, roll = -12+21*u, 6+4*np.cos(phase), -4*np.sin(phase)
        dx, dy = -60+100*u, 45*np.cos(phase)
    else:
        # Reverse lateral velocity twice during a gradual range change.
        distance = 1.05 - .20*u
        yaw, pitch, roll = 27*np.sin(phase), 5*np.cos(phase), 5*np.sin(2*phase)
        dx, dy = 202*np.sin(phase), 38*np.sin(2*phase)
    a, b, c = np.deg2rad([yaw, pitch, roll])
    z = np.array([np.sin(a)*np.cos(b), -np.cos(a)*np.cos(b), np.sin(b)])
    x = np.array([np.cos(a), np.sin(a), 0])
    y = np.cross(z, x)
    matrix = np.eye(4, dtype='f')
    matrix[:3, :3] = [x*np.cos(c)+y*np.sin(c), y*np.cos(c)-x*np.sin(c), z]
    matrix[:3, 3] = [dx*distance/F, -dy*distance/F, -distance]
    return matrix


def run(binary, station, roi, out):
    out.mkdir(parents=True, exist_ok=True)
    camera = out/'camera.txt'
    camera.write_text('1280 592 930 930 639.5 295.5 0 0 0 0 0\n')
    arena = Arena()
    for scene, name in enumerate(('reverse', 'slalom')):
        path = out/f'{name}.mp4'
        with encode(path) as encoder, (out/f'{name}.jsonl').open('w') as stream:
            for i in range(N):
                image, ref = arena.frame(scene, i, view(scene, i/(N-1)))
                ref.update(scene=name)
                encoder.stdin.write(image.tobytes())
                print(json.dumps(ref), file=stream)
        if encoder.returncode:
            raise RuntimeError(name)
        for mode in ('m4', 'm5'):
            with (out/f'{name}-{mode}.dat').open('w') as log:
                subprocess.run([binary, 'vision/v4/station_geometry.json', station, path, camera,
                                '--roi', roi, '--mask-hud', '--threads', '1', '--'+mode],
                               stdout=log, check=True)
        print(name, flush=True)


if __name__ == '__main__':
    cv.setNumThreads(1)
    run(*map(Path, sys.argv[1:]))
