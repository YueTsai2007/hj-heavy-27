"""Compare C++ against Python OpenCV with the same seven measured points."""
import argparse
import json
from pathlib import Path
import subprocess
import cv2 as cv
import numpy as np


def solve(keys, uv, K, D, prev):
    w = np.linalg.norm(uv[3]-uv[0])
    candidates = []
    _, rotations, translations, _ = cv.solvePnPGeneric(keys,uv,K,D,flags=cv.SOLVEPNP_IPPE)
    for r,t in zip(rotations,translations):
        r,t = cv.solvePnPRefineLM(keys,uv,K,D,r,t)
        R = cv.Rodrigues(r)[0]
        if (keys@R.T+t.ravel())[:,2].min()<=0 or R[:,2]@t.ravel()>=0:
            continue
        err = cv.projectPoints(keys,r,t,K,D)[0][:,0]-uv
        rms = np.linalg.norm(err)/np.sqrt(7)
        penalty = min(.5,np.linalg.norm(cv.Rodrigues(R@prev.T)[0])) if prev is not None else 0.
        if rms <= max(2,.03*w):
            candidates.append((rms+penalty,t.ravel(),R))
    return min(candidates,key=lambda v:v[0],default=None)


def run(args, tag):
    data = json.loads(args.geometry.read_text())
    keys = np.array(data['front_hex_corners_mm']+[data['rib_junction_mm']],float)
    polys = np.vstack([p['polygon_mm'] for p in sorted(data['inlays'],key=lambda v:v['slot_id'])])
    raw = list(map(json.loads,(args.logs/(tag+'.jsonl')).open()))
    guard = list(map(json.loads,(args.logs/(tag+'.smooth')).open()))
    cam = raw[0]['camera']
    K,D = np.array(cam['K'],float),np.array(cam['distortion'],float)
    lines = [' '.join(map(str,[K[0,0],K[1,1],K[0,2],K[1,2],*D]))]
    observations = {}
    for i,(r,g) in enumerate(zip(raw,guard,strict=True)):
        assert i==g['frame']==r['frame']
        if g['confirmed'] and r['guided_points']:
            uv = np.array(r['guided_points'],float)
            observations[i] = uv
            lines.append(' '.join(map(str,[i,*uv.ravel()])))
    output = subprocess.check_output([args.exe,args.geometry],input='\n'.join(lines)+'\n',text=True)
    errors, times, rms = [], [], []
    prev, last = None, -2
    for (i,uv),line in zip(observations.items(),output.splitlines(),strict=True):
        a = np.fromstring(line,sep=' ')
        assert a[0]==i
        times.append(a[1])
        ref = solve(keys,uv,K,D,prev if i==last+1 else None)
        last = i
        if len(a)==2:
            assert ref is None, i
            prev = None
            continue
        assert ref is not None, i
        _,t,prev = ref
        proj = cv.projectPoints(polys,prev,t,K,D)[0][:,0]
        errors.append([np.linalg.norm(a[2:5]-t),np.max(np.linalg.norm(proj-a[9:].reshape(-1,2),axis=1))])
        rms.append(a[8])
    print(tag,len(raw),len(times),len(errors),'time_us p50/p95',np.percentile(times,[50,95]),
          'rms_px p50/p95',np.percentile(rms,[50,95]),'max_difference_mm_px',np.max(errors,axis=0))
    assert np.all(np.max(errors,axis=0)<[.01,.01])


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('exe',type=Path)
    cli.add_argument('logs',type=Path)
    cli.add_argument('--geometry',type=Path,default=Path(__file__).resolve().parents[1]/'v4/station_geometry.json')
    args = cli.parse_args()
    args.exe = args.exe.resolve()
    for tag in ['f9e','09d']:
        run(args,tag)
