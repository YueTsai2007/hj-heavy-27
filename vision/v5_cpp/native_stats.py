"""Summarize the two supplied recordings. Guard reference is optional and not ground truth."""
import argparse
import json
from pathlib import Path
import numpy as np

cli=argparse.ArgumentParser()
cli.add_argument('logs',type=Path,nargs='+')
cli.add_argument('--reference',type=Path)
args=cli.parse_args()
for file in args.logs:
    tag=file.stem[:3]
    rows=[np.fromstring(l,sep=' ') for l in file.read_text().splitlines()]
    assert all(len(r) in (7,15) and r[0]==i and np.isfinite(r).all() for i,r in enumerate(rows))
    pose=np.array([len(r)==15 for r in rows])
    print(file.name,'frames',len(rows),'pose',pose.sum(),'window',sum(len(r)==15 and r[8]>0 for r in rows))
    print('first and last pose',np.flatnonzero(pose)[[0,-1]] if pose.any() else 'none')
    print('all frames p50/p95 [processing ms, network incl. pre/post ms]',np.percentile([r[1:3] for r in rows],[50,95],axis=0))
    if pose.any():
        print('pose frames p50/p95 ms',np.percentile([r[1] for r in rows if len(r)==15],[50,95]))
    known={'f9e':list(range(565,572)), '09d':[3376,3465,3525,3526,3527]}
    if tag in known and len(rows)=={'f9e':603,'09d':3710}[tag]:
        print('known bad accepted',[i for i in known[tag] if pose[i]])
    if args.reference:
        stable=list(map(json.loads,(args.reference/(tag+'.smooth')).read_text().splitlines()))
        ref=np.array([r['confirmed'] for r in stable])
        assert len(ref)==len(rows)
        print('Guard confirmed / common / only native / only Guard',ref.sum(),sum(ref&pose),sum(~ref&pose),sum(ref&~pose))
        if all(r[3]==1 for r in rows):
            with (args.reference/(tag+'.jsonl')).open() as src:
                camera=json.loads(src.readline())['camera']
            K=np.asarray(camera['K'])
            assert camera['provisional'] and not any(camera['distortion'])
            common=np.flatnonzero(ref & pose)
            points=np.full((2,len(rows),2),np.nan)
            for i in common:
                uv=K@rows[i][9:12]
                points[0,i]=stable[i]['points'][6]
                points[1,i]=uv[:2]/uv[2]
            if len(common):
                delta=points[0,common]-points[1,common]
                print('center discrepancy px p50/p95',np.percentile(np.linalg.norm(delta,axis=1),[50,95]))
            d=np.linalg.norm(np.diff(points,2,axis=1),axis=2)
            if np.isfinite(d).any():
                print('common triplets',np.isfinite(d[0]).sum(),'center d2 p50/p95 [Stable, native]',np.nanpercentile(d,[50,95],axis=1))
