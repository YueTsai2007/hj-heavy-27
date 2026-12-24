"""Export Guard-confirmed Guided measurements. Preserve every frame number."""
import json
from pathlib import Path
import sys
for tag in ('f9e','09d'):
    root=Path(sys.argv[1])
    with (root/(tag+'.jsonl')).open() as raw, (root/(tag+'.smooth')).open() as gate, open(tag+'.obs','w') as out:
        for i,(a,b) in enumerate(zip(raw,gate,strict=True)):
            r,g=json.loads(a),json.loads(b)
            assert i==r['frame']==g['frame']
            if i==0:
                c=r['camera']
                k=c['K']
                print(k[0][0],k[1][1],k[0][2],k[1][2],*c['distortion'],file=out)
            pts=r['guided_points'] if g['confirmed'] else []
            print(i,*(v for p in pts for v in p),file=out)
