from confirm import Confirmation
import numpy as np,json,itertools,csv
from pathlib import Path
def spans(values):
    for status,g in itertools.groupby(range(len(values)),key=values.__getitem__):
        ii=list(g)
        yield status,ii[0],ii[-1]
def analyze(tag,fps=30):
    path=Path(tag+'.jsonl')
    if not path.exists():return
    rows=[json.loads(s) for s in path.read_text().splitlines()]
    print(tag,len(rows))
    if not rows:return
    gate=Confirmation()
    flags=[gate.update(r[0]) for r in rows]
    with open(tag+'.csv','w') as fp:
        out=csv.writer(fp)
        out.writerow('frame time state accepted_score roi_x roi_y roi_width roi_height searches'.split()+[k+str(i) for i in range(7) for k in 'xy']+['confirmed','edge_count','edge_weight','tx_mm','ty_mm','tz_mm','rx','ry','rz','rmse_px'])
        for i,(state,conf,p,box,n,ms,edges,weight,*pose) in enumerate(rows):
            out.writerow([i,i/fps,state,conf,*box,n,*([None]*14 if p is None else np.array(p).flatten()),int(flags[i]),edges,weight,*(pose[0] if pose and pose[0] else [None]*7)])
    if tag not in ("f9e","09d"):return
    use=[r[2] is not None for r in rows]
    for s,l,h in spans(use):
        if s and (h-l>=10 or l<210 or l>=1900):print('out',l,h)
    for a,b in ([(0,209),(250,559),(267,519),(310,336),(337,519),(520,559),(570,602)] if tag=='f9e' else [(0,349),(370,1819),(392,424),(370,899),(900,1599),(1600,1819),(1900,3709)]):
        z=rows[a:b+1]
        if not z:continue
        valid=use[a:b+1]
        longest=max([0]+[h-l+1 for s,l,h in spans(valid) if not s])
        flow=sum(r[0]=='FLOW_ONLY' for r in z)
        print(a,b,len(z),sum(valid),flow,longest,sum(flags[a:b+1]),*[sum(r[0]==k for r in z) for k in ("RECOVER","TEMPLATE")])
if __name__=='__main__':
    for tag in ['f9e','09d']:analyze(tag)
