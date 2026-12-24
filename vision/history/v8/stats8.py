import json,numpy as np
from edges8 import residual
from collections import Counter
def report(path):
 rows=json.load(open(path))
 errors=[]; counts=Counter();poses=0
 for i,row in enumerate(rows):
    if 'pts' not in row:
        counts['lost']+=1
        continue
    poses+=row['pose'] is not None
    counts[sum(bool(e) for e in row['sides'])]+=1
    for j,e in enumerate(row['sides']):
        if not e or len(e['check'])==0:continue
        a=np.array(e['check'])
        err=residual(np.array(row['pts']),j,a)
        errors.extend([(i,j,r) for r in err])
    if i==96:print('frame 96',np.round(row['pts'],1).tolist())
 print(path,counts,'pose',poses)
 if errors:
    data=np.array(errors)
    for segment in [data,data[data[:,0]>=72]]:
        print(len(segment),'median/p90',np.round(np.percentile(segment[:,2],[50,90]),2))
        print('edge medians',[round(float(np.median(segment[segment[:,1]==j,2])),2) for j in range(6)])
if __name__=='__main__':
 for name in ['res8','mask8','bg8']:report(name+'.json')
