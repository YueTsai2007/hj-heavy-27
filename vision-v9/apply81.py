"""Add optional veto to V8. Never promote a rejected pose or fill gaps."""
from region81 import *
THRESHOLD=-.01608293
def check(gray,projection):
    scores=evidence(gray,offsets(projection))
    return float(scores[0]-max(scores[1:]))>=THRESHOLD
def export(k):
    with gzip.open(k+'8final.csv.gz','rt') as source_file:
        rows=list(csv.DictReader(source_file))
    margins={int(r[0]):r[1] for r in read(k,'81.csv.gz')}
    reject=[]
    with gzip.open(k+'81final.csv.gz','wt') as out:
        w=csv.DictWriter(out,fieldnames=[*rows[0],'v8_state','region_margin','region_check']);w.writeheader()
        for i,r in enumerate(rows):
            assert i==int(r['frame'])
            r['v8_state']=r['state']
            required=r['state']=='TRACK' or r['source']=='recover'
            assert required==(i in margins)
            if required:
                r['region_margin']=margins[i]
                if margins[i]<THRESHOLD:
                    r['state']='DEGRADED';r['region_check']='conflict';reject.append(i)
                else:r['region_check']='pass'
            else:r['region_check']='not_tested'
            w.writerow(r)
    print(k,'frames',len(rows),'conflicts',reject)
if __name__=='__main__':
    for k in ['f9e','09d']:export(k)
