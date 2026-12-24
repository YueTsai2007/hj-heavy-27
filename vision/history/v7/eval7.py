from v7 import *
for method in ('full','raw','log'):run('test.mp4','best.json',method+'.json',method=method)
run('test.mp4','masked7.json','masked_results.json',True)
run('empty.mp4','negcache.json','bg7.json')
a,b=[json.load(open(k+'.json')) for k in ('full','masked_results')]
e=[np.linalg.norm(np.array(x['pts'][6])-y['pts'][6]) for x,y in zip(a,b) if 'pts' in x and 'pts' in y]
print('paired',len(e),'median p95 max',np.percentile(e,[50,95,100]))
for name in ('raw','log','full'):
 q=[r['quality'][:2] for r in json.load(open(name+'.json')) if 'quality' in r]
 print(name,'ridge contrast',np.median(q,axis=0))
