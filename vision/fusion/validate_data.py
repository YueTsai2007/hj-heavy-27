from synthetic import *
from collections import Counter
rows=json.loads(Path('pilot/labels.json').read_text())
assert len(set(r['file'] for r in rows))==len(rows)
worst=0
counts=Counter()
for row in rows:
    y,p,r=np.deg2rad(row['angles'])
    R=cv.Rodrigues(np.array([0.,0.,r]))[0]@cv.Rodrigues(np.array([p,y,0.]))[0]@np.diag([1.,-1.,-1.])
    q=np.asarray(row['q'])
    space=xyz@R.T+[0,0,row['z']]
    a=space[:,:2]/space[:,2:]*row['span']*row['z']/147+q[6]
    worst=max(worst,np.linalg.norm(q-a,axis=1).max())
    assert np.isfinite(q).all() and np.all((q>=0)&(q<256))
    assert cv.imread('pilot/'+row['file']).shape==(256,256,3)
    counts[row['split']]+=1
assert worst<1e-4
print(counts,'max numerical reprojection discrepancy',worst,'occupancy patterns',len(set(r['bits'] for r in rows)))
print('visible distribution',Counter(sum(r['visible']) for r in rows))
