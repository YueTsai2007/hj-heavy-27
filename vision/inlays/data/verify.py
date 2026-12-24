from pathlib import Path
import hashlib,json,cv2 as cv,numpy as np
from collections import Counter
def verify(read):
    rows=json.loads(read('views.json'))
    counts=Counter()
    unique=set()
    numbers=Counter()
    for row in rows:
        path=row['split']+'/'+row['name']
        b=read('images/'+path+'.jpg')
        unique.add(hashlib.sha256(b).digest())
        assert cv.imdecode(np.frombuffer(b,'u1'),1).shape==(448,448,3)
        boxes=read('labels/'+path+'.txt').decode().strip().splitlines()
        polys=read('polygons/'+path+'.txt').decode().strip().splitlines()
        assert 1<=len(boxes)==len(polys)==len(set(row['ids']))<=6
        for box,poly in zip(boxes,polys):
            cls,x,y,w,h=map(float,box.split())
            assert cls==0 and w>0 and h>0 and poly.startswith('0 ')
            a=np.array([x-w/2,y-h/2]);z=np.array([x+w/2,y+h/2])
            pts=np.array(list(map(float,poly.split()[1:]))).reshape(-1,2)
            assert np.all(a>=-1e-6) and np.all(z<=1.000001)
            assert len(pts)>=3 and np.all((pts>=a-1e-6)&(pts<=z+1e-6))
            assert abs(cv.contourArea(pts.astype('f')))>0
        counts[row['split']]+=1
        numbers[len(boxes)]+=1
    assert len(unique)==len(rows)==2000
    print(counts,numbers,'total instances',sum(k*v for k,v in numbers.items()))
if __name__=='__main__':verify(lambda p:(Path(__file__).resolve().parent/p).read_bytes())
