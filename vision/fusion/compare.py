import csv,json,cv2 as cv,numpy as np
from stabilize import XY
from confirm import Confirmation
from pathlib import Path
def data(file):
    gate=Confirmation()
    for line in open(file):
        t,s,p,*_=json.loads(line)
        yield t,np.array(p) if p else np.full((7,2),np.nan),gate.update(t)
for tag,old in [('f9e','previous'),('09d','previous09d')]:
    base=list(csv.DictReader(open(old+'.csv')))
    previous=np.array([[[float(r[a+str(i)] or 'nan') for a in 'xy'] for i in range(7)] for r in base])
    if not Path(tag+'_cad.jsonl').exists():continue
    for name in [tag,tag+'_cad']:
        states,p,flags=zip(*data(name+'.jsonl'))
        p=np.array(p)
        assert len(p)==len(previous)
        valid=np.isfinite(p[:,6,0])
        delta=np.linalg.norm(np.diff(p[:,6],2,axis=0),axis=1)
        print(name,len(p),'valid/confirmed/coast',sum(valid),sum(flags),states.count('COAST'),'median,p95 d2',np.nanpercentile(delta,[50,95]))
        for a,b in ([(0,209),(520,559),(570,602)] if tag=='f9e' else [(370,1819),(1900,3709)]):
            print(a,b,'valid/confirmed/coast',sum(valid[a:b+1]),sum(flags[a:b+1]),states[a:b+1].count('COAST'))
        if tag=='f9e':
            errors=[]
            for i,ref in json.load(open('reference.json')).items():
                if int(i) in (354,450):continue
                h=np.asarray(ref)
                r=np.vstack([h,cv.perspectiveTransform(XY[None],cv.findHomography(XY[:6],h)[0])[0,6]])
                errors.append(np.linalg.norm(p[int(i)]-r,axis=1))
            e=np.array(errors)
            print('center/outer median+p95',np.percentile(e[:,6],[50,95]),np.percentile(e[:,:6],[50,95]))
            if name==tag:
                img=np.full((240,570,3),245,np.uint8)
                for j,row in enumerate(e):
                    for k,val in enumerate((row[6],np.median(row[:6]))):
                        x=50+j*73+20*k
                        cv.rectangle(img,(x,200),(x+16,200-int(val*15)),[(110,148,20),(23,125,220)][k],-1)
                    cv.putText(img,str(366+12*j),(x-18,222),0,.46,(60,60,60),1)
                cv.putText(img,'Center (green) / median corners (orange) | 15 px per px',(12,22),0,.53,(45,45,45),1)
                cv.imwrite('error.jpg',img)
