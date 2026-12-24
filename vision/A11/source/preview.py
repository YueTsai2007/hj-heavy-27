import cv2 as cv,json
import numpy as np
from pathlib import Path
rows=json.load(open('data/audit.json'))
def read(v):
    return cv.imread('data/images/%s/%s.jpg'%(v['split'],v['index']))
def sheet(vs,out):
    tiles=[]
    for v in vs:
        im=read(v)
        small=cv.resize(im,(540,250),interpolation=cv.INTER_AREA)
        if 'points' in v:
            p=np.array([x['pixel'] for x in v['points']])
            size=int(np.ptp(p,axis=0).max()*1.46)
            detail=cv.resize(cv.getRectSubPix(im,(size,size),tuple(p[6]-.5)),(250,250))
            for j,q in enumerate((p-p[6])*250/size+124.5):
                color=(20,60,255) if j in v['hidden'] else ((60,245,85) if j==6 else (20,225,255))
                pt=tuple(np.rint(q).astype(int))
                cv.circle(detail,pt,5,(9,10,12),-1,16)
                cv.circle(detail,pt,3,color,-1,16)
        else:
            detail=np.full((250,250,3),[30,25,22],'uint8')
            cv.putText(detail,'NO STATION',(28,130),0,.88,(183,190,197),1,16)
        tile=cv.copyMakeBorder(np.hstack([small,detail]),35,5,5,5,0,value=(30,25,22))
        text=f"{v['group'].upper()}     #{v['index']}     {v['split']}"
        if 'points' in v:text+=f"     {v['yaw']:+.0f} deg     {len(v['installed'])} units"
        cv.putText(tile,text,(12,23),0,.56,(238,238,238),1,16)
        tiles.append(tile)
    cv.imwrite(out,np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,len(tiles),2)]))
pick=[]
for group,condition in [('close',lambda v:len(v['installed'])==6 and v['hidden']),('close',lambda v:abs(v['yaw'])>31),('close',lambda v:v['profile']=='dim'),('close',lambda v:v['blur_px']>=8),('composite',lambda v:v['cyan'] and v['hidden']),('composite',lambda v:not v['cyan'] and len(v['installed'])==6),('composite',lambda v:len(v['installed'])==0),('composite',lambda v:v['split']=='val'),('cad',lambda v:v['hidden']),('cad',lambda v:v['yaw']<-35),('empty',lambda v:v['split']=='train'),('hard_negative',lambda v:v['split']=='train')]:
    pick.append(next(v for v in rows if v['group']==group and condition(v) and v not in pick))
sheet(pick,'A11.jpg')
