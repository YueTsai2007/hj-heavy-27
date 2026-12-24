"""Run a split by condition without modifying training files."""
import argparse,json
from pathlib import Path
import numpy as np
from ultralytics import YOLO

def main():
    root=Path(__file__).resolve().parent
    p=argparse.ArgumentParser()
    p.add_argument('--weights',type=Path)
    p.add_argument('--split',choices=['val','test'],default='val')
    p.add_argument('--conf',type=float,default=.25)
    p.add_argument('--imgsz',type=int,default=768)
    a=p.parse_args()
    latest=root/'latest.txt'
    weights=a.weights or root/(latest.read_text(encoding='utf8').strip() if latest.exists() else 'stage2.pt')
    print('weights',weights)
    net=YOLO(str(weights))
    groups={}
    for v in json.loads((root/'data/audit.json').read_text()):
        if v['split']!=a.split:continue
        path=root/'data/images'/a.split/(str(v['index'])+'.jpg')
        res=net.predict(str(path),imgsz=a.imgsz,verbose=False,conf=a.conf,max_det=5)[0]
        tags=[v['group']]
        if 'points' not in v:
            groups.setdefault(v['group'],[]).append(bool(len(res)))
            continue
        if v.get('hidden'):tags.append('occluded')
        if v.get('cyan'):tags.append('cyan')
        if len(res):
            xy=np.array([p['pixel'] for p in v['points']])
            err=np.linalg.norm(res.keypoints.xy[0].cpu().numpy()-xy,axis=1)
            entry=[err[6],np.median(err[:6]),err[6]<=.05*np.ptp(xy[:,0])]
        else:entry=[np.nan,np.nan,False]
        for tag in tags:groups.setdefault(tag,[]).append(entry)
    for key,values in groups.items():
        if key in ['empty','hard_negative']:
            print(key,'false positive frames',sum(values),'/',len(values))
        else:
            e=np.asarray(values)
            print(key,'hits',np.isfinite(e[:,0]).sum(),'/',len(e),'median center/outer px',np.nanmedian(e[:,:2],axis=0),'center within 5% width (incl. misses)',round(e[:,2].mean(),3))
if __name__=='__main__':main()
