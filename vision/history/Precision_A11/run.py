from align import Precision
from recover import Recovery
import argparse,json,glob,time
from dynamic import *
def run(path,tag,cache=None,weights=ROOT/'best.pt'):
    cap=cv.VideoCapture(path)
    if not cap.isOpened():raise ValueError(path)
    d=Detector(weights,cap.get(5),cache)
    rec=Recovery(d,cap.get(5))
    precision=Precision(cap.get(5))
    with open(tag+'.jsonl','w') as out:
        i=0
        while True:
            ok,im=cap.read()
            if not ok:break
            start=time.perf_counter()
            p,state,score=d.step(im)
            p,state,score,box=rec.step(im,p,state,score,d.box)
            p=precision.step(im,p)
            if i==0:torch.set_num_threads(1)
            row=[state,score,p.tolist() if p is not None else None,box,d.cost,round((time.perf_counter()-start)*1000,2)]
            print(json.dumps(row),file=out,flush=True)
            if i%200==0:print(tag,i,flush=True)
            i+=1
    cap.release()
