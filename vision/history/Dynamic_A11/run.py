import argparse,json,glob,time
from dynamic import *
def run(path,tag,cache=None,weights=ROOT/'best.pt'):
    cap=cv.VideoCapture(path)
    if not cap.isOpened():raise ValueError(path)
    d=Detector(weights,cap.get(5),cache)
    with open(tag+'.jsonl','w') as out:
        i=0
        while True:
            ok,im=cap.read()
            if not ok:break
            start=time.perf_counter()
            p,state,score=d.step(im)
            if i==0:torch.set_num_threads(1)
            row=[state,score,p.tolist() if p is not None else None,d.box,d.cost,round((time.perf_counter()-start)*1000,2)]
            print(json.dumps(row),file=out,flush=True)
            if i%200==0:print(tag,i,flush=True)
            i+=1
    cap.release()
if __name__=='__main__':
    cv.setNumThreads(1);torch.set_num_threads(1)
    ap=argparse.ArgumentParser()
    ap.add_argument('--video')
    ap.add_argument('--name',default='result')
    ap.add_argument('--weights',default=str(ROOT/'best.pt'))
    a=ap.parse_args()
    if a.video:run(a.video,a.name,weights=a.weights)
    else:
        for tag in ['f9e','09d']:
            run(glob.glob('../../attachments/*/'+tag+'*.mp4')[0],tag,[json.loads(s) for s in open('../'+tag+'.jsonl')])
