from run import StationTracker,cv,torch
import numpy as np,argparse,csv
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--video',default='benchmark.mp4')
    ap.add_argument('--weights',default='best.pt')
    ap.add_argument('--mode',default='balanced')
    ap.add_argument('--out',default='times.csv')
    a=ap.parse_args()
    cv.setNumThreads(1);torch.set_num_threads(1)
    cap=cv.VideoCapture(a.video)
    t=StationTracker((int(cap.get(3)),int(cap.get(4))),cap.get(5),weights=a.weights,mode=a.mode)
    times=[]
    with open(a.out,'w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['frame','latency_ms','state','confirmed','x','y'])
        while True:
            ok,im=cap.read()
            if not ok:break
            r=t.step(im)
            if not times:torch.set_num_threads(1)
            wr.writerow([len(times),r['ms'],r['state'],int(r['confirmed']),*(r['points'][6] if r['points'] is not None else [None,None])])
            times.append(r['ms'])
    if len(times)>5:print(a.mode,len(times),np.percentile(times[5:],[50,95]))
