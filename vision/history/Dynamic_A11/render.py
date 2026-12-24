from confirm import Confirmation
from pathlib import Path
import cv2 as cv,numpy as np,json,subprocess,sys,csv,glob
cv.setNumThreads(1)
def render(src,name,out,baseline=None):
    cap=cv.VideoCapture(src)
    rows=[json.loads(s) for s in open(name+'.jsonl')]
    if baseline:
        with open(baseline) as f:old=list(csv.DictReader(f))
    w,h=map(int,[cap.get(3),cap.get(4)])
    enc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h+48}','-r',str(cap.get(5)),'-i','-','-i',src,'-map','0:v','-map','1:a?','-c:a','aac','-c:v','libx264','-threads','1','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',out],stdin=subprocess.PIPE)
    gate=Confirmation()
    snaps=[]
    for i,(state,score,p,box,n,_) in enumerate(rows):
        ok,f=cap.read();assert ok
        confirmed=gate.update(state)
        x,y,b,t=box
        if state not in ['VERIFY','LOST']:cv.rectangle(f,(x,y),(x+b-1,y+t-1),(175,139,65),1)
        if baseline and old[i]['stable_x0']:
            q=np.int32([[float(old[i][f'stable_{k}{j}']) for k in 'xy'] for j in range(7)])
            cv.polylines(f,[q[:6]],True,(255,120,212),1,16)
        if p is not None:
            q=np.int32(np.rint(p));cv.polylines(f,[q[:6]],True,(0,212,255),2,16)
            cv.circle(f,q[6],4,(50,250,100),-1,16)
        f=cv.copyMakeBorder(f,48,0,0,0,0,value=(32,24,19))
        for left,label,col in [(14,f'#{i:04}',(240,240,240)),(155,('FULL' if name=='f9e' else 'FIXED ROI') if baseline else '',(255,120,212)),(350,'DYNAMIC ROI',(0,212,255)),(575,'CONFIRMED' if confirmed else state,(193,248,214)),(800,f'{score:.2f}' if score else '',(232,232,232))]:
            cv.putText(f,label,(left,32),0,.72,col,2,16)
        enc.stdin.write(f.tobytes())
        ids=[318,430,490,540] if name=='f9e' else [430,900,1690,3485]
        if i in ids:snaps.append(cv.resize(f,(520,270)))
    assert not cap.read()[0]
    enc.stdin.close();assert enc.wait()==0
    if len(snaps)==4:cv.imwrite(name+'.jpg',np.vstack([np.hstack(snaps[:2]),np.hstack(snaps[2:])]))
if __name__=='__main__':
    if len(sys.argv)>1:render(sys.argv[1],'result','result.mp4')
    else:
        for tag,old in [('f9e','f9e'),('09d','roi')]:
            render(glob.glob('../../attachments/*/'+tag+'*.mp4')[0],tag,'../../scratch/real26/dynamic_'+tag+'.mp4','../'+old+'.csv')
