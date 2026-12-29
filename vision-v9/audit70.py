from bridge70 import *
import glob
tiles=[]
for k in ['f9e','09d']:
    camera(k);install(extent())
    cap=cv.VideoCapture(glob.glob(sys.argv[1]+'/*/'+k+'*.mp4')[0])
    for r in np.atleast_2d(read(k,'70-gap.csv')):
        i=int(r[0]);cap.set(1,i);ok,im=cap.read();assert ok
        q=m.project(r[5:]);s=int(norm(q[30]-q[33])*1.05)
        crop=cv.getRectSubPix(im,(2*s,2*s),tuple(q[36]))
        tile=cv.resize(crop,(260,260));overlay=tile.copy()
        pts=np.rint((q-q[36])*130/s+129.5).astype('i')
        color=(110,240,90) if r[4] else (50,100,255)
        for ids in [*slots,np.arange(30,36)]:cv.polylines(overlay,[pts[ids]],True,color,1,cv.LINE_AA)
        row=np.hstack([tile,overlay]);cv.rectangle(row,(0,0),(519,21),(0,0,0),-1)
        cv.putText(row,'%s #%d   %s   margin %+.2f'%(k,i,'PREDICTED' if r[4] else 'REJECTED',r[3]),(6,16),0,.5,color,1,cv.LINE_AA)
        tiles.append(row)
    cap.release()
assert cv.imwrite('audit70.jpg',np.vstack(tiles),[1,82])
