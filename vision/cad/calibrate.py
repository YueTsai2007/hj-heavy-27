"""Camera intrinsics from checkerboards, using a separate held-out view."""
from pathlib import Path
import cv2 as cv,numpy as np,json,argparse
def fit(obj,img,size):
    if len(obj)<10:raise ValueError('Need >=10 usable checkerboard views including an independent test pose')
    rms,K,d,_,_=cv.calibrateCamera(obj[:-1],img[:-1],size,None,None)
    ok,r,t=cv.solvePnP(obj[-1],img[-1],K,d)
    if not ok or not np.isfinite(K).all() or not np.isfinite(d).all():raise ValueError('invalid calibration')
    residual=cv.projectPoints(obj[-1],r,t,K,d)[0]-img[-1]
    return dict(size=size,K=K.tolist(),dist=d.ravel().tolist(),train_rms=float(rms),test_rms=float(np.sqrt(np.mean(np.sum(residual**2,axis=-1)))))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--grid',type=int,nargs=2,default=[9,6])
    parser.add_argument('--square-mm',type=float,required=True)
    args=parser.parse_args()
    grid=tuple(args.grid)
    board=np.zeros((np.prod(grid),3),'f')
    board[:,:2]=np.indices(grid).T.reshape(-1,2)*args.square_mm
    imgs=[];size=None;files=[]
    for path in sorted(args.folder.iterdir()):
        g=cv.imread(str(path),0)
        if g is None:continue
        if size and size!=g.shape[::-1]:raise ValueError('Inconsistent resolution')
        size=g.shape[::-1]
        ok,pts=cv.findChessboardCornersSB(g,grid)
        if ok:imgs.append(pts);files.append(path.name)
    result=fit([board]*len(imgs),imgs,size)
    result['views']=files
    print(result)
    Path('camera.json').write_text(json.dumps(result,indent=2))
