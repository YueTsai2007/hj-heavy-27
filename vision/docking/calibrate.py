"""Pinhole calibration from pattern images at the actual camera resolution."""
import numpy as np,cv2 as cv,json,glob,argparse
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('pattern')
    ap.add_argument('--cols',type=int,required=True)
    ap.add_argument('--rows',type=int,required=True)
    ap.add_argument('--square-mm',type=float,required=True)
    args=ap.parse_args()
    board=(args.cols,args.rows)
    xy=np.mgrid[:args.cols,:args.rows].T.reshape(-1,2)*args.square_mm
    obj=np.c_[xy,np.zeros(len(xy))].astype('f')
    corners=[];size=None
    for path in sorted(glob.glob(args.pattern)):
        a=cv.imread(path,0)
        if a is None:continue
        if size and a.shape[::-1]!=size:raise ValueError('Mixed image sizes')
        size=a.shape[::-1]
        ok,q=cv.findChessboardCornersSB(a,board)
        if ok:corners.append(q)
    if len(corners)<10:raise ValueError('Need 10 or more valid board views')
    rms,K,d,r,t=cv.calibrateCamera([obj]*len(corners),corners,size,None,None)
    print('views',len(corners),'RMS px',rms)
    with open('camera.fit.json','x') as f:json.dump(dict(size=size,K=K.tolist(),distortion=d.ravel().tolist(),rms=rms),f)
