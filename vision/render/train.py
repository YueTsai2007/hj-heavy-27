"""Run from the extracted dataset. Detection by default, optional segmentation."""
from pathlib import Path
import argparse,torch
from ultralytics import YOLO
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=80)
    parser.add_argument('--device',default='0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch',type=int,default=16)
    parser.add_argument('--weights')
    parser.add_argument('--seg',action='store_true')
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    task='segment' if args.seg else 'detect'
    if args.seg:
        import shutil
        folder=root/'segmentation'
        if not folder.exists():
            shutil.copytree(root/'images',folder/'images')
            shutil.copytree(root/'polygons',folder/'labels')
            shutil.copyfile(root/'data.yaml',folder/'data.yaml')
        root=folder
    model=YOLO(args.weights or ('yolo26n-seg.pt' if args.seg else 'yolo26n.pt'))
    model.train(data=str(root/'data.yaml'),imgsz=448,epochs=args.epochs,batch=args.batch,
                device=args.device,workers=2,mosaic=.1,close_mosaic=10,
                degrees=4,translate=.04,scale=.15,fliplr=.5,hsv_h=.008,hsv_s=.2,hsv_v=.18,
                name='inlay_'+task,seed=26,patience=18)
