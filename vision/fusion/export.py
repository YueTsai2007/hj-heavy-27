import argparse
from ultralytics import YOLO
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--format',choices=['onnx','engine','openvino'],default='onnx')
    p.add_argument('--weights',default='best.pt')
    args=p.parse_args()
    gpu=args.format=='engine'
    YOLO(args.weights).export(format=args.format,imgsz=768,dynamic=True,batch=1,device=0 if gpu else 'cpu',half=gpu)
