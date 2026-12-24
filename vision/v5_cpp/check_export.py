"""Numerical check on synthetic inputs, plus optional BGR image crops."""
import argparse
from pathlib import Path
import cv2 as cv
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

parser=argparse.ArgumentParser()
parser.add_argument('onnx',type=Path)
parser.add_argument('images',nargs='*')
parser.add_argument('--weights',type=Path,default=Path(__file__).resolve().parents[1]/'fusion/best.pt')
args=parser.parse_args()
opts=ort.SessionOptions()
opts.intra_op_num_threads=1
session=ort.InferenceSession(str(args.onnx),opts,providers=['CPUExecutionProvider'])
image=session.get_inputs()[0]
size=image.shape[-1]
net=YOLO(str(args.weights)).model.cpu().float().eval()
net.fuse()
head=net.model[-1]
head.export,head.format,head.dynamic=True,'onnx',False
rng=np.random.default_rng(26)
for path in [None,*args.images]:
    bgr=cv.imread(path) if path else rng.integers(0,256,(size,size,3),np.uint8)
    if bgr is None:
        raise FileNotFoundError(path)
    tensor=np.ascontiguousarray(cv.resize(bgr,(size,size))[:,:,::-1].transpose(2,0,1)[None],dtype=np.float32)/255
    with torch.inference_mode():
        expected=net(torch.from_numpy(tensor)).numpy()
    actual=session.run(None,{image.name:tensor})[0]
    peak=expected[0,4].argmax()
    np.testing.assert_allclose(actual[:,4],expected[:,4],atol=1e-4,rtol=1e-4)
    xy=np.array([5+3*i+j for i in range(7) for j in range(2)])
    diff=np.max(np.abs(actual[0,xy,peak]-expected[0,xy,peak]))
    print(path or 'random',float(actual[0,4,peak]),'max keypoint deviation (input pixels)',diff)
    if diff>.01:
        raise ValueError('Keypoint deviation exceeds 0.01 px')
