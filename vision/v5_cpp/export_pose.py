"""Export the one-class, seven-keypoint YOLO head before NMS."""
from pathlib import Path
import argparse
import torch
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument('--weights', type=Path, default=Path(__file__).resolve().parents[1]/'fusion/best.pt')
parser.add_argument('--size', type=int, default=320)
parser.add_argument('--out', type=Path, default=Path('station.onnx'))
args = parser.parse_args()
if args.size < 128 or args.size % 32:
    parser.error('Choose a multiple of 32 >= 128')
net = YOLO(str(args.weights)).model.cpu().float().eval()
net.fuse()
head = net.model[-1]
if head.nc != 1 or list(head.kpt_shape) != [7,3] or getattr(net,'end2end',False):
    raise ValueError('Expected single-class 7x3 non-end2end pose model')
head.export,head.format,head.dynamic = True,'onnx',False
image = torch.zeros(1,3,args.size,args.size)
with torch.no_grad():
    output = net(image)
    print('output',output.shape)
    assert output.ndim==3 and output.shape[:2]==(1,26)
    torch.onnx.export(net,image,str(args.out),opset_version=17,dynamo=False,
                      input_names=['images'],output_names=['poses'])
