"""Single-video demo of the dynamic tracker."""
import argparse
from pathlib import Path
from run import run
from render import render
from stats import analyze
import cv2 as cv
import torch

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--video',type=Path,required=True)
    parser.add_argument('--camera',type=Path)
    parser.add_argument('--mode',choices=['balanced','accurate','realtime'],default='balanced')
    parser.add_argument('--weights',type=Path,default=Path(__file__).with_name('best.pt'))
    parser.add_argument('--out',type=Path,default=Path('results'))
    parser.add_argument('--no-video',action='store_true')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    stem=str(args.out/args.video.stem)
    if Path(stem+'.mp4').resolve()==args.video.resolve():
        parser.error('Choose an output directory separate from the input.')
    run(str(args.video),stem,weights=str(args.weights),camera=args.camera,mode=args.mode)
    cap=cv.VideoCapture(str(args.video))
    analyze(stem,cap.get(5) or 30)
    cap.release()
    if not args.no_video:
        render(str(args.video),stem,stem+'.mp4')
    print('Saved:',stem)
if __name__=='__main__':main()
