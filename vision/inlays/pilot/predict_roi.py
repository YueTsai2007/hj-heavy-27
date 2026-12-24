"""python predict_roi.py path_to_cropped_image_or_video --conf 0.25"""
import argparse
from pathlib import Path
from ultralytics import YOLO

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', help='Cropped station ROI, approximately 2.5 times panel width')
    parser.add_argument('--conf', type=float, default=.25)
    args = parser.parse_args()
    model = YOLO(Path(__file__).with_name('inlay_seg.pt'))
    for result in model.predict(source=args.source, imgsz=192, conf=args.conf,
                                save=True, stream=True, save_txt=True, save_conf=True):
        print(result.path, len(result.boxes))
