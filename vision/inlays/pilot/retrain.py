"""Run with the unpacked Inlays_Arena_2000 dataset directory as argument."""
from pathlib import Path
import sys
import shutil
import torch
from ultralytics import YOLO

if __name__ == '__main__':
    torch.set_num_threads(2)
    root = Path(sys.argv[1]).resolve()
    folder = root / 'pilot_segmentation'
    shutil.copytree(root / 'images', folder / 'images', dirs_exist_ok=True)
    shutil.copytree(root / 'polygons', folder / 'labels', dirs_exist_ok=True)
    shutil.copyfile(root / 'data.yaml', folder / 'data.yaml')
    YOLO('yolo26n-seg.pt').train(
        data=str(folder / 'data.yaml'), imgsz=192, epochs=5, fraction=.25,
        batch=8, workers=0, device='cpu', freeze=10, optimizer='AdamW',
        lr0=.002, warmup_epochs=.5, mosaic=0, scale=.12, translate=.04,
        mask_ratio=2, plots=False, name='pilot', seed=26)
