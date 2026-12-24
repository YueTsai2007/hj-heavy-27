"""Two-stage training of the seven-point station detector."""
import argparse
from pathlib import Path
import os
import multiprocessing
import torch
import yaml
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset
from audit import audit

ROOT = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='0')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--weights', type=Path, default=ROOT/'stage2.pt')
    p.add_argument('--epochs1', type=int, default=20)
    p.add_argument('--epochs2', type=int, default=0)
    p.add_argument('--check', action='store_true', help='Validate files without training')
    p.add_argument('--no-amp', action='store_true')
    args = p.parse_args()
    weights = args.weights.resolve()
    os.chdir(ROOT)
    if min(args.epochs1,args.epochs2)<0 or not args.epochs1+args.epochs2:
        p.error('Choose at least one stage.')
    if not args.check and args.device!='cpu' and not torch.cuda.is_available():
        p.error('CUDA unavailable. Install CUDA-enabled PyTorch or specify --device cpu.')
    if not weights.is_file():
        raise FileNotFoundError(weights)
    audit()
    cfg = yaml.safe_load((ROOT/'data/data.yaml').read_text(encoding='utf8'))
    cfg['path'] = (ROOT/'data').as_posix()
    local = ROOT/'station.local.yaml'
    local.write_text(yaml.safe_dump(cfg),encoding='utf8')
    check_det_dataset(str(local),autodownload=False)
    model = YOLO(str(weights))
    if model.task!='pose' or list(model.model.model[-1].kpt_shape)!=[7,3]:
        raise ValueError('Expected a seven-keypoint pose model.')
    print('Ready:',weights,'CUDA:',torch.cuda.is_available())
    if args.check:
        return
    for name,epochs,size,lr in [('stage1',args.epochs1,768,.00012),('stage2',args.epochs2,960,.0001)]:
        if not epochs:
            continue
        model = YOLO(str(weights))
        model.train(data=str(local),project=str(ROOT/'runs'),name=name,
                    epochs=epochs,imgsz=size,batch=args.batch,device=args.device,
                    workers=args.workers,amp=not args.no_amp and args.device!='cpu',
                    patience=8,optimizer='AdamW',lr0=lr,lrf=.01,warmup_epochs=3,
                    freeze=0,rect=True,mosaic=0,close_mosaic=0,fliplr=0,flipud=0,
                    scale=0,translate=0,hsv_v=.08,hsv_s=.15,hsv_h=.01,
                    save_period=5,seed=26,plots=True)
        weights = Path(model.trainer.best).resolve()
        if not weights.is_file():
            raise FileNotFoundError(weights)
        (ROOT/'latest.txt').write_text(str(weights.relative_to(ROOT)),encoding='utf8')
        print('Best:',weights)

if __name__=='__main__':
    multiprocessing.freeze_support()
    main()
