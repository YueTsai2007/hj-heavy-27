"""取矿站中央七点 YOLO26n-Pose 训练。安装 ultralytics==8.4.234 后运行 python train.py。"""
import argparse
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def locate(relative, fallback):
    # 兼容解压后的独立数据包和项目工作区。
    for base in (HERE, Path.cwd(), HERE / 'station_face7', Path.cwd() / 'station_face7'):
        candidate = base / relative
        if candidate.is_file():
            return candidate.resolve()
    return fallback if fallback.is_file() else Path(relative)


def check_labels(data):
    import yaml

    cfg = yaml.safe_load(data.read_text(encoding='utf-8'))
    if cfg.get('kpt_shape') != [7, 3] or len(cfg.get('names', [])) != 1:
        raise ValueError('需要单类别、kpt_shape 为 [7, 3] 的数据集')
    root = data.parent / (cfg.get('path') or '.')
    for split in ('train', 'val'):
        images = root / cfg[split]
        labels = images.parent.parent / 'labels' / images.name
        files = sorted(images.glob('*.jpg'))
        if not files or {f.stem for f in files} != {f.stem for f in labels.glob('*.txt')}:
            raise ValueError(f'{images} 图片为空或与标签不匹配')
        for image in files:
            label = labels / (image.stem + '.txt')
            row = label.read_text(encoding='utf-8').strip()
            values = list(map(float, row.split()))
            if '\n' in row or len(values) != 26 or values[0] != 0:
                raise ValueError(f'{label} 应为一行单目标七点标签')
            if not all(0 <= x <= 1 for x in values[1:5]) or min(values[3:5]) <= 0:
                raise ValueError(f'{label} 检测框无效')
            for j in range(5, 26, 3):
                x, y, v = values[j:j+3]
                if not (0 <= x <= 1 and 0 <= y <= 1 and v in (0, 1, 2)):
                    raise ValueError(f'{label} 关键点无效')
        print(f'{split} 共 {len(files)} 张，标签检查通过')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scratch = HERE.parent / 'scratch'
    parser.add_argument('--data', type=Path, default=locate('data.yaml', scratch/'arena2000/station_face7/data.yaml'))
    parser.add_argument('--weights', default=str(locate('yolo26n-pose.pt', scratch/'station_yolo/yolo26n-pose.pt')))
    parser.add_argument('--device', default='0', help='CPU 用 cpu，第一张 NVIDIA 显卡用 0')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--imgsz', type=int, default=512)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--out', type=Path, default=HERE/'runs/pose/station_face7')
    parser.add_argument('--check', action='store_true', help='只检查数据，不训练或下载权重')
    parser.add_argument('--resume', type=Path, help='从中断的 last.pt 继续，沿用检查点的训练配置')
    args = parser.parse_args()
    if min(args.epochs, args.imgsz, args.batch, args.threads) < 1:
        parser.error('epochs、imgsz、batch、threads 必须为正数')
    data = args.data.expanduser().resolve()
    if data.is_dir():
        data /= 'data.yaml'
    if not data.is_file():
        parser.error('请用 --data 指定解压后的 data.yaml')
    check_labels(data)
    if args.check:
        return

    os.environ['OMP_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = str(args.threads)
    import torch
    from importlib.metadata import version
    if tuple(map(int, version("ultralytics").split(".")[:2])) < (8, 4):
        parser.error("YOLO26 请先运行 python -m pip install ultralytics==8.4.234")
    from ultralytics import YOLO

    torch.set_num_threads(args.threads)
    if args.device == '0' and not torch.cuda.is_available():
        parser.error('未检测到 CUDA，请检查显卡驱动和 PyTorch CUDA 版本，或显式使用 --device cpu')
    if args.resume and not args.resume.is_file():
        parser.error('找不到续训检查点')
    model = YOLO(str(args.resume or args.weights))
    if model.task != 'pose':
        parser.error('请使用 Pose 权重')
    if args.resume:
        model.train(resume=True, device=args.device, data=str(data))
    else:
        out = args.out.resolve()
        # 三条凸棱有方向性，保持原始点序。限制裁切与拼接，保留完整前盖。
        model.train(
            data=str(data), device=args.device, epochs=args.epochs, imgsz=args.imgsz,
            batch=args.batch, workers=0, cache=False, amp=args.device != 'cpu',
            project=str(out.parent), name=out.name, exist_ok=False, seed=4107,
            patience=10, val=True, save=True, plots=True, rect=True,
            fliplr=0.0, flipud=0.0, mosaic=0.0, mixup=0.0, close_mosaic=0,
            translate=0.025, scale=0.08, hsv_h=0.01, hsv_s=0.25, hsv_v=0.25,
        )
    print('最佳权重', model.trainer.best)


if __name__ == '__main__':
    main()
