"""Train the station's seven-keypoint front-face YOLO11n Pose model on CPU."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1:
        parser.error("--epochs and --threads must be positive")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(args.out.resolve().parent / ".ultralytics"))
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    import cv2
    import torch
    import yaml
    from ultralytics import YOLO

    dataset = (args.dataset / "data.yaml").resolve()
    schema = yaml.safe_load(dataset.read_text())
    if schema.get("kpt_shape") != [7, 3]:
        parser.error("Expected kpt_shape: [7, 3] in data.yaml")
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    YOLO(str(args.weights.resolve()), task="pose").train(
        data=str(dataset), device="cpu", imgsz=416, batch=4,
        epochs=args.epochs, patience=5, workers=0, cache=False, amp=False,
        project=str(args.out.resolve().parent), name=args.out.name, exist_ok=False,
        seed=4107, fliplr=0., flipud=0., mosaic=0., pose=12., plots=False,
    )


if __name__ == "__main__":
    main()
