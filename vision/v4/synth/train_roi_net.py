"""Train the lightweight Stage-2 ROIRefinerNet purely on domain-randomized CAD renders."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Dict

import cv2 as cv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from vision.v4.roi_net import (
    DEFAULT_ROI_WEIGHTS,
    OUT_SIZE,
    ROI_SIZE,
    ROIRefinerNet,
    count_parameters,
)
from vision.v4.synth.generate import DEFAULT_CACHE_DIR


def augment_occlusion(im: np.ndarray) -> None:
    """Change illumination and occlusion without moving the CAD targets."""
    h, w = im.shape[:2]
    if np.random.rand() < 0.35:
        theta = np.random.uniform(0, 2 * np.pi)
        y, x = np.ogrid[-0.5:0.5:complex(h), -0.5:0.5:complex(w)]
        gradient = x * np.cos(theta) + y * np.sin(theta)
        im *= (1 - np.random.uniform(0.2, 0.65) * np.clip(gradient + 0.5, 0, 1))[..., None]
    if np.random.rand() < 0.25:
        x, y = np.random.randint([w, h])
        corner = (int(np.random.choice([0, w])), int(np.random.choice([0, h])))
        color = np.random.uniform(0, 0.8, 3).tolist()
        cv.line(im, corner, (int(x), int(y)), color, int(np.random.randint(4, 19)))
    if np.random.rand() < 0.30:
        x, y = np.random.randint([w // 2, h // 2])
        color = (1.0, 0.95, 0.15) if np.random.rand() < 0.5 else (0.95, 0.95, 0.95)
        cv.rectangle(im, (x, y), (x + w // 2, y + h // 2), color, 1)


class SynthROIDataset(Dataset):
    def __init__(self, npz_path: Path, augment: bool = False):
        data = np.load(npz_path)
        self.images = data["images"]  # (N, 192, 192, 3) uint8 BGR
        self.masks = data["masks"]  # (N, 7, 48, 48) uint8
        self.keypoints = data["keypoints"]  # (N, 7, 2) float32
        self.kp_vis = data["kp_vis"]  # (N, 7) uint8
        self.inlay_present = data["inlay_present"]  # (N, 6) uint8
        self.augment = augment

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        im = self.images[idx].astype(np.float32) * (1.0 / 255.0)
        if self.augment:
            # Online photometric jitter (preserves exact geometry & slot identity — no flips!).
            gain = np.random.uniform(0.75, 1.30)
            bias = np.random.uniform(-0.10, 0.14)
            wb = np.random.uniform(0.85, 1.15, size=(1, 1, 3)).astype(np.float32)
            im = im * (gain * wb) + bias
            augment_occlusion(im)
            if np.random.rand() < 0.35:
                gamma = float(np.random.uniform(0.70, 1.45))
                im = np.clip(im, 0.0, 1.0) ** gamma
            if np.random.rand() < 0.40:
                std = float(np.random.uniform(0.004, 0.028))
                im = im + np.random.normal(0.0, std, im.shape).astype(np.float32)
            im = np.clip(im, 0.0, 1.0)
        x = (im - 0.5).transpose(2, 0, 1)  # (3, H, W)
        return (
            torch.from_numpy(x.astype(np.float32)),
            torch.from_numpy(self.masks[idx].astype(np.float32)),
            torch.from_numpy(self.keypoints[idx].astype(np.float32)),
            torch.from_numpy(self.kp_vis[idx].astype(np.float32)),
            torch.from_numpy(self.inlay_present[idx].astype(np.float32)),
        )


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    num = 2.0 * (probs * targets).sum(dim=(2, 3)) + eps
    den = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + eps
    return (1.0 - num / den).mean()


def compute_loss(
    out: torch.Tensor,
    masks: torch.Tensor,
    kp_gt: torch.Tensor,
    kp_vis: torch.Tensor,
    grid_px: torch.Tensor,
) -> tuple[torch.Tensor, float, float, float]:
    mask_logits = out[:, :7]
    kp_logits = out[:, 7:14]

    # 1. Mask loss: BCE + Dice (higher weight on the 6 inlay slots than front hex).
    bce_inlay = F.binary_cross_entropy_with_logits(mask_logits[:, :6], masks[:, :6])
    dice_inlay = dice_loss(mask_logits[:, :6], masks[:, :6])
    bce_hex = F.binary_cross_entropy_with_logits(mask_logits[:, 6:7], masks[:, 6:7])
    dice_hex = dice_loss(mask_logits[:, 6:7], masks[:, 6:7])
    loss_mask = 1.2 * (bce_inlay + dice_inlay) + 0.4 * (bce_hex + dice_hex)

    # 2. DSNT coordinate loss (subpixel SmoothL1 in pixels) + Gaussian KL heatmap loss.
    flat = kp_logits.flatten(2)  # (B, 7, 2304)
    probs = F.softmax(flat, dim=-1)
    kp_pred = torch.einsum("bkn,nc->bkc", probs, grid_px)
    coord_err = F.smooth_l1_loss(kp_pred, kp_gt, beta=1.5, reduction="none").sum(dim=-1)  # (B, 7)
    loss_coord = (coord_err * kp_vis).sum() / kp_vis.sum().clamp_min(1.0)

    # Target Gaussian heatmap (sigma = 6 px in 192x192 space = 1.5 grid cells).
    dist2 = (grid_px.view(1, 1, -1, 2) - kp_gt.unsqueeze(2)).square().sum(dim=-1)
    target = F.softmax(-dist2 / (2.0 * 6.0 * 6.0), dim=-1)
    kl = -(target * F.log_softmax(flat, dim=-1)).sum(dim=-1)
    loss_hm = (kl * kp_vis).sum() / kp_vis.sum().clamp_min(1.0)

    total = loss_mask + 0.35 * loss_coord + 0.12 * loss_hm
    return total, float(loss_mask.detach()), float(loss_coord.detach()), float(loss_hm.detach())


@torch.no_grad()
def evaluate(model: ROIRefinerNet, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    kp_errs = []
    center_errs = []
    inter_inlay = torch.zeros(6)
    union_inlay = torch.zeros(6)
    inter_hex = 0.0
    union_hex = 0.0
    for x, masks, kp_gt, kp_vis, _ in loader:
        x = x.to(device)
        out = model(x)
        probs = (torch.sigmoid(out[:, :7]) >= 0.5).cpu()
        gt_b = masks >= 0.5
        inter_inlay += (probs[:, :6] & gt_b[:, :6]).sum(dim=(0, 2, 3)).float()
        union_inlay += (probs[:, :6] | gt_b[:, :6]).sum(dim=(0, 2, 3)).float()
        inter_hex += float((probs[:, 6] & gt_b[:, 6]).sum())
        union_hex += float((probs[:, 6] | gt_b[:, 6]).sum())

        kp_pred = model.decode_keypoints(out[:, 7:14], local_radius_px=34.0).cpu()
        errs = torch.norm(kp_pred - kp_gt, dim=-1)  # (B, 7)
        valid = kp_vis > 0.5
        kp_errs.append(errs[valid].numpy())
        c_valid = valid[:, 6]
        if c_valid.any():
            center_errs.append(errs[c_valid, 6].numpy())

    all_kp = np.concatenate(kp_errs) if kp_errs else np.array([np.nan])
    all_c = np.concatenate(center_errs) if center_errs else np.array([np.nan])
    slot_iou = inter_inlay / union_inlay.clamp_min(1.0)
    return {
        "kp_med_px": float(np.median(all_kp)),
        "kp_p95_px": float(np.percentile(all_kp, 95)),
        "center_med_px": float(np.median(all_c)),
        "inlay_iou_mean": float(slot_iou.mean()),
        "inlay_dice_mean": float((2 * inter_inlay / (inter_inlay + union_inlay).clamp_min(1.0)).mean()),
        "hex_iou": float(inter_hex / max(1.0, union_hex)),
    }


def _save_atomic(state: dict, path: Path) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(state, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_ROI_WEIGHTS)
    ap.add_argument("--epochs", type=int, default=22, help="Final epoch, including resumed epochs")
    ap.add_argument("--resume", type=Path, help="Best weights or full training checkpoint")
    ap.add_argument("--checkpoint", type=Path, help="Save latest training state after each epoch")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.checkpoint and args.checkpoint.resolve() == args.out.resolve():
        ap.error("--checkpoint and --out must be different files")

    torch.manual_seed(2027)
    np.random.seed(2027)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)

    train_ds = SynthROIDataset(args.data / "train.npz", augment=True)
    val_ds = SynthROIDataset(args.data / "val.npz", augment=False)
    test_ds = SynthROIDataset(args.data / "test.npz", augment=False) if (args.data / "test.npz").is_file() else None

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    model = ROIRefinerNet().to(device, memory_format=torch.channels_last)
    print(f"ROIRefinerNet params: {count_parameters(model):,} | device={device} | train={len(train_ds)} val={len(val_ds)}", flush=True)

    start = 0
    state = {}
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        start = state["epoch"]
        model.load_state_dict(state["model"])
    if args.epochs <= start:
        ap.error(f"--epochs must exceed the starting epoch ({start})")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs - start, eta_min=args.lr * 0.04)
    if "optimizer" in state:
        opt.load_state_dict(state["optimizer"])
        if state["scheduler"]["T_max"] + state["schedule_start"] == args.epochs:
            sched.load_state_dict(state["scheduler"])
        else:
            # Extending a completed schedule requires a fresh learning rate.
            for group in opt.param_groups:
                group["lr"] = args.lr
                group["initial_lr"] = args.lr
        torch.set_rng_state(state["torch_rng"])
        np.random.set_state(tuple(state["numpy_rng"]))
    elif start:
        print("Weights-only checkpoint: restarting AdamW and cosine schedule.")
    grid_px = model.coords_px.view(-1, 2).to(device)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.checkpoint:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best = state.get("best", state)
    best_metrics = best.get("val_metrics", {})
    best_score = best_metrics.get("kp_med_px", float("inf")) + 6 * (1 - best_metrics.get("inlay_iou_mean", 0))
    if best and args.resume.resolve() != args.out.resolve():
        _save_atomic(best, args.out)
    t0 = time.perf_counter()

    for epoch in range(start + 1, args.epochs + 1):
        model.train()
        sums = [0.0, 0.0, 0.0, 0.0]
        steps = 0
        for x, masks, kp_gt, kp_vis, _ in train_loader:
            x = x.to(device, memory_format=torch.channels_last)
            masks = masks.to(device)
            kp_gt = kp_gt.to(device)
            kp_vis = kp_vis.to(device)
            out = model(x)
            loss, lm, lc, lh = compute_loss(out, masks, kp_gt, kp_vis, grid_px)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sums[0] += float(loss.detach())
            sums[1] += lm
            sums[2] += lc
            sums[3] += lh
            steps += 1
        sched.step()

        metrics = evaluate(model, val_loader, device)
        score = metrics["kp_med_px"] + 6.0 * (1.0 - metrics["inlay_iou_mean"])
        elapsed = time.perf_counter() - t0
        print(
            f"ep {epoch:02d}/{args.epochs} ({elapsed:5.1f}s) | loss={sums[0]/steps:.3f} "
            f"(m={sums[1]/steps:.3f} c={sums[2]/steps:.2f} h={sums[3]/steps:.2f}) | "
            f"val kp_med={metrics['kp_med_px']:.2f}px c_med={metrics['center_med_px']:.2f}px "
            f"p95={metrics['kp_p95_px']:.2f}px inlay_iou={metrics['inlay_iou_mean']:.3f} "
            f"hex_iou={metrics['hex_iou']:.3f}",
            flush=True,
        )
        if score < best_score:
            best_score = score
            best_metrics = metrics
            best = {
                "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "epoch": epoch,
                "val_metrics": metrics,
            }
            _save_atomic(best, args.out)
        if args.checkpoint:
            rng = list(np.random.get_state())
            rng[1] = rng[1].tolist()
            latest = {
                "model": model.state_dict(), "epoch": epoch, "best": best,
                "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                "schedule_start": args.epochs - sched.T_max,
                "torch_rng": torch.get_rng_state(), "numpy_rng": rng,
            }
            _save_atomic(latest, args.checkpoint)

    print("Best val metrics:", json.dumps(best_metrics, indent=2), flush=True)
    if test_ds is not None:
        ckpt = torch.load(args.out, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=0)
        test_metrics = evaluate(model, test_loader, device)
        print("Held-out test metrics:", json.dumps(test_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
