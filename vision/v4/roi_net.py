"""Lightweight Stage-2 ROI Neural Refiner (~215k params, <10 ms CPU).

Predicts simultaneously from a 192x192 axis-aligned station ROI:
  - channels 0..5: slot-specific inlay probability masks (slots 1..6)
  - channel 6:     front hexagon interior probability mask
  - channels 7..13: 7 front-plate keypoint heatmaps decoded via local DSNT soft-argmax
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2 as cv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

V4_ROOT = Path(__file__).resolve().parent
DEFAULT_ROI_WEIGHTS = V4_ROOT / "weights" / "roi_refiner.pt"

ROI_SIZE = 192
OUT_SIZE = 48
DEFAULT_SCALE_FACTOR = 2.75


class DSBlock(nn.Module):
    """Depthwise-separable residual block with SiLU activation."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.use_res = stride == 1 and c_in == c_out
        self.dw = nn.Conv2d(c_in, c_in, 3, stride=stride, padding=1, groups=c_in, bias=False)
        self.bn1 = nn.BatchNorm2d(c_in)
        self.pw = nn.Conv2d(c_in, c_out, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn1(self.dw(x)))
        y = self.bn2(self.pw(y))
        return self.act(y + x) if self.use_res else self.act(y)


class ROIRefinerNet(nn.Module):
    """Multi-scale encoder-decoder with CoordConv head for 6 inlays + front hex + 7 DSNT keypoints."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
        )  # 96x96
        self.enc1 = nn.Sequential(DSBlock(24, 32, 1), DSBlock(32, 32, 1))  # 96x96
        self.enc2 = nn.Sequential(DSBlock(32, 48, 2), DSBlock(48, 48, 1))  # 48x48
        self.enc3 = nn.Sequential(DSBlock(48, 80, 2), DSBlock(80, 80, 1))  # 24x24
        self.enc4 = nn.Sequential(
            DSBlock(80, 128, 2),
            DSBlock(128, 128, 1),
            DSBlock(128, 128, 1),
        )  # 12x12

        self.dec3_proj = nn.Conv2d(128 + 80, 64, 1, bias=False)
        self.dec3_bn = nn.BatchNorm2d(64)
        self.dec3 = DSBlock(64, 64, 1)  # 24x24

        # +2 channels for normalized (x, y) CoordConv at 48x48.
        self.dec2_proj = nn.Conv2d(64 + 48 + 2, 64, 1, bias=False)
        self.dec2_bn = nn.BatchNorm2d(64)
        self.dec2 = nn.Sequential(DSBlock(64, 64, 1), DSBlock(64, 64, 1))  # 48x48

        self.head = nn.Sequential(
            nn.Conv2d(64, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 14, 1),
        )

        # Register 48x48 normalized CoordConv grid [-1, 1] and pixel-space grid [0, ROI_SIZE).
        yy, xx = torch.meshgrid(
            torch.arange(OUT_SIZE, dtype=torch.float32),
            torch.arange(OUT_SIZE, dtype=torch.float32),
            indexing="ij",
        )
        stride = ROI_SIZE / OUT_SIZE  # 4.0
        coords_px = torch.stack([(xx + 0.5) * stride - 0.5, (yy + 0.5) * stride - 0.5], dim=-1)  # (48, 48, 2)
        coord_conv = torch.stack(
            [(xx + 0.5) / OUT_SIZE * 2.0 - 1.0, (yy + 0.5) / OUT_SIZE * 2.0 - 1.0],
            dim=0,
        ).unsqueeze(0)  # (1, 2, 48, 48)
        self.register_buffer("coords_px", coords_px, persistent=False)
        self.register_buffer("coord_conv", coord_conv, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s2 = self.enc1(self.stem(x))  # 96
        s4 = self.enc2(s2)  # 48
        s8 = self.enc3(s4)  # 24
        s16 = self.enc4(s8)  # 12

        d3 = F.interpolate(s16, size=s8.shape[-2:], mode="bilinear", align_corners=False)
        d3 = F.silu(self.dec3_bn(self.dec3_proj(torch.cat([d3, s8], dim=1))), inplace=True)
        d3 = self.dec3(d3)

        d2 = F.interpolate(d3, size=s4.shape[-2:], mode="bilinear", align_corners=False)
        cc = self.coord_conv.expand(x.shape[0], -1, -1, -1)
        d2 = F.silu(self.dec2_bn(self.dec2_proj(torch.cat([d2, s4, cc], dim=1))), inplace=True)
        d2 = self.dec2(d2)
        return self.head(d2)  # (B, 14, 48, 48)

    def decode_keypoints(self, logits_kp: torch.Tensor, local_radius_px: float | None = None) -> torch.Tensor:
        """DSNT soft-argmax over (B, 7, 48, 48) logits -> (B, 7, 2) in ROI pixel coordinates."""
        B = logits_kp.shape[0]
        grid = self.coords_px.view(-1, 2)  # (2304, 2)
        flat = logits_kp.flatten(2)  # (B, 7, 2304)
        if local_radius_px is not None:
            peak_idx = flat.argmax(dim=-1)  # (B, 7)
            peak_xy = grid[peak_idx]  # (B, 7, 2)
            dist = torch.norm(grid.view(1, 1, -1, 2) - peak_xy.unsqueeze(2), dim=-1)
            flat = flat.masked_fill(dist > local_radius_px, -1e4)
        probs = F.softmax(flat, dim=-1)
        return torch.einsum("bkn,nc->bkc", probs, grid)


def compute_roi_transform(
    seed_pts: np.ndarray,
    out_size: int = ROI_SIZE,
    scale_factor: float = DEFAULT_SCALE_FACTOR,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute axis-aligned similarity transform mapping image -> ROI (out_size x out_size).

    Returns (M_img_to_roi (2,3), M_roi_to_img (2,3), side_px).
    """
    pts = np.asarray(seed_pts, dtype=np.float64)[:, :2]
    center = pts[6] if len(pts) >= 7 else pts[:6].mean(axis=0)
    span_x = float(np.ptp(pts[:6, 0]))
    span_y = float(np.ptp(pts[:6, 1]))
    span_diag = float(np.linalg.norm(pts[3] - pts[0])) if len(pts) >= 4 else span_x
    span = max(span_x, span_y * 0.92, span_diag * 0.95, 24.0)
    side = float(scale_factor * span)
    s = out_size / side
    tx = out_size * 0.5 - 0.5 - s * center[0]
    ty = out_size * 0.5 - 0.5 - s * center[1]
    M = np.array([[s, 0.0, tx], [0.0, s, ty]], dtype=np.float64)
    M_inv = cv.invertAffineTransform(M)
    return M, M_inv, side


def map_points(pts: np.ndarray, M: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return p @ M[:, :2].T + M[:, 2]


def preprocess_roi(roi_bgr: np.ndarray) -> torch.Tensor:
    arr = roi_bgr.astype(np.float32) * (1.0 / 255.0) - 0.5
    return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)


def hud_cyan_mask(bgr: np.ndarray) -> np.ndarray:
    """Keep saturated cyan strokes, excluding cyan-tinted white lights."""
    b, g, r = cv.split(bgr)
    chroma = cv.subtract(cv.min(b, g), r)
    mask = (chroma > 55) & (g > 110) & (r < 145)
    cyan = cv.dilate(mask.astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    broad = cv.morphologyEx(cyan, cv.MORPH_OPEN, np.ones((7, 7), np.uint8))
    strokes = cv.subtract(cyan, broad)
    # HUD frames have long horizontal or vertical runs. Short highlights
    # inside the housing are useful for both the geometry and network paths.
    length = max(7, int(min(bgr.shape[:2]) * 0.10) | 1)
    kernel = np.ones((1, length), np.uint8)
    horizontal = cv.morphologyEx(strokes, cv.MORPH_OPEN, kernel)
    vertical = cv.morphologyEx(strokes, cv.MORPH_OPEN, kernel.T)
    return cv.bitwise_or(horizontal, vertical)


class ROIRefinerPredictor:
    """Fast CPU/GPU inference wrapper around ROIRefinerNet."""

    def __init__(self, weights_path: Path = DEFAULT_ROI_WEIGHTS, device: str = "cpu"):
        self.weights_path = Path(weights_path)
        self.device = torch.device(device)
        self.model = ROIRefinerNet().to(self.device, memory_format=torch.channels_last)
        ckpt = torch.load(self.weights_path, map_location=self.device, weights_only=True)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        self.model.load_state_dict(state)
        self.model.eval()

    @torch.inference_mode()
    def predict_roi(
        self,
        image_bgr: np.ndarray,
        seed_pts: np.ndarray,
        scale_factor: float = DEFAULT_SCALE_FACTOR,
        mask_hud: bool = False,
    ) -> dict:
        """Crop similarity-normalized ROI around seed_pts and return image-space predictions."""
        M, M_inv, side = compute_roi_transform(seed_pts, ROI_SIZE, scale_factor)
        # Replicate border softly to avoid hard black cutoffs when station is near image edge.
        roi_bgr = cv.warpAffine(
            image_bgr,
            M,
            (ROI_SIZE, ROI_SIZE),
            flags=cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        if mask_hud:
            strokes = hud_cyan_mask(roi_bgr)
            if cv.countNonZero(strokes):
                roi_bgr = cv.inpaint(roi_bgr, strokes, 2, cv.INPAINT_TELEA)
        inp = preprocess_roi(roi_bgr).to(self.device)
        out = self.model(inp)  # (1, 14, 48, 48)
        masks_prob = torch.sigmoid(out[:, :7]).squeeze(0).cpu().numpy()  # (7, 48, 48)
        kp_roi = self.model.decode_keypoints(out[:, 7:14], local_radius_px=34.0).squeeze(0).cpu().numpy()
        kp_img = map_points(kp_roi, M_inv)

        # Peak confidence of each keypoint heatmap (softmax peak probability * 100 as heuristic score).
        kp_heat = F.softmax(out[:, 7:14].flatten(2), dim=-1).max(dim=-1).values.squeeze(0).cpu().numpy()

        # Map 48x48 mask grid -> original image coordinates via affine composition.
        stride = ROI_SIZE / OUT_SIZE  # 4.0
        G = np.array([[stride, 0.0, 0.5 * stride - 0.5], [0.0, stride, 0.5 * stride - 0.5], [0.0, 0.0, 1.0]])
        M_inv_h = np.vstack([M_inv, [0.0, 0.0, 1.0]])
        M_grid_to_img = (M_inv_h @ G)[:2, :]

        # Extract per-slot subpixel centroids directly in 48x48 grid space then transform to image space.
        inlay_centers_img: Dict[int, Tuple[float, float, float, float]] = {}
        yy, xx = np.mgrid[0:OUT_SIZE, 0:OUT_SIZE]
        for idx in range(6):
            prob = masks_prob[idx]
            peak = float(prob.max())
            if peak < 0.30:
                continue
            hi = prob >= max(0.30, 0.5 * peak)
            area = int(hi.sum())
            if area < 2:
                continue
            # Keep largest connected component to prevent isolated glare blobs shifting centroid.
            n_lbl, lbl, stats, _ = cv.connectedComponentsWithStats(hi.astype(np.uint8))
            if n_lbl <= 1:
                continue
            best_lbl = 1 + int(np.argmax(stats[1:, cv.CC_STAT_AREA]))
            comp = lbl == best_lbl
            comp_area = int(comp.sum())
            if comp_area < 2:
                continue
            w = prob * comp
            wsum = float(w.sum())
            if wsum < 1e-4:
                continue
            gx = float((w * xx).sum() / wsum)
            gy = float((w * yy).sum() / wsum)
            c_img = map_points(np.array([[gx, gy]]), M_grid_to_img)[0]
            # Confidence combines peak probability and mask mass.
            conf = float(np.clip(peak * min(1.0, comp_area / 6.0), 0.0, 1.0))
            inlay_centers_img[idx + 1] = (float(c_img[0]), float(c_img[1]), conf, float(comp_area))

        return {
            "keypoints_img": kp_img,
            "keypoints_roi": kp_roi,
            "keypoint_peak_prob": kp_heat,
            "inlay_probs_48": masks_prob[:6],  # (6, 48, 48)
            "hex_prob_48": masks_prob[6],  # (48, 48)
            "inlay_centers_img": inlay_centers_img,
            "M_img_to_roi": M,
            "M_roi_to_img": M_inv,
            "M_grid_to_img": M_grid_to_img,
            "roi_bgr": roi_bgr,
            "side_px": side,
        }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    net = ROIRefinerNet()
    x = torch.randn(1, 3, ROI_SIZE, ROI_SIZE)
    y = net(x)
    kp = net.decode_keypoints(y[:, 7:14])
    print("ROIRefinerNet params:", count_parameters(net))
    print("out shape:", tuple(y.shape), "kp shape:", tuple(kp.shape))
