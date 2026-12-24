"""Deterministic domain-randomized synthetic ROI dataset generator for ROIRefinerNet.

Generates cached training/val/test samples outside the git repository
(default: /home/antigravity/.cache/vision_v4_synth) using pure 3D CAD rendering
via vision/render/engine.py. Zero real training frames are used.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Tuple

import cv2 as cv
import numpy as np

from vision.v4.cad_model import load_station_geometry
from vision.v4.roi_net import OUT_SIZE, ROI_SIZE
from vision.v4.synth.renderer import StationRenderer

DEFAULT_CACHE_DIR = Path("/home/antigravity/.cache/vision_v4_synth")


def _make_background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize diverse arena-like backgrounds (dark, neutral, bright, cluttered, light blobs)."""
    u = rng.uniform
    mode = rng.choice(["dark", "mid", "bright", "split_lit", "cluttered"], p=[0.22, 0.25, 0.20, 0.18, 0.15])
    if mode == "dark":
        lo, hi = 8, 52
    elif mode == "mid":
        lo, hi = 45, 130
    elif mode == "bright":
        lo, hi = 120, 235
    elif mode == "split_lit":
        lo, hi = 25, 185
    else:
        lo, hi = 30, 170

    # Smooth low-frequency color gradient + subtle texture blocks mimicking walls/banners/floor.
    coarse = rng.uniform(lo, hi, (6, 6, 3)).astype(np.float32)
    tint = np.array([u(0.75, 1.25), u(0.75, 1.25), u(0.75, 1.25)], dtype=np.float32)
    bg = cv.resize(coarse * tint, (w, h), interpolation=cv.INTER_CUBIC)

    # Structural straight edges/bars mimicking arena walls, trusses, and bright overhead strips.
    n_bars = int(rng.integers(1, 6))
    for _ in range(n_bars):
        col = tuple(float(v) for v in rng.uniform(lo * 0.4, min(255, hi * 1.3), 3))
        if u() < 0.5:
            x0, y0 = int(u(0, w)), int(u(0, h))
            x1, y1 = int(u(0, w)), int(u(0, h))
            cv.line(bg, (x0, y0), (x1, y1), col, int(rng.integers(3, 28)), cv.LINE_AA)
        else:
            x0, y0 = int(u(-30, w - 20)), int(u(-30, h - 20))
            bw, bh = int(u(20, 140)), int(u(12, 90))
            cv.rectangle(bg, (x0, y0), (x0 + bw, y0 + bh), col, -1)

    # Occasional bright light blobs or glowing cyan/red/blue strips resembling arena LEDs.
    if u() < 0.55:
        for _ in range(int(rng.integers(1, 4))):
            cx, cy = int(u(0, w)), int(u(0, h))
            rad = int(u(12, 70))
            led_col = rng.choice(["white", "cyan", "red", "blue"])
            cmap = {
                "white": (245, 248, 255),
                "cyan": (235, 240, 75),
                "red": (60, 70, 245),
                "blue": (245, 130, 50),
            }
            overlay = bg.copy()
            cv.circle(overlay, (cx, cy), rad, cmap[led_col], -1)
            alpha = float(u(0.25, 0.7))
            bg = cv.addWeighted(overlay, alpha, bg, 1.0 - alpha, 0.0)

    bg = cv.GaussianBlur(bg, (0, 0), float(u(1.0, 5.0)))
    return np.clip(bg, 0, 255).astype(np.float32)


def _apply_domain_randomization(
    bgr: np.ndarray,
    fg_mask: np.ndarray,
    kp_uv: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply heavy photometric, glare, occlusion, blur, noise, and compression randomization."""
    u = rng.uniform
    h, w = bgr.shape[:2]

    # 1. Composite synthetic arena background behind non-station pixels.
    bg = _make_background(h, w, rng)
    # Soft 1px antialiased feather along station silhouette boundary.
    alpha = cv.GaussianBlur(fg_mask.astype(np.float32), (3, 3), 0.6)[:, :, None]
    im = bgr.astype(np.float32) * alpha + bg * (1.0 - alpha)

    # 2. Color cast, white-balance, gamma, and global exposure shift (dark -> bright onboard camera!).
    wb = np.array([u(0.72, 1.32), u(0.78, 1.24), u(0.72, 1.32)], dtype=np.float32)
    im *= wb
    gamma = float(u(0.58, 1.75))
    im = np.clip(im / 255.0, 0.0, 1.0) ** gamma * 255.0
    # Contrast & black-level lift (real cameras rarely have 0-5 black plastic values!).
    lift = float(u(-8.0, 46.0))
    gain = float(u(0.70, 1.38))
    im = im * gain + lift

    # 3. Optional team-colored ambient bounce on lower bevel / station region.
    if u() < 0.45:
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        grad = np.clip((yy - u(0.35, 0.65)) * 2.0, 0.0, 1.0)[:, :, None]
        col = np.array(
            [u(160, 255), u(150, 240), u(15, 90)]
            if u() < 0.72
            else [u(20, 80), u(40, 110), u(180, 255)],
            dtype=np.float32,
        )
        im += grad * fg_mask[:, :, None] * col * float(u(0.08, 0.30))

    # 4. Synthetic glare streak / horizontal specular reflection (teaches network to reject glare!).
    if u() < 0.38:
        glare = np.zeros((h, w), dtype=np.float32)
        c = kp_uv[6]
        span = max(30.0, float(np.ptp(kp_uv[:6, 0])))
        if u() < 0.65:
            # Horizontal bar across center front plate (mimics 09d specular reflection).
            gx = c[0] + u(-0.18, 0.28) * span
            gy = c[1] + u(-0.12, 0.12) * span
            bw = int(u(0.18, 0.48) * span)
            bh = int(u(0.03, 0.10) * span)
            cv.ellipse(glare, (int(gx), int(gy)), (max(3, bw), max(2, bh)), float(u(-12, 12)), 0, 360, 1.0, -1)
        else:
            # Broad specular bloom over random bevel area.
            gx = c[0] + u(-0.6, 0.6) * span
            gy = c[1] + u(-0.6, 0.6) * span
            rad = int(u(0.12, 0.40) * span)
            cv.circle(glare, (int(gx), int(gy)), max(4, rad), 1.0, -1)
        glare = cv.GaussianBlur(glare, (0, 0), float(u(2.0, 9.0)))
        im += glare[:, :, None] * float(u(70.0, 210.0))

    # 5. Optional thin HUD-like lines / crosshairs (small probability so model doesn't depend on them).
    if u() < 0.22:
        col = tuple(float(v) for v in (u(170, 250), u(180, 255), u(20, 120)))
        c = kp_uv[6]
        span = max(40.0, float(np.ptp(kp_uv[:6, 0])))
        if u() < 0.6:
            pts = np.int32(
                [
                    [c[0] + u(-0.9, -0.3) * span, h],
                    [c[0] + u(-0.5, -0.1) * span, c[1] + u(-0.4, 0.4) * span],
                    [c[0] + u(0.1, 0.5) * span, c[1] + u(-0.4, 0.4) * span],
                    [c[0] + u(0.3, 0.9) * span, h],
                ]
            )
            pts[2, 1] = pts[1, 1]
            cv.polylines(im, [pts], False, col, int(rng.integers(1, 4)), cv.LINE_AA)
        else:
            cv.drawMarker(
                im,
                (int(c[0] + u(-0.4, 0.4) * span), int(c[1] + u(-0.4, 0.4) * span)),
                col,
                cv.MARKER_CROSS,
                int(u(14, 28)),
                int(rng.integers(1, 3)),
            )

    # 6. Optional partial occluder (robot arm/edge/pillar bar, 16% of samples).
    if u() < 0.16:
        c = kp_uv[6]
        span = max(35.0, float(np.ptp(kp_uv[:6, 0])))
        ox = int(c[0] + u(-0.9, 0.9) * span)
        oy = int(c[1] + u(-0.9, 0.9) * span)
        ow = int(u(0.15, 0.55) * span)
        oh = int(u(0.30, 1.30) * span)
        ocol = tuple(float(v) for v in rng.uniform(10, 235, 3))
        cv.rectangle(im, (ox - ow // 2, oy - oh // 2), (ox + ow // 2, oy + oh // 2), ocol, -1)

    # 7. Defocus blur and motion blur.
    if u() < 0.30:
        ksize = int(rng.choice([3, 5, 7, 9, 11]))
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        m = ksize // 2
        if u() < 0.5:
            dy = int(rng.integers(-m, m + 1))
            cv.line(kernel, (0, m - dy), (ksize - 1, m + dy), 1.0)
        else:
            dx = int(rng.integers(-m, m + 1))
            cv.line(kernel, (m - dx, 0), (m + dx, ksize - 1), 1.0)
        s = kernel.sum()
        if s > 0:
            im = cv.filter2D(im, -1, kernel / s)
    if u() < 0.70:
        sigma = float(u(0.4, 1.6))
        im = cv.GaussianBlur(im, (0, 0), sigma)

    # 8. Shot + Gaussian sensor noise.
    shot_scale = float(u(0.0, 0.25))
    gauss_std = float(u(0.8, 6.5))
    noise = rng.normal(0.0, 1.0, im.shape).astype(np.float32) * (gauss_std + shot_scale * np.sqrt(np.maximum(im, 0.0)))
    im = np.clip(im + noise, 0, 255).astype(np.uint8)

    # 9. Occasional low-resolution sensor down/upsample simulation (far-field targets).
    if u() < 0.35:
        factor = float(u(0.45, 0.85))
        small = cv.resize(im, (max(32, int(w * factor)), max(32, int(h * factor))), interpolation=cv.INTER_AREA)
        im = cv.resize(small, (w, h), interpolation=cv.INTER_LINEAR)

    # 10. JPEG compression artifact.
    q = int(rng.integers(45, 96))
    ok, buf = cv.imencode(".jpg", im, [cv.IMWRITE_JPEG_QUALITY, q])
    if ok:
        im = cv.imdecode(buf, cv.IMREAD_COLOR)
    return im


def sample_one(
    renderer: StationRenderer,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Render and crop one domain-randomized 192x192 ROI sample with exact 48x48 masks & 7 keypoints."""
    rng = np.random.default_rng(seed)
    u = rng.uniform

    # Wide 3D viewing angle coverage.
    if rng.random() < 0.55:
        yaw, pitch, roll = u([-24, -18, -12], [24, 18, 12])
    else:
        yaw, pitch, roll = u([-50, -30, -20], [50, 30, 20])
    a, b, c = np.deg2rad([yaw, pitch, roll])
    z = np.array([np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), np.sin(b)])
    x = np.array([np.cos(a), np.sin(a), 0.0])
    y = np.cross(z, x)
    focal = float(u(600, 1120))
    # Keep station sized cleanly in 448x448 before perturbed ROI cropping.
    span_render = float(u(105, 250))
    d = 0.147 * focal / span_render
    M_cam = np.eye(4)
    M_cam[:3, :3] = [x * np.cos(c) + y * np.sin(c), y * np.cos(c) - x * np.sin(c), z]
    off = u(-28, 28, 2)
    M_cam[:3, 3] = [off[0] * d / focal, off[1] * d / focal, -d]

    # Diverse lighting modes spanning pitch-dark arena to bright neutral/overexposed onboard cameras.
    renderer.base_renderer.energy = renderer.base_energy.copy()
    powers = u(0.55, 1.55, 6)
    profile = str(rng.choice(["dark", "neutral", "bright", "cool", "green", "side"], p=[0.18, 0.24, 0.22, 0.14, 0.12, 0.10]))
    if profile == "dark":
        exposure = float(u(-2.2, -0.8))
    elif profile == "bright":
        exposure = float(u(0.3, 1.5))
    elif profile == "cool":
        renderer.base_renderer.energy *= np.array([0.70, 0.92, 1.22])
        exposure = float(u(-0.8, 0.8))
    elif profile == "green":
        powers[3] *= 2.5
        powers[4] *= 0.45
        exposure = float(u(-1.0, 0.6))
    elif profile == "side":
        powers[int(rng.choice([2, 4]))] *= 3.0
        powers[1] *= 0.45
        exposure = float(u(-0.8, 0.9))
    else:
        renderer.base_renderer.energy[3] = renderer.base_energy[3, 1] * np.array([0.82, 0.88, 0.96])
        exposure = float(u(-0.6, 1.0))

    # >= 40% partially empty or completely empty stations.
    n_units = int(rng.choice([0, 1, 2, 3, 4, 5, 6], p=[0.10, 0.08, 0.10, 0.12, 0.12, 0.12, 0.36]))
    installed = rng.choice(np.arange(1, 7), size=n_units, replace=False).tolist() if n_units > 0 else []

    view = dict(
        world_to_camera=M_cam.tolist(),
        focal=focal,
        installed=installed,
        powers=powers.tolist(),
        exposure=exposure,
    )
    out = renderer.render(view)
    im = _apply_domain_randomization(out["bgr"], out["fg_mask"], out["keypoints_uv"], rng)

    # Perturbed Stage-1 ROI crop simulating real YOLO translation/scale jitter.
    kp = out["keypoints_uv"]
    span_true = max(float(np.ptp(kp[:6, 0])), float(np.ptp(kp[:6, 1])) * 0.92, 24.0)
    scale_mult = float(u(2.05, 3.60))
    side = span_true * scale_mult
    jitter = u(-0.18, 0.18, 2) * span_true
    crop_center = kp[6] + jitter

    s = ROI_SIZE / side
    tx = ROI_SIZE * 0.5 - 0.5 - s * crop_center[0]
    ty = ROI_SIZE * 0.5 - 0.5 - s * crop_center[1]
    M_img_to_roi = np.array([[s, 0.0, tx], [0.0, s, ty]], dtype=np.float64)

    # Downsample mask transform matching ROIRefinerNet's 48x48 pixel-center grid.
    stride = ROI_SIZE / OUT_SIZE  # 4.0
    G_inv = np.array([[1.0 / stride, 0.0, (0.5 - 0.5 * stride) / stride], [0.0, 1.0 / stride, (0.5 - 0.5 * stride) / stride], [0.0, 0.0, 1.0]])
    M_img_to_grid = (G_inv @ np.vstack([M_img_to_roi, [0.0, 0.0, 1.0]]))[:2, :]

    roi_bgr = cv.warpAffine(im, M_img_to_roi, (ROI_SIZE, ROI_SIZE), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    kp_roi = kp @ M_img_to_roi[:, :2].T + M_img_to_roi[:, 2]
    kp_vis = out["keypoints_vis"].copy() & (
        (kp_roi[:, 0] >= 1.0) & (kp_roi[:, 0] <= ROI_SIZE - 2.0) & (kp_roi[:, 1] >= 1.0) & (kp_roi[:, 1] <= ROI_SIZE - 2.0)
    )

    masks_48 = np.zeros((7, OUT_SIZE, OUT_SIZE), dtype=np.uint8)
    for idx in range(6):
        if out["inlay_present"][idx]:
            m = cv.warpAffine(out["inlay_masks"][idx], M_img_to_grid, (OUT_SIZE, OUT_SIZE), flags=cv.INTER_LINEAR)
            masks_48[idx] = (m >= 0.45).astype(np.uint8)
    mh = cv.warpAffine(out["hex_mask"], M_img_to_grid, (OUT_SIZE, OUT_SIZE), flags=cv.INTER_LINEAR)
    masks_48[6] = (mh >= 0.5).astype(np.uint8)

    meta = {
        "yaw": float(yaw),
        "pitch": float(pitch),
        "roll": float(roll),
        "distance_mm": float(out["tvec_mm"][2]),
        "focal": focal,
        "exposure": exposure,
        "profile": profile,
        "installed": installed,
        "scale_mult": scale_mult,
        "span_roi_px": float(span_true * s),
        "rvec": out["rvec"].tolist(),
        "tvec_mm": out["tvec_mm"].tolist(),
    }
    return roi_bgr, masks_48, kp_roi.astype(np.float32), kp_vis.astype(np.uint8), out["inlay_present"].astype(np.uint8), meta


def generate_dataset(
    out_dir: Path = DEFAULT_CACHE_DIR,
    n_train: int = 2000,
    n_val: int = 250,
    n_test: int = 200,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    geom = load_station_geometry()
    renderer = StationRenderer(geom=geom)

    # Disjoint seed ranges per split.
    splits = [
        ("train", n_train, 100_000),
        ("val", n_val, 300_000),
        ("test", n_test, 500_000),
    ]
    t0 = time.perf_counter()
    try:
        for split, count, seed_base in splits:
            if count <= 0:
                continue
            images = np.empty((count, ROI_SIZE, ROI_SIZE, 3), dtype=np.uint8)
            masks = np.empty((count, 7, OUT_SIZE, OUT_SIZE), dtype=np.uint8)
            kps = np.empty((count, 7, 2), dtype=np.float32)
            vis = np.empty((count, 7), dtype=np.uint8)
            inlay_pres = np.empty((count, 6), dtype=np.uint8)
            metas = []
            for i in range(count):
                im, m, kp, kv, ip, meta = sample_one(renderer, seed_base + i)
                images[i] = im
                masks[i] = m
                kps[i] = kp
                vis[i] = kv
                inlay_pres[i] = ip
                metas.append(meta)
                if (i + 1) % 250 == 0 or i + 1 == count:
                    dt = time.perf_counter() - t0
                    print(f"[{split}] {i + 1}/{count} ({dt:.1f}s)", flush=True)
            np.savez_compressed(
                out_dir / f"{split}.npz",
                images=images,
                masks=masks,
                keypoints=kps,
                kp_vis=vis,
                inlay_present=inlay_pres,
            )
            (out_dir / f"{split}_meta.json").write_text(json.dumps(metas), encoding="utf-8")

        # Save a quick visual preview strip of 24 train samples.
        d = np.load(out_dir / "train.npz")
        tiles = []
        for i in range(min(24, len(d["images"]))):
            img = d["images"][i].copy()
            for j, (x, y) in enumerate(d["keypoints"][i]):
                if d["kp_vis"][i, j]:
                    cv.circle(img, (int(round(x)), int(round(y))), 2, (0, 255, 0) if j == 6 else (0, 230, 255), -1)
            for s in range(6):
                m = cv.resize(d["masks"][i, s], (ROI_SIZE, ROI_SIZE), interpolation=cv.INTER_NEAREST)
                cnts, _ = cv.findContours(m, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
                cv.drawContours(img, cnts, -1, (255, 180, 0), 1)
            tiles.append(img)
        rows = [np.hstack(tiles[r : r + 6]) for r in range(0, len(tiles), 6) if len(tiles[r : r + 6]) == 6]
        if rows:
            cv.imwrite(str(out_dir / "synth_preview.jpg"), np.vstack(rows))
    finally:
        renderer.close()
    print(f"Done generating dataset at {out_dir} in {time.perf_counter() - t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--train", type=int, default=2000)
    ap.add_argument("--val", type=int, default=250)
    ap.add_argument("--test", type=int, default=200)
    args = ap.parse_args()
    generate_dataset(args.out, args.train, args.val, args.test)


if __name__ == "__main__":
    main()
