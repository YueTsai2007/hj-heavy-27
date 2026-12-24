"""Independent held-out CAD simulation benchmark stratified by lighting, load, and view angle."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import cv2 as cv
import numpy as np
import torch

from vision.v4.cad_model import load_station_geometry
from vision.v4.detector import CoarseDetector
from vision.v4.refiner import GeometricRefiner
from vision.v4.synth.generate import _apply_domain_randomization
from vision.v4.synth.renderer import StationRenderer

EVAL_DIR = Path(__file__).resolve().parent


def _rot_err_deg(rv1: np.ndarray, rv2: np.ndarray) -> float:
    R1, _ = cv.Rodrigues(rv1)
    R2, _ = cv.Rodrigues(rv2)
    return float(np.rad2deg(np.linalg.norm(cv.Rodrigues(R1 @ R2.T)[0])))


def _ippe_best_pose(pts7, geom, K):
    ok, rs, ts, _ = cv.solvePnPGeneric(geom.keypoints7_mm, pts7, K, np.zeros(5), flags=cv.SOLVEPNP_IPPE)
    if not ok:
        return None
    best = None
    for r, t in zip(rs, ts):
        R, _ = cv.Rodrigues(r)
        tv = t.ravel()
        if (geom.keypoints7_mm @ R.T + tv)[:, 2].min() <= 30.0 or float(R[:, 2] @ tv) >= 0.0:
            continue
        proj = cv.projectPoints(geom.keypoints7_mm, r, t, K, np.zeros(5))[0].reshape(-1, 2)
        err = float(np.sqrt(np.mean((proj - pts7) ** 2)))
        if best is None or err < best[0]:
            best = (err, r.ravel(), tv)
    return best[1:] if best is not None else None


def main(n_frames: int = 200) -> None:
    cv.setNumThreads(1)
    torch.set_num_threads(4)
    geom = load_station_geometry()
    renderer = StationRenderer(geom=geom)
    det = CoarseDetector(device="cpu")
    ref_g = GeometricRefiner(geom=geom, mode="geometric", mask_hud=False)
    ref_h = GeometricRefiner(geom=geom, mode="hybrid", mask_hud=False, device="cpu")

    records: List[dict] = []
    t0 = time.perf_counter()
    try:
        for i in range(n_frames):
            rng = np.random.default_rng(900_000 + i)  # completely disjoint from train/val/test
            u = rng.uniform
            light_bucket = ["dark", "normal", "bright"][i % 3]
            if light_bucket == "dark":
                exposure = float(u(-2.0, -1.0))
            elif light_bucket == "normal":
                exposure = float(u(-0.5, 0.3))
            else:
                exposure = float(u(0.6, 1.4))

            angle_bucket = "frontal" if (i % 2 == 0) else "oblique"
            if angle_bucket == "frontal":
                yaw, pitch, roll = u([-18, -12, -8], [18, 12, 8])
            else:
                yaw = float(rng.choice([-1, 1]) * u(22, 44))
                pitch = float(u(-22, 22))
                roll = float(u(-12, 12))

            n_units = int([0, 2, 4, 6][i % 4])
            load_bucket = "empty" if n_units == 0 else ("partial" if n_units < 6 else "full")
            installed = rng.choice(np.arange(1, 7), size=n_units, replace=False).tolist() if n_units else []

            a, b, c = np.deg2rad([yaw, pitch, roll])
            z = np.array([np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), np.sin(b)])
            x = np.array([np.cos(a), np.sin(a), 0.0])
            y = np.cross(z, x)
            focal = float(u(720, 980))
            span = float(u(105, 220))
            d = 0.147 * focal / span
            M = np.eye(4)
            M[:3, :3] = [x * np.cos(c) + y * np.sin(c), y * np.cos(c) - x * np.sin(c), z]
            off = u(-30, 30, 2)
            M[:3, 3] = [off[0] * d / focal, off[1] * d / focal, -d]

            out = renderer.render(
                dict(world_to_camera=M.tolist(), focal=focal, installed=installed, powers=u(0.7, 1.3, 6).tolist(), exposure=exposure)
            )
            im = _apply_domain_randomization(out["bgr"], out["fg_mask"], out["keypoints_uv"], rng)
            gt_kp = out["keypoints_uv"]
            gt_rv, gt_tv, K = out["rvec"], out["tvec_mm"], out["K"]

            # Seed from Stage-1 YOLO full frame (if missed, fall back to jittered synthetic coarse seed to still score refiner).
            yolo_pts, yolo_score, _, _ = det.detect_frame(im, prior_pts=None, miss_age=0)
            yolo_hit = yolo_pts is not None
            seed_pts = yolo_pts if yolo_hit else (gt_kp + rng.normal(0.0, 0.045 * span, (7, 2)))

            rg = ref_g.refine(im, seed_pts, K=K, D=np.zeros(5), mask_hud=False)
            rh = ref_h.refine(im, seed_pts, K=K, D=np.zeros(5), mask_hud=False)

            rec = {
                "light": light_bucket,
                "angle": angle_bucket,
                "load": load_bucket,
                "yolo_hit": yolo_hit,
                "g_edges": rg.edge_count,
                "g_inlays": rg.inlay_count,
                "h_edges": rh.edge_count,
                "h_inlays": rh.inlay_count,
            }
            for tag, pts, rv, tv in [
                ("raw", seed_pts, *(_ippe_best_pose(seed_pts, geom, K) or (None, None))),
                ("v4_geo", rg.points, rg.rvec if rg.valid else None, rg.tvec_mm if rg.valid else None),
                ("v4_hyb", rh.points, rh.rvec if rh.valid else None, rh.tvec_mm if rh.valid else None),
            ]:
                err = np.linalg.norm(pts - gt_kp, axis=1)
                rec[f"{tag}_c_px"] = float(err[6])
                rec[f"{tag}_o_px"] = float(np.median(err[:6]))
                if rv is not None and tv is not None:
                    rec[f"{tag}_t_mm"] = float(np.linalg.norm(tv - gt_tv))
                    rec[f"{tag}_r_deg"] = _rot_err_deg(rv, gt_rv)
                    rec[f"{tag}_flip"] = int(_rot_err_deg(rv, gt_rv) > 25.0)
                else:
                    rec[f"{tag}_t_mm"] = None
                    rec[f"{tag}_r_deg"] = None
                    rec[f"{tag}_flip"] = None
            records.append(rec)
            if (i + 1) % 50 == 0:
                print(f"Evaluated {i+1}/{n_frames} ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        renderer.close()

    def _print_group(label: str, rows: List[dict]):
        print(f"\n--- {label} (n={len(rows)}, YOLO hit={sum(r['yolo_hit'] for r in rows)}/{len(rows)}) ---")
        for tag in ("raw", "v4_geo", "v4_hyb"):
            c = [r[f"{tag}_c_px"] for r in rows]
            o = [r[f"{tag}_o_px"] for r in rows]
            valid = [r for r in rows if r[f"{tag}_r_deg"] is not None]
            t = [r[f"{tag}_t_mm"] for r in valid]
            rot = [r[f"{tag}_r_deg"] for r in valid]
            flips = sum(r[f"{tag}_flip"] for r in valid)
            extra = ""
            if tag == "v4_geo":
                extra = f" | edges={np.mean([r['g_edges'] for r in rows]):.1f} inl={np.mean([r['g_inlays'] for r in rows]):.1f}"
            elif tag == "v4_hyb":
                extra = f" | edges={np.mean([r['h_edges'] for r in rows]):.1f} inl={np.mean([r['h_inlays'] for r in rows]):.1f}"
            print(
                f"  {tag:<7}: c_med={np.median(c):4.2f}px o_med={np.median(o):4.2f}px o_p95={np.percentile(o,95):5.2f}px | "
                f"t_med={np.median(t):5.1f}mm r_med={np.median(rot):4.2f}deg flips={flips}/{len(valid)}{extra}"
            )

    _print_group("ALL UNSEEN SYNTHETIC", records)
    for key in ("light", "angle", "load"):
        for val in sorted({r[key] for r in records}):
            _print_group(f"{key}={val}", [r for r in records if r[key] == val])

    (EVAL_DIR / "eval_synthetic_results.json").write_text(json.dumps(records, indent=1, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
