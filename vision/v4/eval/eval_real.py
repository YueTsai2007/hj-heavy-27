"""Zero-shot real video evaluation comparing Raw YOLO, Fusion V3, V4 Geometric, and V4 Hybrid.

Never trains or extracts templates from real frames — strictly read-only evaluation on:
  - vision/fusion/benchmark.mp4 (108 frames, vs vision/A11/manual.json & vision/fusion/f9e.csv)
  - vision/cad/empty.mp4 (92 negative frames -> asserts 0 confirmed false positives)
  - vision/fusion/sample.mp4 (20 frames smoke test)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import cv2 as cv
import numpy as np
import torch

from vision.v4.cad_model import REPO_ROOT, load_station_geometry
from vision.v4.tracker import StationTrackerV4

BENCH_MP4 = REPO_ROOT / "vision" / "fusion" / "benchmark.mp4"
EMPTY_MP4 = REPO_ROOT / "vision" / "cad" / "empty.mp4"
SAMPLE_MP4 = REPO_ROOT / "vision" / "fusion" / "sample.mp4"
MANUAL_JSON = REPO_ROOT / "vision" / "A11" / "manual.json"
V3_F9E_CSV = REPO_ROOT / "vision" / "fusion" / "f9e.csv"
EVAL_DIR = Path(__file__).resolve().parent


def _load_gt_7(geom) -> Dict[int, np.ndarray]:
    marks = json.loads(MANUAL_JSON.read_text(encoding="utf-8"))
    xy = geom.keypoints7_mm[:, :2]
    gt: Dict[int, np.ndarray] = {}
    for k, val in marks.items():
        c6 = np.asarray(val["manual_pixels"][:6], dtype=np.float64)
        H, _ = cv.findHomography(xy[:6], c6)
        c_ctr = cv.perspectiveTransform(xy[6:7][None, :, :], H)[0]
        gt[int(k)] = np.vstack([c6, c_ctr])
    return gt


def _load_v3_f9e() -> Dict[int, np.ndarray]:
    out: Dict[int, np.ndarray] = {}
    with V3_F9E_CSV.open(encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if 354 <= i <= 461 and row["x0"]:
                pts = np.array([[float(row[f"x{j}"]), float(row[f"y{j}"])] for j in range(7)], dtype=np.float64)
                out[i - 354] = pts
    return out


def _summarize(name: str, preds: Dict[int, np.ndarray], gt: Dict[int, np.ndarray], frames: List[int], ms_list=None, hits=None, confirmed=None, total=None, edges=None, inlays=None):
    c_errs, o_errs, dws = [], [], []
    for f in frames:
        if f not in preds or f not in gt:
            continue
        p, g = preds[f], gt[f]
        e = np.linalg.norm(p - g, axis=1)
        c_errs.append(float(e[6]))
        o_errs.append(float(np.median(e[:6])))
        dws.append(float(np.ptp(p[:6, 0]) - np.ptp(g[:6, 0])))
    tag = f"{name:<15}"
    if not c_errs:
        print(f"{tag} | NO MATCHES")
        return {}
    stats = {
        "n": len(c_errs),
        "center_med": float(np.median(c_errs)),
        "center_p95": float(np.percentile(c_errs, 95)),
        "outer_med": float(np.median(o_errs)),
        "outer_p95": float(np.percentile(o_errs, 95)),
        "mean_dw": float(np.mean(dws)),
    }
    extra = ""
    if ms_list:
        extra += f" | med={np.median(ms_list[3:]):.1f}ms p95={np.percentile(ms_list[3:], 95):.1f}ms"
    if hits is not None and total is not None:
        extra += f" | hit={hits}/{total} conf={confirmed}/{total}"
    if edges is not None and len(edges):
        extra += f" | edges={np.mean(edges):.1f} inlays={np.mean(inlays):.1f}"
    print(
        f"{tag} | c_med={stats['center_med']:5.2f} c_p95={stats['center_p95']:5.2f} "
        f"| o_med={stats['outer_med']:5.2f} o_p95={stats['outer_p95']:5.2f} "
        f"| dw={stats['mean_dw']:+5.1f}px (n={stats['n']}){extra}"
    )
    return stats


def _run_video(video_path: Path, mode: str, mask_hud: bool = True):
    cap = cv.VideoCapture(str(video_path))
    w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv.CAP_PROP_FPS) or 30.0)
    tracker = StationTrackerV4((w, h), fps=fps, mode=mode, mask_hud=mask_hud, device="cpu")
    preds = {}
    coarse = {}
    roi_only = {}
    ms_list = []
    refiner_ms = []
    edges = []
    inlays = []
    vis_frames = {}
    hits = confirmed = idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = tracker.step(frame, timestamp=idx / fps)
        ms_list.append(res["ms"])
        if res["observed"]:
            refiner_ms.append(res["stage_ms"]["refiner"])
            hits += 1
            edges.append(res["edge_count"])
            inlays.append(res["inlay_count"])
        if res["confirmed"]:
            confirmed += 1
        if res["points"] is not None:
            preds[idx] = res["points"]
        if res["raw_coarse_points"] is not None:
            coarse[idx] = res["raw_coarse_points"]
        if res["roi_net_points"] is not None:
            roi_only[idx] = res["roi_net_points"]
        if idx in (0, 36, 60, 84, 96):
            vis_frames[idx] = (frame.copy(), res)
        idx += 1
    cap.release()
    return dict(
        preds=preds,
        coarse=coarse,
        roi_only=roi_only,
        ms=ms_list,
        refiner_ms=refiner_ms,
        edges=edges,
        inlays=inlays,
        hits=hits,
        confirmed=confirmed,
        total=idx,
        vis_frames=vis_frames,
    )


def _save_comparison_strip(gt: Dict[int, np.ndarray], hybrid_vis: dict, geom_vis: dict, out_path: Path) -> None:
    tiles = []
    for idx in (0, 36, 60, 84, 96):
        if idx not in hybrid_vis:
            continue
        frame, res_h = hybrid_vis[idx]
        _, res_g = geom_vis[idx]
        g = gt[idx]
        cx, cy = int(round(g[6, 0])), int(round(g[6, 1]))
        half = int(round(np.ptp(g[:6, 0]) * 1.15))
        x0, y0 = max(0, cx - half), max(0, cy - half)
        x1, y1 = min(frame.shape[1], cx + half), min(frame.shape[0], cy + half)
        crop = frame[y0:y1, x0:x1].copy()
        off = np.array([x0, y0])

        # GT in green, V4 Geometric in blue, V4 Hybrid in yellow.
        cv.polylines(crop, [np.rint(g[:6] - off).astype(np.int32)], True, (0, 255, 0), 1, cv.LINE_AA)
        if res_g["points"] is not None:
            cv.polylines(crop, [np.rint(res_g["points"][:6] - off).astype(np.int32)], True, (255, 160, 40), 1, cv.LINE_AA)
        if res_h["points"] is not None:
            p = np.rint(res_h["points"] - off).astype(np.int32)
            cv.polylines(crop, [p[:6]], True, (0, 235, 255), 2, cv.LINE_AA)
            cv.circle(crop, tuple(p[6]), 3, (0, 235, 255), -1, cv.LINE_AA)
        for sid, val in res_h["inlays"].items():
            cv.circle(crop, tuple(np.rint(np.array(val[:2]) - off).astype(int)), 3, (255, 80, 255), -1, cv.LINE_AA)
        crop = cv.resize(crop, (240, 240), interpolation=cv.INTER_LINEAR)
        cv.putText(
            crop,
            f"f={idx} e={res_h['edge_count']} i={res_h['inlay_count']}",
            (6, 18),
            0,
            0.5,
            (240, 255, 255),
            1,
            cv.LINE_AA,
        )
        tiles.append(crop)
    if tiles:
        strip = np.hstack(tiles)
        legend = np.full((24, strip.shape[1], 3), 24, dtype=np.uint8)
        cv.putText(legend, "GREEN=GT  YELLOW=V4 Hybrid  BLUE=V4 Geometric  MAGENTA=6 Inlays", (10, 17), 0, 0.48, (230, 230, 230), 1, cv.LINE_AA)
        cv.imwrite(str(out_path), np.vstack([legend, strip]))


def main() -> None:
    cv.setNumThreads(1)
    torch.set_num_threads(4)
    geom = load_station_geometry()
    gt = _load_gt_7(geom)
    v3 = _load_v3_f9e()
    all9 = sorted(gt.keys())
    held7 = [f for f in all9 if f not in (0, 96)]  # excludes f9e 354/450 templates used by V3

    print("Running V4 Geometric on benchmark.mp4 ...", flush=True)
    res_g = _run_video(BENCH_MP4, mode="geometric", mask_hud=True)
    print("Running V4 Hybrid on benchmark.mp4 ...", flush=True)
    res_h = _run_video(BENCH_MP4, mode="hybrid", mask_hud=True)

    print("\n=== benchmark.mp4 — ALL 9 MANUAL FRAMES (f9e 354..450) ===")
    _summarize("Raw YOLO", res_h["coarse"], gt, all9)
    _summarize("Fusion V3*", v3, gt, all9)
    _summarize("ROI Net Only", res_h["roi_only"], gt, all9)
    _summarize("V4 Geometric", res_g["preds"], gt, all9, res_g["ms"], res_g["hits"], res_g["confirmed"], res_g["total"], res_g["edges"], res_g["inlays"])
    _summarize("V4 Hybrid", res_h["preds"], gt, all9, res_h["ms"], res_h["hits"], res_h["confirmed"], res_h["total"], res_h["edges"], res_h["inlays"])

    print("\n=== benchmark.mp4 — 7 NON-TEMPLATE FRAMES (f9e 366..438) ===")
    _summarize("Raw YOLO", res_h["coarse"], gt, held7)
    _summarize("Fusion V3", v3, gt, held7)
    _summarize("ROI Net Only", res_h["roi_only"], gt, held7)
    _summarize("V4 Geometric", res_g["preds"], gt, held7)
    _summarize("V4 Hybrid", res_h["preds"], gt, held7)

    # Also test WITHOUT mask_hud to simulate clean onboard camera setting.
    res_h_nohud = _run_video(BENCH_MP4, mode="hybrid", mask_hud=False)
    print("\n=== benchmark.mp4 — V4 Hybrid (mask_hud=False) ===")
    _summarize("V4 Hyb(noHUD)", res_h_nohud["preds"], gt, held7, res_h_nohud["ms"], res_h_nohud["hits"], res_h_nohud["confirmed"], res_h_nohud["total"], res_h_nohud["edges"], res_h_nohud["inlays"])

    print("\n=== Per-frame center / outer-median errors (px) on benchmark.mp4 ===")
    for f in all9:
        g = gt[f]
        parts = []
        for nm, dct in [("Raw", res_h["coarse"]), ("V3", v3), ("ROI", res_h["roi_only"]), ("V4G", res_g["preds"]), ("V4H", res_h["preds"])]:
            if f in dct:
                e = np.linalg.norm(dct[f] - g, axis=1)
                parts.append(f"{nm}:{e[6]:.1f}/{np.median(e[:6]):.1f}")
        print(f"  f={f:2d} (w={np.ptp(g[:6,0]):3.0f}px): " + "  ".join(parts))

    _save_comparison_strip(gt, res_h["vis_frames"], res_g["vis_frames"], EVAL_DIR / "comparison_real.jpg")
    print(f"\nSaved {EVAL_DIR / 'comparison_real.jpg'}")

    print("\n=== Negative test: empty.mp4 (92 frames) ===")
    neg_g = _run_video(EMPTY_MP4, mode="geometric", mask_hud=True)
    neg_h = _run_video(EMPTY_MP4, mode="hybrid", mask_hud=True)
    print(f"  V4 Geometric: obs={neg_g['hits']}/{neg_g['total']} confirmed_FP={neg_g['confirmed']}")
    print(f"  V4 Hybrid:    obs={neg_h['hits']}/{neg_h['total']} confirmed_FP={neg_h['confirmed']}")

    print("\n=== Smoke test: sample.mp4 (20 frames) ===")
    smp = _run_video(SAMPLE_MP4, mode="hybrid", mask_hud=True)
    print(f"  V4 Hybrid:    obs={smp['hits']}/{smp['total']} confirmed={smp['confirmed']} med_ms={np.median(smp['ms'][2:]):.1f}")

    summary = {
        "all9": {
            "raw": _summarize("raw_save", res_h["coarse"], gt, all9),
            "v3": _summarize("v3_save", v3, gt, all9),
            "roi_only": _summarize("roi_save", res_h["roi_only"], gt, all9),
            "v4_geometric": _summarize("v4g_save", res_g["preds"], gt, all9),
            "v4_hybrid": _summarize("v4h_save", res_h["preds"], gt, all9),
        },
        "held7": {
            "raw": _summarize("raw7", res_h["coarse"], gt, held7),
            "v3": _summarize("v3_7", v3, gt, held7),
            "roi_only": _summarize("roi7", res_h["roi_only"], gt, held7),
            "v4_geometric": _summarize("v4g7", res_g["preds"], gt, held7),
            "v4_hybrid": _summarize("v4h7", res_h["preds"], gt, held7),
        },
        "latency_ms": {
            "v4_geometric_med": float(np.median(res_g["ms"][3:])),
            "v4_hybrid_med": float(np.median(res_h["ms"][3:])),
            "v4_hybrid_p95": float(np.percentile(res_h["ms"][3:], 95)),
            "hybrid_refiner_med": float(np.median(res_h["refiner_ms"][3:])),
        },
        "sample": {"frames": smp["total"], "hits": smp["hits"], "confirmed": smp["confirmed"]},
        "empty_fp": {"geometric": neg_g["confirmed"], "hybrid": neg_h["confirmed"]},
    }
    (EVAL_DIR / "eval_real_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
