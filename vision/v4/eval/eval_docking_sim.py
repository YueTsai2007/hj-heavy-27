"""DockV4 stress tests: point-noise stress (matching V3.1), wheel-slip recovery, and true rendered closed-loop docking."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from vision.v4.cad_model import S_LM_TO_RENDER, load_station_geometry
from vision.v4.docking import DockV4, _planar_se3, pose_error_3dof, project_3d
from vision.v4.pose3d import PoseEstimatorV4
from vision.v4.refiner import GeometricRefiner
from vision.v4.synth.renderer import StationRenderer

EVAL_DIR = Path(__file__).resolve().parent


def _dock_fixture():
    mount = np.array([[0, 0, 1, 105], [-1, 0, 0, -18], [0, -1, 0, 490], [0, 0, 0, 1.0]])
    goal = np.array([[0, 0, -1, 710], [-1, 0, 0, 15], [0, 1, 0, 575], [0, 0, 0, 1.0]])
    cam = dict(
        K=[[910.0, 0.0, 640.0], [0.0, 910.0, 296.0], [0.0, 0.0, 1.0]],
        distortion=[0.01, -0.02, 0.0, 0.0, 0.0],
        size=[1280, 592],
        T_base_camera=mount.tolist(),
    )
    return cam, goal


def _point_noise_trial(initial, noise_px: float, seed: int, loss: bool = False, slip_frame: int | None = None):
    geom = load_station_geometry()
    cam, goal = _dock_fixture()
    ctrl = DockV4(cam, goal, geom=geom)
    est = PoseEstimatorV4(cam, (1280, 592))
    truth = _planar_se3(*initial)
    rng = np.random.default_rng(seed)
    out = {"ready": False}
    for i in range(360):
        if slip_frame is not None and i == slip_frame:
            truth = _planar_se3(0.0, 30.0, 0.04) @ truth
        T_cs = ctrl.T_cam_base @ truth @ goal
        pts = project_3d(geom.keypoints7_mm, T_cs, ctrl.K, ctrl.D) + rng.normal(0.0, noise_px, (7, 2))
        inl = project_3d(geom.inlay_centers_mm, T_cs, ctrl.K, ctrl.D) + rng.normal(0.0, noise_px, (6, 2))
        inlays = {k + 1: [float(inl[k, 0]), float(inl[k, 1]), 0.9] for k in range(6)}
        ok = not (loss and 35 <= i < 47)
        rv_t, _ = cv.Rodrigues(T_cs[:3, :3])
        # Use IPPE + noisy points just like a real frame would feed the pose estimator.
        ok_p, rs, ts, _ = cv.solvePnPGeneric(geom.keypoints7_mm, pts, ctrl.K, ctrl.D, flags=cv.SOLVEPNP_IPPE)
        pose_obs = None
        if ok and ok_p:
            best = min(
                zip(rs, ts),
                key=lambda rt: float(np.linalg.norm(cv.projectPoints(geom.inlay_centers_mm, rt[0], rt[1], ctrl.K, ctrl.D)[0].reshape(-1, 2) - inl)),
            )
            pose_obs = est.step(best[0], best[1], confirmed=True, dt=1 / 30, geom_rmse_px=max(0.4, noise_px), edge_count=6, inlay_count=6)
        else:
            est.step(None, None, confirmed=False, dt=1 / 30)
        res = dict(confirmed=ok, observed=ok, pose=pose_obs, T_base_station=est.base_pose, points=pts, inlays=inlays)
        out = ctrl.step(res, i / 30.0, i / 30.0 + 0.035)
        v = np.asarray(out["velocity"], dtype=np.float64)
        if not ok:
            assert not v.any()
        if out["ready"]:
            break
        truth = _planar_se3(*(-v / 30.0)) @ truth
    return bool(out["ready"]), i + 1, pose_error_3dof(truth)


def run_point_stress():
    print("=== Point-Noise Stress Test (20 trials each, matching V3.1 stress.py) ===")
    summary = {}
    for noise in (0.35, 1.0, 2.0, 3.34):
        rng = np.random.default_rng(28)
        done = good = 0
        errs = []
        for k in range(20):
            init = rng.uniform([0, -130, -0.2], [370, 130, 0.2])
            ready, _, e = _point_noise_trial(init, noise, k, loss=(k % 2 == 0))
            if ready:
                done += 1
                errs.append(np.abs(e))
                if np.all(np.abs(e) <= [10.0, 8.0, np.deg2rad(1.5)]):
                    good += 1
        worst = np.max(errs, axis=0).tolist() if errs else None
        print(f"  sigma={noise:4.2f}px: ready={done:2d}/20  within_tol={good:2d}/20  worst={np.round(worst, 3) if worst else '-'}")
        summary[str(noise)] = {"ready": done, "within_tol": good, "worst": worst}

    # Wheel slip stress test.
    ready, frames, e = _point_noise_trial([260.0, -70.0, 0.12], 0.6, seed=123, slip_frame=40)
    print(f"  wheel_slip(30mm,2.3deg@f40): ready={ready} frames={frames} final_err={np.round(e, 3)}")
    summary["wheel_slip"] = {"ready": ready, "frames": frames, "final_err": e.tolist()}
    return summary


def run_rendered_closed_loop(
    mode: str = "hybrid", focal: float = 540.0, *, observations: str = "vision",
    mirrored: bool = False, trace_dir: Path | None = None,
):
    """True closed-loop rendered-image docking: every frame is live-rendered from 3D CAD meshes."""
    side = "mirror" if mirrored else "original"
    print(f"\n=== Rendered-Image Docking ({mode}, focal={focal}, {observations}, {side}) ===")
    if observations not in ("vision", "truth", "truth_inlays", "truth_points"):
        raise ValueError(f"Unknown observation source: {observations}")
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=True)
    geom = load_station_geometry()
    renderer = StationRenderer(geom=geom)
    refiner = GeometricRefiner(geom=geom, mode=mode, mask_hud=False, device="cpu")
    est_size = (448, 448)
    # Use matching intrinsics for the renderer, refiner and controller.
    K = np.array([[focal, 0.0, 223.5], [0.0, focal, 223.5], [0.0, 0.0, 1.0]])
    mount = np.array([[0, 0, 1, 100], [-1, 0, 0, 0], [0, -1, 0, 490], [0, 0, 0, 1.0]])
    goal = np.array([[0, 0, -1, 760], [-1, 0, 0, 0], [0, 1, 0, 490], [0, 0, 0, 1.0]])
    cam = dict(K=K.tolist(), distortion=[0, 0, 0, 0, 0], size=list(est_size), T_base_camera=mount.tolist())

    F_CV_TO_GL = np.diag([1.0, -1.0, -1.0])
    S_RENDER_TO_LM = S_LM_TO_RENDER.T

    cases = [
        ([260.0, 95.0, 0.14], -0.4, [1, 2, 3, 4, 5, 6], False),
        ([180.0, -110.0, -0.16], 0.8, [1, 3, 5], False),
        ([320.0, -60.0, 0.10], -1.6, [1, 2, 3, 4, 5, 6], True),  # dark + dropout!
        ([150.0, 80.0, -0.12], 0.2, [], False),  # empty station!
        ([300.0, 115.0, 0.17], 0.9, [2, 4, 6], True),  # bright + partial + dropout!
    ]
    results = []
    try:
        for ci, (init, exp, installed, do_drop) in enumerate(cases):
            if mirrored:
                init = [init[0], -init[1], -init[2]]
            trace = []
            ctrl = DockV4(cam, goal, geom=geom)
            est = PoseEstimatorV4(cam, est_size)
            truth = _planar_se3(*init)
            initial_uv = project_3d(geom.keypoints7_mm, ctrl.T_cam_base @ truth @ goal, K, ctrl.D)
            initial_in_view = bool(np.all((initial_uv >= 0) & (initial_uv < est_size)))
            states = Counter()
            rng = np.random.default_rng(700 + ci)
            last_pts = None
            streak = 0
            out = {"ready": False}
            for i in range(300):
                T_cs = ctrl.T_cam_base @ truth @ goal
                # Convert T_cv_lm (mm) -> OpenGL world_to_camera (m) matching engine.py.
                M_gl = np.eye(4)
                M_gl[:3, :3] = F_CV_TO_GL @ T_cs[:3, :3] @ S_RENDER_TO_LM
                M_gl[:3, 3] = (F_CV_TO_GL @ T_cs[:3, 3]) / 1000.0
                r_out = renderer.render(
                    dict(world_to_camera=M_gl.tolist(), focal=focal, installed=installed, powers=[1.0] * 6, exposure=exp)
                )
                bgr = r_out["bgr"]
                ok = not (do_drop and 35 <= i < 45)
                if ok:
                    # Simulate coarse Stage-1 seed (jittered from true projection on frame 0 or tracked from last_pts).
                    if last_pts is None:
                        seed = r_out["keypoints_uv"] + rng.normal(0.0, 4.5, (7, 2))
                    else:
                        seed = last_pts + rng.normal(0.0, 2.5, (7, 2))
                    ref = refiner.refine(bgr, seed, K=K, D=np.zeros(5), mask_hud=False)
                    streak += 1
                    confirmed = streak >= 2
                    last_pts = ref.points.copy()
                    pose_obs = est.step(
                        ref.rvec if ref.valid else None,
                        ref.tvec_mm if ref.valid else None,
                        confirmed=confirmed,
                        dt=1 / 30,
                        geom_rmse_px=ref.geom_rmse_px,
                        edge_count=ref.edge_count,
                        inlay_count=ref.inlay_count,
                        width_px=float(np.ptp(ref.points[:6, 0])),
                    )
                    res = dict(
                        observed=True,
                        confirmed=confirmed,
                        pose=pose_obs,
                        T_base_station=est.base_pose,
                        points=ref.points,
                        inlays={k: [float(v.uv[0]), float(v.uv[1]), float(v.conf)] for k, v in ref.inlays.items()},
                    )
                    # Replace only the measurements entering DockV4. Keep the
                    # same EKF, visibility, confidence, dropout and tracking logic.
                    if observations in ("truth", "truth_points"):
                        res["points"] = r_out["keypoints_uv"]
                    if observations in ("truth", "truth_inlays"):
                        for slot, measurement in res["inlays"].items():
                            measurement[:2] = r_out["inlay_centers_uv"][slot - 1]
                else:
                    streak = 0
                    est.step(None, None, confirmed=False, dt=1 / 30)
                    res = dict(observed=False, confirmed=False, pose=None, T_base_station=None, points=None)

                out = ctrl.step(res, i / 30.0, i / 30.0 + 0.030)
                states[out["state"]] += 1
                if trace_dir is not None:
                    trace.append({
                        "frame": i,
                        "state": out["state"],
                        "truth_mm_rad": pose_error_3dof(truth).tolist(),
                        "estimate_mm_rad": out["error"],
                        "ready": bool(out["ready"]),
                    })
                v = np.asarray(out["velocity"], dtype=np.float64)
                if out["ready"]:
                    break
                truth = _planar_se3(*(-v / 30.0)) @ truth

            if trace_dir is not None:
                path = trace_dir / f"{observations}_{side}_{ci}.json"
                path.write_text(json.dumps(trace, allow_nan=False), encoding="utf-8")
            err = pose_error_3dof(truth)
            within = bool(np.all(np.abs(err) <= [10.0, 8.0, np.deg2rad(1.5)]))
            print(
                f"  case {ci} init={init} exp={exp:+.1f} units={len(installed)} drop={do_drop}: "
                f"ready={out['ready']} frames={i+1} within_tol={within} "
                f"final=[{err[0]:+.2f}mm, {err[1]:+.2f}mm, {np.rad2deg(err[2]):+.2f}deg]"
            )
            results.append(
                {
                    "init": init,
                    "observations": observations,
                    "mirrored": mirrored,
                    "false_ready": bool(out["ready"] and not within),
                    "focal_px": focal,
                    "initial_in_view": initial_in_view,
                    "controller_states": dict(states),
                    "exposure": exp,
                    "units": len(installed),
                    "dropout": do_drop,
                    "ready": bool(out["ready"]),
                    "frames": i + 1,
                    "within_tol": within,
                    "final_err_mm_rad": err.tolist(),
                }
            )
    finally:
        renderer.close()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--diagnostics", type=Path, help="Write original and mirrored measurement ablations here",
    )
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1 if args.diagnostics else 4)
    if args.diagnostics:
        results = []
        for source in ("vision", "truth", "truth_inlays", "truth_points"):
            for mirrored in (False, True):
                results.extend(run_rendered_closed_loop(
                    observations=source, mirrored=mirrored, trace_dir=args.diagnostics,
                ))
        (args.diagnostics / "summary.json").write_text(
            json.dumps(results, indent=2, allow_nan=False), encoding="utf-8"
        )
        return
    p = run_point_stress()
    r = run_rendered_closed_loop("hybrid")
    (EVAL_DIR / "eval_docking_results.json").write_text(
        json.dumps({"point_stress": p, "rendered_closed_loop": r}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
