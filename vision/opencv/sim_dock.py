import sys, json, cv2, numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "tools"))
from docking import Dock, station_base, error, T, yaw
from station_precision import (
    ShoulderLocator,
    verified_face,
    strips,
    correspond,
    INSERTS,
)
from render_arena_batch import Renderer


def run(src, out, x, z, a):
    cfg = json.load(open("dock.json"))
    from panel_flow import PanelFlow

    panel = PanelFlow()
    ctrl = Dock(cfg)
    probe = Dock(cfg)
    render = Renderer(Path(src))
    pose = station_base(x, z, np.deg2rad(a), cfg["station_height"])
    cv2.setNumThreads(1)
    video = cv2.VideoWriter(
        out + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10, (960, 510)
    )
    log = open(out + ".jsonl", "w")
    for i in range(110):
        C = np.linalg.inv(pose @ ctrl.mount)
        M = (
            np.diag([1, -1, -1, 1])
            @ C
            @ T([[1, 0, 0], [0, 0, 1], [0, -1, 0]], [0, 0, 0])
        )
        M[:3, 3] /= 1000
        f = render.render(
            dict(
                world_to_camera=M,
                index=i,
                exposure=-0.32,
                powers=[1] * 6,
                installed=list(range(1, 7)),
                focal=820,
            )
        )
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        obs = ShoulderLocator().locate(g, ctrl.K)
        pts = None if obs is None else verified_face(g, obs[0])[0]
        m = correspond(strips(g))
        obs3 = None if m is None else (INSERTS[m[0]], m[1][:, :2])
        if pts is None or probe.solve(pts, obs3) is None:
            for sigma in (1.5, 2.4):
                blurred = cv2.GaussianBlur(g, (0, 0), sigma)
                obs = ShoulderLocator().locate(blurred, ctrl.K)
                if obs is None:
                    continue
                m = correspond(strips(blurred))
                obs3 = (INSERTS[m[0]], m[1][:, :2])
                pts = verified_face(blurred, obs[0])[0]
                if probe.solve(pts, obs3) is not None:
                    break
        contrast = cv2.convertScaleAbs(g, alpha=5)
        flow = panel.track(contrast, 0.1)
        if flow is not None and (pts is None or probe.solve(pts, obs3) is None):
            from panel_flow import recover

            recovered = recover(g, flow, ctrl)
            if recovered is not None:
                pts, obs3 = flow, recovered
        state, v, info = ctrl.step(pts, 0.1, obs3, flow)
        absolute = info is not None and info["source"] == "absolute"
        if not absolute:
            pts = flow if info else None
        panel.update(contrast, pts, 0.1, absolute)
        truth = error(np.linalg.inv(pose) @ ctrl.goal)
        print(
            json.dumps(
                dict(
                    frame=i,
                    state=state,
                    truth=truth.tolist(),
                    command=v.tolist(),
                    estimate=info,
                )
            ),
            file=log,
            flush=True,
        )
        if i % 10 == 0 or state == "READY":
            print(i, state, truth, flush=True)
        if pts is not None:
            cv2.polylines(f, [np.int32(pts[:6])], True, (120, 235, 115), 2, 16)
            cv2.circle(f, tuple(np.int32(pts[6])), 4, (50, 210, 255), -1)
        im = cv2.copyMakeBorder(f, 0, 66, 0, 0, 0, value=(20, 21, 24))
        for j, (title, e) in enumerate(
            [
                ("SIM truth", truth),
                ("Estimated", info["error"] if info else [np.nan] * 3),
            ]
        ):
            cv2.putText(
                im,
                f"{title:10}  forward {e[0]:7.1f} mm   left {e[1]:7.1f} mm   yaw {np.rad2deg(e[2]):6.2f} deg",
                (14, 469 + 27 * j),
                0,
                0.56,
                (230, 230, 230),
                1,
                16,
            )
        cv2.putText(im, state, (795, 486), 0, 0.73, (95, 245, 170), 2, 16)
        cv2.putText(
            im, info["source"] if info else "lost", (15, 30), 0, 0.7, (60, 215, 255), 2
        )
        video.write(im)
        if state == "READY":
            break
        pose = pose @ T(yaw(0.1 * v[2]), [0.1 * v[0], 0.1 * v[1], 0])
    video.release()
    log.close()


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], *map(float, sys.argv[3:]))
