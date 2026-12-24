"""Score native pose logs on the V4 arena and frozen rib references."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

V4 = Path(__file__).resolve().parents[1] / "v4"
MODES = ("raw", "m3", "filter")


def read(path, n):
    rows = [list(map(float, line.split())) for line in path.read_text().splitlines()]
    if len(rows) != n or any(row[0] != i or len(row) not in (7, 15)
                             for i, row in enumerate(rows)):
        raise ValueError(f"Invalid native log {path}")
    return rows


def score(arena, logs, modes=MODES, full=False, holdout=False):
    geo = json.loads((V4 / "station_geometry.json").read_text())
    keys = np.array(geo["front_hex_corners_mm"] + [geo["rib_junction_mm"]], float)
    real = json.loads((V4 / "eval/rib_benchmark/labels.json").read_text())
    header = "scene,mode,total,poses,common,center50,center95,outer50,t50_mm,r50_deg,d2_50,d2_95"
    extended = modes != MODES
    geometry = "m5" in modes
    if geometry:
        header += ",outer95,r95_deg,width_bias50,z_abs50"
    print(header + (",error_d2_95,within10,ms50,ms95,error_d2_50,error_d2_max,depth_d2_95,angle_step95,angle_step_max" if extended else ""))
    scenes = ["approach", "crossing", "glare", "benchmark", "sample", "empty"]
    if extended:
        scenes.append("fast")
    if holdout:
        scenes = ["reverse", "slalom"]
    for scene in scenes:
        refs = {"benchmark": real, "sample": real[36:56], "empty": [None]*92}.get(scene)
        if refs is None:
            source = "crossing" if scene == "fast" else scene
            refs = list(map(json.loads, (arena / (source + ".jsonl")).read_text().splitlines()))
            if scene == "fast":
                refs = refs[::2]
        selected = list(modes)
        if "raw4" in selected and scene in ("benchmark", "sample", "empty"):
            selected.remove("raw4")  # rec is the actual pre-EKF path under --approx
        runs = [read(logs / f"{scene}-{mode}.dat", len(refs)) for mode in selected]
        if extended and not geometry and any(a[3:9] != b[3:9] for a,b in zip(runs[-2],runs[-1])):
            raise ValueError(f"M4 changed upstream evidence in {scene}")
        if not extended and any(a[3:9] != b[3:9] for a, b in zip(runs[0], runs[2])):
            raise ValueError(f"Upstream mismatch in {scene}")
        common = [all(len(row) == 15 for row in rows) for rows in zip(*runs)]
        for mode, rows in zip(selected, runs):
            center, outer, trans, rot, d2 = [], [], [], [], []
            widths, depth = [], []
            history, jitter, depth_jump, turn = [], [], [], []
            last_R = None
            for row, ref, ok in zip(rows, refs, common):
                if (not full and not ok) or len(row) != 15 or ref is None:
                    last_R = None
                    history.clear()
                    continue
                t, r = np.array(row[9:12]), np.array(row[12:])
                K = np.array(ref.get("K", [[1152., 0, 640], [0, 1152., 296], [0, 0, 1]]))
                pts = cv2.projectPoints(keys, r, t, K, None)[0].reshape(7, 2)
                err = np.linalg.norm(pts - ref["points"], axis=1)
                center.append(err[6])
                outer.append(np.median(err[:6]))
                widths.append(np.linalg.norm(pts[3]-pts[0])-np.linalg.norm(
                    np.subtract(ref["points"][3], ref["points"][0])))
                if "R" in ref:
                    depth.append(abs(t[2]-ref["t_mm"][2]))
                    trans.append(np.linalg.norm(t - ref["t_mm"]))
                    relative = cv2.Rodrigues(r)[0] @ np.array(ref["R"]).T
                    rot.append(np.degrees(np.linalg.norm(cv2.Rodrigues(relative)[0])))
                R = cv2.Rodrigues(r)[0]
                if last_R is not None:
                    turn.append(np.degrees(np.linalg.norm(cv2.Rodrigues(R @ last_R.T)[0])))
                last_R = R
                history.append(np.r_[pts[6], pts[6]-ref["points"][6], t[2]])
                if len(history) >= 3:
                    accel = history[-1]-2*history[-2]+history[-3]
                    d2.append(np.linalg.norm(accel[:2]))
                    jitter.append(np.linalg.norm(accel[2:4]))
                    depth_jump.append(abs(accel[4]))
            metrics = [(center, 50), (center, 95), (outer, 50), (trans, 50),
                       (rot, 50), (d2, 50), (d2, 95)]
            if geometry:
                metrics.extend([(outer,95), (rot,95), (widths,50), (depth,50)])
            extra = []
            if extended:
                times = [x[1] for x in rows]
                extra = [f"{np.percentile(jitter,95):.4f}" if jitter else "",
                         sum(e <= 10 for e in center), *np.round(np.percentile(times,[50,95]),2)]
                for data, q in [(jitter, 50), (jitter, 100), (depth_jump, 95), (turn, 95), (turn, 100)]:
                    extra.append(f"{np.percentile(data,q):.4f}" if data else "")
            print(scene, mode, len(rows), sum(len(x) == 15 for x in rows), sum(common),
                  *(f"{np.percentile(x, p):.4f}" if x else "" for x, p in metrics), *extra, sep=",")


if __name__ == "__main__":
    if "--m5" in sys.argv:
        score(Path(sys.argv[1]), Path(sys.argv[2]), ("m4", "m5"), "--full" in sys.argv, "--holdout" in sys.argv)
    elif "--m4" in sys.argv:
        score(Path(sys.argv[1]), Path(sys.argv[2]), ("m3", "rec", "raw4", "m4"), "--full" in sys.argv)
    else:
        score(*map(Path, sys.argv[1:]))
