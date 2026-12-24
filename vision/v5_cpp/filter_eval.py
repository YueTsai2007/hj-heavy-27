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


def score(arena, logs):
    geo = json.loads((V4 / "station_geometry.json").read_text())
    keys = np.array(geo["front_hex_corners_mm"] + [geo["rib_junction_mm"]], float)
    real = json.loads((V4 / "eval/rib_benchmark/labels.json").read_text())
    print("scene,mode,total,poses,common,center50,center95,outer50,t50_mm,r50_deg,d2_50,d2_95")
    for scene in ("approach", "crossing", "glare", "benchmark", "sample", "empty"):
        refs = {"benchmark": real, "sample": real[36:56], "empty": [None]*92}.get(scene)
        if refs is None:
            refs = list(map(json.loads, (arena / (scene + ".jsonl")).read_text().splitlines()))
        runs = [read(logs / f"{scene}-{mode}.dat", len(refs)) for mode in MODES]
        if any(a[3:9] != b[3:9] for a, b in zip(runs[0], runs[2])):
            raise ValueError(f"Upstream mismatch in {scene}")
        common = [all(len(row) == 15 for row in rows) for rows in zip(*runs)]
        for mode, rows in zip(MODES, runs):
            center, outer, trans, rot, d2 = [], [], [], [], []
            history = []
            for row, ref, ok in zip(rows, refs, common):
                if not ok or ref is None:
                    history.clear()
                    continue
                t, r = np.array(row[9:12]), np.array(row[12:])
                K = np.array(ref.get("K", [[1152., 0, 640], [0, 1152., 296], [0, 0, 1]]))
                pts = cv2.projectPoints(keys, r, t, K, None)[0].reshape(7, 2)
                err = np.linalg.norm(pts - ref["points"], axis=1)
                center.append(err[6])
                outer.append(np.median(err[:6]))
                if "R" in ref:
                    trans.append(np.linalg.norm(t - ref["t_mm"]))
                    relative = cv2.Rodrigues(r)[0] @ np.array(ref["R"]).T
                    rot.append(np.degrees(np.linalg.norm(cv2.Rodrigues(relative)[0])))
                history.append(pts[6])
                if len(history) >= 3:
                    d2.append(np.linalg.norm(history[-1]-2*history[-2]+history[-3]))
            metrics = [(center, 50), (center, 95), (outer, 50), (trans, 50),
                       (rot, 50), (d2, 50), (d2, 95)]
            print(scene, mode, len(rows), sum(len(x) == 15 for x in rows), sum(common),
                  *(f"{np.percentile(x, p):.4f}" if x else "" for x, p in metrics), sep=",")


if __name__ == "__main__":
    score(*map(Path, sys.argv[1:]))
