"""Summarize uncalibrated seven-point detection and occlusion tracks."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def describe(values):
    if not values:
        return None
    return dict(zip(("median", "p95", "max"), np.round(np.percentile(values, [50, 95, 100]), 4).tolist()))


def subset(rows):
    hits = [r for r in rows if "fine" in r]
    return dict(
        total=len(rows),
        detected=len(hits),
        center_px=describe([r["fine"][6] for r in hits]),
        corners_px=describe([x for r in hits for x in r["fine"][:6]]),
        within_5px=sum(r["fine"][6] <= 5 for r in hits),
    )


def images(rows):
    return dict(
        all=subset(rows),
        units={k: subset([r for r in rows if r["units"] == k]) for k in range(7)},
        yaw={
            f"{lo}-{hi}": subset([r for r in rows if lo <= abs(r["yaw"]) < hi])
            for lo, hi in [(0, 15), (15, 30), (30, 45)]
        },
        near=subset([r for r in rows if r["distance"] <= 0.82]),
        far=subset([r for r in rows if r["distance"] > 0.82]),
    )


def dark(path, truth):
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    if len(truth) != len(rows) or any(r["frame"] != t["frame"] for r, t in zip(rows, truth)):
        raise ValueError("Frame mismatch")
    results = {}
    for kind in ("visible", "partial", "full"):
        pairs = [(r, t) for r, t in zip(rows, truth) if t["occlusion"] == kind]
        errors = [
            np.linalg.norm(np.array([r["center"]["x"], r["center"]["y"]]) - t["rib_junction"])
            for r, t in pairs
            if r["found"]
        ]
        results[kind] = dict(states=Counter(r["track_state"] for r, t in pairs), center_px=describe(errors))
    results["recovery_frames"] = []
    for i in range(1, len(rows)):
        if truth[i - 1]["occlusion"] == "full" and truth[i]["occlusion"] != "full":
            results["recovery_frames"].append(
                next((j - i for j in range(i, len(rows)) if rows[j]["found"]), None)
            )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("truth", type=Path)
    args = parser.parse_args()
    root = args.results
    truth = json.loads(args.truth.read_text())["frames"]
    result = {k: images(json.loads((root / (k + ".json")).read_text())) for k in ["train", "val"]}
    result["dark"] = {k: dark(root / ("dark" + k + ".jsonl"), truth) for k in ["base", "precise"]}
    print(json.dumps(result, indent=2))
