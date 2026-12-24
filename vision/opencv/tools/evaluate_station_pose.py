"""Score held-out Blender frames and compare paired field-video CAD results."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from station_wireframe import StationWireframe, _Pose, _project
from station_yolo_pose import YoloPoseDetector, solve_station_pose


def errors(values):
    if not values:
        return {"n": 0, "median_px": None, "p95_px": None}
    return dict(n=len(values), median_px=float(np.median(values)),
                p95_px=float(np.percentile(values, 95)))


def synthetic(args):
    model = YoloPoseDetector(args.weights, args.dataset / "keypoints.json")
    counts, groups, solvers = Counter(), {}, Counter()
    point_types = {"face": np.arange(6), "junction": np.array([6])}
    pixel_errors = {key: [] for key in point_types}
    projected_errors = {key: [] for key in point_types}
    keypoint_coverage = Counter()
    for path in sorted((args.dataset / "meta/test").glob("*.json")):
        data = json.loads(path.read_text())
        image = cv2.imread(str(args.dataset / data["image"]))
        camera = np.array(data["camera_matrix"])
        truth = np.array([p["pixel"] for p in data["points"]])
        visible = np.array([p["status"] == "visible" for p in data["points"]])
        subgroup = "with_blocker" if data["occlusion"] else "without_blocker"
        group = groups.setdefault(subgroup, dict(
            positives=0, predicted=0, candidate=0, points=[], center=[], projected=[], oracle_center=[],
        ))
        counts["frames"] += 1
        pred = model.predict(image)
        if data["bbox_px"] is None:
            counts["negative"] += 1
            if pred is not None:
                counts["negative_box_detection"] += 1
                if solve_station_pose(model.landmarks, *pred, camera, max_error=4.) is not None:
                    counts["negative_pose"] += 1
            continue
        counts["positive"] += 1
        group["positives"] += 1
        keypoint_coverage["visible_ground_truth"] += int(visible.sum())
        oracle = solve_station_pose(model.landmarks, truth, visible.astype(float), camera, max_error=4.)
        if oracle is not None:
            counts["positive_pose_possible_from_truth"] += 1
            oracle_center = _project(model.landmarks.xyz[6:7], oracle.pose, camera)[0][0]
            group["oracle_center"].append(float(np.linalg.norm(oracle_center - truth[6])))
        if pred is None:
            continue
        group["predicted"] += 1
        points, scores = pred
        confident = scores >= .50
        usable = visible & confident
        keypoint_coverage["confident_visible"] += int(usable.sum())
        keypoint_coverage["confident_occluded_or_absent"] += int((confident & ~visible).sum())
        raw_error = np.linalg.norm(points - truth, axis=1)
        group["points"].extend(raw_error[usable].tolist())
        for kind, indices in point_types.items():
            pixel_errors[kind].extend(raw_error[indices[usable[indices]]].tolist())
        fit = solve_station_pose(model.landmarks, points, scores, camera, max_error=4.)
        if fit is None:
            continue
        group["candidate"] += 1
        solvers[fit.solver] += 1
        projected = _project(model.landmarks.xyz, fit.pose, camera)[0]
        group["center"].append(float(np.linalg.norm(projected[6] - truth[6])))
        cad_error = np.linalg.norm(projected - truth, axis=1)
        group["projected"].extend(cad_error[visible].tolist())
        for kind, indices in point_types.items():
            projected_errors[kind].extend(cad_error[indices[visible[indices]]].tolist())
    return dict(counts=dict(counts), solvers=dict(solvers), keypoint_coverage=dict(keypoint_coverage),
                raw_keypoints={kind: errors(values) for kind, values in pixel_errors.items()},
                projected_keypoints={kind: errors(values) for kind, values in projected_errors.items()},
                groups={name: {k: errors(v) if isinstance(v, list) else v for k, v in row.items()}
                        for name, row in groups.items()})


def _read_records(path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if not records or any(row["frame"] != i for i, row in enumerate(records)):
        raise ValueError(f"Expected sequential frame numbers in {path}")
    return records


def _fit(record):
    p = record.get("cad_pose")
    if p is None or record.get("track_state") not in ("measured", "tracked"):
        return None
    return _Pose(np.array(p["rotation_vector"]), np.array(p["translation_mm"]))


def _draw_segments(crop, record, left, top):
    for wire in record.get("wireframe", []):
        for line in wire["strokes"]:
            pixels = np.rint([(p["x"] - left, p["y"] - top) for p in line["points"]]).astype(np.int32)
            green = wire["unit_id"] is None
            color = (117, 238, 101) if green else (40, 224, 255)
            if line["observed"]:
                cv2.polylines(crop, [pixels], False, (17, 23, 24), 3, cv2.LINE_AA)
                cv2.polylines(crop, [pixels], False, color, 1, cv2.LINE_AA)
            else:
                for start in range(0, len(pixels)-1, 4):
                    cv2.polylines(crop, [pixels[start:start+3]], False, tuple(int(.65*c) for c in color), 1, cv2.LINE_AA)
    fit = record.get("cad_pose")
    if fit is not None:
        center = fit["projected_junction"]
        start = (round(center["x"] - left), round(center["y"] - top))
        for point in fit["projected_rib_tips"]:
            end = (round(point["x"] - left), round(point["y"] - top))
            if record.get("track_state") == "predicted":
                a = tuple(round(.6*x+.4*y) for x,y in zip(start,end))
                b = tuple(round(.4*x+.6*y) for x,y in zip(start,end))
                cv2.line(crop, start, a, (85, 198, 86), 2, cv2.LINE_AA)
                cv2.line(crop, b, end, (85, 198, 86), 2, cv2.LINE_AA)
            else:
                cv2.line(crop, start, end, (74, 235, 105), 2, cv2.LINE_AA)


def field(args):
    baseline = _read_records(args.baseline)
    hybrid = _read_records(args.hybrid)
    if len(baseline) != len(hybrid):
        raise ValueError("Baseline and hybrid need the same clip and frame count")
    marks = json.loads(args.marks.read_text())
    capture = cv2.VideoCapture(str(args.video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    model = StationWireframe()
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if min(fps, width, height) <= 0:
        raise ValueError(f"Unreadable video: {args.video}")
    camera = model._camera((height, width))
    shaft_midpoints = np.vstack([
        model._to_station(np.array([[0., 73., 0.]]), slot) for slot in model.slots
    ])
    xyz = np.vstack((model.face, shaft_midpoints))
    compared, per_frame = {"opencv": [], "hybrid": []}, {}
    compared_face = {"opencv": [], "hybrid": []}
    compared_junction = {"opencv": [], "hybrid": []}
    for index, mark in marks.items():
        truth = np.array(mark["manual_pixels"])
        ids = np.array(mark["landmark_indices"])
        measurements = (_fit(baseline[int(index)]), _fit(hybrid[int(index)]))
        face = ids < 6
        junction = None
        if face.sum() >= 4:
            homography, _ = cv2.findHomography(xyz[ids[face], :2], truth[face])
            if homography is not None:
                junction = cv2.perspectiveTransform(model.ribs[None, :1, :2], homography)[0, 0]
        row = {}
        for mode, fit in zip(compared, measurements):
            if fit is None:
                row[mode] = None
                continue
            offsets = np.linalg.norm(_project(xyz[ids], fit, camera)[0] - truth, axis=1)
            row[mode] = dict(shaft_px=offsets[~face].tolist(), face_px=offsets[face].tolist())
            if junction is not None:
                center = _project(model.ribs[:1], fit, camera)[0][0]
                row[mode]["junction_from_face_marks_px"] = float(np.linalg.norm(center - junction))
            if all(p is not None for p in measurements):
                compared[mode].extend(row[mode]["shaft_px"])
                compared_face[mode].extend(row[mode]["face_px"])
                if junction is not None:
                    compared_junction[mode].append(row[mode]["junction_from_face_marks_px"])
        per_frame[index] = row

    states = {name: dict(Counter(row.get("track_state", "unknown") for row in rows))
              for name, rows in (("opencv", baseline), ("hybrid", hybrid))}
    coverage = {name: sum(state.get(k, 0) for k in ("measured", "tracked")) for name,state in states.items()}
    shaft_metrics = {name: errors(values) for name, values in compared.items()}
    old_p95 = shaft_metrics["opencv"]["p95_px"]
    new_p95 = shaft_metrics["hybrid"]["p95_px"]
    sources = Counter(row["measurement_source"] for row in hybrid
                      if row.get("track_state") == "measured" and "measurement_source" in row)
    improved = (old_p95 is not None and new_p95 is not None and new_p95 < old_p95
                and coverage["hybrid"] >= coverage["opencv"]
                and any(name.startswith("yolo") for name in sources))

    precision = getattr(args, "precision", False)
    if args.comparison:
        panel_width = min(width, 512)
        panel_height = min(height, 438)
        video = cv2.VideoWriter(str(args.comparison), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                (2 * panel_width, panel_height + 28))
        try:
            if not video.isOpened():
                raise OSError(f"Cannot write {args.comparison}")
            for base_row, hybrid_row in zip(baseline, hybrid):
                ok, frame = capture.read()
                if not ok:
                    raise ValueError("Video ended before frame records")
                center = base_row.get("cad_pose", {}).get("projected_junction", {"x": width / 2, "y": height / 2})
                left = int(np.clip(center["x"] - panel_width / 2, 0, width - panel_width))
                top = int(np.clip(center["y"] - panel_height / 2, 0, height - panel_height))
                panels = []
                for source, row in (("OpenCV baseline", base_row), ("OpenCV precision" if precision else "YOLO + OpenCV", hybrid_row)):
                    crop = frame[top:top+panel_height, left:left+panel_width].copy()
                    _draw_segments(crop, row, left, top)
                    panel = cv2.copyMakeBorder(crop, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(18,18,18))
                    status = row.get("track_state", "unknown")
                    if source == "YOLO + OpenCV" and status == "measured":
                        status = row.get("measurement_source", status)
                    cv2.putText(panel, f"{source} | {status} | {row['frame']}", (9, 18), 0,
                                .49, (245, 245, 245), 1, cv2.LINE_AA)
                    panels.append(panel)
                video.write(np.hstack(panels))
        finally:
            video.release()
    capture.release()

    return dict(frames=len(baseline), marked_frames=len(marks), paired_shaft=shaft_metrics,
                paired_face={name: errors(values) for name, values in compared_face.items()},
                paired_junction_from_face_marks={name: errors(values) for name, values in compared_junction.items()},
                track_states=states, usable_frames=coverage, hybrid_measurements=dict(sources),
                gate_passed=bool(improved), per_frame=per_frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    synth = modes.add_parser("synthetic")
    synth.add_argument("dataset", type=Path)
    synth.add_argument("weights", type=Path)
    real = modes.add_parser("field")
    for name in ("baseline", "hybrid", "marks", "video"):
        real.add_argument(name, type=Path)
    real.add_argument("--comparison", type=Path)
    real.add_argument("--precision", action="store_true", help="Compare two pure OpenCV runs")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    report = synthetic(args) if args.mode == "synthetic" else field(args)
    if getattr(args, "precision", False):
        report.pop("gate_passed")
        report.pop("hybrid_measurements")
        def rename(data):
            if isinstance(data, dict):
                return {{"opencv": "baseline", "hybrid": "precision"}.get(k,k): rename(v) for k,v in data.items()}
            return data
        report = rename(report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
