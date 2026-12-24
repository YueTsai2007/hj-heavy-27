"""Unified latest-frame camera capture stream (always includes captured_at, dropped, frame_age_ms)."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Iterator

import cv2 as cv

from vision.v4.detector import DEFAULT_STAGE1_WEIGHTS
from vision.v4.roi_net import DEFAULT_ROI_WEIGHTS
from vision.v4.tracker import StationTrackerV4


class LatestFrame:
    """Single-slot latest-frame reader that drops stale buffered frames."""

    def __init__(self, cap: cv.VideoCapture):
        self.cap = cap
        self.cv = threading.Condition()
        self.frame = None
        self.done = False
        self.dropped = 0

    def read_loop(self) -> None:
        try:
            while not self.done:
                ok, frame = self.cap.read()
                if not ok:
                    break
                ts = time.monotonic()
                with self.cv:
                    if self.frame is not None:
                        self.dropped += 1
                    self.frame = (ts, frame)
                    self.cv.notify()
        finally:
            with self.cv:
                self.done = True
                self.cv.notify_all()

    def pop(self):
        with self.cv:
            self.cv.wait_for(lambda: self.frame is not None or self.done)
            item = self.frame
            self.frame = None
            return item


def track_stream(
    camera: int | str = 0,
    mode: str = "hybrid",
    calibration: dict | None = None,
    mask_hud: bool = False,
    stage1_weights: Path = DEFAULT_STAGE1_WEIGHTS,
    roi_weights: Path = DEFAULT_ROI_WEIGHTS,
    fusion: str = "off",
    protect_seed: bool = False,
) -> Iterator[dict]:
    """Yield live tracking results with monotonic captured_at timestamps."""
    cap = cv.VideoCapture(camera)
    if not cap.isOpened():
        raise ValueError(f"Cannot open camera source: {camera}")
    width, height = int(cap.get(cv.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv.CAP_PROP_FPS) or 30.0)
    tracker = StationTrackerV4(
        (width, height),
        fps=fps,
        stage1_weights=stage1_weights,
        roi_weights=roi_weights,
        camera=calibration,
        fusion=fusion, protect_seed=protect_seed,
        mode=mode,
        mask_hud=mask_hud,
    )
    reader = LatestFrame(cap)
    worker = threading.Thread(target=reader.read_loop, daemon=True)
    worker.start()
    try:
        while True:
            item = reader.pop()
            if item is None:
                break
            captured_at, frame = item
            result = tracker.step(frame, timestamp=captured_at)
            result.update(
                captured_at=captured_at,
                dropped=reader.dropped,
                frame_age_ms=(time.monotonic() - captured_at) * 1000.0,
            )
            yield result
    finally:
        reader.done = True
        worker.join(timeout=2.0)
        cap.release()
