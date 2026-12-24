"""Project the compact station mesh into a depth and component image."""

from __future__ import annotations

from dataclasses import dataclass
import ctypes
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np


MESH_PATH = Path(__file__).resolve().parent / "model/station_raster_mesh.npz"
HUB = 1
SUPPORT = 2


@lru_cache(maxsize=1)
def _load_parts():
    with np.load(MESH_PATH) as mesh:
        return {slot: (mesh[f"vertices_{slot}"], mesh[f"faces_{slot}"]) for slot in range(1, 9)}


@lru_cache(maxsize=1)
def _native_rasterizer():
    compiler = shutil.which("cc")
    if compiler is None or sys.platform not in ("linux", "darwin"):
        return None
    source = Path(__file__).with_name("station_raster.c")
    try:
        with tempfile.TemporaryDirectory(prefix="station_raster_") as build:
            target = Path(build) / "station_raster.so"
            flags = "-dynamiclib" if sys.platform == "darwin" else "-shared"
            subprocess.run([compiler, "-O3", flags, "-fPIC", str(source), "-lm", "-o", str(target)],
                           check=True, capture_output=True, timeout=20)
            fn = ctypes.CDLL(str(target)).rasterize
    except (OSError, subprocess.SubprocessError):
        return None
    array = np.ctypeslib.ndpointer
    fn.argtypes = [ctypes.c_int] * 3 + [array(dtype=dtype, flags="C_CONTIGUOUS")
                                      for dtype in (np.float32, np.float32, np.uint8, np.int64)]
    fn.restype = None
    return fn


@dataclass(frozen=True)
class MeshImage:
    codes: np.ndarray
    inverse_depth: np.ndarray

    def part(self, slot: int):
        return self.codes == HUB if slot == 7 else self.codes // 4 == slot

    def contours(self, slot: int):
        mask = self.part(slot)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        # An outline introduced by nearer geometry belongs to the foreground, not this component.
        nearer = cv2.dilate(np.where(mask, 0., self.inverse_depth).astype(np.float32), np.ones((3, 3), np.uint8))
        visible = nearer <= self.inverse_depth * 1.004
        for contour in contours:
            points = contour[:, 0]
            if len(points) < 8:
                continue
            x, y = points.T
            height, width = mask.shape
            keep = visible[y, x] & (x > 0) & (x < width - 1) & (y > 0) & (y < height - 1)
            if np.all(keep):
                yield np.vstack((points, points[0]))
                continue
            first_hidden = int(np.flatnonzero(~keep)[0])
            points, keep = np.roll(points, -first_hidden, axis=0), np.roll(keep, -first_hidden)
            for section in np.split(points, np.flatnonzero(keep[1:] != keep[:-1]) + 1)[1::2]:
                if len(section) >= 5:
                    yield section

    def points_on_surface(self, pixels, rotation, translation, camera):
        xy = pixels.astype(int)
        depth = 1. / self.inverse_depth[xy[:, 1], xy[:, 0]]
        rays = np.column_stack(((pixels - camera[:2, 2]) / camera.diagonal()[:2], np.ones(len(pixels))))
        return (rays * depth[:, None] - translation) @ cv2.Rodrigues(rotation)[0]


class StationMesh:
    """Use original GLB surfaces, simplified offline, with perspective-correct depth."""

    _depth_scale = 1.e9

    def __init__(self, slots):
        parts = _load_parts()
        vertices, faces, codes = [], [], []
        offset = 0
        for slot in (*slots, 7, 8):
            xyz, index = parts[slot]
            if slot in slots:
                transform = slots[slot]
                means = xyz[index].mean(axis=1)
                axial = ((means - transform[:3, 3]) @ transform[:3, :3])[:, 1]
                code = slot * 4 + 1 + (axial >= 36.).astype(np.uint8) + (axial >= 109.).astype(np.uint8)
            else:
                code = np.full(len(index), HUB if slot == 7 else SUPPORT, np.uint8)
            vertices.append(xyz)
            faces.append(index + offset)
            codes.append(code)
            offset += len(xyz)
        self.vertices = np.vstack(vertices)
        self.faces = np.vstack(faces)
        self.codes = np.concatenate(codes)

    def render(self, shape, rotation, translation, camera):
        height, width = shape
        r = cv2.Rodrigues(rotation)[0].astype(np.float32)
        space = self.vertices @ r.T + np.float32(translation)
        safe_depth = np.maximum(space[:, 2], 1.)
        image = space[:, :2] / safe_depth[:, None] * np.float32(camera.diagonal()[:2]) + np.float32(camera[:2, 2])
        image -= .5  # Raster samples are at pixel centers.
        triangles = np.ascontiguousarray(image[self.faces])
        depth = np.ascontiguousarray(space[self.faces, 2])
        buffer = np.zeros(height * width, dtype=np.int64)
        native = _native_rasterizer()
        if native is not None:
            native(width, height, len(triangles), triangles, depth, self.codes, buffer)
        else:
            self._raster_numpy(buffer, width, height, triangles, depth)
        packed = buffer.reshape(height, width)
        return MeshImage((packed & 31).astype(np.uint8), np.float32((packed >> 5) / self._depth_scale))

    def _raster_numpy(self, buffer, width, height, triangles, depth):
        low = np.maximum(0., np.ceil(triangles.min(axis=1))).astype(np.int32)
        high = np.minimum((width - 1, height - 1), np.floor(triangles.max(axis=1))).astype(np.int32)
        sizes = high - low + 1
        ab = triangles[:, 1] - triangles[:, 0]
        ac = triangles[:, 2] - triangles[:, 0]
        determinant = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        active = (sizes > 0).all(axis=1) & (depth > 1.).all(axis=1) & (np.abs(determinant) > 1.e-6)
        indices = np.flatnonzero(active)
        if len(indices):
            areas = np.prod(sizes[indices], axis=1, dtype=np.int64)
            batches = np.cumsum(areas - 1) // 160_000
            for group in np.split(indices, np.flatnonzero(batches[1:] != batches[:-1]) + 1):
                self._raster_batch(buffer, width, group, low, sizes, triangles, depth, ab, ac, determinant)

    def _raster_batch(self, buffer, width, group, low, sizes, triangles, depth, ab, ac, determinant):
        heights = sizes[group, 1]
        ids = np.repeat(group, heights)
        rows = low[ids, 1] + np.arange(len(ids)) - np.repeat(np.cumsum(heights) - heights, heights)
        corners = triangles[ids]
        edges = np.roll(corners, -1, axis=1) - corners
        position = np.float32(rows[:, None]) - corners[:, :, 1]
        crossing = (edges[:, :, 1] != 0) & (position >= np.minimum(0, edges[:, :, 1])) & (position <= np.maximum(0, edges[:, :, 1]))
        fraction = np.divide(position, edges[:, :, 1], out=np.zeros_like(position), where=crossing)
        intersections = corners[:, :, 0] + fraction * edges[:, :, 0]
        begin = np.ceil(np.maximum(0., np.min(np.where(crossing, intersections, float(width)), axis=1))).astype(np.int32)
        end = np.floor(np.minimum(width - 1., np.max(np.where(crossing, intersections, -1.), axis=1))).astype(np.int32)
        runs = np.maximum(0, end - begin + 1)
        x = np.repeat(begin, runs) + np.arange(runs.sum()) - np.repeat(np.cumsum(runs) - runs, runs)
        y = np.repeat(rows, runs)
        ids = np.repeat(ids, runs)
        dx = np.float32(x) - triangles[ids, 0, 0]
        dy = np.float32(y) - triangles[ids, 0, 1]
        v = (dx * ac[ids, 1] - dy * ac[ids, 0]) / determinant[ids]
        w = (ab[ids, 0] * dy - ab[ids, 1] * dx) / determinant[ids]
        u = 1. - v - w
        inverse = u / depth[ids, 0] + v / depth[ids, 1] + w / depth[ids, 2]
        values = (np.rint(inverse * self._depth_scale).astype(np.int64) << 5) | self.codes[ids]
        np.maximum.at(buffer, y * width + x, values)
