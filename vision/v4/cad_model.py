"""Unified 3D CAD geometry extraction and OpenGL-to-OpenCV projection bridge.

Coordinate conventions
----------------------
1. Landmark frame (mm): origin at front rib junction on front plate plane,
   +X right, +Y up, +Z out of the front plate toward the viewer.
2. Render mesh frame (vision/render/*.npz, meters):
   +X right, +Y into the station (away from viewer), +Z up.
   Conversion: x_lm = 1000*x_r, y_lm = 1000*z_r, z_lm = -1000*y_r.
3. OpenCV camera frame (mm): +X right, +Y down, +Z forward (into scene).

Only reads static asset files from existing directories; never modifies them.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2 as cv
import numpy as np

V4_ROOT = Path(__file__).resolve().parent
VISION_ROOT = V4_ROOT.parent
REPO_ROOT = VISION_ROOT.parent

LANDMARKS_PATH = VISION_ROOT / "fusion" / "visual_landmarks.json"
RENDER_DIR = VISION_ROOT / "render"
RENDER_BASE_NPZ = RENDER_DIR / "0.npz"
CAD_FEATURES_PATH = VISION_ROOT / "cad" / "model" / "features.json"
DEFAULT_GEOMETRY_JSON = V4_ROOT / "station_geometry.json"

# Orthogonal rotation (det = +1) mapping landmark frame directions to render frame directions.
# p_render_m = (p_lm_mm / 1000.0) @ S_LM_TO_RENDER.T
S_LM_TO_RENDER = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
S_RENDER_TO_LM = S_LM_TO_RENDER.T

# Orthogonal flip (det = +1) mapping OpenGL camera coordinates to OpenCV camera coordinates.
F_GL_TO_CV = np.diag([1.0, -1.0, -1.0])


@dataclass(frozen=True)
class InlayGeometry:
    """3D geometry of a single trapezoidal light inlay in the landmark frame (mm)."""

    slot_id: int  # 1..6 (1 = top, clockwise viewed from front)
    edge_idx: int  # index of adjacent front_hex edge (edge_idx -> (edge_idx+1)%6)
    center_mm: np.ndarray  # (3,)
    normal: np.ndarray  # (3,) unit outward surface normal
    tangent_u: np.ndarray  # (3,) unit axis along long edge
    tangent_v: np.ndarray  # (3,) unit axis from inner edge toward outer edge
    polygon_mm: np.ndarray  # (M, 3) ordered CCW convex hull boundary in 3D
    corners_mm: np.ndarray  # (4, 3) [inner_left, inner_right, outer_right, outer_left]
    inner_mid_mm: np.ndarray  # (3,) midpoint of inner edge
    outer_mid_mm: np.ndarray  # (3,) midpoint of outer edge
    vertices_mm: np.ndarray  # (K, 3) deduplicated mesh vertices

    def to_dict(self) -> dict:
        return {
            "slot_id": self.slot_id,
            "edge_idx": self.edge_idx,
            "center_mm": np.round(self.center_mm, 4).tolist(),
            "normal": np.round(self.normal, 6).tolist(),
            "tangent_u": np.round(self.tangent_u, 6).tolist(),
            "tangent_v": np.round(self.tangent_v, 6).tolist(),
            "polygon_mm": np.round(self.polygon_mm, 4).tolist(),
            "corners_mm": np.round(self.corners_mm, 4).tolist(),
            "inner_mid_mm": np.round(self.inner_mid_mm, 4).tolist(),
            "outer_mid_mm": np.round(self.outer_mid_mm, 4).tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "InlayGeometry":
        poly = np.asarray(d["polygon_mm"], dtype=np.float64)
        return cls(
            slot_id=int(d["slot_id"]),
            edge_idx=int(d["edge_idx"]),
            center_mm=np.asarray(d["center_mm"], dtype=np.float64),
            normal=np.asarray(d["normal"], dtype=np.float64),
            tangent_u=np.asarray(d["tangent_u"], dtype=np.float64),
            tangent_v=np.asarray(d["tangent_v"], dtype=np.float64),
            polygon_mm=poly,
            corners_mm=np.asarray(d["corners_mm"], dtype=np.float64),
            inner_mid_mm=np.asarray(d["inner_mid_mm"], dtype=np.float64),
            outer_mid_mm=np.asarray(d["outer_mid_mm"], dtype=np.float64),
            vertices_mm=poly,
        )


@dataclass(frozen=True)
class StationGeometry:
    """Complete 3D station geometry in landmark frame (mm)."""

    hex_corners_mm: np.ndarray  # (6, 3) left, upper_left, upper_right, right, lower_right, lower_left
    rib_junction_mm: np.ndarray  # (3,)
    keypoints7_mm: np.ndarray  # (7, 3) hex_corners + [rib_junction]
    fastener_holes_mm: np.ndarray  # (12, 3)
    inlays: Dict[int, InlayGeometry]  # keys 1..6
    inlay_centers_mm: np.ndarray  # (6, 3) ordered slot 1..6
    inlay_normals: np.ndarray  # (6, 3) ordered slot 1..6

    @property
    def hex_width_mm(self) -> float:
        return float(np.ptp(self.hex_corners_mm[:, 0]))

    def edge_endpoints_mm(self, edge_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        return self.hex_corners_mm[edge_idx], self.hex_corners_mm[(edge_idx + 1) % 6]

    def to_dict(self) -> dict:
        return {
            "unit": "mm",
            "coordinate_system": (
                "Landmark frame: origin at front rib junction, "
                "+X right, +Y up, +Z out of front plate"
            ),
            "front_hex_order": [
                "left",
                "upper_left",
                "upper_right",
                "right",
                "lower_right",
                "lower_left",
            ],
            "front_hex_corners_mm": np.round(self.hex_corners_mm, 4).tolist(),
            "rib_junction_mm": np.round(self.rib_junction_mm, 4).tolist(),
            "fastener_holes_mm": np.round(self.fastener_holes_mm, 4).tolist(),
            "inlays": [self.inlays[k].to_dict() for k in range(1, 7)],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "StationGeometry":
        hex6 = np.asarray(d["front_hex_corners_mm"], dtype=np.float64)
        rib = np.asarray(d["rib_junction_mm"], dtype=np.float64)
        kp7 = np.vstack([hex6, rib[None, :]])
        holes = np.asarray(d["fastener_holes_mm"], dtype=np.float64)
        inlays = {int(item["slot_id"]): InlayGeometry.from_dict(item) for item in d["inlays"]}
        return cls(
            hex_corners_mm=hex6,
            rib_junction_mm=rib,
            keypoints7_mm=kp7,
            fastener_holes_mm=holes,
            inlays=inlays,
            inlay_centers_mm=np.vstack([inlays[k].center_mm for k in range(1, 7)]),
            inlay_normals=np.vstack([inlays[k].normal for k in range(1, 7)]),
        )


def _deduplicate_vertices(pts: np.ndarray, normals: np.ndarray, tol_mm: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """Deduplicate vertices within rounding tolerance while averaging their normals."""
    keys = np.round(pts / tol_mm).astype(np.int64)
    buckets: Dict[Tuple[int, int, int], List[int]] = {}
    for idx, k in enumerate(map(tuple, keys)):
        buckets.setdefault(k, []).append(idx)
    uniq_pts = []
    uniq_n = []
    for idxs in buckets.values():
        uniq_pts.append(pts[idxs].mean(axis=0))
        n = normals[idxs].mean(axis=0)
        norm = np.linalg.norm(n)
        uniq_n.append(n / norm if norm > 1e-8 else np.array([0.0, 0.0, 1.0]))
    return np.asarray(uniq_pts, dtype=np.float64), np.asarray(uniq_n, dtype=np.float64)


def _fit_trapezoid_corners(uv: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute [inner_left, inner_right, outer_right, outer_left] and midpoints in 2D tangent plane.

    Assumes u runs along the long axis and v runs from inner edge (low v) to outer edge (high v).
    """
    v_min, v_max = uv[:, 1].min(), uv[:, 1].max()
    v_span = v_max - v_min
    inner_pts = uv[uv[:, 1] <= v_min + 0.18 * v_span]
    outer_pts = uv[uv[:, 1] >= v_max - 0.18 * v_span]
    inner_mid = np.array([0.5 * (inner_pts[:, 0].min() + inner_pts[:, 0].max()), np.median(inner_pts[:, 1])])
    outer_mid = np.array([0.5 * (outer_pts[:, 0].min() + outer_pts[:, 0].max()), np.median(outer_pts[:, 1])])

    # Intersect robust horizontal lines at inner/outer bands with extreme left/right slanted lines.
    u_min_pts = uv[uv[:, 0] <= np.percentile(uv[:, 0], 15)]
    u_max_pts = uv[uv[:, 0] >= np.percentile(uv[:, 0], 85)]

    def _fit_u_of_v(pts: np.ndarray) -> Tuple[float, float]:
        if len(pts) >= 2 and np.ptp(pts[:, 1]) > 1.0:
            slope, intercept = np.polyfit(pts[:, 1], pts[:, 0], 1)
            return float(slope), float(intercept)
        return 0.0, float(np.median(pts[:, 0]))

    sl_l, ic_l = _fit_u_of_v(u_min_pts)
    sl_r, ic_r = _fit_u_of_v(u_max_pts)
    vi, vo = float(inner_mid[1]), float(outer_mid[1])
    corners = np.array(
        [
            [sl_l * vi + ic_l, vi],  # inner_left
            [sl_r * vi + ic_r, vi],  # inner_right
            [sl_r * vo + ic_r, vo],  # outer_right
            [sl_l * vo + ic_l, vo],  # outer_left
        ],
        dtype=np.float64,
    )
    return corners, inner_mid, outer_mid


def extract_station_geometry(
    landmarks_path: Path = LANDMARKS_PATH,
    render_npz_path: Path = RENDER_BASE_NPZ,
) -> StationGeometry:
    """Extract unified 3D station geometry from visual_landmarks.json and render/0.npz."""
    land = json.loads(landmarks_path.read_text(encoding="utf-8"))
    hex6 = np.asarray(land["front_hex_corners"], dtype=np.float64)
    rib = np.asarray(land["rib_junction"], dtype=np.float64)
    holes = np.asarray(land["front_fastener_holes"], dtype=np.float64)

    with np.load(render_npz_path) as data:
        verts = data["v"]  # (N, 9): pos(3), normal(3), attr(3)

    edge_mids = np.array([0.5 * (hex6[i] + hex6[(i + 1) % 6]) for i in range(6)], dtype=np.float64)
    edge_angles = np.arctan2(edge_mids[:, 1], edge_mids[:, 0])

    inlays: Dict[int, InlayGeometry] = {}
    used_edges = set()

    for iid in range(1, 7):
        mask = np.abs(verts[:, 6] + float(iid)) < 0.25
        if not np.any(mask):
            raise ValueError(f"Inlay slot {iid} not found in {render_npz_path}")
        raw_pts_m = verts[mask, :3].astype(np.float64)
        raw_n = verts[mask, 3:6].astype(np.float64)

        pts_lm = (raw_pts_m @ S_RENDER_TO_LM.T) * 1000.0
        n_lm = raw_n @ S_RENDER_TO_LM.T
        uniq_pts, uniq_n = _deduplicate_vertices(pts_lm, n_lm, tol_mm=0.05)

        center = uniq_pts.mean(axis=0)
        mean_n = uniq_n.mean(axis=0)
        mean_n /= np.linalg.norm(mean_n)
        if np.dot(mean_n, center) < 0.0:
            mean_n = -mean_n

        # Match inlay to nearest front-hex edge by azimuth angle.
        inlay_angle = float(np.arctan2(center[1], center[0]))
        ang_diff = np.abs(np.angle(np.exp(1j * (edge_angles - inlay_angle))))
        edge_idx = int(np.argmin(ang_diff))
        if np.rad2deg(ang_diff[edge_idx]) > 10.0:
            raise ValueError(f"Inlay {iid} angle mismatch: {np.rad2deg(ang_diff[edge_idx]):.2f} deg")
        if edge_idx in used_edges:
            raise ValueError(f"Duplicate edge mapping for inlay {iid} -> edge {edge_idx}")
        used_edges.add(edge_idx)

        # Tangent plane basis: t_u along adjacent front-hex edge, t_v outward (inner -> outer).
        edge_vec = hex6[(edge_idx + 1) % 6] - hex6[edge_idx]
        t_u = edge_vec - np.dot(edge_vec, mean_n) * mean_n
        t_u /= np.linalg.norm(t_u)
        t_v = np.cross(mean_n, t_u)
        if np.dot(t_v, center) < 0.0:
            t_u = -t_u
            t_v = np.cross(mean_n, t_u)
        t_v /= np.linalg.norm(t_v)

        # Project vertices onto tangent plane (and record exact signed plane offset for accuracy).
        rel = uniq_pts - center
        uv = np.column_stack([rel @ t_u, rel @ t_v]).astype(np.float32)
        hull_idx = cv.convexHull(uv, returnPoints=False).ravel()
        # Keep CCW order in (u, v).
        hull_uv = uv[hull_idx].astype(np.float64)
        hull_3d = uniq_pts[hull_idx]

        # Recompute mean plane offset from hull and exact 4 trapezoid corners.
        # Project corner estimates onto the best-fit plane through the unique vertices.
        d_offsets = rel @ mean_n
        d_med = float(np.median(d_offsets))
        plane_origin = center + d_med * mean_n
        uv_f64 = np.column_stack([rel @ t_u, rel @ t_v])
        corners_uv, inner_uv, outer_uv = _fit_trapezoid_corners(uv_f64)

        def _uv_to_3d(xy: np.ndarray) -> np.ndarray:
            return plane_origin + xy[..., :1] * t_u + xy[..., 1:2] * t_v

        corners_3d = _uv_to_3d(corners_uv)
        inner_mid_3d = _uv_to_3d(inner_uv[None, :])[0]
        outer_mid_3d = _uv_to_3d(outer_uv[None, :])[0]

        inlays[iid] = InlayGeometry(
            slot_id=iid,
            edge_idx=edge_idx,
            center_mm=center,
            normal=mean_n,
            tangent_u=t_u,
            tangent_v=t_v,
            polygon_mm=hull_3d,
            corners_mm=corners_3d,
            inner_mid_mm=inner_mid_3d,
            outer_mid_mm=outer_mid_3d,
            vertices_mm=uniq_pts,
        )

    return StationGeometry(
        hex_corners_mm=hex6,
        rib_junction_mm=rib,
        keypoints7_mm=np.vstack([hex6, rib[None, :]]),
        fastener_holes_mm=holes,
        inlays=inlays,
        inlay_centers_mm=np.vstack([inlays[k].center_mm for k in range(1, 7)]),
        inlay_normals=np.vstack([inlays[k].normal for k in range(1, 7)]),
    )


def save_station_geometry(geom: StationGeometry, path: Path = DEFAULT_GEOMETRY_JSON) -> None:
    path.write_text(json.dumps(geom.to_dict(), indent=2) + "\n", encoding="utf-8")


def load_station_geometry(path: Path = DEFAULT_GEOMETRY_JSON) -> StationGeometry:
    if path.is_file():
        return StationGeometry.from_dict(json.loads(path.read_text(encoding="utf-8")))
    geom = extract_station_geometry()
    save_station_geometry(geom, path)
    return geom


def gl_view_to_cv_pose(
    world_to_camera: np.ndarray,
    focal: float,
    size: int = 448,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert vision/render/engine.py OpenGL view matrix to OpenCV (R, t_mm, K) for landmark frame.

    Returns
    -------
    R_lm_to_cv : (3, 3) float64 rotation matrix (det = +1)
    t_lm_to_cv_mm : (3,) float64 translation vector in mm
    K : (3, 3) float64 camera intrinsic matrix matching pixel-center coordinates
    """
    M = np.asarray(world_to_camera, dtype=np.float64)
    if M.shape != (4, 4):
        raise ValueError(f"Expected 4x4 world_to_camera, got {M.shape}")
    R_lm_to_cv = F_GL_TO_CV @ M[:3, :3] @ S_LM_TO_RENDER
    t_lm_to_cv_mm = (F_GL_TO_CV @ M[:3, 3]) * 1000.0
    c = size * 0.5 - 0.5
    K = np.array([[focal, 0.0, c], [0.0, focal, c], [0.0, 0.0, 1.0]], dtype=np.float64)
    return R_lm_to_cv, t_lm_to_cv_mm, K


def project_points(
    pts_mm: np.ndarray,
    rvec: np.ndarray,
    tvec_mm: np.ndarray,
    K: np.ndarray,
    D: np.ndarray | None = None,
) -> np.ndarray:
    """Project 3D landmark-frame points (mm) to 2D image pixels."""
    r = np.asarray(rvec, dtype=np.float64)
    if r.shape == (3, 3):
        r, _ = cv.Rodrigues(r)
    dist = np.zeros(5, dtype=np.float64) if D is None else np.asarray(D, dtype=np.float64)
    pts = np.asarray(pts_mm, dtype=np.float64).reshape(-1, 3)
    uv, _ = cv.projectPoints(pts, r.reshape(3, 1), np.asarray(tvec_mm, dtype=np.float64).reshape(3, 1), K, dist)
    return uv.reshape(-1, 2)


def inlay_visible_mask(
    geom: StationGeometry,
    R_lm_to_cv: np.ndarray,
    t_lm_to_cv_mm: np.ndarray,
    min_cos: float = 0.05,
) -> np.ndarray:
    """Return boolean (6,) array indicating which inlays face toward the camera."""
    cam_pos_lm = -(R_lm_to_cv.T @ t_lm_to_cv_mm)
    vis = np.zeros(6, dtype=bool)
    for idx, iid in enumerate(range(1, 7)):
        inlay = geom.inlays[iid]
        ray = cam_pos_lm - inlay.center_mm
        dist = np.linalg.norm(ray)
        if dist < 1e-6:
            continue
        vis[idx] = float(np.dot(inlay.normal, ray / dist)) > min_cos
    return vis


def estimate_approx_K(width: int, height: int, focal_ratio: float = 0.9) -> np.ndarray:
    """Approximate pinhole intrinsics strictly for uncalibrated 2D perspective consistency."""
    f = float(focal_ratio * max(width, height))
    return np.array([[f, 0.0, width * 0.5], [0.0, f, height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)


def verify_projection_alignment(num_views: int = 10) -> dict:
    """Verify exact OpenGL-to-OpenCV projection against vision/render/engine.py alpha IDs."""
    import sys

    render_dir_str = str(RENDER_DIR)
    if render_dir_str not in sys.path:
        sys.path.insert(0, render_dir_str)
    import engine  # type: ignore

    geom = extract_station_geometry()
    save_station_geometry(geom, DEFAULT_GEOMETRY_JSON)

    renderer = engine.Renderer(RENDER_DIR)
    rng = np.random.default_rng(202704)
    centroid_errs: List[float] = []
    ious: List[float] = []
    checked = 0

    for i in range(num_views):
        yaw, pitch, roll = rng.uniform([-42, -25, -14], [42, 25, 14])
        a, b, c = np.deg2rad([yaw, pitch, roll])
        z = np.array([np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), np.sin(b)])
        x = np.array([np.cos(a), np.sin(a), 0.0])
        y = np.cross(z, x)
        focal = float(rng.uniform(620, 1060))
        span = float(rng.uniform(110, 260))
        d = 0.147 * focal / span
        M = np.eye(4)
        M[:3, :3] = [x * np.cos(c) + y * np.sin(c), y * np.cos(c) - x * np.sin(c), z]
        off = rng.uniform(-35, 35, 2)
        M[:3, 3] = [off[0] * d / focal, off[1] * d / focal, -d]

        view = dict(
            world_to_camera=M.tolist(),
            focal=focal,
            installed=[] if i % 3 == 0 else [1, 2, 3, 4, 5, 6],
            powers=[1.0] * 6,
            exposure=0.0,
        )
        _, mask = renderer.render(view)
        R_cv, t_cv, K = gl_view_to_cv_pose(M, focal, size=engine.WIDTH)
        rvec, _ = cv.Rodrigues(R_cv)

        for iid in range(1, 7):
            gt = mask == iid
            if gt.sum() < 40:
                continue
            inlay = geom.inlays[iid]
            poly_uv = project_points(inlay.polygon_mm, rvec, t_cv, K)
            pred = np.zeros_like(mask, dtype=np.uint8)
            cv.fillConvexPoly(pred, np.rint(poly_uv).astype(np.int32), 1)
            pred_b = pred.astype(bool)

            inter = int((gt & pred_b).sum())
            union = int((gt | pred_b).sum())
            if union == 0:
                continue
            iou = inter / union
            gy, gx = np.nonzero(gt)
            py, px = np.nonzero(pred_b)
            gt_c = np.array([gx.mean(), gy.mean()])
            pr_c = np.array([px.mean(), py.mean()])
            err = float(np.linalg.norm(gt_c - pr_c))

            centroid_errs.append(err)
            ious.append(iou)
            checked += 1

    renderer.ctx.release()
    summary = {
        "views": num_views,
        "inlays_checked": checked,
        "centroid_err_median_px": float(np.median(centroid_errs)),
        "centroid_err_max_px": float(np.max(centroid_errs)),
        "iou_median": float(np.median(ious)),
        "iou_min": float(np.min(ious)),
        "edge_mapping": {k: geom.inlays[k].edge_idx for k in range(1, 7)},
    }
    return summary


if __name__ == "__main__":
    geom = extract_station_geometry()
    save_station_geometry(geom, DEFAULT_GEOMETRY_JSON)
    print(f"Saved {DEFAULT_GEOMETRY_JSON}")
    print("Hex width (mm):", round(geom.hex_width_mm, 2))
    for k in range(1, 7):
        inl = geom.inlays[k]
        print(
            f"  inlay {k} -> hex edge {inl.edge_idx}->{((inl.edge_idx+1)%6)}: "
            f"center={np.round(inl.center_mm, 2)} normal={np.round(inl.normal, 3)} "
            f"hull_pts={len(inl.polygon_mm)}"
        )
    print("Running projection alignment check against vision/render/engine.py ...")
    stats = verify_projection_alignment(10)
    print(json.dumps(stats, indent=2))
