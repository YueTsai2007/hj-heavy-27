"""Exposure-adaptive 3D CAD geometric refiner with 6-inlay non-coplanar constraints.

Key properties:
- Zero real-shot static templates (no 354.npz / 450.npz).
- Exposure-invariant local contrast normalization for the 6 front-hex straight edges
  (eliminates V3's hardcoded np.minimum(lines, 25.0) failure on normal/bright cameras).
- Sector-constrained 6-inlay extraction in either 'hybrid' (ROIRefinerNet slot masks
  + local contrast verification) or 'geometric' (pure-CV sector top-hat) mode.
- Joint 6-DoF Levenberg-Marquardt pose refinement combining 6 front-hex lines (z=0)
  with 6 non-coplanar 3D inlays (z~=-28.5 mm), refining BOTH IPPE branches to resolve
  planar flips deterministically.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2 as cv
import numpy as np

from vision.v4.cad_model import (
    StationGeometry,
    estimate_approx_K,
    inlay_visible_mask,
    load_station_geometry,
    project_points,
)
from vision.v4.detector import fit_planar_hex7
from vision.v4.roi_net import (
    DEFAULT_ROI_WEIGHTS,
    OUT_SIZE,
    ROIRefinerPredictor,
    hud_cyan_mask,
    map_points,
)


@dataclass
class EdgeObs:
    edge_idx: int
    p0_img: np.ndarray  # (2,) observed line point near t=0.25 (undistorted if D!=0)
    p1_img: np.ndarray  # (2,) observed line point near t=0.75 (undistorted if D!=0)
    n_img: np.ndarray  # (2,) unit line normal in image space
    quality: float
    inliers: int


@dataclass
class InlayObs:
    slot_id: int  # 1..6
    uv: np.ndarray  # (2,) subpixel centroid in image space (undistorted if D!=0)
    conf: float
    source: str  # 'roi_net' | 'sector_cv' | 'silhouette'


@dataclass
class RefineResult:
    points: np.ndarray  # (7, 2) perspective-consistent projected keypoints in image pixels
    edges: List[EdgeObs]
    inlays: Dict[int, InlayObs]
    edge_count: int
    inlay_count: int
    geom_rmse_px: float
    rvec: np.ndarray  # (3,)
    tvec_mm: np.ndarray  # (3,)
    ambiguity_ratio: float
    roi_net_points: Optional[np.ndarray]
    hex_prob_48: Optional[np.ndarray]
    inlay_probs_48: Optional[np.ndarray]
    valid: bool
    used_calibrated_K: bool


def _undistort_pts(pts: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv.undistortPoints(p, K, D, P=K).reshape(-1, 2)


def _distort_pts(pts_undist: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Re-apply distortion D to undistorted pixel coordinates."""
    if not np.any(np.abs(D) > 1e-12):
        return np.asarray(pts_undist, dtype=np.float64)
    p = np.asarray(pts_undist, dtype=np.float64).reshape(-1, 2)
    xn = (p[:, 0] - K[0, 2]) / K[0, 0]
    yn = (p[:, 1] - K[1, 2]) / K[1, 1]
    pts3 = np.column_stack([xn, yn, np.ones(len(p))])
    out, _ = cv.projectPoints(pts3, np.zeros(3), np.zeros(3), K, D)
    return out.reshape(-1, 2)


def _is_valid_hex7(pts: np.ndarray, ref_pts: np.ndarray | None = None) -> bool:
    if pts is None or pts.shape != (7, 2) or not np.isfinite(pts).all():
        return False
    w = float(np.ptp(pts[:6, 0]))
    if w < 18.0:
        return False
    if not cv.isContourConvex(pts[:6].astype(np.float32)):
        return False
    if cv.pointPolygonTest(pts[:6].astype(np.float32), (float(pts[6, 0]), float(pts[6, 1])), False) < 0:
        return False
    if ref_pts is not None:
        rw = max(20.0, float(np.ptp(ref_pts[:6, 0])))
        if not (0.55 < w / rw < 1.75):
            return False
        if float(np.linalg.norm(pts[6] - ref_pts[6])) > 0.55 * rw:
            return False
    return True


def _front_plane_update(coarse: np.ndarray, proposal: np.ndarray, edges: List[EdgeObs]):
    """Constrain uncalibrated 2D updates by lines measured around the original input.

    Oblique lights are behind the plate. With unknown intrinsics their projection
    cannot independently verify a tangential shift of the front face.
    """
    span = float(np.ptp(coarse[:6], axis=0).max())
    normals = np.array([edge.n_img for edge in edges])
    if len(edges) < 4 or np.linalg.eigvalsh(normals.T @ normals)[0] < 1:
        return None
    mid = (coarse[:6] + np.roll(coarse[:6], -1, axis=0)) / 2
    offsets = np.array([e.n_img @ (e.p0_img - mid[e.edge_idx]) for e in edges])
    # Opposite sides distinguish translation from a common scale error.
    radial = np.array([e.n_img @ (mid[e.edge_idx] - coarse[6]) for e in edges]) / span
    design = np.column_stack((normals, radial))
    shift = np.linalg.lstsq(design, offsets, rcond=None)[0][:2]
    # One local edge search must not move the entire face across a bevel.
    radius = max(1., 0.02 * span)
    shift *= min(1., radius / max(np.linalg.norm(shift), 1e-9))
    anchored = coarse + shift
    # Preserve perspective corrections only within the local search uncertainty.
    delta = proposal - anchored
    # Redescending influence: a grossly inconsistent network prediction
    # should not consume another full search radius after the edge update.
    distance = np.linalg.norm(delta, axis=1).max()
    weight = 1. / (2. + (distance / radius) ** 2)
    result = anchored + weight * delta
    if not _is_valid_hex7(result, coarse):
        return None
    residual = [e.n_img @ (result[j] - e.p0_img) for e in edges
                for j in (e.edge_idx, (e.edge_idx + 1) % 6)]
    return result, float(np.sqrt(np.mean(np.square(residual))))


def _validated_roi_seed(prediction: dict, coarse: np.ndarray, xy_mm: np.ndarray) -> np.ndarray | None:
    """Allow recovery from truncated coarse detections only with mask support."""
    candidate = fit_planar_hex7(prediction["keypoints_img"], xy_mm)
    if candidate is None:
        return None
    span = max(20.0, float(np.ptp(coarse[:6], axis=0).max()))
    scale = np.ptp(candidate[:6], axis=0).max() / span
    shift = np.linalg.norm(candidate[6] - coarse[6]) / span
    if not (0.70 <= scale <= 1.65 and shift <= 0.35):
        return None
    if scale <= 1.35 and shift <= 0.28 and _is_valid_hex7(candidate, coarse):
        return candidate

    # Crops can cut off one side of a station. Compare both projected polygons
    # with the independent front-plate segmentation head in its native grid.
    mask = prediction["hex_prob_48"] >= 0.5
    transform = cv.invertAffineTransform(prediction["M_grid_to_img"])

    def overlap(points):
        polygon = np.zeros(mask.shape, dtype=np.uint8)
        corners = map_points(points[:6], transform)
        cv.fillConvexPoly(polygon, np.rint(corners).astype(np.int32), 1)
        return np.count_nonzero(mask & polygon) / max(1, np.count_nonzero(mask | polygon))

    score = overlap(candidate)
    if score >= 0.70 and score > overlap(coarse) + 0.10:
        return candidate
    return None


def _fast_project(
    pts_mm: np.ndarray,
    rvec: np.ndarray,
    tvec_mm: np.ndarray,
    K: np.ndarray,
    D: np.ndarray | None = None,
) -> np.ndarray:
    """Fast pinhole projection in NumPy when D is zero; falls back to cv.projectPoints."""
    if D is None or not np.any(np.abs(D) > 1e-12):
        R, _ = cv.Rodrigues(rvec)
        pc = pts_mm @ R.T + tvec_mm
        inv_z = 1.0 / np.maximum(1e-3, pc[:, 2:3])
        return np.column_stack(
            [K[0, 0] * pc[:, 0] * inv_z[:, 0] + K[0, 2], K[1, 1] * pc[:, 1] * inv_z[:, 0] + K[1, 2]]
        )
    return project_points(pts_mm, rvec, tvec_mm, K, D)


def _inverse_left_jacobian(rot: np.ndarray) -> np.ndarray:
    """Derivative of log(exp(delta) exp(rot)) at delta=0, stable near zero and pi."""
    x, y, z = rot
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    theta = np.linalg.norm(rot)
    half = 0.5 * theta
    coeff = 1 / 12 if theta < 1e-4 else (1 - half / np.tan(half)) / theta**2
    return np.eye(3) - 0.5 * skew + coeff * (skew @ skew)


def _left_update_rvec(rvec: np.ndarray, dr: np.ndarray) -> np.ndarray:
    R_cur, _ = cv.Rodrigues(rvec)
    R_inc, _ = cv.Rodrigues(dr)
    r_new, _ = cv.Rodrigues(R_inc @ R_cur)
    return r_new.ravel()


def _silhouette_system(
    polygons: List[np.ndarray], observed: np.ndarray, rv: np.ndarray, tv: np.ndarray, K: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray] | None:
    """Centroid and sqrt(area) residuals and their additive Rodrigues/translation Jacobian."""
    vertices = np.vstack(polygons)
    lengths = [len(p) for p in polygons]
    ends = np.cumsum(lengths)
    starts = ends - lengths
    following = np.arange(len(vertices)) + 1
    following[ends - 1] = starts

    uv, jac = cv.projectPoints(vertices, rv, tv, K, None)
    uv = uv.reshape(-1, 2)
    # Center each polygon before computing signed area and first moments.
    local = uv - np.repeat(observed[:, :2], lengths, axis=0)
    other = local[following]
    cross = local[:, 0] * other[:, 1] - local[:, 1] * other[:, 0]
    twice_area = np.add.reduceat(cross, starts)
    if np.any(np.abs(twice_area) < 1):
        return None
    numerator = np.add.reduceat((local + other) * cross[:, None], starts, axis=0)
    offset = numerator / (3 * twice_area[:, None])
    # Express area residuals in pixels via the equivalent side length.
    side = np.sqrt(np.abs(twice_area) / 2)
    residual = np.column_stack([offset, side - np.sqrt(observed[:, 2])])
    deriv = jac[:, :6].reshape(-1, 2, 6)
    d_other = deriv[following]
    d_cross = (
        deriv[:, 0] * other[:, 1:2] - deriv[:, 1] * other[:, :1]
        + d_other[:, 1] * local[:, :1] - d_other[:, 0] * local[:, 1:2]
    )
    d_area = np.add.reduceat(d_cross, starts, axis=0)
    d_num = np.add.reduceat(
        (deriv + d_other) * cross[:, None, None] + (local + other)[:, :, None] * d_cross[:, None],
        starts, axis=0,
    )
    d_center = (d_num / 3 - offset[:, :, None] * d_area[:, None]) / twice_area[:, None, None]
    d_side = 0.5 * side[:, None] * d_area / twice_area[:, None]
    return residual, np.concatenate([d_center, d_side[:, None]], axis=1).reshape(-1, 6)


class GeometricRefiner:
    """Zero-template exposure-adaptive front-hex + 6-inlay 3D geometric refiner."""

    CANON_SIZE = 224
    CANON_HALF = 112.0

    def __init__(
        self,
        geom: StationGeometry | None = None,
        mode: str = "hybrid",
        roi_weights: Path | None = None,
        mask_hud: bool = False,
        device: str = "cpu",
        protect_seed: bool = False,
    ):
        if mode not in ("hybrid", "geometric"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.geom = geom if geom is not None else load_station_geometry()
        self.mode = mode
        self.protect_seed = protect_seed
        self.mask_hud = mask_hud
        self.roi_net: Optional[ROIRefinerPredictor] = None
        if mode == "hybrid":
            wp = Path(roi_weights) if roi_weights is not None else DEFAULT_ROI_WEIGHTS
            if wp.is_file():
                self.roi_net = ROIRefinerPredictor(wp, device=device)
            else:
                raise FileNotFoundError(f"ROIRefinerNet weights not found: {wp}")

        # Canonical front-plate 2D coordinates (1 px = 1 mm, Y flipped for image convention).
        self.canon_pts = self.geom.hex_corners_mm[:, :2] * np.array([1.0, -1.0])
        self.canon_center = self.canon_pts + self.CANON_HALF

        # Precompute 3D straight-edge anchor points at t=0.25 and t=0.75 (avoid rounded corners).
        self.edge_anchors_3d = np.zeros((6, 2, 3), dtype=np.float64)
        for i in range(6):
            a, b = self.geom.edge_endpoints_mm(i)
            self.edge_anchors_3d[i, 0] = 0.75 * a + 0.25 * b
            self.edge_anchors_3d[i, 1] = 0.25 * a + 0.75 * b

    def extract_hex_edges(
        self,
        gray: np.ndarray,
        seed_pts: np.ndarray,
        hud_mask: np.ndarray | None = None,
        search_radius: int = 16,
        gauss_sigma: float = 9.5,
        min_grad: float = 0.14,
    ) -> List[EdgeObs]:
        """Extract subpixel straight edges for the 6 front-hex sides using adaptive contrast."""
        H = cv.findHomography(self.canon_center, np.float64(seed_pts[:6]))[0]
        if H is None or not np.isfinite(H).all():
            return []

        S = self.CANON_SIZE
        crop = cv.warpPerspective(
            gray,
            H,
            (S, S),
            flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
            borderMode=cv.BORDER_REPLICATE,
        ).astype(np.float32)

        if hud_mask is not None:
            vis_mask = cv.warpPerspective(
                (hud_mask == 0).astype(np.uint8),
                H,
                (S, S),
                flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP,
                borderValue=0,
            )
        else:
            vis_mask = np.ones((S, S), dtype=np.uint8)

        # Exposure-invariant normalization using local interior dark median vs outer bevel ring.
        poly_in = np.rint(self.CANON_HALF + 0.70 * self.canon_pts).astype(np.int32)
        poly_mid = np.rint(self.CANON_HALF + 1.04 * self.canon_pts).astype(np.int32)
        poly_out = np.rint(self.CANON_HALF + 1.16 * self.canon_pts).astype(np.int32)

        m_in = np.zeros((S, S), dtype=np.uint8)
        cv.fillConvexPoly(m_in, poly_in, 1)
        m_ring = np.zeros((S, S), dtype=np.uint8)
        cv.fillConvexPoly(m_ring, poly_out, 1)
        cv.fillConvexPoly(m_ring, poly_mid, 0)

        in_vals = crop[(m_in > 0) & (vis_mask > 0)]
        ring_vals = crop[(m_ring > 0) & (vis_mask > 0)]
        if in_vals.size < 40 or ring_vals.size < 40:
            return []

        # Use 40th percentile inside to be resilient against central specular glare bars.
        I_in = float(np.percentile(in_vals, 40))
        I_out = float(np.median(ring_vals))
        denom = max(10.0, I_out - I_in)

        # Normalize & clip highlights so bright bevel shoulders don't swamp the inner rim edge.
        norm = np.clip((crop - I_in) / denom, -0.35, 1.15)
        norm = cv.GaussianBlur(norm, (5, 5), 1.1)

        a = self.canon_pts
        delta = np.roll(a, -1, axis=0) - a
        # Outward normals in canonical space (image coords: +x right, +y down).
        n_out = np.column_stack([delta[:, 1], -delta[:, 0]])
        n_out /= np.linalg.norm(n_out, axis=1)[:, None]
        mids = 0.5 * (a + np.roll(a, -1, axis=0))
        signs = np.where((n_out * mids).sum(axis=1) >= 0.0, 1.0, -1.0)
        n_out *= signs[:, None]

        ts = np.linspace(0.16, 0.84, 36)
        pos = a[:, None, :] + delta[:, None, :] * ts[None, :, None]  # (6, 36, 2)
        half = search_radius + 2
        steps = np.arange(-half, half + 1, dtype=np.float32)  # length 2*search_radius+5
        sample_xy = (
            self.CANON_HALF + pos[:, :, None, :] + n_out[:, None, None, :] * steps[None, None, :, None]
        ).reshape(-1, len(steps), 2).astype(np.float32)

        lines = cv.remap(norm, sample_xy, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        allowed = cv.remap(vis_mask, sample_xy, None, cv.INTER_NEAREST, borderValue=0) > 0

        g = (lines[:, 4:] - lines[:, :-4]).reshape(6, 36, -1)
        valid = (allowed[:, 4:] & allowed[:, :-4]).reshape(g.shape)
        s_grid = steps[2:-2]  # [-search_radius .. +search_radius]
        prior = np.exp(-0.5 * (s_grid / gauss_sigma) ** 2)
        # Positive outward step from dark interior (~0) to lighter bevel (~1).
        score = np.where(valid, np.clip(g, -0.4, 0.90), 0.0) * prior[None, None, :]
        profiles = np.median(score, axis=1)  # (6, K)

        obs_list: List[EdgeObs] = []
        K_len = len(s_grid)
        for i in range(6):
            prof = profiles[i]
            k_best = int(np.argmax(prof))
            if prof[k_best] < min_grad or k_best in (0, K_len - 1):
                continue
            # Localize per-sample subpixel peak near the edge's consensus peak.
            local_w = np.exp(-0.5 * ((np.arange(K_len) - k_best) / 2.8) ** 2)
            s_i = score[i] * local_w[None, :]
            b = np.clip(s_i.argmax(axis=1), 1, K_len - 2)
            j = np.arange(36)
            lv, mv, rv = s_i[j, b - 1], s_i[j, b], s_i[j, b + 1]
            curv = np.maximum(1e-4, 2.0 * mv - lv - rv)
            sub = np.clip(0.5 * (rv - lv) / curv, -0.5, 0.5)
            off = b - search_radius + sub

            good = (mv > min_grad * 0.65) & (np.abs(b - k_best) <= 4)
            if int(good.sum()) < 16:
                continue

            # 1D slope-offset consensus to drop glare or partial-occluder outliers.
            edge_dir = delta[i] / np.linalg.norm(delta[i])
            s_along = (pos[i, good] - mids[i]) @ edge_dir
            offs_g = off[good]
            slopes = np.linspace(-0.20, 0.20, 17)[:, None]
            res = offs_g[None, :] - slopes * s_along[None, :]
            inl_mat = np.abs(res - np.median(res, axis=1, keepdims=True)) < 2.2
            sel = inl_mat[int(np.argmax(inl_mat.sum(axis=1)))]
            if int(sel.sum()) < 14:
                continue

            xy_canon = pos[i, good][sel] + offs_g[sel, None] * n_out[i]
            vx, vy, x0, y0 = cv.fitLine(xy_canon.astype(np.float32), cv.DIST_HUBER, 0, 0.01, 0.01).ravel()
            n_fit = np.array([vy, -vx], dtype=np.float64)
            if float(abs(n_fit @ n_out[i])) < 0.975:
                continue
            if float(n_fit @ n_out[i]) < 0.0:
                n_fit = -n_fit

            # Project two canonical straight-edge anchors onto the fitted line, then warp to image.
            u_pair = pos[i, [4, -5]]  # roughly t=0.24 and t=0.76
            d_perp = ((np.array([x0, y0]) - u_pair) @ n_fit)[:, None] * n_fit[None, :]
            pts_fit_canon = u_pair + d_perp + self.CANON_HALF
            pts_img = cv.perspectiveTransform(pts_fit_canon[None, :, :], H)[0]
            dv = pts_img[1] - pts_img[0]
            dlen = float(np.linalg.norm(dv))
            if dlen < 1e-4:
                continue
            n_img = np.array([dv[1], -dv[0]], dtype=np.float64) / dlen
            obs_list.append(
                EdgeObs(
                    edge_idx=i,
                    p0_img=pts_img[0],
                    p1_img=pts_img[1],
                    n_img=n_img,
                    quality=float(np.clip(prof[k_best], 0.1, 1.0)),
                    inliers=int(sel.sum()),
                )
            )
        return obs_list

    def _extract_inlays_hybrid(
        self,
        max_ch_roi: np.ndarray,
        origin: Tuple[int, int],
        roi_pred: dict,
        expected_pts_uv: np.ndarray,
        inlay_vis: np.ndarray,
        hud_mask_roi: np.ndarray | None = None,
    ) -> Dict[int, InlayObs]:
        """Extract slot-specific inlays from ROIRefinerNet probability maps masked to CAD sectors."""
        probs_48 = roi_pred["inlay_probs_48"]  # (6, 48, 48)
        M_g2i = roi_pred["M_grid_to_img"]  # (2, 3)
        M_i2g = cv.invertAffineTransform(M_g2i)
        span = max(24.0, float(np.ptp(expected_pts_uv[:6, 0])))
        ox, oy = origin
        rh, rw = max_ch_roi.shape

        yy, xx = np.mgrid[0:OUT_SIZE, 0:OUT_SIZE]
        obs: Dict[int, InlayObs] = {}

        center = expected_pts_uv[6]
        for idx in range(6):
            iid = idx + 1
            if not inlay_vis[idx]:
                continue
            edge_idx = self.geom.inlays[iid].edge_idx
            a = expected_pts_uv[edge_idx]
            b = expected_pts_uv[(edge_idx + 1) % 6]
            sector_img = np.array(
                [
                    center + (a + (b - a) * 0.05 - center) * 0.78,
                    center + (a + (b - a) * 0.95 - center) * 0.78,
                    center + (a + (b - a) * 1.05 - center) * 1.62,
                    center + (a + (b - a) * -0.05 - center) * 1.62,
                ],
                dtype=np.float64,
            )
            sector_g = map_points(sector_img, M_i2g)
            sec_mask = np.zeros((OUT_SIZE, OUT_SIZE), dtype=np.uint8)
            cv.fillConvexPoly(sec_mask, np.rint(sector_g).astype(np.int32), 1)
            if int(sec_mask.sum()) == 0:
                continue

            prob = probs_48[idx] * sec_mask
            peak = float(prob.max())
            if peak < 0.35:
                continue
            thr = max(0.35, 0.55 * peak)
            bin_m = (prob >= thr).astype(np.uint8)
            n_lbl, lbl, stats, _ = cv.connectedComponentsWithStats(bin_m)
            if n_lbl <= 1:
                continue
            best_lbl = 1 + int(np.argmax(stats[1:, cv.CC_STAT_AREA]))
            comp = lbl == best_lbl
            comp_area = int(comp.sum())
            if comp_area < 2:
                continue

            # Sharper prob^2 weighting suppresses soft edge bleed from adjacent bevel glare.
            wp = (prob * prob) * comp
            wsum = float(wp.sum())
            if wsum < 1e-5:
                continue
            gx = float((wp * xx).sum() / wsum)
            gy = float((wp * yy).sum() / wsum)
            c_img = map_points(np.array([[gx, gy]]), M_g2i)[0]

            ci, ri = int(round(c_img[0])) - ox, int(round(c_img[1])) - oy
            if not (0 <= ci < rw and 0 <= ri < rh):
                continue
            if hud_mask_roi is not None and hud_mask_roi[ri, ci] > 0:
                continue
            # Skip local contrast check only when neural slot peak confidence is very high (> 0.75).
            if peak <= 0.75:
                r_in = max(2, int(round(0.035 * span)))
                r_out = max(5, int(round(0.11 * span)))
                x0, y0 = max(0, ci - r_out), max(0, ri - r_out)
                x1, y1 = min(rw, ci + r_out + 1), min(rh, ri + r_out + 1)
                patch = max_ch_roi[y0:y1, x0:x1]
                inner_patch = max_ch_roi[
                    max(0, ri - r_in) : min(rh, ri + r_in + 1), max(0, ci - r_in) : min(rw, ci + r_in + 1)
                ]
                if patch.size < 16 or inner_patch.size == 0:
                    continue
                inlay_val = float(np.percentile(inner_patch, 75))
                border_val = float(np.percentile(patch, 25))
                if inlay_val < border_val * 1.10 + 4.0:
                    continue

            conf = float(np.clip(peak * min(1.0, comp_area / 4.0), 0.0, 1.0))
            obs[iid] = InlayObs(slot_id=iid, uv=c_img, conf=conf, source="roi_net")
        return obs

    def _extract_inlays_geometric(
        self,
        max_ch_roi: np.ndarray,
        origin: Tuple[int, int],
        rvec: np.ndarray,
        tvec_mm: np.ndarray,
        K: np.ndarray,
        D: np.ndarray,
        hud_mask_roi: np.ndarray | None = None,
    ) -> Dict[int, InlayObs]:
        """Pure-CV sector-constrained inlay centroid extractor using projected CAD trapezoids."""
        R_cv, _ = cv.Rodrigues(rvec)
        inlay_vis = inlay_visible_mask(self.geom, R_cv, tvec_mm, min_cos=0.10)
        ox, oy = origin
        obs: Dict[int, InlayObs] = {}

        PW, PH = 64, 36
        canon_box = np.array([[12.0, 10.0], [52.0, 10.0], [56.0, 26.0], [8.0, 26.0]], dtype=np.float64)
        for idx in range(6):
            iid = idx + 1
            if not inlay_vis[idx]:
                continue
            inlay = self.geom.inlays[iid]
            corners_uv = _fast_project(inlay.corners_mm, rvec, tvec_mm, K, D)
            span = float(np.linalg.norm(corners_uv[1] - corners_uv[0]))
            if span < 9.0:
                continue
            corners_roi = corners_uv - np.array([ox, oy], dtype=np.float64)
            H = cv.findHomography(canon_box, corners_roi)[0]
            if H is None or not np.isfinite(H).all():
                continue
            patch = cv.warpPerspective(
                max_ch_roi, H, (PW, PH), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, borderMode=cv.BORDER_REPLICATE
            )
            if hud_mask_roi is not None:
                vm = cv.warpPerspective(
                    (hud_mask_roi == 0).astype(np.uint8),
                    H,
                    (PW, PH),
                    flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP,
                    borderValue=0,
                )
            else:
                vm = np.ones((PH, PW), dtype=np.uint8)
            valid_vals = patch[vm > 0]
            if valid_vals.size < 100:
                continue
            bg = float(np.percentile(valid_vals, 25))
            excess = np.where(vm > 0, patch - bg, 0.0)
            peak = float(np.percentile(excess[4:-4, 4:-4], 97))
            if peak < max(12.0, 0.22 * bg):
                continue
            mask = (excess >= 0.48 * peak).astype(np.uint8)
            mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n_lbl, lbl, stats, _ = cv.connectedComponentsWithStats(mask)
            if n_lbl <= 1:
                continue
            best_score = -1.0
            best_c = None
            for li in range(1, n_lbl):
                area = int(stats[li, cv.CC_STAT_AREA])
                if area < 35 or area > 1300:
                    continue
                comp = lbl == li
                ys, xs = np.nonzero(comp)
                cx, cy = float(xs.mean()), float(ys.mean())
                dist_c = np.hypot((cx - PW * 0.5) / PW, (cy - PH * 0.5) / PH)
                if dist_c > 0.36:
                    continue
                bw = stats[li, cv.CC_STAT_WIDTH]
                bh = max(1, stats[li, cv.CC_STAT_HEIGHT])
                aspect = bw / bh
                if aspect < 1.1:
                    continue
                sc = float(excess[comp].mean() / peak) * max(0.2, 1.0 - 1.8 * dist_c)
                if sc > best_score:
                    best_score = sc
                    w_comp = np.maximum(0.0, excess * comp)
                    ws = float(w_comp.sum())
                    mx = float((w_comp * np.arange(PW)[None, :]).sum() / ws)
                    my = float((w_comp * np.arange(PH)[:, None]).sum() / ws)
                    best_c = np.array([[mx, my]], dtype=np.float64)
            if best_c is not None:
                c_img = cv.perspectiveTransform(best_c[None, :, :], H)[0, 0] + np.array([ox, oy], dtype=np.float64)
                conf = float(np.clip(best_score * 0.85, 0.15, 0.85))
                obs[iid] = InlayObs(slot_id=iid, uv=c_img, conf=conf, source="sector_cv")
        return obs

    def _ippe_hypotheses(
        self,
        seed_pts: np.ndarray,
        K: np.ndarray,
        D: np.ndarray,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        ok, rs, ts, _ = cv.solvePnPGeneric(
            self.geom.keypoints7_mm, seed_pts, K, D, flags=cv.SOLVEPNP_IPPE
        )
        hyps: List[Tuple[np.ndarray, np.ndarray]] = []
        if not ok:
            return hyps
        for r, t in zip(rs, ts):
            R, _ = cv.Rodrigues(r)
            tv = t.ravel().astype(np.float64)
            if not (np.isfinite(R).all() and np.isfinite(tv).all()):
                continue
            pts_cam = self.geom.keypoints7_mm @ R.T + tv
            if pts_cam[:, 2].min() <= 30.0:
                continue
            # Front plate normal (+Z in landmark frame) must face camera.
            if float(R[:, 2] @ tv) >= 0.0:
                continue
            hyps.append((r.ravel().astype(np.float64), tv))
        return hyps

    def _gate_inlays(
        self,
        inlays: Dict[int, InlayObs],
        hypotheses: List[Tuple[np.ndarray, np.ndarray]],
        K: np.ndarray,
    ) -> Dict[int, InlayObs]:
        """Intersect camera rays with each slot's CAD depth for all plausible poses."""
        if not inlays:
            return {}
        slots = list(inlays)
        centers = self.geom.inlay_centers_mm[np.array(slots) - 1]
        pixels = np.array([inlays[k].uv for k in slots])
        rays = np.column_stack([pixels, np.ones(len(slots))]) @ np.linalg.inv(K).T
        radii = np.linalg.norm(centers[:, :2], axis=1)
        keep = np.zeros(len(slots), dtype=bool)
        for rv, tv in hypotheses:
            rotation = cv.Rodrigues(rv)[0]
            origin = -rotation.T @ tv
            directions = rays @ rotation
            with np.errstate(divide="ignore", invalid="ignore"):
                distance = (centers[:, 2] - origin[2]) / directions[:, 2]
                xy = origin[:2] + directions[:, :2] * distance[:, None]
                r = np.linalg.norm(xy, axis=1)
                cosine = np.sum(xy * centers[:, :2], axis=1) / (r * radii)
            # Allow for variation between the simulated and physical housings.
            keep |= (distance > 0) & (r > 0.72 * radii) & (r < 1.35 * radii) & (cosine > np.cos(np.deg2rad(18)))
        return {k: inlays[k] for k, valid in zip(slots, keep) if valid}

    def _joint_lm(
        self,
        rvec_init: np.ndarray,
        tvec_init: np.ndarray,
        edges: List[EdgeObs],
        inlays: Dict[int, InlayObs],
        seed_pts: np.ndarray,
        K: np.ndarray,
        D: np.ndarray,
        prior_pose: Tuple[np.ndarray, np.ndarray] | None = None,
        n_iters: int = 8,
        has_roi_net: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """Huber-weighted Levenberg-Marquardt over 6-DoF (left-error dr, dt)."""
        rvec = rvec_init.copy()
        tvec = tvec_init.copy()
        n_edges = len(edges)
        n_inlays = len(inlays)
        span_px = max(24.0, float(np.ptp(seed_pts[:6, 0])))

        # Rebalanced anchor weight: trust de-biased ROIRefinerNet moderately (0.75);
        # keep raw YOLO anchor weak (0.12) when geometry is well constrained.
        if has_roi_net:
            w_anchor = 0.75
        elif n_inlays >= 3 or n_edges >= 4:
            w_anchor = 0.12
        else:
            w_anchor = 0.45

        inlay_items = [inlays[k] for k in sorted(inlays)]
        pts3_inlays = (
            np.vstack([self.geom.inlays[item.slot_id].center_mm for item in inlay_items])
            if inlay_items
            else np.zeros((0, 3))
        )
        obs_inlays = np.vstack([item.uv for item in inlay_items]) if inlay_items else np.zeros((0, 2))
        w_inlays = np.array([item.conf for item in inlay_items], dtype=np.float64) if inlay_items else np.zeros(0)

        pts3_edges = (
            np.vstack([self.edge_anchors_3d[e.edge_idx] for e in edges]) if edges else np.zeros((0, 3))
        )
        edge_p0 = np.array([e.p0_img for e in edges], dtype=np.float64) if edges else np.zeros((0, 2))
        edge_n = np.array([e.n_img for e in edges], dtype=np.float64) if edges else np.zeros((0, 2))
        edge_w = np.array([e.quality for e in edges], dtype=np.float64) if edges else np.zeros(0)

        # Put edges first, then inlays, then keypoints so geometric RMSE slicing is exact.
        all_pts3 = np.vstack([pts3_edges, pts3_inlays, self.geom.keypoints7_mm])
        n_e2 = 2 * n_edges
        n_i2 = 2 * n_inlays
        edge_gain = 0.75 if n_inlays >= 4 else 1.20

        # With front edges constraining scale, downweight common lamp radius error.
        radial = None
        if n_edges >= 3 and n_inlays >= 3:
            radial = (obs_inlays - seed_pts[6]).ravel()
            radial /= max(1e-8, np.linalg.norm(radial))

        # Ordering matches the projected edge endpoints, inlays, then the seven anchors.
        normals = np.repeat(edge_n, 2, axis=0)
        origins = np.repeat(edge_p0, 2, axis=0)
        observations = np.vstack([obs_inlays, seed_pts])
        wb = np.concatenate([
            np.repeat(edge_gain * edge_w, 2),
            np.repeat(2.4 * w_inlays, 2),
            np.full(14, w_anchor),
        ])
        hub = np.concatenate([
            np.full(n_e2, 2.2),
            np.full(n_i2, max(2.2, 0.025 * span_px)),
            np.full(14, max(3.0, 0.035 * span_px)),
        ])
        if prior_pose is not None:
            prior_inv = cv.Rodrigues(prior_pose[0])[0].T
            wb = np.append(wb, np.full(3, 0.15))
            hub = np.append(hub, np.full(3, 2.0))

        def linearize(rv: np.ndarray, tv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            uv, jac = cv.projectPoints(all_pts3, rv, tv, K, D)
            uv = uv.reshape(-1, 2)
            # OpenCV differentiates additive Rodrigues coordinates. LM applies
            # a left rotation increment while translation stays independent.
            jac = jac[:, :6].copy()
            jac[:, :3] = jac[:, :3] @ _inverse_left_jacobian(rv)
            residual = np.empty_like(wb)
            J = np.empty((len(wb), 6))
            if n_edges:
                residual[:n_e2] = np.einsum("ij,ij->i", uv[:n_e2] - origins, normals)
                endpoint_jac = jac[:2 * n_e2].reshape(n_e2, 2, 6)
                J[:n_e2] = np.einsum("ij,ijk->ik", normals, endpoint_jac)
            end = n_e2 + n_i2 + 14
            residual[n_e2:end] = (uv[n_e2:] - observations).ravel()
            J[n_e2:end] = jac[2 * n_e2:]
            if radial is not None:
                lamps = slice(n_e2, n_e2 + n_i2)
                # Retain some depth information when front edges are weak.
                residual[lamps] -= 0.5 * radial * (radial @ residual[lamps])
                J[lamps] -= 0.5 * np.outer(radial, radial @ J[lamps])
            if prior_pose is not None:
                relative = cv.Rodrigues(cv.Rodrigues(rv)[0] @ prior_inv)[0].ravel()
                residual[end:] = relative * 12.0
                J[end:, :3] = 12.0 * _inverse_left_jacobian(relative)
                J[end:, 3:] = 0
            return residual, J

        def eval_cost(r: np.ndarray) -> float:
            ar = np.abs(r)
            rho = np.where(ar <= hub, 0.5 * r * r, hub * (ar - 0.5 * hub))
            return float((wb * wb * rho).sum())

        lam = 1e-3
        r0, J = linearize(rvec, tvec)
        cost = eval_cost(r0)

        for _ in range(n_iters):

            h_w = np.minimum(1.0, hub / np.maximum(1e-6, np.abs(r0)))
            eff_w = (wb * wb) * h_w
            JT_W = J.T * eff_w[None, :]
            H_mat = JT_W @ J
            g = JT_W @ r0
            diag_damp = lam * np.maximum(np.diag(H_mat), 1e-4)
            try:
                delta = -np.linalg.solve(H_mat + np.diag(diag_damp), g)
            except np.linalg.LinAlgError:
                break
            delta[:3] = np.clip(delta[:3], -0.25, 0.25)
            delta[3:] = np.clip(delta[3:], -80.0, 80.0)

            rv_try = _left_update_rvec(rvec, delta[:3])
            tv_try = tvec + delta[3:]
            if tv_try[2] <= 30.0:
                lam *= 10.0
                continue
            r_try, J_try = linearize(rv_try, tv_try)
            cost_try = eval_cost(r_try)
            if np.isfinite(cost_try) and cost_try < cost:
                rvec, tvec, r0, cost = rv_try, tv_try, r_try, cost_try
                J = J_try
                lam = max(1e-6, lam * 0.35)
                if np.linalg.norm(delta[:3]) < 1e-4 and np.linalg.norm(delta[3:]) < 0.05:
                    break
            else:
                lam = min(1e4, lam * 5.0)

        geom_res = []
        if n_edges > 0:
            geom_res.append(r0[:n_e2])
        if n_inlays > 0:
            geom_res.append(r0[n_e2 : n_e2 + n_i2])
        if geom_res:
            gr = np.concatenate(geom_res)
            rmse = float(np.sqrt(np.mean(gr * gr)))
        else:
            rmse = float(np.sqrt(np.mean(r0[n_e2 + n_i2 : n_e2 + n_i2 + 14] ** 2)))
        return rvec, tvec, cost, rmse

    def _sqpnp_inlay_hypothesis(
        self,
        inlays: Dict[int, InlayObs],
        center_uv: np.ndarray,
        K: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Direct 3D non-coplanar PnP seed from >=4 observed inlays + center rib junction."""
        if len(inlays) < 4:
            return None
        items = [inlays[k] for k in sorted(inlays)]
        pts3 = np.vstack([self.geom.inlays[it.slot_id].center_mm for it in items] + [self.geom.rib_junction_mm])
        pts2 = np.vstack([it.uv for it in items] + [center_uv])
        try:
            ok, rv, tv = cv.solvePnP(pts3, pts2, K, np.zeros(5), flags=cv.SOLVEPNP_SQPNP)
        except cv.error:
            return None
        if not ok:
            return None
        rv_f = rv.ravel().astype(np.float64)
        tv_f = tv.ravel().astype(np.float64)
        if not (np.isfinite(rv_f).all() and np.isfinite(tv_f).all()) or tv_f[2] <= 50.0:
            return None
        R, _ = cv.Rodrigues(rv_f)
        if float(R[:, 2] @ tv_f) >= 0.0:
            return None
        return rv_f, tv_f

    def _gate_edges_against_pose(
        self,
        edges: List[EdgeObs],
        rvec: np.ndarray,
        tvec_mm: np.ndarray,
        K: np.ndarray,
        max_offset_px: float,
    ) -> List[EdgeObs]:
        """Reject individual hex edges whose normal offset exceeds max_offset_px from pose."""
        if not edges:
            return []
        pts3 = np.vstack([self.edge_anchors_3d[e.edge_idx] for e in edges])
        proj = _fast_project(pts3, rvec, tvec_mm, K, None).reshape(len(edges), 2, 2)
        kept = []
        for idx, e in enumerate(edges):
            offs = np.abs(((proj[idx] - e.p0_img[None, :]) * e.n_img[None, :]).sum(axis=1))
            if float(offs.max()) <= max_offset_px:
                kept.append(e)
        return kept

    def _fit_inlay_silhouettes(
        self, image: np.ndarray, origin: np.ndarray, inlays: Dict[int, InlayObs],
        rvec: np.ndarray, tvec: np.ndarray, K: np.ndarray, span: float,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[int, InlayObs], float] | None:
        """Resolve near-frontal yaw using the projected area of sloped lamp faces.

        Work in undistorted full-resolution pixels. Only accept isolated, complete
        components whose areas and centroids agree with a single rigid CAD pose.
        """
        radius = int(np.ceil(0.26 * span))
        slots = []
        measurements = []
        for slot, obs in inlays.items():
            x, y = np.rint(obs.uv - origin).astype(int)
            if min(x, y, image.shape[1] - 1 - x, image.shape[0] - 1 - y) < radius:
                continue
            patch = image[y - radius : y + radius + 1, x - radius : x + radius + 1]
            peak = patch[radius, radius]
            background = np.median(patch)
            if peak - background < 40:
                continue
            mask = (patch > background + 0.75 * (peak - background)).astype(np.uint8)
            _, labels, stats, centers = cv.connectedComponentsWithStats(mask)
            label = labels[radius, radius]
            left, top, w, h, area = stats[label]
            if min(left, top) == 0 or max(left + w, top + h) >= len(patch) or area < 80:
                continue
            polygon = _fast_project(self.geom.inlays[slot].polygon_mm, rvec, tvec, K)
            expected = cv.contourArea(polygon.astype(np.float32))
            if not 0.65 * expected <= area <= 1.35 * expected:
                continue
            center = centers[label] + [x - radius, y - radius] + origin
            if np.linalg.norm(center - obs.uv) > 0.04 * span:
                continue
            slots.append(slot)
            measurements.append([*center, area])

        if len(slots) < 4:
            return None
        observed = np.array(measurements)
        polygons = [self.geom.inlays[k].polygon_mm for k in slots]
        rv, tv = rvec.copy(), tvec.copy()
        for _ in range(4):
            projection = _silhouette_system(polygons, observed, rv, tv, K)
            if projection is None:
                return None
            residual, jac = projection
            if not np.isfinite(residual).all() or np.max(np.abs(residual)) > 0.06 * span:
                return None
            delta, _, rank, _ = np.linalg.lstsq(jac, -residual.ravel(), rcond=None)
            if rank < 6 or np.linalg.norm(delta[:3]) > 0.2:
                return None
            rv += delta[:3]
            tv += delta[3:]
            if np.linalg.norm(delta) < 1e-4:
                break
        projection = _silhouette_system(polygons, observed, rv, tv, K)
        if projection is None:
            return None
        residual, _ = projection
        if not np.isfinite(residual).all() or np.max(np.abs(residual)) > 0.6 or tv[2] <= 50:
            return None
        # The centroid of a projected trapezoid differs from its CAD center.
        centers = _fast_project(self.geom.inlay_centers_mm[np.array(slots) - 1], rv, tv, K)
        corrected = {
            k: InlayObs(k, center - offset[:2], inlays[k].conf, "silhouette")
            for k, center, offset in zip(slots, centers, residual)
        }
        return rv, tv, corrected, float(np.sqrt(np.mean(residual**2)))

    def refine(
        self,
        image_bgr: np.ndarray,
        coarse_pts: np.ndarray,
        K: np.ndarray | None = None,
        D: np.ndarray | None = None,
        prior_pose: Tuple[np.ndarray, np.ndarray] | None = None,
        mask_hud: bool | None = None,
    ) -> RefineResult:
        """Refine coarse 7-point detection into subpixel 7 points + 3D pose + 6 inlays."""
        h, w = image_bgr.shape[:2]
        use_calib = K is not None
        K_use = np.asarray(K, dtype=np.float64) if use_calib else estimate_approx_K(w, h)
        D_use = np.asarray(D, dtype=np.float64).ravel() if D is not None else np.zeros(5, dtype=np.float64)
        has_dist = bool(np.any(np.abs(D_use) > 1e-12))
        do_hud = self.mask_hud if mask_hud is None else mask_hud

        coarse = np.asarray(coarse_pts, dtype=np.float64)[:, :2]
        seed = coarse.copy()
        roi_net_pts = None
        hex_prob_48 = None
        inlay_probs_48 = None
        roi_pred = None

        # Stage 2a: Run lightweight ROIRefinerNet in hybrid mode.
        if self.roi_net is not None:
            roi_pred = self.roi_net.predict_roi(image_bgr, coarse, mask_hud=do_hud)
            cand_pts = _validated_roi_seed(roi_pred, coarse, self.geom.keypoints7_mm[:, :2].copy())
            hex_prob_48 = roi_pred["hex_prob_48"]
            inlay_probs_48 = roi_pred["inlay_probs_48"]
            if cand_pts is not None:
                roi_net_pts = cand_pts
                seed = cand_pts.copy()

        # Slice a tight padded ROI once for gray, max_ch, and optional HUD mask.
        span = max(28.0, float(np.ptp(seed[:6, 0])))
        pad = int(round(1.5 * span))
        rx0 = max(0, int(np.floor(seed[6, 0])) - pad)
        ry0 = max(0, int(np.floor(seed[6, 1])) - pad)
        rx1 = min(w, int(np.ceil(seed[6, 0])) + pad)
        ry1 = min(h, int(np.ceil(seed[6, 1])) + pad)
        roi_bgr = image_bgr[ry0:ry1, rx0:rx1]
        roi_origin = np.array([rx0, ry0], dtype=np.float64)
        gray_roi = cv.cvtColor(roi_bgr, cv.COLOR_BGR2GRAY)
        max_ch_roi = np.max(roi_bgr, axis=2).astype(np.float32)
        hud_m_roi = hud_cyan_mask(roi_bgr) if do_hud else None

        seed_u = _undistort_pts(seed, K_use, D_use) if has_dist else seed
        D_zero = np.zeros(5, dtype=np.float64)

        def _extract_edges_shifted(target_pts: np.ndarray, radius: int, sigma: float) -> List[EdgeObs]:
            raw_e = self.extract_hex_edges(
                gray_roi, target_pts - roi_origin, hud_mask=hud_m_roi, search_radius=radius, gauss_sigma=sigma
            )
            out_e: List[EdgeObs] = []
            for e in raw_e:
                p0 = e.p0_img + roi_origin
                p1 = e.p1_img + roi_origin
                if has_dist:
                    p0 = _undistort_pts(p0, K_use, D_use)[0]
                    p1 = _undistort_pts(p1, K_use, D_use)[0]
                out_e.append(
                    EdgeObs(e.edge_idx, p0, p1, _normalize_normal(p1 - p0), quality=e.quality, inliers=e.inliers)
                )
            return out_e

        # Retain independent evidence before the network seed drives IPPE and LM.
        front_edges = []
        if self.protect_seed and not use_calib and roi_net_pts is not None and _is_valid_hex7(coarse):
            front_edges = _extract_edges_shifted(coarse, 16, 9.5)

        # Stage 2b: Generate IPPE pose hypotheses from current seed.
        hyps = self._ippe_hypotheses(seed_u, K_use, D_zero)
        if not hyps:
            return RefineResult(
                points=coarse if front_edges else seed,
                edges=[],
                inlays={},
                edge_count=0,
                inlay_count=0,
                geom_rmse_px=float("inf"),
                rvec=np.zeros(3),
                tvec_mm=np.zeros(3),
                ambiguity_ratio=1.0,
                roi_net_points=roi_net_pts,
                hex_prob_48=hex_prob_48,
                inlay_probs_48=inlay_probs_48,
                valid=False,
                used_calibrated_K=use_calib,
            )

        # Stage 2c: Extract sector-constrained 6 inlays WITHOUT hyps[0] visibility gating!
        inlays: Dict[int, InlayObs] = {}
        if roi_pred is not None:
            all_vis = np.ones(6, dtype=bool)
            inlays = self._extract_inlays_hybrid(
                max_ch_roi, (rx0, ry0), roi_pred, seed, all_vis, hud_mask_roi=hud_m_roi
            )
            if has_dist and inlays:
                inlays = {
                    k: InlayObs(v.slot_id, _undistort_pts(v.uv, K_use, D_use)[0], v.conf, v.source)
                    for k, v in inlays.items()
                }
        else:
            # Always test ALL IPPE branches in pure-CV mode and keep highest confidence sum.
            best_inlays: Dict[int, InlayObs] = {}
            best_conf_sum = -1.0
            for rv0, tv0 in hyps:
                cand_inl = self._extract_inlays_geometric(
                    max_ch_roi, (rx0, ry0), rv0, tv0, K_use, D_use, hud_mask_roi=hud_m_roi
                )
                conf_sum = sum(v.conf for v in cand_inl.values())
                if conf_sum > best_conf_sum:
                    best_conf_sum = conf_sum
                    best_inlays = cand_inl
            if has_dist and best_inlays:
                best_inlays = {
                    k: InlayObs(v.slot_id, _undistort_pts(v.uv, K_use, D_use)[0], v.conf, v.source)
                    for k, v in best_inlays.items()
                }
            inlays = best_inlays

        # A biased coarse hex can displace both IPPE branches. Let the independent
        # lamp-based hypothesis support the slot gate in oblique views.
        sq_hyp = self._sqpnp_inlay_hypothesis(inlays, seed_u[6], K_use)
        cand_hyps = list(hyps)
        if sq_hyp is not None:
            cand_hyps.append(sq_hyp)
        inlays = self._gate_inlays(inlays, cand_hyps, K_use)

        has_net = roi_net_pts is not None
        if len(inlays) >= 3:
            # Stage 2d (Inlay-first): solve 3D pose on ALL hypotheses using inlays + seed FIRST.
            solutions = []
            for rv0, tv0 in cand_hyps:
                rv1, tv1, cost1, rmse1 = self._joint_lm(
                    rv0, tv0, [], inlays, seed_u, K_use, D_zero,
                    prior_pose=prior_pose, n_iters=8, has_roi_net=has_net,
                )
                solutions.append((cost1, rv1, tv1, rmse1))
            solutions.sort(key=lambda s: s[0])
            best_cost, rvec, tvec, rmse = solutions[0]
            ambiguity = float(solutions[1][0] / max(1e-6, best_cost)) if len(solutions) > 1 else 10.0

            # Stage 2e: Extract tight front-hex edges around inlay-anchored pose & gate out shadow-shifted edges.
            anchored_u = _fast_project(self.geom.keypoints7_mm, rvec, tvec, K_use, D_zero)
            anchored_img = _distort_pts(anchored_u, K_use, D_use) if has_dist else anchored_u
            edges: List[EdgeObs] = []
            refined_img = anchored_img
            if _is_valid_hex7(anchored_img, seed):
                raw_edges = _extract_edges_shifted(anchored_img, radius=8, sigma=5.0)
                gate_px = max(4.5, 0.04 * span)
                edges = self._gate_edges_against_pose(raw_edges, rvec, tvec, K_use, gate_px)
                if edges:
                    rv2, tv2, _, rmse2 = self._joint_lm(
                        rvec, tvec, edges, inlays, seed_u, K_use, D_zero,
                        prior_pose=prior_pose, n_iters=6, has_roi_net=has_net,
                    )
                    proj2_u = _fast_project(self.geom.keypoints7_mm, rv2, tv2, K_use, D_zero)
                    proj2_img = _distort_pts(proj2_u, K_use, D_use) if has_dist else proj2_u
                    if _is_valid_hex7(proj2_img, seed):
                        rvec, tvec, rmse, refined_img = rv2, tv2, rmse2, proj2_img
        else:
            # Fallback when <3 inlays are visible: wide hex-edge pass + joint LM + tight 2nd pass.
            edges = _extract_edges_shifted(seed, radius=16, sigma=10.5)
            solutions = []
            for rv0, tv0 in cand_hyps:
                rv1, tv1, cost1, rmse1 = self._joint_lm(
                    rv0, tv0, edges, inlays, seed_u, K_use, D_zero,
                    prior_pose=prior_pose, n_iters=8, has_roi_net=has_net,
                )
                solutions.append((cost1, rv1, tv1, rmse1))
            solutions.sort(key=lambda s: s[0])
            best_cost, rvec, tvec, rmse = solutions[0]
            ambiguity = float(solutions[1][0] / max(1e-6, best_cost)) if len(solutions) > 1 else 10.0

            refined_u = _fast_project(self.geom.keypoints7_mm, rvec, tvec, K_use, D_zero)
            refined_img = _distort_pts(refined_u, K_use, D_use) if has_dist else refined_u
            if _is_valid_hex7(refined_img, seed):
                edges2 = _extract_edges_shifted(refined_img, radius=10, sigma=5.5)
                if len(edges2) >= 3:
                    rv2, tv2, _, rmse2 = self._joint_lm(
                        rvec, tvec, edges2, inlays, seed_u, K_use, D_zero,
                        prior_pose=prior_pose, n_iters=6, has_roi_net=has_net,
                    )
                    proj2_u = _fast_project(self.geom.keypoints7_mm, rv2, tv2, K_use, D_zero)
                    proj2_img = _distort_pts(proj2_u, K_use, D_use) if has_dist else proj2_u
                    if _is_valid_hex7(proj2_img, seed):
                        rvec, tvec, rmse, refined_img, edges = rv2, tv2, rmse2, proj2_img, edges2

        # Reject inconsistent slots and refit without them. Account for the
        # common radial offset before testing individual reprojection errors.
        if inlays:
            slots = list(inlays)
            centers = self.geom.inlay_centers_mm[np.array(slots) - 1]
            predicted = _fast_project(centers, rvec, tvec, K_use)
            observed = np.array([inlays[k].uv for k in slots])
            error = predicted - observed
            if len(edges) >= 3 and len(slots) >= 3:
                radial = observed - seed_u[6]
                scale = np.median(np.sum(error * radial, axis=1) / np.maximum(1, np.sum(radial**2, axis=1)))
                error -= np.clip(scale, -0.16, 0.16) * radial
            extent = np.ptp(seed_u[:6], axis=0).max()
            good = np.linalg.norm(error, axis=1) <= max(4.0, 0.055 * extent)
            if not good.all():
                inlays = {k: inlays[k] for k, ok in zip(slots, good) if ok}
                rvec, tvec, _, rmse = self._joint_lm(
                    rvec, tvec, edges, inlays, seed_u, K_use, D_zero,
                    prior_pose=prior_pose, has_roi_net=has_net,
                )
                refined_img = _fast_project(self.geom.keypoints7_mm, rvec, tvec, K_use, D_use)

        if use_calib and not has_dist and has_net and len(inlays) >= 4 and span >= 60:
            fit = self._fit_inlay_silhouettes(max_ch_roi, roi_origin, inlays, rvec, tvec, K_use, span)
            if fit is not None:
                rv, tv, corrected, error = fit
                projected = _fast_project(self.geom.keypoints7_mm, rv, tv, K_use)
                if _is_valid_hex7(projected, seed):
                    rvec, tvec, refined_img, inlays, rmse = rv, tv, projected, corrected, error

        # Final sanity gate on viewing angle & shift.
        R_final, _ = cv.Rodrigues(rvec)
        front_cos = float(-(R_final[:, 2] @ (tvec / max(1e-6, np.linalg.norm(tvec)))))
        valid = bool(
            np.isfinite(refined_img).all()
            and tvec[2] > 50.0
            and front_cos > np.cos(np.deg2rad(78.0))
            and _is_valid_hex7(refined_img, seed)
        )
        if not valid:
            refined_img = seed

        if front_edges:
            update = _front_plane_update(coarse, refined_img, front_edges)
            if update is not None:
                refined_img, rmse = update
                edges = front_edges

        return RefineResult(
            points=refined_img,
            edges=edges,
            inlays=inlays,
            edge_count=len(edges),
            inlay_count=len(inlays),
            geom_rmse_px=rmse,
            rvec=rvec,
            tvec_mm=tvec,
            ambiguity_ratio=ambiguity,
            roi_net_points=roi_net_pts,
            hex_prob_48=hex_prob_48,
            inlay_probs_48=inlay_probs_48,
            valid=valid,
            used_calibrated_K=use_calib,
        )


def _normalize_normal(dv: np.ndarray) -> np.ndarray:
    dlen = float(np.linalg.norm(dv))
    if dlen < 1e-6:
        return np.array([0.0, 1.0], dtype=np.float64)
    return np.array([dv[1], -dv[0]], dtype=np.float64) / dlen
