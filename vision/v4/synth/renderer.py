"""Clean wrapper around vision/render/engine.py adding exact silhouette/depth masks and 3D GT."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2 as cv
import moderngl
import numpy as np

from vision.v4.cad_model import (
    RENDER_DIR,
    StationGeometry,
    gl_view_to_cv_pose,
    inlay_visible_mask,
    load_station_geometry,
    project_points,
)

# Shader for exact foreground silhouette + linearized depth (-p.z in meters).
_SIL_VERTEX = """
#version 330
uniform mat4 camera;
uniform float focal;
in vec3 vertex;
out float depth_m;
void main() {
    vec4 p = camera * vec4(vertex, 1.0);
    gl_Position = vec4(p.x * focal / 224.0, p.y * focal / 224.0, -1.004 * p.z - 0.08, -p.z);
    depth_m = -p.z;
}
"""

_SIL_FRAGMENT = """
#version 330
in float depth_m;
out vec4 frag;
void main() {
    frag = vec4(depth_m, 0.0, 0.0, 1.0);
}
"""


class StationRenderer:
    """Renders RGB, inlay ID mask (0..6), exact station foreground mask, and exact depth (m)."""

    def __init__(self, render_dir: Path = RENDER_DIR, geom: StationGeometry | None = None):
        render_dir = Path(render_dir)
        if str(render_dir) not in sys.path:
            sys.path.insert(0, str(render_dir))
        import engine  # type: ignore

        self._engine_mod = engine
        self.width = int(engine.WIDTH)
        self.height = int(engine.HEIGHT)
        self.geom = geom if geom is not None else load_station_geometry()
        self.base_renderer = engine.Renderer(render_dir)
        self.base_energy = self.base_renderer.energy.copy()
        self.ctx = self.base_renderer.ctx

        # Companion float32 framebuffer for exact silhouette & depth (no changes to engine.py).
        self._sil_prog = self.ctx.program(vertex_shader=_SIL_VERTEX, fragment_shader=_SIL_FRAGMENT)
        self._sil_tex = self.ctx.texture((self.width, self.height), 4, dtype="f4")
        self._sil_rb = self.ctx.depth_renderbuffer((self.width, self.height))
        self._sil_fbo = self.ctx.framebuffer(color_attachments=[self._sil_tex], depth_attachment=self._sil_rb)
        self._sil_vaos: Dict[int, moderngl.VertexArray] = {}
        for slot in range(7):
            with np.load(render_dir / f"{slot}.npz") as m:
                xyz = np.ascontiguousarray(m["v"][m["i"], :3], dtype=np.float32)
            vbo = self.ctx.buffer(xyz.tobytes())
            self._sil_vaos[slot] = self.ctx.vertex_array(self._sil_prog, [(vbo, "3f", "vertex")])

    def render(self, view: dict) -> dict:
        """Render view dict and return RGB, inlay mask, foreground mask, depth, and exact CV GT."""
        # Reset energy unless caller overrode it before calling render.
        self.base_renderer.frame.use()
        bgr, inlay_mask = self.base_renderer.render(view)

        # Render exact station foreground depth pass.
        camera = np.asarray(view["world_to_camera"], dtype=np.float64)
        self._sil_fbo.use()
        self.ctx.enable(moderngl.DEPTH_TEST)
        self._sil_fbo.clear(0.0, 0.0, 0.0, 0.0)
        self._sil_prog["camera"].write(camera.T.astype("f4").tobytes())
        self._sil_prog["focal"].value = float(view["focal"])
        for slot in [0, *view["installed"]]:
            self._sil_vaos[slot].render()
        raw = self._sil_tex.read(alignment=1)
        sil = np.frombuffer(raw, dtype=np.float32).reshape(self.height, self.width, 4)[::-1]
        depth_m = sil[:, :, 0].copy()
        fg_mask = sil[:, :, 3] > 0.5

        R_cv, t_cv_mm, K = gl_view_to_cv_pose(camera, float(view["focal"]), size=self.width)
        rvec, _ = cv.Rodrigues(R_cv)
        kp7_uv = project_points(self.geom.keypoints7_mm, rvec, t_cv_mm, K)
        inlay_centers_uv = project_points(self.geom.inlay_centers_mm, rvec, t_cv_mm, K)
        inlay_vis = inlay_visible_mask(self.geom, R_cv, t_cv_mm, min_cos=0.04)

        # Build front-plate hex interior mask (only pixels where the front plate isn't occluded by nearer parts).
        hex_mask = np.zeros((self.height, self.width), dtype=np.uint8)
        cv.fillConvexPoly(hex_mask, np.rint(kp7_uv[:6]).astype(np.int32), 1)
        # Check visibility of each keypoint against depth buffer (in meters).
        kp_vis = np.zeros(7, dtype=bool)
        kp_z_m = ((self.geom.keypoints7_mm @ R_cv.T) + t_cv_mm)[:, 2] / 1000.0
        for i, (u, v) in enumerate(kp7_uv):
            ui, vi = int(round(u)), int(round(v))
            if 0 <= ui < self.width and 0 <= vi < self.height and kp_z_m[i] > 0.05:
                d_buf = depth_m[vi, ui]
                # Allow modest tolerance because virtual hex corners lie slightly outside chamfered rim.
                kp_vis[i] = (d_buf == 0.0) or (d_buf >= kp_z_m[i] - 0.020)
            else:
                kp_vis[i] = False

        # Inlay slot binary masks (6, H, W) + visibility flag from alpha ID buffer.
        inlay_masks = np.zeros((6, self.height, self.width), dtype=np.uint8)
        inlay_present = np.zeros(6, dtype=bool)
        for idx, iid in enumerate(range(1, 7)):
            m = inlay_mask == iid
            if m.sum() >= 16:
                inlay_masks[idx] = m.astype(np.uint8)
                inlay_present[idx] = True

        # Restore default energy for next render.
        self.base_renderer.energy = self.base_energy.copy()

        return {
            "bgr": bgr,
            "fg_mask": fg_mask,
            "depth_m": depth_m,
            "inlay_id": inlay_mask,
            "inlay_masks": inlay_masks,
            "inlay_present": inlay_present & inlay_vis,
            "inlay_centers_uv": inlay_centers_uv,
            "hex_mask": hex_mask,
            "keypoints_uv": kp7_uv,
            "keypoints_vis": kp_vis,
            "R_lm_to_cv": R_cv,
            "rvec": rvec.ravel(),
            "tvec_mm": t_cv_mm,
            "K": K,
        }

    def close(self) -> None:
        self.ctx.release()
