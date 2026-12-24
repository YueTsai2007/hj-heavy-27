"""Station curves in landmark millimetres and piecewise differentiable edge rendering."""
import json

import cv2 as cv
import moderngl as gl
import numpy as np

from vision.v4.cad_model import CAD_FEATURES_PATH, RENDER_DIR, S_LM_TO_RENDER, load_station_geometry


def mesh(slot):
    with np.load(RENDER_DIR / f"{slot}.npz") as data:
        vertices = data["v"][:, :3] @ S_LM_TO_RENDER * 1000
        return vertices[data["i"]].reshape(-1, 3, 3)


def mounting_edges(triangles):
    """Long sharp creases of the six mounting bays, excluding triangulation diagonals."""
    center = triangles.mean(axis=1)
    radius = np.linalg.norm(center[:, :2], axis=1)
    faces = triangles[(radius > 95) & (radius < 230) & (center[:, 2] > -155) & (center[:, 2] < -40)]
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    seen = {}
    emitted = set()
    for offset in range(3):
        a, b = faces[:, offset], faces[:, (offset + 1) % 3]
        length = np.linalg.norm(a - b, axis=1)
        for i in np.flatnonzero((length > 15) & (length < 110)):
            key = tuple(sorted((tuple(a[i].round(2)), tuple(b[i].round(2)))))
            if key in seen and key not in emitted and abs(seen[key] @ normals[i]) < 0.8:
                emitted.add(key)
                yield np.array(key)
            seen[key] = normals[i]


def station_curves():
    geom = load_station_geometry()
    features = json.loads(CAD_FEATURES_PATH.read_text())
    groups = {"hex": [geom.hex_corners_mm],
              "inlay": [lamp.polygon_mm for lamp in geom.inlays.values()],
              "rib": [], "hole": [], "mount": list(mounting_edges(mesh(0)))}
    # The three recess boundaries define both sides of each raised rib.
    for recess in features["recess"]:
        curve = cv.approxPolyDP(np.float32(recess)[:, :2].copy(), 0.45, True)[:, 0]
        groups["rib"].append(np.column_stack((curve, -np.ones(len(curve)))))
    angle = np.arange(12) * np.pi / 6
    # Front bore radius measured on the station mesh.
    ring = 2.1 * np.column_stack((np.cos(angle), np.sin(angle), np.zeros(12)))
    groups["hole"] = [center + ring for center in geom.fastener_holes_mm]
    points, tangents, names = [], [], []
    for name, curves in groups.items():
        for curve in curves:
            ends = curve[1:] if name == "mount" else np.roll(curve, -1, axis=0)
            for start, end in zip(curve, ends):
                length = np.linalg.norm(end - start)
                if length < 1e-5:
                    continue
                count = int(np.ceil(length / (6 if name == "mount" else 3)))
                fraction = (np.arange(count) + 0.5) / count
                points.extend(start + fraction[:, None] * (end - start))
                tangents.extend([(end - start) / length] * count)
                names.extend([name] * count)
    return np.array(points), np.array(tangents), np.array(names)


class DepthBuffer:
    """Rasterize station and known installed units in a rectified OpenCV camera."""

    def __init__(self, size, K, installed=()):
        self.ctx = gl.create_standalone_context(backend="egl")
        self.ctx.enable(gl.DEPTH_TEST)
        self.frame = self.ctx.simple_framebuffer(size, components=1, dtype="f4")
        self.program = self.ctx.program(vertex_shader="""
            #version 330
            uniform mat4 projection;
            in vec3 xyz;
            out float depth;
            void main() {
                gl_Position = projection * vec4(xyz, 1.);
                depth = gl_Position.w;
            }
        """, fragment_shader="""
            #version 330
            in float depth;
            out float value;
            void main() { value = depth; }
        """)
        w, h = size
        self.projection = np.array([
            [2*K[0, 0]/w, 0, (2*K[0, 2]+1)/w-1, 0],
            [0, 2*K[1, 1]/h, (2*K[1, 2]+1)/h-1, 0],
            [0, 0, 1, -100], [0, 0, 1, 0],
        ])
        triangles = np.concatenate([mesh(slot) for slot in (0, *installed)])
        self.buffer = self.ctx.buffer(triangles.astype("f4").tobytes())
        self.vao = self.ctx.simple_vertex_array(self.program, self.buffer, "xyz")

    def render(self, pose):
        transform = np.eye(4)
        transform[:3, :3] = cv.Rodrigues(pose[:3])[0]
        transform[:3, 3] = pose[3:]
        with self.ctx:
            self.program["projection"].write((self.projection @ transform).T.astype("f4").tobytes())
            self.frame.use()
            self.frame.clear()
            self.vao.render()
            return np.frombuffer(self.frame.read(components=1, dtype="f4"), np.float32).reshape(self.frame.size[::-1])

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.ctx is None:
            return
        with self.ctx:
            self.vao.release()
            self.buffer.release()
            self.frame.release()
            self.program.release()
        self.ctx.release()
        self.ctx = None


def project(xyz, pose, K):
    uv, jac = cv.projectPoints(xyz, pose[:3], pose[3:], K, None)
    return uv[:, 0], jac[:, :6].reshape(-1, 2, 6)


def direction(x, y, bins):
    return np.rint(np.arctan2(y, x) * bins / np.pi).astype(int) % bins


def distance_fields(edges, angles, bins):
    fields = []
    for i in range(bins):
        mask = edges & (angles == i)
        dist = cv.distanceTransform((~mask).astype("uint8"), cv.DIST_L2, 5)
        fields.append(np.minimum(dist, 9))
    fields = np.stack(fields)
    adjacent = np.minimum(np.roll(fields, 1, 0), np.roll(fields, -1, 0))
    return np.minimum(fields, adjacent + 1.5)


def panel_edges(gray, bins, hud_mask=None):
    """Keep coherent dark-metal transitions above the local noise floor."""
    smooth = cv.GaussianBlur(gray.astype(np.float32), (7, 7), 1.25)
    dx = cv.Sobel(smooth, cv.CV_32F, 1, 0)
    dy = cv.Sobel(smooth, cv.CV_32F, 0, 1)
    # Use sub-grey-level derivatives to avoid quantizing faint transitions.
    # Median gradient in the panel tracks noise and compression across frames.
    magnitude = cv.magnitude(dx, dy)
    dark = smooth < 60
    threshold = max(6., 2.5 * float(np.median(magnitude[dark]))) if dark.any() else 70.
    scale = 16
    edges = cv.Canny(np.int16(dx*scale), np.int16(dy*scale),
                     0.5*scale*threshold, scale*threshold, L2gradient=True) > 0
    # A true edge maintains a common gradient direction across a neighborhood.
    xx = cv.blur(dx*dx, (7, 7))
    yy = cv.blur(dy*dy, (7, 7))
    xy = cv.blur(dx*dy, (7, 7))
    coherent = cv.magnitude(xx-yy, 2*xy) > 0.75*(xx+yy)
    edges &= dark & coherent
    if hud_mask is not None:
        edges &= cv.dilate(hud_mask.astype(np.uint8), np.ones((7, 7), np.uint8)) == 0
    return edges, direction(dx, dy, bins)


class Chamfer:
    """Freeze visibility and edge orientation per frame, differentiate subpixel distance."""

    def __init__(self, gray, pose, K, curves, depth, bins=8, hud_mask=None):
        xyz, tangent, name = curves
        uv, _ = project(xyz, pose, K)
        z = xyz @ cv.Rodrigues(pose[:3])[0][2] + pose[5]
        h, w = gray.shape
        valid = (z > 50) & (uv > 1).all(1) & (uv < [w-2, h-2]).all(1)
        x, y = np.rint(np.clip(uv, 0, [w-1, h-1])).astype(int).T
        valid &= (depth[y, x] == 0) | (z <= depth[y, x] + 3)
        # Avoid weighting unresolved screw holes as twelve independent curves.
        valid &= (name != "hole") | (4.2 * K[0, 0] > 3 * z)
        # Limit repeated evidence from dense mounting-bay creases.
        mount = np.flatnonzero(valid & (name == "mount"))
        if len(mount) > 200:
            valid[mount] = False
            valid[mount[np.linspace(0, len(mount)-1, 200, dtype=int)]] = True
        self.xyz = xyz[valid]
        self.K = K
        self.names = name[valid]
        self.confidence = np.ones(len(self.xyz))
        if not len(self.xyz):
            return
        uv = uv[valid]
        delta = project(self.xyz + tangent[valid], pose, K)[0] - uv
        self.bin = direction(-delta[:, 1], delta[:, 0], bins)
        self.origin = np.maximum(0, np.floor(uv.min(0)).astype(int) - 14)
        x0, y0 = self.origin
        x1, y1 = np.ceil(uv.max(0)).astype(int) + 15
        patch = cv.GaussianBlur(gray[y0:y1, x0:x1], (3, 3), 0.8)
        edges = cv.Canny(patch, 25, 70, L2gradient=True) > 0
        if hud_mask is not None:
            hud_patch = cv.dilate(hud_mask[y0:y1, x0:x1].astype(np.uint8), np.ones((3, 3), np.uint8))
            edges &= hud_patch == 0
        angles = direction(cv.Sobel(patch, cv.CV_32F, 1, 0), cv.Sobel(patch, cv.CV_32F, 0, 1), bins)
        self.fields = distance_fields(edges, angles, bins)
        self.panel = None
        front = (self.names == "hex") | (self.names == "rib")
        if not front.any():
            return
        # Keep weak responses out of the other CAD features' distance fields.
        start = np.maximum(0, np.floor(uv[front].min(0)).astype(int) - 12)
        end = np.ceil(uv[front].max(0)).astype(int) + 13
        region = np.s_[start[1]:end[1], start[0]:end[0]]
        hidden = None if hud_mask is None else hud_mask[region]
        weak, orientation = panel_edges(gray[region], bins, hidden)
        if not weak.any():
            return
        fields = distance_fields(weak, orientation, bins)
        idx = np.flatnonzero(front)
        u, v = np.rint(uv[idx] - start).astype(int).T
        x, y = np.rint(uv[idx] - self.origin).astype(int).T
        strong = self.fields[self.bin[idx], y, x]
        nearby = fields[self.bin[idx], v, u]
        use = (nearby < 4) & (strong >= 9)
        if use.any():
            self.panel = idx[use], fields, start - self.origin
            # Weak edges on bevels may be several pixels from the virtual
            # CAD outline. Downweight them relative to lamp contours.
            self.confidence[idx[use]] = 0.03

    def linearize(self, pose):
        if not len(self.xyz):
            return np.empty(0), np.empty((0, 6))
        uv, jac = project(self.xyz, pose, self.K)
        _, h, w = self.fields.shape
        local = uv - self.origin
        inside = (local >= 0).all(1) & (local < [w-1, h-1]).all(1)
        x, y = np.clip(local, 0, [w-2, h-2]).astype(int).T
        # Render a Gaussian footprint per projected curve sample. Integrating
        # the directional field against normalized splats gives a smooth cost.
        ix = x[:, None] + np.tile([-1, 0, 1, 2], 4)
        iy = y[:, None] + np.repeat([-1, 0, 1, 2], 4)
        offset = np.stack((ix, iy), axis=2) - local[:, None]
        variance = 0.55**2
        weights = np.exp(-np.sum(offset**2, axis=2) / (2 * variance))
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
        samples = self.fields[self.bin[:, None], iy.clip(0, h-1), ix.clip(0, w-1)]
        if self.panel is not None:
            idx, fields, shift = self.panel
            px = (ix[idx] - shift[0]).clip(0, fields.shape[2]-1)
            py = (iy[idx] - shift[1]).clip(0, fields.shape[1]-1)
            samples[idx] = fields[self.bin[idx, None], py, px]
        distance = (weights * samples).sum(axis=1)
        gradient = np.einsum("ni,nij->nj", weights * (samples - distance[:, None]), offset) / variance
        distance[~inside] = 9
        gradient[~inside] = 0
        return distance, np.einsum("ni,nij->nj", gradient, jac)
