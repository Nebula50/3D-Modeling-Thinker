"""Software triangle rasteriser (NumPy only) with exact z-buffer.

Why not rely on Blender/OpenGL: previews and error maps must work in a locked-down
sandbox. This renderer produces, for any Mesh + Camera:

    depth     camera-space z per pixel (inf = background)
    face_id   index of the visible triangle (-1 = background)
    bary      perspective-correct barycentric weights of the visible point
    rgb       shaded image (optional)

Everything the differentiable renderer and the error mapper need (which face is
visible, where inside it, at what depth) comes from these buffers, so previews,
metrics and optimisation use *one* consistent image-formation model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .camera import Camera
from .mesh import Mesh
from .normals import corners, interpolate


@dataclass
class RenderBuffers:
    camera: Camera
    depth: np.ndarray
    face_id: np.ndarray
    bary: np.ndarray
    rgb: np.ndarray | None = None
    n_dropped: int = 0  # triangles discarded by near-plane handling
    meta: dict = field(default_factory=dict)

    @property
    def mask(self):
        return self.face_id >= 0

    @property
    def shape(self):
        return self.depth.shape

    def boundary(self):
        """Mask pixels that touch background (4-neighbourhood)."""
        m = self.mask
        p = np.pad(m, 1, constant_values=False)
        inner = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        return m & ~inner

    def points(self):
        """World position of every covered pixel, (H,W,3) with NaN on background."""
        H, W = self.depth.shape
        v, u = np.mgrid[0:H, 0:W]
        pts = self.camera.unproject(u + 0.5, v + 0.5, np.where(self.mask, self.depth, 0.0))
        pts[~self.mask] = np.nan
        return pts


# ---------------------------------------------------------------------------
# Rasterisation
# ---------------------------------------------------------------------------

def rasterize(mesh: Mesh, cam: Camera, near=1e-6, face_subset=None,
              max_candidates=320_000) -> RenderBuffers:
    """Rasterize on a rectified pixel grid. Near-plane intersections are counted and skipped."""
    if cam.dist is not None:
        raise ValueError("Rectify the photo and use the pinhole camera for rasterization")
    width, height = cam.size
    depth = np.full(height * width, np.inf)
    ids = np.full(height * width, -1, np.int32)
    bary = np.zeros((height * width, 3), np.float32)
    uv, z = cam.project(mesh.v)
    indices = np.arange(mesh.n_faces) if face_subset is None else np.asarray(face_subset, dtype=int)
    faces = mesh.f[indices]
    triangle_depth = z[faces]
    front = np.all(triangle_depth > near, axis=1)
    dropped = int(np.count_nonzero(~front & np.any(triangle_depth > near, axis=1)))
    indices, triangle_depth, tri = indices[front], triangle_depth[front], uv[faces[front]]
    # Clamp floating bounds before integer conversion, including wildly offscreen meshes.
    limits = np.array([width, height])
    low = np.clip(np.ceil(tri.min(axis=1) - .5), 0, limits).astype(int)
    high = np.clip(np.floor(tri.max(axis=1) - .5), -1, limits - 1).astype(int)
    ext = high - low + 1
    v1, v2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = v1[:, 0] * v2[:, 1] - v2[:, 0] * v1[:, 1]
    selected = np.flatnonzero((ext > 0).all(axis=1) & (np.abs(area) > 1e-12))
    bins = np.ceil(np.log2(ext[selected])).astype(int)
    for bw, bh in np.unique(bins, axis=0):
        group = selected[(bins == [bw, bh]).all(axis=1)]
        step_x, step_y = min(2**int(bw), 128), min(2**int(bh), 128)
        dy, dx = np.mgrid[:step_y, :step_x].reshape(2, -1)
        batch = max(1, max_candidates // len(dx))
        for start_y in range(0, int(ext[group, 1].max()), step_y):
            for start_x in range(0, int(ext[group, 0].max()), step_x):
                tile = group[(ext[group, 0] > start_x) & (ext[group, 1] > start_y)]
                for start in range(0, len(tile), batch):
                    g = tile[start:start + batch]
                    x = low[g, 0, None] + dx + start_x
                    y = low[g, 1, None] + dy + start_y
                    px, py = x + .5 - tri[g, 0, 0, None], y + .5 - tri[g, 0, 1, None]
                    w1 = (px * v2[g, 1, None] - py * v2[g, 0, None]) / area[g, None]
                    w2 = (py * v1[g, 0, None] - px * v1[g, 1, None]) / area[g, None]
                    w0 = 1 - w1 - w2
                    inside = ((w0 >= -1e-10) & (w1 >= -1e-10) & (w2 >= -1e-10)
                              & (x <= high[g, 0, None]) & (y <= high[g, 1, None]))
                    jj, ii = np.nonzero(inside)
                    weights = np.column_stack((w0[jj, ii], w1[jj, ii], w2[jj, ii]))
                    depths = triangle_depth[g[jj]]
                    if cam.ortho:
                        candidate = np.sum(weights * depths, axis=1)
                    else:
                        weights /= depths
                        candidate = 1 / weights.sum(axis=1)
                        weights *= candidate[:, None]
                    pixel = y[jj, ii] * width + x[jj, ii]
                    face = indices[g[jj]]
                    order = np.lexsort((face, candidate, pixel))
                    _, first = np.unique(pixel[order], return_index=True)
                    choice = order[first]
                    ip = pixel[choice]
                    win = ((candidate[choice] < depth[ip])
                           | ((candidate[choice] == depth[ip]) & (face[choice] < ids[ip])))
                    choice = choice[win]
                    ip = pixel[choice]
                    depth[ip], ids[ip], bary[ip] = candidate[choice], face[choice], weights[choice]
    return RenderBuffers(cam, depth.reshape(height, width), ids.reshape(height, width),
                         bary.reshape(height, width, 3), n_dropped=dropped)


def shade(mesh, buffers, face_colors=None):
    """Shade visible exported triangles with a camera-fixed directional light."""
    mask = buffers.mask
    rgb = np.broadcast_to(np.array([234, 237, 241], np.uint8), (*mask.shape, 3)).copy()
    ids = buffers.face_id[mask]
    flat = mesh.face_normals()
    table = corners(mesh.v, mesh.f, flat)
    normals = interpolate(table, ids, buffers.bary[mask], flat[ids]) @ buffers.camera.R.T
    light = np.array([-.38, -.50, -.78])
    diffuse = .39 + .61 * np.clip(normals @ light, 0, 1)
    base = mesh.face_rgb if face_colors is None else face_colors
    base = np.array([149, 169, 197]) if base is None else base[ids]
    rgb[mask] = np.rint(base * diffuse[:, None]).astype(np.uint8)
    buffers.rgb = rgb
    return rgb


def preview_camera(mesh, size=(640, 480)):
    bounds = mesh.bounds
    center = bounds.mean(axis=0)
    extent = max(np.linalg.norm(bounds[1] - bounds[0]), 1e-9)
    return Camera.look_at(center + np.array([1.25, -1.6, .95]) * extent,
                          center, size=size, ortho_scale=.88 * min(size) / extent)
