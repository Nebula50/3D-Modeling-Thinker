"""CPU product views from reimported surfaces via RECON3D cameras and Embree."""

import numpy as np
from PIL import Image, ImageColor
from scipy.ndimage import gaussian_filter
import trimesh as tm

from recon3d.camera import Camera
from recon3d.normals import corners, interpolate

VIEWS = {
    "perspective": (1, -1.6, 1.15),
    "front": (0, -1, 0),
    "rear": (0, 1, 0),
    "side": (1, 0, 0),
    "top": (0, 0, 1),
    "detail": (-0.72, -1.1, 1.65),
}


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-10)


def frame(
    m, color, view, direction, path, n=768, *, table=None, focus=None, supersample=1
):
    output = n
    n = round(n * supersample)
    if table is None:
        table = corners(m.vertices, m.faces, m.face_normals)
    # Fit projected vertices, including perspective foreshortening.
    center = m.bounds.mean(axis=0)
    extent = np.linalg.norm(m.extents)
    if focus is not None:
        center = np.asarray(focus["center_mm"], dtype=float)
        width = float(focus["width_mm"])
        if (
            center.shape != (3,)
            or not np.isfinite(center).all()
            or not 0.05 <= width <= 500
        ):
            raise ValueError("Invalid detail center or width")
        if np.any(center < m.bounds[0]) or np.any(center > m.bounds[1]):
            raise ValueError("Detail center outside the assembly")
    eye = center + unit(np.array(direction)) * extent * 2.15
    perspective = view in ("perspective", "detail", "exploded")
    cam = Camera.look_at(
        eye, center, size=(n, n), ortho_scale=None if perspective else 1.0
    )
    uv, _ = cam.project(m.vertices)
    scale = 0.85 * n / np.ptp(uv, axis=0).max()
    cam.K[:2, :2] *= scale
    uv, _ = cam.project(m.vertices)
    shift = (uv.max(axis=0) + uv.min(axis=0)) / 2
    if focus is not None:
        # Project a physical window through a point in the assembly frame.
        cam.K[0, 0] = cam.K[1, 1] = n / width * (2.15 * extent if perspective else 1)
        shift = np.array([n / 2, n / 2])
    elif view == "detail":
        # Pick an exposed sharp edge near the projected center, or the front surface.
        edges = m.face_adjacency_edges[m.face_adjacency_angles > 0.36]
        ids = np.unique(edges.ravel()) if len(edges) else np.arange(len(uv))
        proximity = np.linalg.norm(uv[ids] - shift, axis=1) / n
        z = cam.to_cam(m.vertices[ids])[:, 2]
        shift = uv[ids[(proximity + (z - z.min()) / extent * 0.6).argmin()]]
        cam.K[:2, :2] *= 3.2
        shift = (shift - n / 2) * 3.2 + n / 2
    cam.K[:2, 2] += n / 2 - shift
    # Trace in strips to cap memory independently of the final image height.
    yy, xx = np.indices((n, n), dtype=np.float32)
    rgb = np.empty((n, n, 3), np.float32)
    rgb[:] = np.array([239, 244, 249]) - ((yy / n) * 11)[:, :, None]
    depth = np.zeros((n, n), np.float32)
    normals = m.face_normals
    light = unit(np.array([-0.45, -0.73, -0.62]) @ cam.R)
    for row in range(0, n, 96):
        sl = slice(row, row + 96)
        offsets = (
            np.stack(
                [
                    (xx[sl].ravel() + 0.5 - cam.K[0, 2]) / cam.K[0, 0],
                    (yy[sl].ravel() + 0.5 - cam.K[1, 2]) / cam.K[1, 1],
                ],
                axis=1,
            )
            @ cam.R[:2]
        )
        ray = np.tile(cam.R[2], (len(offsets), 1))
        origin = np.tile(eye, (len(offsets), 1))
        if perspective:
            ray += offsets
        else:
            origin += offsets
        ids = m.ray.intersects_first(origin, ray)
        hit = ids >= 0
        faces = ids[hit]
        if not len(faces):
            continue
        normal = normals[faces]
        den = np.einsum("ij,ij->i", normal, ray[hit])
        length = np.einsum(
            "ij,ij->i", normal, m.triangles_center[faces] - origin[hit]
        ) / np.minimum(-1e-9, den)
        depth[sl].reshape(-1)[hit] = np.clip(length / extent, 0.1, 4)
        pos = origin[hit] + ray[hit] * length[:, None]
        weights = tm.triangles.points_to_barycentric(m.triangles[faces], pos)
        normal = interpolate(table, faces, weights, normal)
        diffuse = np.maximum(normal @ light, 0)
        rim = (1 - np.clip(normal @ (-cam.R[2]), 0, 1)) ** 3
        spec = np.maximum(normal @ unit(light - cam.R[2]), 0) ** 28
        tone = 0.57 + 0.48 * diffuse + 0.10 * normal[:, 2]
        rgb[sl].reshape(-1, 3)[hit] = (
            color[faces] * tone[:, None] + (spec * 38 + rim * 30)[:, None]
        )
    mask = depth > 0
    if mask.sum() < 0.002 * n * n:
        raise ValueError(f"Empty {view} render")
    # Screen-space contact shading with background excluded.
    for sigma in (4, 16):
        weight = gaussian_filter(mask.astype(np.float32), sigma)
        avg = gaussian_filter(depth, sigma) / np.maximum(weight, 0.001)
        rgb *= 1 - np.clip((depth - avg) * 4, 0, 0.18)[:, :, None]
    if perspective:
        shadow = gaussian_filter(mask.astype(np.float32), 15)
        # Pad cropped views at their boundaries. A wrapped shadow produces
        # spurious dark strips on the opposite side of a macro crop.
        shadow = np.pad(shadow, ((14, 0), (8, 0)), mode="edge")[:n, :n]
        rgb[~mask] *= 1 - 0.17 * shadow[~mask, None]
    image = Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))
    if n != output:
        image = image.resize((output, output), Image.Resampling.LANCZOS)
    image.save(path)
    return dict(
        coverage=float(mask.mean()),
        sample_size_px=n,
        contrast=float(rgb[mask].mean(axis=1).std()),
        clipped=bool(mask[[0, -1]].any() or mask[:, [0, -1]].any()),
    )


def render(meshes, colors, folder, joint=None, detail=None):
    color = np.vstack(
        [
            np.tile(ImageColor.getrgb(c), (len(m.faces), 1))
            for m, c in zip(meshes, colors)
        ]
    )
    scene = tm.util.concatenate(meshes)
    table = corners(scene.vertices, scene.faces, scene.face_normals)
    report = {
        k: frame(
            scene,
            color,
            k,
            d,
            folder / (k + ".png"),
            table=table,
            focus=detail if k == "detail" else None,
            supersample=2 if k in ("perspective", "detail") else 1.25,
        )
        for k, d in VIEWS.items()
    }
    if len(meshes) > 1:
        if joint and joint["type"] == "dowels":
            axis = np.eye(3)[joint["axis"]]
            pieces = [
                m.copy().apply_translation(axis * shift * max(scene.extents) * 0.18)
                for m, shift in zip(meshes, (-1, 1, 0, 0))
            ]
        else:
            pieces = [
                m.copy().apply_translation((0, 0, i * max(scene.extents) * 0.45))
                for i, m in enumerate(meshes)
            ]
        report["exploded"] = frame(
            tm.util.concatenate(pieces),
            color,
            "exploded",
            (1, -1.6, 0.95),
            folder / "exploded.png",
        )
    return report
