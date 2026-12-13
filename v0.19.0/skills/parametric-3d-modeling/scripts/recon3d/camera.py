"""Pinhole / orthographic camera model (OpenCV convention).

Camera frame: x right, y down, z forward (depth). World frame: right-handed, Z up.
``x_cam = R @ X_world + t``; pixel ``u = fx*x/z + cx`` (perspective) or
``u = s*x + cx`` (orthographic, ``K[0,0] = s`` pixels per world unit).
Pixel (0,0) is the *corner* of the top-left pixel, so pixel centres are at +0.5.
"""
from __future__ import annotations

import numpy as np
from scipy import linalg, ndimage, optimize
from scipy.spatial.transform import Rotation


def rodrigues(rvec):
    r = np.asarray(rvec, float).reshape(3)
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def rotation_to_rvec(R):
    return Rotation.from_matrix(R).as_rotvec()


class Camera:
    def __init__(self, K, R=None, t=None, size=(640, 480), ortho=False, name="cam", dist=None):
        self.K = np.asarray(K, float).reshape(3, 3).copy()
        self.R = np.eye(3) if R is None else np.asarray(R, float).reshape(3, 3).copy()
        self.t = np.zeros(3) if t is None else np.asarray(t, float).reshape(3).copy()
        self.size = (int(size[0]), int(size[1]))  # (W, H)
        self.ortho = bool(ortho)
        self.name = name
        self.dist = None if dist is None else np.asarray(dist, float).ravel()
        if (min(self.size) <= 0 or not np.isfinite(self.K).all()
                or min(self.K[0, 0], self.K[1, 1]) <= 0
                or not np.allclose(self.K[2], [0, 0, 1]) or abs(self.K[1, 0]) > 1e-10):
            raise ValueError("Invalid image size or camera intrinsic matrix")
        if (not np.allclose(self.R @ self.R.T, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(self.R), 1.0, atol=1e-5)
                or not np.isfinite(self.t).all()):
            raise ValueError("Camera pose must be finite with a proper rotation")
        if self.dist is not None and (self.dist.size not in (4, 5)
                                      or not np.isfinite(self.dist).all() or self.ortho):
            raise ValueError("Perspective distortion requires four or five Brown–Conrady coefficients")

    # ---- construction --------------------------------------------------
    @staticmethod
    def look_at(eye, target, up=(0, 0, 1), fov_deg=40.0, size=(640, 480), focal_px=None, ortho_scale=None,
                name="cam"):
        eye, target = np.asarray(eye, float), np.asarray(target, float)
        f = target - eye
        if not np.linalg.norm(f) or not np.linalg.norm(up):
            raise ValueError("The camera needs a viewing direction and nonzero up vector")
        f = f / np.linalg.norm(f)
        up = np.asarray(up, float)
        if abs(np.dot(f, up / np.linalg.norm(up))) > 0.999:
            up = np.array([0.0, 1.0, 0.0]) if abs(f[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        right = np.cross(f, up)
        right /= np.linalg.norm(right)
        down = np.cross(f, right)
        R = np.stack([right, down, f])
        t = -R @ eye
        W, H = size
        if ortho_scale is not None:
            K = np.array([[ortho_scale, 0, W / 2], [0, ortho_scale, H / 2], [0, 0, 1.0]])
            return Camera(K, R, t, size, ortho=True, name=name)
        if focal_px is None:
            focal_px = 0.5 * H / np.tan(np.radians(fov_deg) / 2)
        K = np.array([[focal_px, 0, W / 2], [0, focal_px, H / 2], [0, 0, 1.0]])
        return Camera(K, R, t, size, name=name)

    @staticmethod
    def from_P(P, size=(640, 480), name="cam"):
        """Decompose a 3x4 projection matrix (RQ decomposition)."""
        P = np.asarray(P, float)
        M = P[:, :3]
        if P.shape != (3, 4) or np.linalg.matrix_rank(P[:, :3]) < 3:
            raise ValueError("Expected a finite full-rank 3×4 projection matrix")
        if np.linalg.det(P[:, :3]) < 0:
            P = -P
        K, R = linalg.rq(P[:, :3])
        signs = np.diag(np.sign(np.diag(K)))
        K, R = K @ signs, signs @ R
        t = np.linalg.solve(K, P[:, 3])
        return Camera(K / K[2, 2], R, t, size, name=name)

    @property
    def eye(self):
        return -self.R.T @ self.t

    def to_cam(self, points):
        return np.asarray(points, float) @ self.R.T + self.t

    def to_dict(self):
        return dict(K=self.K.tolist(), R=self.R.tolist(), t=self.t.tolist(),
                    size=list(self.size), ortho=self.ortho, name=self.name,
                    dist=None if self.dist is None else self.dist.tolist())

    def scaled(self, size):
        return Camera(np.diag([size[0] / self.size[0], size[1] / self.size[1], 1]) @ self.K,
                      self.R, self.t, size, self.ortho, self.name, self.dist)

    def pinhole(self):
        return Camera(self.K, self.R, self.t, self.size, self.ortho, self.name)

    def _distort(self, xy):
        if self.dist is None:
            return xy
        k1, k2, p1, p2, k3 = np.pad(self.dist, (0, 5 - len(self.dist)))
        x, y = np.moveaxis(xy, -1, 0)
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        return np.stack((x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                         y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y), axis=-1)

    def project_cam(self, points):
        points = np.asarray(points, float)
        z = points[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            xy = points[..., :2] if self.ortho else points[..., :2] / z[..., None]
            return self._distort(xy) @ self.K[:2, :2].T + self.K[:2, 2], z

    def project(self, points):
        return self.project_cam(self.to_cam(points))

    def unproject(self, u, v, depth):
        uv = np.stack(np.broadcast_arrays(u, v), axis=-1)
        target = (uv - self.K[:2, 2]) @ np.linalg.inv(self.K[:2, :2]).T
        xy = target.copy()
        if self.dist is not None:
            for _ in range(20):
                xy += target - self._distort(xy)
            if np.max(np.abs(target - self._distort(xy)), initial=0) > 1e-6:
                raise ValueError("Lens distortion could not be inverted across these pixels")
        z = np.broadcast_to(depth, xy.shape[:-1])
        if not self.ortho:
            xy *= z[..., None]
        return (np.concatenate((xy, z[..., None]), axis=-1) - self.t) @ self.R

    def rectify(self, image, order=1):
        """Map sampled pixels from a distorted input to the same pinhole grid."""
        if self.dist is None:
            return image
        width, height = self.size
        rows, cols = np.mgrid[:height, :width]
        xy = ((np.stack((cols, rows), axis=-1) + .5 - self.K[:2, 2])
              @ np.linalg.inv(self.K[:2, :2]).T)
        u, v = np.moveaxis(self._distort(xy) @ self.K[:2, :2].T + self.K[:2, 2] - .5, -1, 0)
        if image.ndim == 2:
            return ndimage.map_coordinates(image, (v, u), order=order)
        return np.stack([ndimage.map_coordinates(channel, (v, u), order=order)
                         for channel in np.moveaxis(image, -1, 0)], axis=-1)


def _normalize(points):
    center = points.mean(axis=0)
    rms = np.sqrt(np.mean(np.sum((points - center)**2, axis=1)))
    if rms <= 1e-12:
        raise ValueError("Calibration points have zero spread")
    dimension = points.shape[1]
    transform = np.eye(dimension + 1)
    transform[:dimension] *= np.sqrt(dimension) / rms
    transform[:dimension, -1] = -center * transform[0, 0]
    return (points - center) * transform[0, 0], transform


def fit_camera(world, pixels, size, initial=None, refine_focal=False):
    """Fit from known 3D landmarks. Pixel coordinates follow the +0.5 convention."""
    world, pixels = np.asarray(world, float), np.asarray(pixels, float)
    if (world.ndim != 2 or world.shape[1] != 3 or pixels.shape != (len(world), 2)
            or len(world) < (6 if initial is None else 4)
            or not np.isfinite(world).all() or not np.isfinite(pixels).all()):
        raise ValueError("Calibration requires at least six 3D/2D pairs or four with an initial camera")
    if np.linalg.matrix_rank(world - world.mean(axis=0)) < (3 if initial is None else 2):
        raise ValueError("The calibration landmarks are degenerate")
    if initial is None:
        x, tx = _normalize(world)
        uv, tu = _normalize(pixels)
        x = np.column_stack((x, np.ones(len(x))))
        z = np.zeros_like(x)
        design = np.vstack((np.column_stack((x, z, -x * uv[:, :1])),
                            np.column_stack((z, x, -x * uv[:, 1:]))))
        if np.linalg.matrix_rank(design) < 11:
            raise ValueError("The landmarks do not determine a unique camera")
        _, _, vh = np.linalg.svd(design, full_matrices=False)
        initial = Camera.from_P(np.linalg.solve(tu, vh[-1].reshape(3, 4)) @ tx, size)
    if initial.size != tuple(size):
        raise ValueError("Initial camera and landmark image sizes differ")

    start = np.r_[rotation_to_rvec(initial.R), initial.t]
    if refine_focal:
        start = np.r_[start, 0.]

    def make_camera(values):
        K = initial.K.copy()
        if refine_focal:
            K[:2, :2] *= np.exp(values[6])
        return Camera(K, rodrigues(values[:3]), values[3:6], size, initial.ortho,
                      initial.name, initial.dist)

    def residual(values):
        uv, depth = make_camera(values).project(world)
        error = np.nan_to_num(uv - pixels, nan=1e6, posinf=1e6, neginf=-1e6)
        return np.r_[error.ravel(), np.maximum(0, 1e-6 - depth) * max(size)]

    bounds = (-np.inf, np.inf)
    if refine_focal:
        bounds = (np.r_[np.full(6, -np.inf), -1.5], np.r_[np.full(6, np.inf), 1.5])
    result = optimize.least_squares(residual, start, bounds=bounds, loss="soft_l1",
                                    f_scale=2, x_scale="jac", max_nfev=160)
    camera = make_camera(result.x)
    uv, depth = camera.project(world)
    if not np.isfinite(uv).all() or np.any(depth <= 0):
        raise ValueError("The fitted camera puts calibration landmarks behind the image plane")
    return camera, float(np.sqrt(np.mean(np.sum((uv - pixels)**2, axis=1))))
