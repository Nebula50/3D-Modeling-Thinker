"""Tensor-product NURBS evaluation, surface fitting and geometric seam continuity."""

import numpy as np
from scipy.interpolate import BSpline

from .mesh import ESTIMATED, Mesh


def clamped_knots(count, degree):
    if not 1 <= degree < count:
        raise ValueError("A spline control count must exceed its positive degree")
    return np.r_[np.zeros(degree), np.linspace(0, 1, count - degree + 1), np.ones(degree)]


class NurbsSurface:
    def __init__(self, control, degree=(3, 3), weights=None, knots=None):
        self.control = np.asarray(control, float).copy()
        if self.control.ndim != 3 or self.control.shape[-1] != 3 or not np.isfinite(self.control).all():
            raise ValueError("Control points need shape (u, v, 3)")
        self.degree = tuple(degree)
        shape = self.control.shape[:2]
        self.weights = np.ones(shape) if weights is None else np.asarray(weights, float).copy()
        if self.weights.shape != shape or not np.isfinite(self.weights).all() or np.any(self.weights <= 0):
            raise ValueError("NURBS weights need a positive value for every control point")
        self.knots = tuple(clamped_knots(n, d) for n, d in zip(shape, self.degree)) if knots is None else tuple(
            np.asarray(k, float).copy() for k in knots)
        if len(self.degree) != 2 or len(self.knots) != 2:
            raise ValueError("Two degrees and knot vectors are required")
        self.splines = tuple(BSpline(k, np.eye(n), d, extrapolate=False)
                             for k, n, d in zip(self.knots, shape, self.degree))

    def parameter_domain(self, axis):
        d, k = self.degree[axis], self.knots[axis]
        return k[d], k[-d-1]

    def _basis(self, axis, values, derivative):
        if derivative > self.degree[axis]:
            return np.zeros((len(values), self.control.shape[axis]))
        return self.splines[axis](values, nu=derivative)

    def evaluate(self, uv, derivatives=False):
        uv = np.atleast_2d(np.asarray(uv, float))
        if uv.shape[-1] != 2 or not np.isfinite(uv).all():
            raise ValueError("Expected finite (u, v) coordinates")
        for axis in (0, 1):
            low, high = self.parameter_domain(axis)
            if np.any((uv[:, axis] < low) | (uv[:, axis] > high)):
                raise ValueError("Parameter outside the spline domain")
        u, v = uv.T
        weighted = np.concatenate((self.control, np.ones((*self.weights.shape, 1))), axis=-1)
        weighted *= self.weights[..., None]
        def homogeneous(du, dv):
            return np.einsum("ni,nj,ijx->nx", self._basis(0, u, du), self._basis(1, v, dv), weighted)
        h = homogeneous(0, 0)
        w = h[:, 3:4]
        p = h[:, :3] / w
        if not derivatives:
            return p
        hu, hv = homogeneous(1, 0), homogeneous(0, 1)
        wu, wv = hu[:, 3:4], hv[:, 3:4]
        pu = (hu[:, :3] - p * wu) / w
        pv = (hv[:, :3] - p * wv) / w
        huu, huv, hvv = homogeneous(2, 0), homogeneous(1, 1), homogeneous(0, 2)
        puu = (huu[:, :3] - p * huu[:, 3:4] - 2 * pu * wu) / w
        puv = (huv[:, :3] - p * huv[:, 3:4] - pv * wu - pu * wv) / w
        pvv = (hvv[:, :3] - p * hvv[:, 3:4] - 2 * pv * wv) / w
        return p, pu, pv, puu, puv, pvv

    def tessellate(self, count=(30, 30)):
        u, v = [np.linspace(*self.parameter_domain(i), count[i]) for i in (0, 1)]
        uv = np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1).reshape(-1, 2)
        i = np.arange(len(uv)).reshape(*count)
        a, b, c, d = (item.ravel() for item in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]))
        triangles = np.concatenate((np.column_stack((a, b, c)), np.column_stack((a, c, d))))
        return Mesh(self.evaluate(uv), triangles, face_prov=np.full(len(triangles), ESTIMATED))


def fit_surface(uv, points, count=(5, 5), degree=(3, 3), reliability=None):
    """Fit a B-spline (unit-weight NURBS) using supplied UV/XYZ correspondences."""
    uv, points = np.asarray(uv, float), np.asarray(points, float)
    if uv.shape != (len(points), 2) or points.shape[1:] != (3,) or not np.isfinite(points).all():
        raise ValueError("Provide N×2 UV parameters and N×3 finite points")
    if len(points) < np.prod(count) or np.any((uv < 0) | (uv > 1)) or not np.isfinite(uv).all():
        raise ValueError("Need sufficient normalized UV samples for the control grid")
    surface = NurbsSurface(np.zeros((*count, 3)), degree)
    u, v = [surface._basis(axis, uv[:, axis], 0) for axis in (0, 1)]
    a = (u[:, :, None] * v[:, None, :]).reshape(len(uv), -1)
    w = np.ones(len(a)) if reliability is None else np.asarray(reliability, float)
    if w.shape != (len(a),) or not np.isfinite(w).all() or np.min(w) < 0 or w.sum() <= 0:
        raise ValueError("Reliability must be a nonnegative vector with positive total weight")
    design = a * np.sqrt(w[:, None])
    control, _, rank, _ = np.linalg.lstsq(design, points * np.sqrt(w[:, None]), rcond=None)
    if rank != np.prod(count):
        raise ValueError("UV samples do not constrain all surface control points")
    surface.control[:] = control.reshape(*count, 3)
    residual = np.linalg.norm(surface.evaluate(uv) - points, axis=1)
    return surface, float(np.sqrt(np.average(residual**2, weights=w)))


def _forms(derivatives):
    _, u, v, uu, uv, vv = derivatives
    n = np.cross(u, v)
    size = np.linalg.norm(n, axis=1)
    if np.any(size < 1e-14):
        raise ValueError("Curvature is undefined on a degenerate surface sample")
    n /= size[:, None]
    e1 = v / np.linalg.norm(v, axis=1, keepdims=True)
    e2 = np.cross(n, e1)
    jacobian = np.stack((u, v), axis=2)
    transform = np.linalg.inv(np.stack((e1, e2), axis=1) @ jacobian)
    a, b, c = [(term * n).sum(axis=1) for term in (uu, uv, vv)]
    second = np.stack((np.column_stack((a, b)), np.column_stack((b, c))), axis=1)
    return n, np.swapaxes(transform, 1, 2) @ second @ transform


def curvature(surface, uv):
    _, operator = _forms(surface.evaluate(uv, derivatives=True))
    return np.linalg.eigvalsh(operator)


def _edge_parameter(surface, fraction, side):
    u = surface.parameter_domain(0)[side]
    low, high = surface.parameter_domain(1)
    return np.column_stack((np.full(len(fraction), u), low + (high - low) * fraction))


def continuity(left, right, samples=40):
    """Measure gap, normal angle and second fundamental form mismatch along an aligned seam."""
    t = np.linspace(0, 1, samples)
    a = left.evaluate(_edge_parameter(left, t, 1), derivatives=True)
    b = right.evaluate(_edge_parameter(right, t, 0), derivatives=True)
    an, ac = _forms(a)
    bn, bc = _forms(b)
    angle = np.degrees(np.arccos(np.clip((an * bn).sum(axis=1), -1, 1)))
    return {"g0_max_gap": float(np.linalg.norm(a[0] - b[0], axis=1).max()),
            "g1_max_normal_deg": float(angle.max()),
            "g2_max_curvature_difference": float(np.linalg.norm(ac - bc, axis=(1, 2)).max())}


def join_surfaces(left, right, order=2):
    """Enforce C0, C1 or C2, sufficient for G0/G1/G2 on regular aligned unit-weight patches."""
    if order not in (0, 1, 2) or order > min(left.degree[0], right.degree[0]):
        raise ValueError("Requested continuity needs a sufficient spline degree")
    if (left.degree[1] != right.degree[1] or left.knots[1].shape != right.knots[1].shape
            or not np.allclose(left.knots[1], right.knots[1])
            or not np.allclose(left.weights, 1) or not np.allclose(right.weights, 1)):
        raise ValueError("Joining requires unit weights and matching cross-seam knot bases")
    p, q = left.parameter_domain(0)[1], right.parameter_domain(0)[0]
    a = np.vstack([left._basis(0, [p], d) for d in range(order + 1)])
    b = np.vstack([right._basis(0, [q], d) for d in range(order + 1)])
    target = np.einsum("ij,jvk->ivk", a, left.control)
    fixed = np.einsum("ij,jvk->ivk", b[:, order + 1:], right.control[order + 1:])
    updated = right.control.copy()
    updated[:order + 1] = np.linalg.solve(b[:, :order + 1], (target - fixed).reshape(order + 1, -1)).reshape(
        order + 1, *updated.shape[1:])
    return NurbsSurface(updated, right.degree, right.weights, right.knots)
