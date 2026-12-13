"""Image features in pixel-corner coordinates (pixel centres at +0.5)."""

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from . import util


def edges(image, sigma=1.3, low=None, high=None):
    """Canny-style edges using Gaussian, Sobel, nonmaximum suppression and hysteresis."""
    smooth = ndi.gaussian_filter(util.grayscale(image), sigma)
    dx, dy = ndi.sobel(smooth, axis=1) / 8, ndi.sobel(smooth, axis=0) / 8
    mag = np.hypot(dx, dy)
    sector = (np.rint(np.arctan2(dy, dx) * 4 / np.pi).astype(int)) % 4
    maxima = np.zeros(mag.shape, bool)
    for k, (y, x) in enumerate(((0, 1), (1, 1), (1, 0), (1, -1))):
        maxima |= ((sector == k) & (mag >= np.roll(mag, (y, x), axis=(0, 1)))
                   & (mag >= np.roll(mag, (-y, -x), axis=(0, 1))))
    maxima[[0, -1], :] = False
    maxima[:, [0, -1]] = False
    positive = mag[maxima & (mag > 1e-10)]
    if not len(positive):
        return np.zeros(mag.shape, bool)
    high = np.percentile(positive, 70) if high is None else float(high)
    low = .4 * high if low is None else float(low)
    if not 0 <= low <= high:
        raise ValueError("Expected 0 <= low <= high")
    eligible = maxima & (mag > 0) & (mag >= low)
    return ndi.binary_propagation(eligible & (mag >= high), mask=eligible,
                                  structure=np.ones((3, 3), bool))


def contours(mask):
    """Return ordered boundary rings on the pixel grid, including inner holes."""
    mask = np.asarray(mask, bool)
    height, width = mask.shape
    padded = np.pad(mask, 1)
    sides = ((padded[:height, 1:-1], (0, 0), (1, 0)),
             (padded[1:-1, 2:], (1, 0), (1, 1)),
             (padded[2:, 1:-1], (1, 1), (0, 1)),
             (padded[1:-1, :width], (0, 1), (0, 0)))
    links = {}
    for neighbor, a, b in sides:
        for y, x in np.argwhere(mask & ~neighbor):
            start = (int(x) + a[0], int(y) + a[1])
            end = (int(x) + b[0], int(y) + b[1])
            links.setdefault(start, []).append(end)
    rings = []
    while links:
        start = next(iter(links))
        path = [start]
        node = start
        while node in links:
            ends = links[node]
            if len(ends) > 1 and len(path) > 1:
                dx, dy = np.subtract(node, path[-2])
                right = (node[0] - dy, node[1] + dx)
                end = right if right in ends else ends[-1]
                ends.remove(end)
            else:
                end = ends.pop()
            if not ends:
                del links[node]
            path.append(end)
            node = end
            if node == start:
                break
        rings.append(np.asarray(path, dtype=float))
    return sorted(rings, key=len, reverse=True)


def douglas_peucker(poly, eps):
    points = np.asarray(poly, float)
    if len(points) < 3 or eps <= 0:
        return points
    keep = np.zeros(len(points), bool)
    keep[[0, -1]] = True
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        vector = points[b] - points[a]
        segment = points[a + 1:b] - points[a]
        extent = vector @ vector
        if extent > 0:
            segment -= np.clip(segment @ vector / extent, 0, 1)[:, None] * vector
        distances = np.linalg.norm(segment, axis=1)
        offset = np.argmax(distances)
        if distances[offset] > eps:
            mid = a + 1 + offset
            keep[mid] = True
            stack.extend(((a, mid), (mid, b)))
    return points[keep]


def keypoints(image, mask=None, limit=900):
    """Harris features and normalized patches for modest viewpoint changes."""
    g = ndi.gaussian_filter(util.grayscale(image), .85)
    dy, dx = ndi.sobel(g, axis=0), ndi.sobel(g, axis=1)
    xx, xy, yy = [ndi.gaussian_filter(m, 1.4) for m in (dx**2, dx * dy, dy**2)]
    response = xx * yy - xy**2 - .05 * (xx + yy)**2
    margin = 5
    permitted = np.zeros(response.shape, bool)
    permitted[margin:-margin, margin:-margin] = True
    if mask is not None:
        permitted &= mask
    is_corner = (response >= ndi.maximum_filter(response, 7)) & permitted
    ys, xs = np.nonzero(is_corner & (response > max(0, response.max() * .0003)))
    rank = np.argsort(response[ys, xs], kind="stable")[-limit:][::-1]
    ys, xs = ys[rank], xs[rank]
    dy, dx = np.mgrid[-4:5, -4:5].reshape(2, -1)
    patches = g[ys[:, None] + dy, xs[:, None] + dx]
    patches -= patches.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(patches, axis=1)
    use = norm > 1e-9
    return np.column_stack((xs[use], ys[use])) + .5, patches[use] / norm[use, None]


def match_features(image_a, image_b, mask_a=None, mask_b=None, ratio=.8):
    """Match mutually nearest descriptors, rejecting ambiguous candidates."""
    cv = util.cv2()
    if cv is not None and hasattr(cv, "SIFT_create"):
        sift = cv.SIFT_create(nfeatures=1200)
        def detect(image, mask):
            gray = util.grayscale(image)
            if gray.max() <= 1:
                gray *= 255
            allowed = None if mask is None else np.asarray(mask, np.uint8) * 255
            points, descriptors = sift.detectAndCompute(np.clip(gray, 0, 255).astype(np.uint8),
                                                        allowed)
            coordinates = np.asarray([p.pt for p in points], float).reshape(-1, 2) + .5
            return coordinates, descriptors
        pa, a = detect(image_a, mask_a)
        pb, b = detect(image_b, mask_b)
    else:
        pa, a = keypoints(image_a, mask_a)
        pb, b = keypoints(image_b, mask_b)
    if len(pa) < 2 or len(pb) < 2:
        return pa[:0], pb[:0]
    distance, index = cKDTree(b).query(a, k=2)
    reverse = cKDTree(a).query(b)[1]
    accepted = ((distance[:, 0] < ratio * distance[:, 1])
                & (reverse[index[:, 0]] == np.arange(len(a))))
    return pa[accepted], pb[index[accepted, 0]]
