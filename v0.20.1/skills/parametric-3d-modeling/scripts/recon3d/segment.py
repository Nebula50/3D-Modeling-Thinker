"""Foreground, numbered image regions, and confidence cues."""

import numpy as np
from scipy import ndimage as ndi

from . import util


def rgb8(image):
    image = np.asarray(image)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=2)
    if image.ndim != 3 or image.shape[-1] < 3 or not image.size or not np.isfinite(image).all():
        raise ValueError("Expected a finite nonempty grayscale or RGB image")
    rgb = image[..., :3].astype(float)
    if image.dtype.kind == "f" and rgb.max() <= 1:
        rgb *= 255
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _otsu(values):
    hist, edges = np.histogram(values, bins=128)
    p = hist / hist.sum()
    weight = np.cumsum(p)
    mean = np.cumsum(p * (edges[:-1] + edges[1:]) / 2)
    denom = weight * (1 - weight)
    variance = np.divide((mean[-1] * weight - mean)**2, denom,
                         out=np.zeros_like(denom), where=denom > 1e-15)
    best = np.argmax(variance)
    return float((edges[best] + edges[best + 1]) / 2)


def _clean(mask, keep_all=False):
    labels, count = ndi.label(ndi.binary_opening(mask, np.ones((3, 3), bool)))
    if count == 0:
        return np.zeros(mask.shape, bool)
    sizes = np.bincount(labels.ravel())[1:]
    components = sizes >= max(12, mask.size * .001) if keep_all else sizes == sizes.max()
    return np.r_[False, components][labels]


def foreground_mask(image, method="auto", keep_all=False):
    """Segment foreground against a mostly uniform border, or use explicit masks."""
    rgb = rgb8(image)
    height, width = rgb.shape[:2]
    band = max(1, round(.03 * min(height, width)))
    ring = np.ones((height, width), bool)
    ring[band:-band, band:-band] = False
    border = rgb[ring].astype(float)
    center = np.median(border, axis=0)
    distance = np.linalg.norm(rgb - center, axis=2)
    spread = np.percentile(distance[ring], 90)
    smooth = ndi.gaussian_filter(distance, 1)
    threshold = max(spread + 6, .75 * _otsu(smooth))
    mask = _clean(smooth > threshold, keep_all)
    if method == "grabcut" or (method == "auto" and util.cv2() is not None and mask.any()
                               and np.mean(mask) < .85):
        cv = util.cv2()
        if cv is None:
            raise ValueError("GrabCut requires OpenCV")
        if not mask.any() or mask.all():
            raise ValueError("GrabCut needs a foreground seed or an explicit mask")
        seed = np.full(mask.shape, cv.GC_PR_BGD, np.uint8)
        seed[mask] = cv.GC_PR_FGD
        seed[ring & (distance < threshold)] = cv.GC_BGD
        seed[ndi.binary_erosion(mask, iterations=4)] = cv.GC_FGD
        try:
            cv.grabCut(rgb[..., ::-1].copy(), seed, None, np.zeros((1, 65)), np.zeros((1, 65)),
                       3, cv.GC_INIT_WITH_MASK)
        except cv.error as exc:
            if method == "grabcut":
                raise ValueError("GrabCut could not refine the foreground") from exc
        else:
            refined = _clean(np.isin(seed, [cv.GC_FGD, cv.GC_PR_FGD]), keep_all)
            if refined.any():
                mask = refined
    elif method not in ("auto", "border"):
        raise ValueError("Foreground method must be auto, border or grabcut")
    if not mask.any() or np.mean(mask) > .95:
        raise ValueError("Automatic foreground segmentation is ambiguous. Supply an explicit mask")
    return mask


def _cluster(data, count):
    from scipy.spatial.distance import cdist

    rng = np.random.default_rng(42)
    if count < 1:
        raise ValueError("At least one color or part is required")
    train = data[rng.choice(len(data), min(len(data), 20_000), replace=False)]
    centers = [train[rng.integers(len(train))]]
    closest = np.full(len(train), np.inf)
    for _ in range(1, min(count, len(train))):
        closest = np.minimum(closest, ((train - centers[-1])**2).sum(axis=1))
        if closest.sum() <= 1e-12:
            break
        centers.append(train[rng.choice(len(train), p=closest / closest.sum())])
    centers = np.asarray(centers, float)
    for _ in range(20):
        label = cdist(train, centers, metric="sqeuclidean").argmin(axis=1)
        new = np.array([train[label == i].mean(axis=0) if np.any(label == i) else center
                        for i, center in enumerate(centers)])
        if np.allclose(new, centers, atol=.1):
            break
        centers = new
    return centers


def part_regions(image, mask, count=6):
    """Unsupervised color/location regions. IDs are local to the image."""
    rgba = rgb8(image)
    y, x = np.nonzero(mask)
    if not len(x):
        raise ValueError("Part segmentation needs a nonempty foreground mask")
    spatial = np.column_stack((x, y)) * [85 / rgba.shape[1], 85 / rgba.shape[0]]
    samples = np.column_stack((rgba[mask], spatial))
    centers = _cluster(samples, count)
    from scipy.spatial import cKDTree
    labels = np.zeros(mask.shape, np.int32)
    labels[mask] = 1 + cKDTree(centers).query(samples)[1]
    return labels


def reflection_confidence(image, mask):
    """Downweight bright nearly neutral highlights close to more saturated colors."""
    rgb = rgb8(image).astype(float) / 255
    light = rgb.mean(axis=2)
    saturation = rgb.max(axis=2) - rgb.min(axis=2)
    local_color = ndi.maximum_filter(saturation * mask, size=9)
    local_light = ndi.gaussian_filter(light, 4)
    highlights = np.clip((light - .70) / .22, 0, 1) * np.clip((.21 - saturation) / .18, 0, 1)
    highlights *= np.clip((local_color - saturation + light - local_light) * 3, 0, 1)
    return np.where(mask, 1 - .8 * highlights, 0)


def symmetry_axis(mask, max_shift_fraction=.20):
    """Estimate a vertical image axis by maximizing the mirror-mask IoU."""
    mask = np.asarray(mask, bool)
    _, cols = np.nonzero(mask)
    if not len(cols):
        raise ValueError("Symmetry estimation requires a foreground mask")
    center = (int(cols.min()) + int(cols.max()) + 1) / 2
    width = mask.shape[1]
    radius = min(width * max_shift_fraction, (cols.max() - cols.min() + 1) / 3)
    x = np.arange(width)
    total = int(mask.sum())
    candidates = range(int(2 * (center - radius)), int(np.ceil(2 * (center + radius))) + 1)
    def score(position):
        mirrored = position - 1 - x
        valid = (mirrored >= 0) & (mirrored < width)
        overlap = np.count_nonzero(mask[:, valid] & mask[:, mirrored[valid]])
        return overlap / (2 * total - overlap)
    best = max(candidates, key=lambda position: (score(position), -abs(position - 2*center)))
    return best / 2, score(best)
