"""Pinned Depth Anything V2 and SAM 2.1 image inference through ONNX Runtime."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np
from scipy import ndimage, optimize

from . import util
from .backends import resize
from .segment import rgb8


DEPTH = "depth-anything-v2-small.onnx"
SAM = "sam2"
ENCODER = "vision_encoder_quantized.onnx"
DECODER = "prompt_encoder_mask_decoder_quantized.onnx"
DEPTH_MODEL = "onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d"
SAM_MODEL = "onnx-community/sam2.1-hiera-tiny-ONNX/resolve/b9034919d2d898944252ac8984061e0efa48ed21"
ASSETS = (
    (DEPTH, DEPTH_MODEL, "model_quantized.onnx",
     "fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d"),
    (f"{SAM}/{ENCODER}", SAM_MODEL, ENCODER,
     "8800fdd04b9045cb6060ba8962b83c78ce9bb0976da8f030afa073467a888524"),
    (f"{SAM}/{ENCODER}_data", SAM_MODEL, f"{ENCODER}_data",
     "ea1f677596dc82cef0dc317d78135d892f4b26e20a4439f899aa58d84965b324"),
    (f"{SAM}/{DECODER}", SAM_MODEL, DECODER,
     "a5f31dba5a7f03203dc3a130fdd7766f0fea952eb4aac1f55458549170eb51ff"),
    (f"{SAM}/{DECODER}_data", SAM_MODEL, f"{DECODER}_data",
     "fdb3179a32388267a944a416c0f992c77a138b69a4bfd94f0bbf7089430d7489"),
)


def fetch_models(directory, sam_only=False):
    """Fetch declared model artifacts to the selected model cache."""
    directory = Path(directory).resolve()

    def install(entry):
        name, repo, filename, expected = entry
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file():
            with path.open("rb") as stream:
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
                if digest.hexdigest() == expected:
                    return path
            raise ValueError(f"{path} exists with different content. Select a fresh model directory")
        with tempfile.TemporaryDirectory(dir=path.parent, prefix=".weights-") as work:
            draft = Path(work) / filename
            digest = hashlib.sha256()
            with urlopen(f"https://huggingface.co/{repo}/onnx/{filename}?download=true", timeout=60) as source:
                with draft.open("wb") as stream:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(block)
                        stream.write(block)
            if digest.hexdigest() != expected:
                raise ValueError(f"Model checksum did not match for {filename}")
            draft.replace(path)
        return path

    with ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(install, ASSETS[1:] if sam_only else ASSETS))


def _session(path, device):
    ort = util.optional("onnxruntime")
    if ort is None:
        raise ValueError("ONNX Runtime is required for photo inference")
    if device not in ("cpu", "cuda", "dml"):
        raise ValueError("Device must be cpu, cuda or dml")
    provider = {"cuda":"CUDAExecutionProvider", "cpu":"CPUExecutionProvider", "dml":"DmlExecutionProvider"}[device]
    if provider not in ort.get_available_providers():
        raise ValueError(f"{provider} is unavailable on the active machine")
    if not Path(path).is_file():
        raise ValueError(f"Missing ONNX model {path}. Run fetch-photo-models first")
    options = ort.SessionOptions()
    if device == "dml":
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    try:
        session = ort.InferenceSession(str(path), sess_options=options, providers=[provider])
    except Exception as error:
        raise ValueError(f"Could not load {Path(path).name}: {error}") from error
    if session.get_providers()[0] != provider:
        raise ValueError(f"Requested ONNX provider did not start: {provider}")
    session.disable_fallback()
    return session


def _predict(session, names, data):
    try:
        return session.run(names, data)
    except Exception as error:
        raise ValueError(f"ONNX inference failed: {error}") from error


def _tensor(image, height, width, cubic=False):
    image = rgb8(image)
    pillow = util.pil()
    if pillow is not None:
        method = pillow.Resampling.BICUBIC if cubic else pillow.Resampling.BILINEAR
        resized = np.asarray(pillow.fromarray(image).resize((width, height), method))
    else:
        resized = resize(image, (height, width))
    normalized = (resized.astype(np.float32) / 255 - np.float32((.485, .456, .406)))
    normalized /= np.float32((.229, .224, .225))
    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])


def depth_anything(image, model, device="cpu", side=518):
    """Predict relative inverse depth in the original oriented pixel grid."""
    if type(side) is not int or not 224 <= side <= 700:
        raise ValueError("Depth Anything working side must be an integer from 224 to 700")
    height, width = image.shape[:2]
    factor = side / max(height, width)
    size = tuple(max(28, round(n * factor / 14) * 14) for n in (height, width))
    session = _session(model, device)
    raw = _predict(session, ["predicted_depth"], {"pixel_values": _tensor(image, *size, cubic=True)})[0]
    if raw.shape != (1, *size) or not np.isfinite(raw).all() or np.ptp(raw) <= 1e-8:
        raise ValueError("Depth Anything returned an invalid or constant map")
    return resize(raw[0], (height, width)).astype(np.float32)


def align_depth(raw, samples):
    """Fit the affine inverse-depth gauge to known camera-Z samples."""
    points = np.asarray(samples, float)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 3 or not np.isfinite(points).all()
            or np.any(points[:, 2] <= 0)):
        raise ValueError("Depth alignment needs at least three [x,y,camera_z] samples")
    uv, depth = points[:, :2], points[:, 2]
    if np.any(uv < .5) or np.any(uv > np.asarray(raw.shape[::-1]) - .5):
        raise ValueError("Depth alignment samples must lie on the source image")
    values = ndimage.map_coordinates(raw, (uv - .5)[:, ::-1].T, order=1, mode="nearest")
    if np.ptp(values) < 1e-7:
        raise ValueError("Reference samples do not span enough predicted depth")
    measured = 1 / depth
    design = np.column_stack((values, np.ones(len(values))))
    initial = np.linalg.lstsq(design, measured, rcond=None)[0]
    if initial[0] <= 0:
        raise ValueError("Depth anchors disagree with the predicted front-to-back ordering")
    fit = optimize.least_squares(lambda x: design @ x - measured, initial,
                                 bounds=([0, -np.inf], [np.inf, np.inf]), loss="soft_l1",
                                 f_scale=.01 * np.median(measured))
    inverse = raw * fit.x[0] + fit.x[1]
    result = np.divide(1, inverse, out=np.full(raw.shape, np.nan, np.float32), where=inverse > 0)
    estimated = design @ fit.x
    if np.any(estimated <= 0):
        raise ValueError("Depth alignment has nonpositive depth on the reference samples")
    return result, {"sample_count": len(points), "sample_fit_rmse_scene_units":
                    float(np.sqrt(np.mean((1 / estimated - depth) ** 2))),
                    "inverse_depth_scale": float(fit.x[0]), "inverse_depth_offset": float(fit.x[1])}


class SamPhoto:
    """Reuse the SAM 2.1 image encoding across named part prompts."""

    def __init__(self, image, model_directory, device="cpu"):
        self.height, self.width = image.shape[:2]
        model_directory = Path(model_directory)
        encoder = _session(model_directory / ENCODER, device)
        self.decoder = _session(model_directory / DECODER, device)
        self.embeddings = dict(zip((o.name for o in encoder.get_outputs()),
                                   _predict(encoder, None, {"pixel_values": _tensor(image, 1024, 1024)})))

    def segment(self, hint):
        scale = np.float32((1024 / self.width, 1024 / self.height))
        points = np.asarray(hint.get("points", []), np.float32).reshape(-1, 3)
        coords, labels = points[:, :2], points[:, 2]
        if (not np.isfinite(points).all() or np.any(coords < 0)
                or np.any(coords >= [self.width, self.height])
                or not np.all(np.isin(labels, [0, 1]))):
            raise ValueError("SAM points need [x,y,1] foreground or [x,y,0] background inside the photo")
        box = hint.get("box")
        if box is None:
            boxes = np.empty((1, 0, 4), np.float32)
            if not np.any(labels == 1):
                raise ValueError("Each SAM region needs a box or a positive point")
        else:
            box = np.asarray(box, np.float32)
            if (box.shape != (4,) or not np.isfinite(box).all() or np.any(box[:2] < 0)
                    or np.any(box[2:] > [self.width, self.height]) or np.any(box[2:] <= box[:2])):
                raise ValueError("A SAM box must be [xmin,ymin,xmax,ymax] inside the oriented photo")
            boxes = (box * np.tile(scale, 2))[None, None]
        if box is None:
            # SAM applies the extra not-a-point token for point-only prompts.
            coords = np.vstack((coords, [[0, 0]])).astype(np.float32)
            labels = np.r_[labels, -1]
        scores, masks, object_logits = _predict(
            self.decoder, ["iou_scores", "pred_masks", "object_score_logits"],
            {**self.embeddings, "input_points": (coords * scale)[None, None],
             "input_labels": labels[None, None].astype(np.int64), "input_boxes": boxes})
        best = int(np.argmax(scores[0, 0]))
        logits = resize(masks[0, 0, best], (self.height, self.width))
        quality = float(scores[0, 0, best])
        if not np.isfinite(logits).all() or not np.isfinite(quality):
            raise ValueError("SAM returned nonfinite masks or scores")
        return logits, quality, float(object_logits[0, 0, 0])


def segment_parts(image, hints, model_directory, device="cpu"):
    regions = hints["regions"]
    if not isinstance(regions, list) or not 1 <= len(regions) <= 32:
        raise ValueError("A parts project needs one to 32 named regions")
    ids = set()
    for part in regions:
        label = part.get("id")
        if type(label) is not int or not 1 <= label <= 65535 or label in ids or not str(part.get("name", "")).strip():
            raise ValueError("Give each named part a unique integer id from 1 to 65535")
        ids.add(label)
    sam = SamPhoto(image, model_directory, device)
    results, masks = [], {}
    labels = np.zeros(image.shape[:2], np.uint16)
    winner = np.full(image.shape[:2], -np.inf, np.float32)
    for part in regions:
        logits, score, presence = sam.segment(part)
        mask = logits > 0
        label = part["id"]
        masks[label] = mask
        take = mask & (logits > winner)
        winner[take] = logits[take]
        labels[take] = label
        results.append({"id": label, "name": part["name"], "mask_pixels": int(mask.sum()),
                        "predicted_mask_iou": score, "object_presence_logit": presence})
    for result in results:
        result["label_pixels_after_overlap_resolution"] = int(np.count_nonzero(labels == result["id"]))
    return labels, masks, results
