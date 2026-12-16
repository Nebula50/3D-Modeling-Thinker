"""Optional ONNX adapters for explicitly supplied RGB models."""

import numpy as np
from scipy import ndimage as ndi

from .segment import rgb8
from .util import optional


def infer_onnx(image, model, input_size=None, mean=(.485, .456, .406),
               std=(.229, .224, .225), output_name=None):
    """Run one user-supplied NCHW RGB model on the CPU."""
    runtime = optional("onnxruntime")
    if runtime is None:
        raise ValueError("ONNX inference requires the optional onnxruntime package")
    session = runtime.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    models_in = session.get_inputs()
    if len(models_in) != 1 or len(models_in[0].shape) != 4:
        raise ValueError("The ONNX adapter needs a single NCHW RGB input")
    original_size = models_in[0].shape
    if original_size[0] not in (1, None) and isinstance(original_size[0], int):
        raise ValueError("The ONNX model must accept a single image")
    if isinstance(original_size[1], int) and original_size[1] != 3:
        raise ValueError("The ONNX model must accept three color channels")
    if input_size is None:
        if not all(isinstance(n, int) for n in original_size[2:]):
            raise ValueError("Provide input_size [width, height] for a dynamic ONNX model")
        input_size = original_size[:1:-1]
    width, height = (int(x) for x in input_size)
    if min(width, height) < 8 or max(width, height) > 2048:
        raise ValueError("ONNX image width/height must be between 8 and 2048")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or min(std) <= 0:
        raise ValueError("Model normalization needs finite RGB means and positive deviations")
    img = rgb8(image).astype(np.float32) / 255
    img = resize(img, (height, width))
    tensor = ((img - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
    return session.run(None if output_name is None else [output_name],
                       {models_in[0].name: tensor})[0]


def resize(data, shape, order=1):
    """Resample pixel centers without changing channel order."""
    source = np.asarray(data)
    if source.ndim not in (2, 3) or min(shape) < 1:
        raise ValueError("Resampling requires a nonempty image and target shape")
    if source.shape[:2] == tuple(shape):
        return source.copy()
    y, x = np.indices(shape, float)
    y = (y + .5) * source.shape[0] / shape[0] - .5
    x = (x + .5) * source.shape[1] / shape[1] - .5
    if source.ndim == 2:
        return ndi.map_coordinates(source, [y, x], order=order, mode="nearest")
    return np.stack([ndi.map_coordinates(channel, [y, x], order=order, mode="nearest")
                     for channel in np.moveaxis(source, -1, 0)], axis=-1)


def model_labels(image, model, **options):
    output = np.asarray(infer_onnx(image, model, **options))
    if output.ndim != 4 or output.shape[0] != 1 or output.shape[1] < 2:
        raise ValueError("Semantic ONNX output must have shape (1, classes, height, width)")
    labels = output[0].argmax(axis=0).astype(np.int32)
    return resize(labels, image.shape[:2], order=0)


def model_depth(image, model, scale, offset=0, inverse=False, **options):
    """Return user-calibrated relative depth estimates, in camera-space Z units."""
    raw = np.squeeze(infer_onnx(image, model, **options))
    if raw.ndim != 2 or not np.isfinite([scale, offset]).all() or scale == 0:
        raise ValueError("Depth model requires a spatial output and explicit nonzero conversion scale")
    values = np.asarray(raw, float) * scale + offset
    valid = np.isfinite(values) & (values > 0)
    if inverse:
        values = np.divide(1, values, out=np.full_like(values, np.nan), where=valid)
    values[~valid] = np.nan
    return resize(values, image.shape[:2], order=0)
