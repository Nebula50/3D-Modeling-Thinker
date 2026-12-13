"""One isolated CPU SAM attempt. Only pinned assets enter the model cache."""
import hashlib
import importlib.util
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import zipfile

from . import photo_models as pm

KIT = "Thinker-SAM-CPU.zip"
WHEELS = {
    "311": "da44b99206e77734c5819aa2142c69e64f3b46edc3bd314f6a45a932defc0b3e",
    "312": "0f9b4ae77f8e3c9bee50c27bc1beede83f786fe1d52e99ac85aa8d65a01e9b77",
    "313": "8bace4e0d46480fbeeb7bbe1ffe1f080e6663a42d1086ff95c1551f2d39e7872",
}


def _verify(path, expected):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f'Checksum failed for {path.name}')


def _unpack(kit, name, expected, target):
    """Read only allowlisted members, never use archive paths for extraction."""
    with zipfile.ZipFile(kit) as z:
        if z.getinfo(name).file_size > 64*1024**2:
            raise ValueError('Oversized kit member')
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            draft = Path(tmp)/target.name
            with z.open(name) as source, draft.open('wb') as sink:
                for chunk in iter(lambda: source.read(1024**2), b''):
                    sink.write(chunk)
            _verify(draft, expected)
            draft.replace(target)


def weights(directory, cache, kit, offline):
    entries = pm.ASSETS[1:]
    if directory:
        candidates = [Path(directory)]
    else:
        candidates = [Path(os.environ['RECON3D_ONNX_MODELS'])] if os.getenv('RECON3D_ONNX_MODELS') else []
        candidates += [Path(__file__).resolve().parents[2]/'assets/models', cache/'models',
                       Path.cwd()/'models', Path('/mnt/data/models')]
    for folder in candidates:
        if all((folder/name).is_file() for name, *_ in entries):
            for name, _, _, digest in entries:
                _verify(folder/name, digest)
            return folder
    if directory:
        raise FileNotFoundError('Incomplete SAM model directory')
    folder = cache/'models'
    if kit:
        for name, _, _, digest in entries:
            _unpack(kit, name, digest, folder/name)
    elif not offline:
        pm.fetch_models(folder, sam_only=True)
    else:
        raise FileNotFoundError('No verified local SAM weights')
    return folder


def runtime(cache, kit, offline):
    if importlib.util.find_spec('onnxruntime') is not None:
        return
    version = '%d%d' % sys.version_info[:2]
    target = cache/('ort-1.23.2-' + sys.implementation.cache_tag + '-' + platform.machine())
    if not (target/'onnxruntime/__init__.py').is_file():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            draft = Path(tmp)/'lib'
            cmd = [sys.executable, '-I', '-m', 'pip', '--isolated', '--disable-pip-version-check',
                   'install', '--no-input', '--no-compile', '--no-deps', '--only-binary=:all:',
                   '--retries', '0', '--timeout', '10', '--target', str(draft)]
            if kit and sys.platform == 'linux' and platform.machine() == 'x86_64' and version in WHEELS:
                filename = f'onnxruntime-1.23.2-cp{version}-cp{version}-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl'
                wheel = Path(tmp)/filename
                _unpack(kit, filename, WHEELS[version], wheel)
                cmd += ['--no-index', str(wheel)]
            elif not offline:
                cmd += ['--index-url', 'https://pypi.org/simple', 'onnxruntime==1.23.2']
            else:
                raise RuntimeError('No compatible local ONNX Runtime')
            result = subprocess.run(cmd, capture_output=True, timeout=38)
            if result.returncode:
                raise RuntimeError('Cannot prepare isolated ONNX Runtime')
            draft.rename(target)
    sys.path.insert(0, str(target))


def predict(image, hints, models, cache, kit, offline):
    folder = weights(models, cache, kit, offline)
    runtime(cache, kit, offline)
    labels, masks, parts = pm.segment_parts(image, hints, folder/pm.SAM, 'cpu')
    import numpy as np
    if any(not m.any() or m.all() for m in masks.values()) or not np.isfinite(
            [x['object_presence_logit'] for x in parts]).all():
        raise ValueError('Unusable SAM mask or score')
    import onnxruntime as ort
    return labels, masks, {'backend':'sam2.1_tiny_onnx', 'sam2_used':True,
                           'onnxruntime':ort.__version__, 'parts':parts}
