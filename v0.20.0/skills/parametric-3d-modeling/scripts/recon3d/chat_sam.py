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


RUNTIME_DIR = Path(__file__).resolve().parents[2] / 'assets' / 'runtime'


def compatible_wheel():
    """Recognize only the standard CPython ABI and manylinux x86-64 wheels."""
    import sysconfig
    version = '%d%d' % sys.version_info[:2]
    if (sys.platform != 'linux' or platform.machine() != 'x86_64'
            or sys.implementation.name != 'cpython' or version not in WHEELS
            or sysconfig.get_config_var('Py_GIL_DISABLED')
            or sys.maxsize <= 2**32):
        return None
    try:
        libc = os.confstr('CS_GNU_LIBC_VERSION').split()
        if libc[0] != 'glibc' or tuple(map(int, libc[1].split('.')[:2])) < (2, 27):
            return None
    except (ValueError, AttributeError, IndexError, OSError):
        return None
    name = f'onnxruntime-1.23.2-cp{version}-cp{version}-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl'
    return name, WHEELS[version]


def bundled_status():
    choice = compatible_wheel()
    path = RUNTIME_DIR / choice[0] if choice else None
    info = dict(platform=sys.platform, machine=platform.machine(),
                python=platform.python_version(), compatible=bool(choice),
                included=bool(path and path.is_file()), checksum_ok=False)
    if info['included']:
        try:
            _verify(path, choice[1])
            info['checksum_ok'] = True
        except (ValueError, OSError) as exc:
            info['error'] = str(exc)
    return info


def _activate(wheel, digest, cache):
    """Expand only the runtime package from a pinned, self-contained wheel.

    Verify the cache against the authenticated wheel's RECORD, never against a
    digest stored in the writable cache. Only the SAM subprocess changes sys.path.
    """
    import base64
    import csv
    import io
    import shutil
    _verify(wheel, digest)
    target = cache / ('ort-1.23.2-' + sys.implementation.cache_tag + '-' + digest[:16])
    with zipfile.ZipFile(wheel) as z:
        records = z.read('onnxruntime-1.23.2.dist-info/RECORD').decode('utf-8')
        entries = {}
        for name, checksum, _ in csv.reader(io.StringIO(records)):
            if name.startswith('onnxruntime/'):
                if '..' in Path(name).parts or not checksum.startswith('sha256='):
                    raise ValueError('Unexpected wheel entry')
                entries[name] = base64.urlsafe_b64decode(checksum[7:] + '==').hex()
        if 'onnxruntime/__init__.py' not in entries:
            raise ValueError('Missing runtime package')

        def validate(folder):
            if folder.is_symlink() or not folder.is_dir():
                raise ValueError('Invalid runtime cache directory')
            for item in folder.rglob('*'):
                if item.is_symlink() or (not item.is_dir() and item.relative_to(folder).as_posix() not in entries):
                    raise ValueError('Unexpected file in runtime cache')
            for name, expected in entries.items():
                _verify(folder / name, expected)

        reused = target.exists()
        if not reused:
            cache.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=cache, prefix='.ort-') as tmp:
                draft = Path(tmp)/'lib'
                for name in entries:
                    path = draft/name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(name) as src, path.open('xb') as sink:
                        shutil.copyfileobj(src, sink, 1024**2)
                validate(draft)
                try:
                    draft.rename(target)
                except OSError:
                    if not target.is_dir():
                        raise
                    reused = True
        if reused:
            validate(target)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(target))
    return reused


def runtime(cache, kit, offline, prefer_system=True):
    if prefer_system and importlib.util.find_spec('onnxruntime') is not None:
        return {'runtime_source': 'system', 'runtime_cache_hit': False}
    choice = compatible_wheel()
    if choice:
        filename, checksum = choice
        wheel = RUNTIME_DIR / filename
        if wheel.is_file():
            hit = _activate(wheel, checksum, cache)
            return {'runtime_source': 'bundled', 'runtime_cache_hit': hit}
        if kit:
            wheel = cache/'wheels'/filename
            if not wheel.exists():
                _unpack(kit, filename, checksum, wheel)
            hit = _activate(wheel, checksum, cache)
            return {'runtime_source': 'kit', 'runtime_cache_hit': hit}

    # Keep the optional pip path for platforms without a bundled build.
    target = cache/('ort-1.23.2-' + sys.implementation.cache_tag + '-' + platform.machine())
    hit = (target/'onnxruntime/__init__.py').is_file()
    if not hit:
        if offline:
            raise RuntimeError('No matching offline runtime for this Python and platform')
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            draft = Path(tmp)/'lib'
            cmd = [sys.executable, '-I', '-m', 'pip', '--isolated', '--disable-pip-version-check',
                   'install', '--no-input', '--no-compile', '--no-deps', '--only-binary=:all:',
                   '--retries', '0', '--timeout', '10', '--target', str(draft),
                   '--index-url', 'https://pypi.org/simple', 'onnxruntime==1.23.2']
            result = subprocess.run(cmd, capture_output=True, timeout=38)
            if result.returncode:
                raise RuntimeError('Cannot prepare isolated ONNX Runtime')
            draft.rename(target)
    sys.path.insert(0, str(target))
    return {'runtime_source': 'pip', 'runtime_cache_hit': hit}


def predict(image, hints, models, cache, kit, offline, prefer_system=True):
    folder = weights(models, cache, kit, offline)
    provenance = runtime(cache, kit, offline, prefer_system)
    labels, masks, parts = pm.segment_parts(image, hints, folder/pm.SAM, 'cpu')
    import numpy as np
    if any(not m.any() or m.all() for m in masks.values()) or not np.isfinite(
            [x['object_presence_logit'] for x in parts]).all():
        raise ValueError('Unusable SAM mask or score')
    import onnxruntime as ort
    return labels, masks, {**provenance, 'backend':'sam2.1_tiny_onnx', 'sam2_used':True,
                           'onnxruntime':ort.__version__, 'parts':parts}
