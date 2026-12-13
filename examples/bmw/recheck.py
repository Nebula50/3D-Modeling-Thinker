"""Reproduce the BMW contour metrics with the saved projection or a local GLB."""
from pathlib import Path
import argparse
import json
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent


def read_mask(name):
    with Image.open(ROOT / name) as im:
        return np.asarray(im.convert('L')) > 0


def measure(ref, model):
    if ref.shape != model.shape or not ref.any() or not model.any():
        raise ValueError('Expected two nonempty masks of identical size')
    a, b = [m & ~ndi.binary_erosion(m) for m in (ref, model)]
    distances = np.r_[ndi.distance_transform_edt(~a)[b], ndi.distance_transform_edt(~b)[a]]
    return dict(iou=float((ref & model).sum() / (ref | model).sum()),
                mean_px=float(distances.mean()), p95_px=float(np.percentile(distances, 95)))


def project(path, report):
    from recon3d.mesh import load_mesh
    from recon3d.camera import Camera
    from recon3d.render import rasterize
    camera = Camera(**report['camera'])
    camera.t *= 1000  # Blender metres to RECON3D millimetres
    return rasterize(load_mesh(path), camera).mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--glb', type=Path, help='Reproject the original revision 6 GLB')
    args = parser.parse_args()
    report = json.loads((ROOT / 'BMW-overenie.json').read_text(encoding='utf-8'))
    ref = read_mask('reference-mask.png')
    model = project(args.glb, report) if args.glb else read_mask('model-mask.png')
    result = measure(ref, model)
    print(json.dumps(result, indent=2))
    for key, value in result.items():
        tolerance = 0.0001 if key == 'iou' else 0.01
        if abs(report['after'][key] - value) > tolerance:
            raise SystemExit(f'Unexpected difference for {key}')


if __name__ == '__main__':
    main()
