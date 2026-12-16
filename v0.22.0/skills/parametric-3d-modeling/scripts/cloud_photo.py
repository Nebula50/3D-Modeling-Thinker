"""Photo segmentation for chat. Only auto can prepare missing SAM assets unless --offline."""
import argparse
import importlib
import importlib.util
import json
from pathlib import Path


def doctor():
    modules = {}
    for name in ('numpy', 'scipy', 'cv2', 'PIL', 'trimesh', 'cadquery', 'skimage', 'onnxruntime', 'torch', 'sam2', 'transformers'):
        try:
            mod = importlib.import_module(name)
            modules[name] = {'available': True, 'version': getattr(mod, '__version__', None)}
        except Exception as exc:
            modules[name] = {'available': False, 'error': type(exc).__name__ + ': ' + str(exc)}
    core = all(modules[n]['available'] for n in ('numpy', 'scipy', 'PIL'))
    bundled = None
    if core:
        from recon3d.chat_sam import bundled_status
        bundled = bundled_status()
    return {'bundled_onnxruntime': bundled, 'cpu_core_ready': core, 'seeded_grabcut_ready': core and modules['cv2']['available'],
            'modules': modules, 'sam2_inference_verified': False, 'depth_anything_inference_verified': False,
            'note': 'Host imports and bundled runtime checksum only. Run auto to verify inference.'}


def segment(rgb, box, foreground=None, background=None, iterations=5):
    import cv2
    import numpy as np
    rgb = np.asarray(rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Expected RGB image')
    h,w = rgb.shape[:2]
    x0,y0,x1,y1 = map(int,box)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h and (x1-x0)*(y1-y0)<w*h):
        raise ValueError('Bounding box must be inside image and leave background pixels')
    mask=np.full((h,w),cv2.GC_BGD,np.uint8)
    mask[y0:y1,x0:x1]=cv2.GC_PR_FGD
    for points,label in ((foreground or [],cv2.GC_FGD),(background or [],cv2.GC_BGD)):
        for point in points:
            x,y,r=map(int,point)
            if not (0<=x<w and 0<=y<h and 1<=r<=max(h,w)):
                raise ValueError('Invalid seed x,y,radius')
            cv2.circle(mask,(x,y),r,int(label),-1)
    cv2.setRNGSeed(42)
    cv2.grabCut(rgb[:,:,::-1].copy(),mask,None,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),iterations,cv2.GC_INIT_WITH_MASK)
    out=np.isin(mask,[cv2.GC_FGD,cv2.GC_PR_FGD])
    if not out.any() or out.all():
        raise ValueError('Ambiguous segmentation; revise seeds or supply a reviewed explicit mask')
    return out



def validate_hints(hints, w, h):
    import numpy as np
    regions = hints.get('regions')
    if not isinstance(regions, list) or not 1 <= len(regions) <= 32:
        raise ValueError('Expected 1 to 32 regions')
    seen = set()
    for part in regions:
        key = part.get('id')
        if type(key) is not int or not 1 <= key <= 65535 or key in seen or not str(part.get('name','')).strip():
            raise ValueError('Each region needs a name and a unique positive uint16 id')
        seen.add(key)
        points = np.asarray(part.get('points', []), float)
        if points.size:
            if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
                    or np.any(points[:,:2] < 0) or np.any(points[:,:2] >= [w,h])
                    or not np.isin(points[:,2], [0,1]).all()):
                raise ValueError('Invalid [x,y,0 or 1] point')
        if 'box' in part:
            box = np.asarray(part['box'], float)
            if (box.shape != (4,) or not np.isfinite(box).all() or np.any(box[:2] < 0)
                    or np.any(box[2:] > [w,h]) or np.any(box[:2] >= box[2:])):
                raise ValueError('Invalid [left,top,right,bottom] box')
        elif not points.size or not np.any(points[:,2] == 1):
            raise ValueError('Use a box or a positive point')


def fallback(rgb, hints):
    import numpy as np
    from recon3d import util
    from recon3d.segment import foreground_mask
    h,w = rgb.shape[:2]
    labels = np.zeros((h,w), np.uint16)
    masks, parts = {}, []
    for part in hints['regions']:
        box = list(map(int, part.get('box', [1,1,w-1,h-1])))
        x0,y0,x1,y1 = box
        seeds = [[[int(x),int(y),1] for x,y,t in part.get('points',[]) if t==label] for label in (1,0)]
        mask = None
        cv = util.cv2()
        if cv is not None:
            try:
                mask = segment(rgb, box, *seeds)
                method = 'opencv_seeded_grabcut'
            except (cv.error, ValueError):
                pass
        if mask is None:
            method = 'scipy_border'
            mask = foreground_mask(rgb, 'border')
            window = np.zeros((h,w), bool)
            window[y0:y1,x0:x1] = True
            mask &= window
            from scipy import ndimage
            components, _ = ndimage.label(mask)
            for i, group in enumerate(seeds):
                indexes = {components[y,x] for x,y,_ in group} - {0}
                if indexes:
                    mask &= np.isin(components, list(indexes)) == (i==0)
        if (not mask.any() or mask.all()
                or any(bool(mask[int(y),int(x)]) != bool(t) for x,y,t in part.get('points',[]))):
            raise ValueError('Mask uncertain. Provide a tighter box or an explicit mask')
        masks[part['id']] = mask
        labels[mask] = part['id']
        parts.append(dict(id=part['id'], name=part['name'], mask_pixels=int(mask.sum()), backend=method))
    for part in parts:
        part['label_pixels_after_overlap_resolution'] = int((labels==part['id']).sum())
    return labels, masks, dict(backend='+'.join(sorted({p['backend'] for p in parts})), parts=parts, sam2_used=False)


def worker(folder):
    import numpy as np
    from recon3d.chat_sam import predict
    config = json.loads((folder/'input.json').read_text())
    config['cache'] = Path(config['cache'])
    image = np.load(folder/'image.npy',allow_pickle=False)
    try:
        labels, masks, report = predict(image, **config)
    except OSError as exc:
        # Some chat hosts allow writes only in the selected output directory.
        import errno
        if exc.errno not in (errno.EROFS, errno.EACCES, errno.ENOTDIR):
            raise
        config['cache'] = folder/'temporary-cache'
        labels, masks, report = predict(image, **config)
        report['temporary_cache'] = True
    np.save(folder/'labels.npy', labels)
    for k,m in masks.items():
        np.save(folder/f'{k}.npy', m)
    (folder/'sam.json').write_text(json.dumps(report, allow_nan=False))


def automatic(a):
    import numpy as np
    from PIL import Image, ImageOps
    from recon3d.chat_sam import KIT, compatible_wheel
    import os, subprocess, sys, tempfile, time
    start = time.monotonic()
    out = a.output.resolve()
    if out.exists():
        raise FileExistsError('Choose a new output directory')
    with Image.open(a.photo) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert('RGB'))
    h,w = rgb.shape[:2]
    if min(h,w)<6 or np.all(rgb == rgb[0,0]):
        raise ValueError('Empty or uniform image')
    margin = max(1, round(.02*min(w,h)))
    hints = json.loads(a.hints.read_text(encoding='utf-8')) if a.hints else {
        'regions':[{'id':1,'name':'object','box':a.box or [margin,margin,w-margin,h-margin]}]}
    validate_hints(hints,w,h)
    kit = a.kit or next((p for p in (a.photo.parent/KIT, Path('/mnt/data')/KIT, Path.cwd()/KIT) if p.is_file()),None)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix='.chat-') as tmp:
        folder = Path(tmp)
        cfg = dict(hints=hints, models=a.models, cache=a.cache, kit=kit, offline=a.offline)
        np.save(folder/'image.npy',rgb)
        failed = None
        # Retry an unusable host runtime in a fresh process. A failing native
        # import can leave modules loaded, so do not import two builds together.
        deadline = time.monotonic() + a.timeout
        system = importlib.util.find_spec('onnxruntime') is not None
        attempts = [True, False] if system and compatible_wheel() else [True]
        failures = []
        completed = False
        for prefer_system in attempts:
            cfg['prefer_system'] = prefer_system
            (folder/'input.json').write_text(json.dumps(cfg,default=str))
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError('SAM time limit reached')
                proc = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '_sam', tmp],
                                      capture_output=True, timeout=remaining, text=True, errors='replace',
                                      env={**os.environ,'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1'})
                if proc.returncode:
                    raise RuntimeError((proc.stderr.strip().splitlines() or [f'worker exit {proc.returncode}'])[-1][:350])
                report = json.loads((folder/'sam.json').read_text())
                labels = np.load(folder/'labels.npy', allow_pickle=False)
                masks = {p['id']:np.load(folder/f"{p['id']}.npy",allow_pickle=False) for p in hints['regions']}
                report['runtime_retry'] = failures or None
                completed = True
                break
            except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                failures.append(str(exc))
                if time.monotonic() >= deadline:
                    break
        if not completed:
            failed = ' | '.join(failures)
            if a.require_sam:
                raise RuntimeError('SAM_REQUIRED: '+failed)
            labels, masks, report = fallback(rgb, hints)
        fg = labels > 0
        if fg.all() or not fg.any():
            raise ValueError('Ambiguous foreground. Use tighter prompts')
        draft = folder/'result'
        draft.mkdir()
        overlay = rgb.copy()
        for k,m in masks.items():
            Image.fromarray(m.astype(np.uint8)*255).save(draft/f'part-{k}.png')
            visible = labels==k
            col = np.random.default_rng(k).integers(50,230,3)
            overlay[visible] = np.rint(.55*rgb[visible]+.45*col).astype(np.uint8)
        Image.fromarray(overlay).save(draft/'overlay.png')
        Image.fromarray(fg.astype(np.uint8)*255).save(draft/'foreground.png')
        np.save(draft/'foreground.npy',fg)
        np.save(draft/'parts.npy',labels)
        report.update(device='cpu', sam_failure=failed, hints=hints, image_shape=[h,w],
                      foreground_pixels=int(fg.sum()), requires_visual_review=True,
                      depth_anything_used=False, metric_depth_measured=False,
                      mask=str(out/'foreground.npy'), labels=str(out/'parts.npy'),
                      elapsed_seconds=round(time.monotonic()-start,3))
        (draft/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        draft.rename(out)
    print(json.dumps(report))

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    sub.add_parser('doctor')
    s=sub.add_parser('segment');s.add_argument('photo',type=Path);s.add_argument('config',type=Path);s.add_argument('output',type=Path)
    runner=sub.add_parser('_sam')
    runner.add_argument('folder',type=Path)
    auto=sub.add_parser('auto',help='Use verified SAM 2.1 on CPU with automatic recovery')
    auto.add_argument('photo',type=Path)
    auto.add_argument('output',type=Path)
    prompt=auto.add_mutually_exclusive_group()
    prompt.add_argument('--box',type=int,nargs=4)
    prompt.add_argument('--hints',type=Path)
    auto.add_argument('--models',type=Path)
    auto.add_argument('--kit',type=Path)
    auto.add_argument('--cache',type=Path,default=Path.home()/'.cache/3d-modeling-thinker')
    auto.add_argument('--offline',action='store_true')
    auto.add_argument('--require-sam',action='store_true')
    auto.add_argument('--timeout',type=int,default=105)
    a=p.parse_args()
    if a.action=='_sam':
        return worker(a.folder)
    if a.action=='auto':
        return automatic(a)
    if a.action=='doctor':
        print(json.dumps(doctor(),indent=2));return
    import numpy as np
    from PIL import Image,ImageOps
    cfg=json.loads(a.config.read_text(encoding='utf-8'))
    rgb=np.asarray(ImageOps.exif_transpose(Image.open(a.photo)).convert('RGB'))
    mask=segment(rgb,cfg['box'],cfg.get('foreground'),cfg.get('background'))
    a.output.mkdir(parents=True,exist_ok=False)
    np.save(a.output/'foreground.npy',mask)
    Image.fromarray(mask.astype(np.uint8)*255).save(a.output/'foreground.png')
    overlay=rgb.copy();overlay[mask]=(overlay[mask].astype(float)*.65+np.array([30,200,100])*.35).astype(np.uint8)
    Image.fromarray(overlay).save(a.output/'overlay.png')
    report={'backend':'opencv_seeded_grabcut','foreground_pixels':int(mask.sum()),'image_shape':list(mask.shape),
            'sam2_used':False,'depth_anything_used':False,'metric_depth_measured':False,'requires_visual_review':True}
    (a.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
