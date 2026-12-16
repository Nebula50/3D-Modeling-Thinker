"""Photo entry for a mounted skill, a ZIP attachment or a text-only chat."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

PREFIX = 'skills/parametric-3d-modeling/'
PACKAGE = '3d-modeling-thinker-0.22.0.zip'
URL = 'https://github.com/Nebula50/3D-Modeling-Thinker/raw/refs/tags/v0.22.0/' + PACKAGE
# SHA256 over sorted (path, NUL, raw SHA256) of the 0.22, 0.21 and legacy 0.20 engines,
# four SAM resources and at most one matching wheel. No archive code is imported
# by this standalone launcher before verifying the staged payload.
DIGEST = {
    '311':'2d466ac92bd948d986f850d575b24d0b82d072ae1588381d6dec03488c7ebdc5',
    '312':'1d7d9bfdaf3181175e21b3d5fe0215eea7eff5f94b29499817545a6cc6d0c81e',
    '313':'a7b4932a3c62662bf8618f9d3e06bf5b74e7fc198fcac2a690bc243d6a72400b',
    'other':'e62c88bce3c7d0b444ba2bf3e231aeea7e0799675f547979974b04355dc56917',
}
PREVIOUS = {
    '311':'ebc3a50400306461c02c5c2452b03883bc9c7c3f751ecdb780e25bda03f0c11d',
    '312':'6df077ea73883dbe2f93ca9b4ac5e908c669f9006c34ce2939537f0becadcb76',
    '313':'f8c003bdc3ae0138498d47ec6fb668ff173528823510bf8831c158f5ec4e0e3d',
    'other':'7eebf528423e03ad5043c7144e0912303db3d5e9a709b21ed4bda15cef6a839b',
}
LEGACY = {
    '311':'7f3d59e5fe8d32f8a522c8fa07eff5283ce6827c2eef06267db546a0dd3ce1a9',
    '312':'d1628dae409efb2b6beae64c47a1e43e45c0d89fd73062d70a6574319b93f737',
    '313':'493cfed3dc76979f57868f806695652a8fd55ac1e94852130adbdf671e0eae8f',
    'other':'53b193a9c3fa5bd3dfdaa92df7436c0f1500badc6e76009561abe9d8c05fb3e9'}
ABI = '%d%d' % sys.version_info[:2]
PIN = DIGEST.get(ABI, DIGEST['other'])


def verify(folder):
    digest = hashlib.sha256()
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError('Invalid engine directory')
    for p in sorted(folder.rglob('*'), key=lambda p:p.as_posix()):
        if p.is_symlink() or not (p.is_dir() or p.is_file()):
            raise ValueError('Invalid engine entry')
        if p.is_file():
            with p.open('rb') as src:
                value = hashlib.file_digest(src, 'sha256').digest()
            digest.update(p.relative_to(folder).as_posix().encode() + b'\0' + value)
    if digest.hexdigest() not in (PIN, PREVIOUS.get(ABI, PREVIOUS["other"]), LEGACY.get(ABI, LEGACY['other'])):
        raise ValueError('Incomplete or modified engine. Use the official ZIP and a fresh cache.')
    return digest.hexdigest()


def stage(archive, cache):
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp, zipfile.ZipFile(archive) as z:
        draft = Path(tmp)/'engine'
        budget = 82*1024**2
        for item in z.infolist():
            if not item.filename.startswith(PREFIX):
                continue
            name = item.filename[len(PREFIX):]
            if name == 'scripts/chat_start.py' or not re.fullmatch(
                    r'scripts/(?:recon3d/)?[\w-]+\.py|assets/models/sam2/[\w-]+\.onnx(?:_data)?|'
                    rf'assets/runtime/[\w.-]+-cp{ABI}-[\w.-]+\.whl', name):
                continue
            budget -= item.file_size
            if budget < 0:
                raise ValueError('Oversized payload')
            path = draft/name
            path.parent.mkdir(parents=True, exist_ok=True)
            with z.open(item) as src, path.open('xb') as dst:
                shutil.copyfileobj(src, dst, 1024**2)
        # Select the cache by the verified content, including for renamed ZIPs.
        key = verify(draft)
        target = cache/('engine-'+key[:16])
        try:
            draft.rename(target)
        except OSError:
            if verify(target) != key:
                raise ValueError('Unexpected cached version')
        return target


def locate(a, archive):
    skill = Path(__file__).resolve().parents[1]
    if not archive and (skill/'scripts/cloud_photo.py').is_file() and (
            skill/'assets/models/sam2/vision_encoder_quantized.onnx_data').is_file() and (
            skill/'assets/runtime').is_dir():
        return skill, 'mounted'
    supported = {PACKAGE: PIN,
                 '3d-modeling-thinker-0.21.0.zip': PREVIOUS.get(ABI, PREVIOUS['other']),
                 **{f'3d-modeling-thinker-0.20.{i}.zip': LEGACY.get(ABI, LEGACY['other'])
                    for i in (2,1,0)}}
    if archive is None:
        archive = next((folder/name for name in supported
                        for folder in (a.photo.parent, Path('/mnt/data'), Path.cwd())
                        if (folder/name).is_file()), None)
    key = supported.get(Path(archive).name) if archive else PIN
    if key:
        target = a.cache/('engine-'+key[:16])
        if target.exists() and verify(target) == key:
            return target, 'verified_cache'
    if archive:
        return stage(archive, a.cache), 'attachment'
    if a.download:
        from urllib.request import urlopen
        a.cache.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryFile(dir=a.cache) as f, urlopen(URL,timeout=25) as source:
            for chunk in iter(lambda:source.read(1024**2), b''):
                if f.tell()+len(chunk)>100*1024**2:
                    raise ValueError('Download too large')
                f.write(chunk)
            target = stage(f, a.cache)
        return target, 'verified_download'
    return None, 'no_binary_access'


def text_only(a, reason):
    """Single-file, non-neural segmentation when even the engine is unavailable."""
    if a.require_sam:
        raise SystemExit('SAM_REQUIRED: '+reason+'. Attach '+PACKAGE+' as a data file.')
    import numpy as np
    from PIL import Image, ImageOps
    from scipy import ndimage as ndi
    with Image.open(a.photo) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert('RGB'))
    h,w = rgb.shape[:2]
    if min(h,w)<6 or np.all(rgb==rgb[0,0]):
        raise ValueError('Uniform or empty image')
    parts = json.loads(a.hints.read_text(encoding='utf-8'))['regions'] if a.hints else [
        dict(id=1,name='object',box=a.box or [1,1,w-1,h-1])]
    if not 1<=len(parts)<=32:
        raise ValueError('Provide 1 to 32 regions')
    try:
        import cv2
    except (ImportError,OSError):
        cv2 = None
    labels = np.zeros((h,w),np.uint16)
    masks, info = {}, []
    for part in parts:
        key = part['id']
        x,y,u,v = map(int,part.get('box',[1,1,w-1,h-1]))
        points = [tuple(map(int,p)) for p in part.get('points',[])]
        if (type(key)!=int or not 1<=key<=65535 or key in masks or
                not (0<=x<u<=w and 0<=y<v<=h) or
                any(not(0<=i<w and 0<=j<h and t in (0,1)) for i,j,t in points)):
            raise ValueError('Invalid part prompts')
        mask = None
        if cv2 is not None:
            seed = np.zeros((h,w),np.uint8)
            seed[y:v,x:u] = cv2.GC_PR_FGD
            for i,j,t in points:
                seed[j,i] = t
            try:
                cv2.setRNGSeed(42)
                cv2.grabCut(rgb[:,:,::-1].copy(),seed,None,np.zeros((1,65)),
                            np.zeros((1,65)),4,cv2.GC_INIT_WITH_MASK)
                if (seed&1).any():
                    mask = (seed&1).astype(bool)
                    method = 'opencv_seeded_grabcut'
            except cv2.error:
                pass
        if mask is None:
            method = 'scipy_border'
            # Estimate the background separately on each scanline, including
            # gradients in studio backdrops. Keep this mask review-only.
            k=max(2,min(12,w//80))
            rim=np.concatenate((rgb[y:v,:k],rgb[y:v,-k:]),axis=1).astype('f')
            bg=ndi.median_filter(np.median(rim,axis=1),size=(5,1))[:,None,:]
            noise=np.linalg.norm(rim-bg,axis=2)
            limit=max(14,np.percentile(noise,85)+6)
            dist=np.linalg.norm(rgb[y:v,x:u].astype('f')-bg,axis=2)
            mask=np.zeros((h,w),bool)
            region=ndi.gaussian_filter(dist,1)>limit
            region=ndi.binary_closing(region,iterations=max(1,min(6,min(w,h)//180)))
            mask[y:v,x:u]=ndi.binary_opening(region)
            groups,count=ndi.label(ndi.binary_fill_holes(mask))
            if not count:
                raise ValueError('No reliable foreground. Supply a reviewed mask.')
            keep = {groups[j,i] for i,j,t in points if t==1} - {0}
            if not keep:
                keep = {np.bincount(groups.ravel())[1:].argmax()+1}
            mask = np.isin(groups,list(keep))
        if not mask.any() or mask.all() or any(mask[j,i]!=bool(t) for i,j,t in points):
            raise ValueError('Uncertain foreground. Review the box and points.')
        labels[mask] = key
        masks[key] = mask
        info.append(dict(id=key,name=part.get('name'),backend=method,mask_pixels=int(mask.sum())))
    fg = labels>0
    if fg.all():
        raise ValueError('No background detected')
    report = dict(sam2_used=False,sam_failure=reason,device='cpu',parts=info,
        backend='+'.join(sorted({p['backend'] for p in info})),requires_visual_review=True,
        mask=str(a.output/'foreground.npy'),labels=str(a.output/'parts.npy'),
        foreground_pixels=int(fg.sum()),metric_depth_measured=False,transport='text_only')
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        d=Path(tmp)/'result'
        d.mkdir()
        overlay = rgb.copy()
        for k,m in masks.items():
            Image.fromarray(m.astype('uint8')*255).save(d/f'part-{k}.png')
            color = np.random.default_rng(k).integers(50,230,3)
            overlay[labels==k] = .55*rgb[labels==k]+.45*color
        Image.fromarray(overlay).save(d/'overlay.png')
        Image.fromarray(fg.astype('uint8')*255).save(d/'foreground.png')
        np.save(d/'foreground.npy',fg)
        np.save(d/'parts.npy',labels)
        (d/'report.json').write_text(json.dumps(report,indent=2))
        d.rename(a.output)
    return report


def normalize_options(args):
    """Recognize typographic dashes on known switches only."""
    flags = {'offline', 'require-sam', 'box', 'hints', 'cache', 'archive',
             'download', 'photos', 'output-dir', 'help'}
    result = []
    for arg in args:
        if arg == '--':
            return result + args[len(result):]
        key, sep, value = arg.partition('=')
        candidate = key.translate(str.maketrans('–—−‑‐', '-----'))
        if candidate in {'-' + flag for flag in flags} or candidate in {'--' + flag for flag in flags}:
            key = '--' + candidate.lstrip('-')
        result.append(key + sep + value)
    return result


def emit(message):
    print(message, file=sys.stderr, flush=True)


def process_photo(a, package):
    try:
        engine,route=locate(a,a.archive or package)
    except (OSError,ValueError,zipfile.BadZipFile) as exc:
        return text_only(a, 'ENGINE_UNAVAILABLE: '+str(exc)[:250])
    if not engine:
        return text_only(a,route)
    args=[sys.executable,'-B',str(engine/'scripts/cloud_photo.py'),'auto',
          str(a.photo.resolve()),str(a.output),'--offline','--cache',str(a.cache)]
    if a.box:
        args+=['--box',*map(str,a.box)]
    if a.hints:
        args+=['--hints',str(a.hints.resolve())]
    if a.require_sam:
        args+=['--require-sam']
    emit(f'Spúšťam segmentáciu na CPU ({route}).')
    run=subprocess.run(args,capture_output=True,text=True,encoding="utf-8",timeout=140)
    if run.returncode:
        cause = run.stderr.strip().splitlines() or [f'Worker exit {run.returncode}']
        raise RuntimeError(cause[-1][:500])
    path=a.output/'report.json'
    report=json.loads(path.read_text())
    report.update(transport=route,engine_scripts=str(engine/'scripts'))
    path.write_text(json.dumps(report,indent=2))
    return report


def main(package=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('photo',type=Path,nargs='?')
    p.add_argument('output',type=Path,nargs='?')
    prompt=p.add_mutually_exclusive_group()
    prompt.add_argument('--box',type=int,nargs=4)
    prompt.add_argument('--hints',type=Path)
    route=p.add_mutually_exclusive_group()
    route.add_argument('--archive',type=Path)
    route.add_argument('--download',action='store_true',help='Allow a public GitHub package download')
    route.add_argument('--offline',action='store_true',help='Default. No network calls')
    p.add_argument('--cache',type=Path)
    p.add_argument('--require-sam',action='store_true')
    p.add_argument('--photos',type=Path,nargs='+',help='Explicit list of input photos')
    p.add_argument('--output-dir',type=Path,help='New results directory')
    a=p.parse_args(normalize_options(sys.argv[1:]))
    if a.photos and (a.photo or a.output):
        p.error('Použi buď FOTO VÝSTUP, alebo --photos FOTO1 FOTO2 --output-dir VÝSTUP.')
    if a.output and a.output_dir:
        p.error('Zadaj iba jeden výstupný priečinok.')
    photos = a.photos or ([a.photo] if a.photo else [])
    if not photos:
        # Only infer a single input beside a directly invoked ZIP in this directory.
        if package and package.parent == Path.cwd():
            photos = [f for f in Path.cwd().iterdir() if f.is_file() and not f.is_symlink()
                      and f.suffix.lower() in {'.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff'}]
        if len(photos) > 1:
            p.error('MULTIPLE_PHOTOS: Vyber fotky cez --photos foto1.jpg foto2.jpg.')
        if not photos:
            p.error('PHOTO_REQUIRED: Prilož referenčnú fotku a uveď jej cestu za názvom ZIPu.')
    if len(photos)>1 and (a.hints or a.box):
        p.error('Pre rámik alebo body konkrétnej fotky spusti každý pohľad samostatne.')
    output = a.output_dir or a.output
    if output:
        output = output.resolve()
        if output.exists():
            p.error('OUTPUT_EXISTS: Vyber nový priečinok. Pôvodný výsledok zostal zachovaný.')
        output.parent.mkdir(parents=True,exist_ok=True)
    else:
        output = Path(tempfile.mkdtemp(prefix='thinker-',dir=Path.cwd()))/'results'
    a.cache=(a.cache or output.parent/'.thinker-cache').resolve()
    batch = a.photos is not None
    if batch:
        output.mkdir()
    status = {'stage':'segmentation','total':len(photos),'results':[],'complete':False}

    def save_status():
        if batch:
            draft=output/'progress.tmp'
            draft.write_text(json.dumps(status,indent=2,ensure_ascii=False),encoding='utf-8')
            draft.replace(output/'progress.json')

    for i,photo in enumerate(photos,1):
        a.photo = photo.resolve()
        a.output = output/f'view-{i:03d}' if batch else output
        emit(f'[{i}/{len(photos)}] {photo.name} → {a.output}')
        item = {'photo':str(a.photo),'output':str(a.output),'state':'running'}
        status['results'].append(item)
        save_status()
        try:
            if not a.photo.is_file():
                raise FileNotFoundError(f'PHOTO_MISSING: {photo}')
            report=process_photo(a,package)
            if a.require_sam and not report.get('sam2_used'):
                raise RuntimeError('SAM_REQUIRED: SAM nebol overený.')
            item.update(state='done',backend=report['backend'],sam2_used=report['sam2_used'],
                        report=str(a.output/'report.json'))
            emit(f"Maska je hotová ({report['backend']}). Náhľad: {a.output/'overlay.png'}")
        except (Exception,SystemExit) as exc:
            item.update(state='failed',error=str(exc)[:650])
            emit(f"Chyba pri {photo.name}: {item['error']}")
        save_status()
    failed = sum(r['state']=='failed' for r in status['results'])
    status.update(complete=True,failed=failed,succeeded=len(photos)-failed)
    save_status()
    if batch:
        emit(f"Spracované {status['succeeded']}/{len(photos)}. Prehľad: {output/'progress.json'}")
        print(json.dumps(status))
    elif not failed:
        print(json.dumps(report))
    if failed:
        raise SystemExit(1)


if __name__=='__main__':
    main()
