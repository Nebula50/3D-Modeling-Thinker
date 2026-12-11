"""Explicit, opt-in installation and real inference gate for 3D Modeling Thinker.
Run with Python 3.11 or 3.12 recommended. Installs only into a dedicated venv.
"""
from pathlib import Path
import argparse, importlib, json, os, subprocess, sys, time, urllib.request, venv

SAM_URL = 'https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt'
SAM_CONFIG = 'configs/sam2.1/sam2.1_hiera_t.yaml'
DEPTH_REPO = 'depth-anything/Depth-Anything-V2-Small-hf'
SCRIPTS = Path(__file__).resolve().parent


def run(cmd, **kwargs):
    subprocess.run([str(x) for x in cmd], check=True, **kwargs)


def paths(root):
    env = root / 'venv'
    py = env / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    return env, py, root / 'weights' / 'sam2.1_hiera_tiny.pt', root / 'weights' / 'depth-anything-v2-small'


def install(root):
    env, py, sam, depth = paths(root)
    if not py.is_file():
        venv.EnvBuilder(with_pip=True).create(env)
    pip = [py, '-m', 'pip', '--disable-pip-version-check']
    run(pip + ['install', '--upgrade', 'pip', 'setuptools', 'wheel'])
    # CPU wheels on Windows/Linux avoid a large unnecessary CUDA toolkit.
    args = ['install', 'torch>=2.5.1', 'torchvision>=0.20.1']
    if sys.platform in ('win32','linux'):
        args += ['--index-url', 'https://download.pytorch.org/whl/cpu']
    run(pip + args)
    run(pip + ['install','numpy','Pillow','scipy','trimesh','cadquery','pytest',
               'transformers>=4.45,<5','huggingface_hub','safetensors'])
    run(pip + ['install','--no-build-isolation','git+https://github.com/facebookresearch/sam2.git'],
        env=dict(os.environ, SAM2_BUILD_CUDA='0'))
    run(pip + ['check'])
    sam.parent.mkdir(parents=True,exist_ok=True)
    if not sam.is_file():
        partial = sam.with_suffix('.partial')
        try:
            with urllib.request.urlopen(SAM_URL,timeout=60) as response, partial.open('wb') as out:
                import shutil
                shutil.copyfileobj(response,out)
            if partial.stat().st_size < 1_000_000:
                raise RuntimeError('Unexpected checkpoint size')
            partial.replace(sam)
        finally:
            partial.unlink(missing_ok=True)
    run([py,'-c','from huggingface_hub import snapshot_download; import sys; snapshot_download(repo_id=sys.argv[1],local_dir=sys.argv[2],allow_patterns=["*.json","model.safetensors","*.md"])',DEPTH_REPO,depth])
    with (root/'pip-freeze.txt').open('w',encoding='utf-8') as f:
        run(pip+['freeze'],stdout=f)
    run([py,__file__,'--root',root,'smoke','--in-venv'])


def smoke(root, image=None):
    _,_,sam,depth=paths(root)
    sys.path.insert(0,str(SCRIPTS))
    from recon3d.advanced import sam2_predict, depth_anything
    import numpy as np
    from PIL import Image
    import torch
    t=time.perf_counter()
    if image:
        rgb=np.asarray(Image.open(image).convert('RGB'))
        h,w=rgb.shape[:2]; box=[w*.1,h*.1,w*.9,h*.9]
    else:
        rgb=np.full((256,256,3),235,np.uint8); rgb[48:208,64:192]=[50,90,160];box=[60,44,196,212]
    labels, parts, overlap=sam2_predict(rgb,[{'name':'test_object','box':box}],sam,SAM_CONFIG,'cpu')
    if labels.shape != rgb.shape[:2] or not (labels>0).any():
        raise RuntimeError('SAM2 returned no usable mask')
    depthmap=depth_anything(rgb,depth,'cpu')
    if depthmap.shape != rgb.shape[:2] or not np.isfinite(depthmap).all() or np.ptp(depthmap)<=1e-8:
        raise RuntimeError('Depth model returned invalid or constant map')
    report={'passed':True,'sam2_real_inference':True,'depth_anything_v2_real_inference':True,
            'device':'cpu','torch':torch.__version__,'image_shape':list(rgb.shape),
            'foreground_pixels':int((labels>0).sum()),'relative_depth_range':[float(depthmap.min()),float(depthmap.max())],
            'elapsed_seconds':time.perf_counter()-t,'note':'Inference smoke test only, not a reconstruction accuracy test.'}
    np.save(root/'smoke-mask.npy',labels);np.save(root/'smoke-depth.npy',depthmap)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.home()/'.3d-modeling-thinker'/'ai-runtime')
    p.add_argument('action',choices=['doctor','install','smoke'])
    p.add_argument('--image',type=Path)
    p.add_argument('--in-venv',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args();root=a.root.expanduser().resolve();env,py,sam,depth=paths(root)
    if a.action=='doctor':
        print(json.dumps({'venv_python':str(py),'venv_exists':py.is_file(),'sam_checkpoint_present':sam.is_file(),
        'depth_weights_present':(depth/'model.safetensors').is_file(),'smoke_report_present':(root/'smoke-report.json').is_file(),
        'note':'Presence is not proof of working inference. Run smoke.'},indent=2));return
    root.mkdir(parents=True,exist_ok=True)
    if a.action=='install':
        install(root);return
    if not a.in_venv:
        if not py.is_file():p.error('Run install first')
        cmd=[py,__file__,'--root',root,'smoke','--in-venv']
        if a.image:cmd+=['--image',a.image.resolve()]
        run(cmd);return
    try:report=smoke(root,a.image)
    except Exception as exc:
        report={'passed':False,'error':str(exc),'error_type':type(exc).__name__}
    (root/'smoke-report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2));sys.exit(0 if report['passed'] else 1)

if __name__=='__main__':main()
