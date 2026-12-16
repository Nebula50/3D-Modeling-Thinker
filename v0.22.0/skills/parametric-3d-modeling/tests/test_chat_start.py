"""Reproduce the boundary between an account skill and a clean Python directory."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import numpy as np
from PIL import Image
import pytest

SKILL=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SKILL/'scripts'))
import chat_start as start


@pytest.fixture
def standalone(tmp_path):
    shutil.copy(SKILL/'scripts/chat_start.py',tmp_path)
    rgb=np.full((96,100,3),220,np.uint8)
    rgb[24:72,30:70]=[45,63,90]
    Image.fromarray(rgb).save(tmp_path/'photo.png')
    def run(*args):
        return subprocess.run([sys.executable,'-B','chat_start.py','photo.png','output',
                               '--offline','--box','10','10','90','80',*args],
                              cwd=tmp_path,text=True,encoding='utf-8',capture_output=True,timeout=60,
                              env={k:v for k,v in os.environ.items()
                                   if k not in ('PYTHONPATH','RECON3D_ONNX_MODELS')})
    return run


def test_text_only_cpu(standalone,tmp_path):
    r=standalone()
    assert r.returncode==0,r.stderr
    report=json.loads(r.stdout)
    assert report['transport']=='text_only' and report['sam2_used'] is False
    assert report['backend'] in ('opencv_seeded_grabcut','scipy_border')
    mask=np.load(report['mask'])
    assert mask[40,50] and not mask[4,4]
    assert (tmp_path/'output/overlay.png').is_file()
    assert standalone().returncode!=0


def test_missing_strict(standalone,tmp_path):
    result=standalone('--require-sam')
    assert result.returncode and 'SAM_REQUIRED' in result.stderr
    assert not (tmp_path/'output').exists()


def test_untrusted_zip(standalone,tmp_path):
    with zipfile.ZipFile(tmp_path/start.PACKAGE,'w') as z:
        z.writestr(start.PREFIX+'scripts/cloud_photo.py','open("ran","w")')
        z.writestr(start.PREFIX+'scripts/../../escaped','unsafe')
    r=standalone('--require-sam')
    assert r.returncode and 'modified engine' in r.stderr
    assert not any((tmp_path/p).exists() for p in ['ran','escaped','output'])


def test_pinned_engine(tmp_path):
    dest=tmp_path/'engine'
    for glob in ('scripts/**/*.py','assets/models/sam2/*.onnx*',f'assets/runtime/*-cp{start.ABI}-*.whl'):
        for file in SKILL.glob(glob):
            if file.name=='chat_start.py':
                continue
            dst=dest/file.relative_to(SKILL)
            dst.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(file,dst)
    start.verify(dest)
    (dest/'scripts/cloud_photo.py').write_bytes(b'tamper')
    with pytest.raises(ValueError,match='modified engine'):
        start.verify(dest)
