"""Standard chat entry point and verified offline inference."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import cloud_photo as cp
from recon3d import chat_sam


def cli(tmp_path, *args, disabled=''):
    rgb = np.full((100,120,3),220,np.uint8)
    rgb[25:75,35:85]=[50,80,120]
    Image.fromarray(rgb).save(tmp_path/'object.png')
    return subprocess.run([sys.executable, cp.__file__, 'auto','object.png','result',
                           '--offline','--box','20','10','100','90', *args],
                          cwd=tmp_path, env={**os.environ,'RECON3D_DISABLE':disabled},
                          text=True, capture_output=True, timeout=70)


@pytest.mark.parametrize('disabled,method', [('', 'opencv_seeded_grabcut'), ('cv2','scipy_border')])
def test_auto_without_sam(tmp_path, disabled, method):
    if not disabled:
        pytest.importorskip('cv2')
    r=cli(tmp_path,'--models','missing',disabled=disabled)
    assert r.returncode==0, r.stderr
    audit=json.loads(r.stdout)
    assert not audit['sam2_used'] and audit['sam_failure'] and audit['backend']==method
    mask=np.load(audit['mask'])
    assert mask[55,55] and not mask[2,2] and 2400<=mask.sum()<=2700
    assert (tmp_path/'result/overlay.png').is_file()
    assert cli(tmp_path,'--models','missing').returncode


def test_strict_no_fake_output(tmp_path):
    r=cli(tmp_path,'--models','missing','--require-sam')
    assert r.returncode and 'SAM_REQUIRED' in r.stderr
    assert not (tmp_path/'result').exists()


def test_timeout_recovers(tmp_path):
    r=cli(tmp_path,'--timeout','0',disabled='cv2')
    assert r.returncode==0 and not json.loads(r.stdout)['sam2_used']


def test_kit_corruption(tmp_path):
    kit=tmp_path/'demo.zip'
    with zipfile.ZipFile(kit,'w') as archive:
        archive.writestr('x',b'wrong')
        archive.writestr('../escaped',b'other')
    with pytest.raises(ValueError,match='Checksum'):
        chat_sam._unpack(kit,'x',hashlib.sha256(b'right').hexdigest(),tmp_path/'x')
    assert not (tmp_path/'x').exists() and not (tmp_path/'escaped').exists()


def test_bad_prompt():
    for hint in [{'points':[[200,2,1]]},{'box':[5,5,4,8]},{'points':[[2,2,0]]}]:
        with pytest.raises(ValueError):
            cp.validate_hints({'regions':[dict(id=1,name='body',**hint)]},100,100)


@pytest.mark.skipif(not os.getenv('RECON3D_ONNX_MODELS'), reason='requires ONNX weights')
def test_real_sam_auto(tmp_path):
    r=cli(tmp_path,'--require-sam')
    assert r.returncode==0,r.stderr
    audit=json.loads(r.stdout)
    assert audit['sam2_used'] and audit['device']=='cpu' and not audit['sam_failure']
    assert np.load(audit['mask'])[50,60]
