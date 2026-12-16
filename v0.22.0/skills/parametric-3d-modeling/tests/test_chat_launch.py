"""Tests for mobile punctuation, missing inputs and batch progress."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from PIL import Image,ImageDraw
import pytest


@pytest.fixture
def launch(tmp_path):
    root=Path(__file__).resolve().parents[3]
    path=tmp_path/'app.zip'
    with zipfile.ZipFile(path,'w') as archive:
        for name in ['__main__.py','skills/parametric-3d-modeling/scripts/chat_start.py']:
            archive.write(root/name,name)
    def run(*args):
        return subprocess.run([sys.executable,'-B',path,*args],cwd=tmp_path,
                              text=True,encoding='utf-8',capture_output=True,timeout=40)
    return run


def photo(folder):
    im=Image.new('RGB',(90,90),'white')
    ImageDraw.Draw(im).rectangle((25,20,65,68),fill='navy')
    im.save(folder/'one.jpg')


def test_missing_photo(launch):
    r=launch('–offline','–require-sam')
    assert r.returncode==2 and 'PHOTO_REQUIRED' in r.stderr


def test_strict_mobile(launch,tmp_path):
    photo(tmp_path)
    r=launch('–offline','–require-sam')
    assert r.returncode and 'SAM_REQUIRED' in r.stderr
    assert '[1/1]' in r.stderr and not list(tmp_path.rglob('report.json'))


def test_ambiguous(launch,tmp_path):
    photo(tmp_path)
    shutil.copy(tmp_path/'one.jpg',tmp_path/'two.jpg')
    r=launch('—offline')
    assert r.returncode==2 and 'MULTIPLE_PHOTOS' in r.stderr


def test_partial_results(launch,tmp_path):
    photo(tmp_path)
    r=launch('--photos','one.jpg','absent.png','one.jpg','--output-dir','views','–offline')
    assert r.returncode==1 and '[3/3]' in r.stderr
    out=tmp_path/'views'
    job=json.loads((out/'progress.json').read_text(encoding='utf-8'))
    assert job['succeeded']==2 and job['failed']==1 and job['complete']
    assert [v['state'] for v in job['results']]==['done','failed','done']
    assert (out/'view-003'/'overlay.png').exists()
    assert 'OUTPUT_EXISTS' in launch('one.jpg','views').stderr


def test_implicit_output(launch,tmp_path):
    photo(tmp_path)
    r=launch('–offline')
    assert r.returncode==0,r.stderr
    assert not json.loads(r.stdout)['sam2_used']
    assert len(list(tmp_path.rglob('overlay.png')))==1
