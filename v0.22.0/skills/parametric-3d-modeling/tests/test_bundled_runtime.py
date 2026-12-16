"""CPU runtime selection, verification and isolated loading."""
from pathlib import Path
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from recon3d import chat_sam as sam


@pytest.mark.parametrize('version', ['311', '312', '313'])
def test_release_wheels(version):
    wheel, = sam.RUNTIME_DIR.glob(f'*-cp{version}-*.whl')
    sam._verify(wheel, sam.WHEELS[version])
    with zipfile.ZipFile(wheel) as z:
        assert 'onnxruntime/LICENSE' in z.namelist()
        assert 'onnxruntime/ThirdPartyNotices.txt' in z.namelist()
        assert z.testzip() is None


@pytest.mark.parametrize('system,arch,libc', [
    ('win32','x86_64','glibc 2.40'), ('linux','aarch64','glibc 2.40'),
    ('linux','x86_64','glibc 2.26'), ('linux','x86_64','musl 1.2')])
def test_unsupported(monkeypatch, tmp_path, system, arch, libc):
    monkeypatch.setattr(sam.sys,'platform',system)
    monkeypatch.setattr(sam.platform,'machine',lambda: arch)
    monkeypatch.setattr(sam.os,'confstr',lambda key: libc,raising=False)
    assert sam.compatible_wheel() is None
    with pytest.raises(RuntimeError, match='No matching offline runtime'):
        sam.runtime(tmp_path, None, offline=True, prefer_system=False)


def test_damaged_wheel_rejected_before_extraction(tmp_path,monkeypatch):
    (tmp_path/'bad.whl').write_bytes(b'wrong')
    monkeypatch.setattr(sam,'RUNTIME_DIR',tmp_path)
    monkeypatch.setattr(sam,'compatible_wheel',lambda: ('bad.whl',sam.WHEELS['312']))
    with pytest.raises(ValueError,match='Checksum'):
        sam.runtime(tmp_path/'cache', None, True, False)
    assert not (tmp_path/'cache').exists()


@pytest.mark.parametrize('use_kit',[False,True])
def test_cached_runtime_integrity(tmp_path,monkeypatch,use_kit):
    name,digest=next((p.name,sam.WHEELS['312']) for p in sam.RUNTIME_DIR.glob('*-cp312-*.whl'))
    monkeypatch.setattr(sam,'compatible_wheel', lambda: (name,digest))
    monkeypatch.setattr(sys,'path',list(sys.path))
    monkeypatch.setattr(sys,'dont_write_bytecode',True)
    kit=None
    if use_kit:
        kit=tmp_path/sam.KIT
        with zipfile.ZipFile(kit,'w') as archive:
            archive.write(sam.RUNTIME_DIR/name,name)
        monkeypatch.setattr(sam,'RUNTIME_DIR',tmp_path/'empty')
    first=sam.runtime(tmp_path,kit,True,False)
    assert first['runtime_source']==('kit' if use_kit else 'bundled')
    assert first['runtime_cache_hit'] is False
    root=Path(sys.path[0])
    entry=root/'onnxruntime/__init__.py'
    timestamp=entry.stat().st_mtime_ns
    assert sam.runtime(tmp_path,kit,True,False)['runtime_cache_hit'] is True
    assert entry.stat().st_mtime_ns==timestamp
    entry.write_bytes(b'changed')
    with pytest.raises(ValueError,match='Checksum'):
        sam.runtime(tmp_path,kit,True,False)


def test_installed_priority(monkeypatch,tmp_path):
    monkeypatch.setattr(sam.importlib.util,'find_spec',lambda name: object())
    assert sam.runtime(tmp_path,None,True)['runtime_source']=='system'
    assert not list(tmp_path.iterdir())
