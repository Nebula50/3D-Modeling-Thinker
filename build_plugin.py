"""Build and read back versioned release archives from the selected marketplace tree."""
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import zipfile


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(root):
    listing = json.loads((root / ".agents/plugins/marketplace.json").read_text())
    entry = listing["plugins"][0]
    source = root / entry["source"]["path"]
    version = source.name.removeprefix("v")
    for path in ["plugin.json", ".codex-plugin/plugin.json"]:
        meta = json.loads((source / path).read_text(encoding="utf-8"))
        assert meta["version"] == version and meta["name"] == entry["name"]
    base = f"{entry['name']}-{version}"
    files = sorted(
        p.relative_to(source).as_posix()
        for p in source.rglob("*")
        if p.is_file()
        and not p.is_symlink()
        and not set(p.parts).intersection({".pytest_cache", "__pycache__", ".ruff_cache", ".venv"})
        and p.suffix != ".pyc"
        and p.relative_to(source).as_posix() != "skills/parametric-3d-modeling/result.json"
    )
    expected = {p: sha(source / p) for p in files}
    with tempfile.TemporaryDirectory(dir=root) as work:
        stage = Path(work)
        package = stage / f"{base}.zip"
        archive = stage / f"{base}.tar.gz"
        with zipfile.ZipFile(package, "w") as z, archive.open("wb") as stream, gzip.GzipFile(
            filename="", fileobj=stream, mode="wb", mtime=0
        ) as compressed, tarfile.open(fileobj=compressed, mode="w") as tar:
            for name in files:
                path = source / name
                info = zipfile.ZipInfo(name)
                info.external_attr = 0o100644 << 16
                z.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
                header = tarfile.TarInfo(name)
                header.size = path.stat().st_size
                with path.open("rb") as f:
                    tar.addfile(header, f)
        with zipfile.ZipFile(package) as z:
            assert {name: hashlib.sha256(z.read(name)).hexdigest() for name in z.namelist()} == expected
        with tarfile.open(archive, "r:gz") as t:
            assert {e.name: hashlib.sha256(t.extractfile(e).read()).hexdigest() for e in t} == expected
        current = stage / "current.tar.gz"
        shutil.copyfile(archive, current)
        for file in (package, archive, current):
            if file.stat().st_size >= 100 * 1024**2:
                raise ValueError(f"{file.name} too large for a regular GitHub repository")
            file.replace(root / file.name)
        artifacts = [archive.name, package.name, current.name, "examples/bmw/BMW.pdf"]
        (root / "SHA256SUMS").write_text("".join(f"{sha(root / p)}  {p}\n" for p in artifacts))
    print(f"Verified ZIP and TAR.GZ for {version} ({len(files)} files each)")


if __name__ == "__main__":
    build(Path(__file__).resolve().parent)
