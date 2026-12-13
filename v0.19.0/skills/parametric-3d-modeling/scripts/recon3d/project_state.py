"""Atomic project JSON saves and recoverable local checkpoints."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from uuid import uuid4


_REVISION = re.compile(r"[0-9]{20}-[0-9a-f]{12}")


def _json_bytes(data):
    if not isinstance(data, dict):
        raise ValueError("A RECON3D project must be a JSON object")
    return (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            + "\n").encode("utf-8")


def _read_object(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    _json_bytes(data)
    return data


def _rebase_project(data, source_directory, target_directory):
    """Keep known reconstruction references when moving the project JSON."""
    if source_directory == target_directory:
        return data
    data = deepcopy(data)

    def rebase(container, keys):
        if not isinstance(container, dict):
            return
        for key in keys:
            value = container.get(key)
            if isinstance(value, str) and value and not Path(value).is_absolute():
                source = source_directory / value
                try:
                    container[key] = os.path.relpath(source, target_directory)
                except ValueError:  # Relative paths cannot cross Windows volumes.
                    container[key] = str(source.resolve())

    rebase(data, ("mesh", "surface"))
    for key, path in (("panels", "project"), ("parts", "mesh")):
        if isinstance(data.get(key), list):
            for entry in data[key]:
                rebase(entry, (path,))
    views = data.get("views")
    if isinstance(views, list):
        for view in views:
            if not isinstance(view, dict):
                continue
            rebase(view, ("photo", "mask", "confidence"))
            rebase(view.get("parts"), ("labels", "model"))
            rebase(view.get("depth"), ("array", "model"))
    seams = data.get("seams")
    if isinstance(seams, dict):
        for spec in seams.values():
            rebase(spec, ("surface",))
    return data


def _sync_directory(path):
    if os.name == "posix":
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        except OSError as error:
            if error.errno not in (errno.EINVAL, errno.ENOTSUP):
                raise
        finally:
            os.close(descriptor)


def _atomic_write(path, payload, *, replace=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".recon3d-", delete=False) as stream:
        draft = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            if replace:
                os.replace(draft, path)
            else:
                os.link(draft, path)
            _sync_directory(path.parent)
        finally:
            draft.unlink(missing_ok=True)


def _history(project):
    return project.parent / ".recon3d-history" / project.name


def _save_snapshot(project, data, kind):
    revision = f"{time.time_ns():020d}-{uuid4().hex[:12]}"
    entry = {
        "schema": 1,
        "project": project.name,
        "revision": revision,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "kind": kind,
        "sha256": hashlib.sha256(_json_bytes(data)).hexdigest(),
        "data": data,
    }
    _atomic_write(_history(project) / f"{revision}.json", _json_bytes(entry))
    return revision


def _snapshot_files(project):
    return sorted(
        (path for path in _history(project).glob("*.json") if _REVISION.fullmatch(path.stem)),
        reverse=True,
    )


def _read_snapshot(project, path):
    entry = _read_object(path)
    if entry.get("schema") != 1 or entry.get("revision") != path.stem or entry.get("project") != project.name:
        raise ValueError(f"Unrecognized project revision: {path.name}")
    digest = hashlib.sha256(_json_bytes(entry.get("data"))).hexdigest()
    if digest != entry.get("sha256"):
        raise ValueError(f"Project revision checksum does not match: {path.name}")
    return entry


def _retain(project, keep):
    for older in _snapshot_files(project)[keep:]:
        older.unlink(missing_ok=True)


def _validate_retention(keep):
    if type(keep) is not int or not 1 <= keep <= 1000:
        raise ValueError("Revision retention must be from 1 to 1000")


def save_project(project, data, *, keep=10):
    """Preserve the previous project and publish the new JSON with one replacement."""
    _validate_retention(keep)
    path = Path(project).resolve()
    payload = _json_bytes(data)
    if path.is_file():
        previous = _read_object(path)
        if previous != data:
            _save_snapshot(path, previous, "previous")
    revision = _save_snapshot(path, data, "save")
    _atomic_write(path, payload)
    _retain(path, keep)
    return {"project": str(path), "revision": revision}


def autosave_project(project, data, *, keep=10):
    """Store an editable draft without replacing the open project."""
    _validate_retention(keep)
    path = Path(project).resolve()
    revision = _save_snapshot(path, data, "autosave")
    _retain(path, keep)
    return {"project": str(path), "revision": revision}


def list_snapshots(project):
    path = Path(project).resolve()
    snapshots, invalid = [], []
    for entry in _snapshot_files(path):
        try:
            revision = _read_snapshot(path, entry)
        except (OSError, ValueError):
            invalid.append(entry.stem)
            continue
        snapshots.append({key: revision[key]
                          for key in ("revision", "kind", "created_at", "sha256") if key in revision})
    return {"project": str(path), "snapshots": snapshots, "invalid_snapshots": invalid}


def recover_project(project, revision="latest", output=None):
    """Write a verified checkpoint to a new JSON file."""
    path = Path(project).resolve()
    if revision == "latest":
        available = list_snapshots(path)["snapshots"]
        if not available:
            raise ValueError("No valid project revision is available")
        revision = available[0]["revision"]
    if not _REVISION.fullmatch(revision):
        raise ValueError("Invalid project revision ID")
    entry = _read_snapshot(path, _history(path) / f"{revision}.json")
    destination = (Path(output).resolve() if output is not None
                   else path.with_name(f"{path.stem}.recovered-{revision}{path.suffix or '.json'}"))
    restored = _rebase_project(entry["data"], path.parent, destination.parent)
    _atomic_write(destination, _json_bytes(restored), replace=False)
    return {"project": str(path), "revision": revision, "recovered": str(destination)}


def watch_project(project, draft, *, keep=10, interval=2):
    """Autosave valid changes to a draft file until interrupted."""
    _validate_retention(keep)
    project, draft = Path(project).resolve(), Path(draft).resolve()
    if not .1 <= interval <= 3600:
        raise ValueError("Autosave polling must be from 0.1 to 3600 seconds")
    previous = None
    last_error = None
    while True:
        try:
            data = _read_object(draft)
        except (OSError, ValueError) as error:
            if str(error) != last_error:
                print(json.dumps({"draft": str(draft), "error": str(error)}), file=sys.stderr, flush=True)
                last_error = str(error)
        else:
            last_error = None
            if data != previous:
                rebased = _rebase_project(data, draft.parent, project.parent)
                print(json.dumps(autosave_project(project, rebased, keep=keep)), flush=True)
                previous = data
        time.sleep(interval)


def configure_parser(parser):
    commands = parser.add_subparsers(dest="state_action", required=True)
    for name in ("save", "autosave", "watch", "list", "recover"):
        action = commands.add_parser(name)
        action.add_argument("project", type=Path)
        if name in ("save", "autosave", "watch"):
            action.add_argument("--from", type=Path, dest="draft", required=name != "autosave")
            action.add_argument("--keep", type=int, default=10)
        if name == "watch":
            action.add_argument("--interval", type=float, default=2)
        elif name == "recover":
            action.add_argument("--revision", default="latest")
            action.add_argument("--output", type=Path)


def run(args):
    action = args.state_action
    if action in ("save", "autosave"):
        project, draft = args.project.resolve(), (args.draft or args.project).resolve()
        data = _rebase_project(_read_object(draft), draft.parent, project.parent)
        operation = save_project if action == "save" else autosave_project
        return operation(project, data, keep=args.keep)
    if action == "watch":
        watch_project(args.project, args.draft, keep=args.keep, interval=args.interval)
    if action == "list":
        return list_snapshots(args.project)
    return recover_project(args.project, args.revision, args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    configure_parser(parser)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args), ensure_ascii=False, indent=2))
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
