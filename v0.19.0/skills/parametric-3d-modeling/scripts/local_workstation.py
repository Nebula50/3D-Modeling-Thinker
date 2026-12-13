"""Check a local 3D project or render a project model with installed Blender."""

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

from runtime_stack import runtime_stack


RENDERER = Path(__file__).with_name("render_checkpoint.py").resolve()


def find_blender(explicit):
    if explicit is not None:
        candidate = explicit.expanduser().resolve()
        valid = candidate.is_file() and os.access(candidate, os.X_OK)
        if os.name == "nt":
            valid = valid and candidate.suffix.lower() == ".exe"
        if not valid:
            raise ValueError(f"Blender executable not found: {candidate}")
        return candidate

    system = platform.system()
    command = shutil.which("blender.exe" if system == "Windows" else "blender")
    if command:
        return Path(command).resolve()
    candidates = []
    if system == "Darwin":
        for directory in (Path("/Applications"), Path.home() / "Applications"):
            candidates.append(directory / "Blender.app" / "Contents" / "MacOS" / "Blender")
    elif system == "Windows":
        for variable in ("ProgramW6432", "ProgramFiles"):
            if program_files := os.environ.get(variable):
                directory = Path(program_files) / "Blender Foundation"
                candidates.extend(sorted(directory.glob("Blender*/blender.exe"), reverse=True))
    return next((path.resolve() for path in candidates if path.is_file() and os.access(path, os.X_OK)), None)


def project_path(project, path):
    resolved = (project / path.expanduser()).resolve()
    if not resolved.is_relative_to(project):
        raise ValueError(f"Path is outside the selected project: {path}")
    return resolved


def render_preview(project, blender, args):
    model = project_path(project, args.model)
    output = project_path(project, args.output)
    if not model.is_file() or model.suffix.lower() not in {".stl", ".glb"}:
        raise ValueError("Select an existing STL or GLB file in the project")
    if output.suffix.lower() != ".png":
        raise ValueError("Choose a PNG output path")
    if output.exists():
        raise ValueError(f"Preview output already exists: {output}")
    if blender is None:
        raise ValueError("Install Blender or supply its executable with --blender")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".3d-preview-", dir=output.parent) as temp:
        draft = Path(temp) / "preview.png"
        result = subprocess.run(
            [str(blender), "--background", "--factory-startup", "--disable-autoexec",
             "--threads", "2", "--python-exit-code", "1", "--python", str(RENDERER),
             "--", str(model), str(draft), "--view", args.view, "--size", str(args.size)],
            cwd=project, capture_output=True, encoding="utf-8", errors="replace", timeout=180,
        )
        if result.returncode or not draft.is_file():
            details = "\n".join((result.stderr + "\n" + result.stdout).strip().splitlines()[-12:])
            raise ValueError(f"Blender did not produce the preview.\n{details}")
        with draft.open("rb") as source:
            if source.read(8) != b"\x89PNG\r\n\x1a\n":
                raise ValueError("Blender did not produce a PNG")
            source.seek(0)
            target = output.open("xb")
            try:
                with target:
                    shutil.copyfileobj(source, target)
            except BaseException:
                output.unlink(missing_ok=True)
                raise
    return {"project": str(project), "model": str(model), "preview": str(output), "blender": str(blender)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="Selected local project folder")
    parser.add_argument("--blender", type=Path, help="Path to the Blender executable")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Report project paths and installed 3D backends")
    doctor.add_argument("--verify", action="store_true", help="Run a small offline operation on available backends")
    doctor.add_argument("--models", type=Path, help="Directory with Depth Anything V2 and SAM 2 checkpoints")
    preview = commands.add_parser("preview", help="Render a project STL or GLB to a new PNG")
    preview.add_argument("model", type=Path)
    preview.add_argument("output", type=Path)
    preview.add_argument("--view", choices=("iso", "front", "side", "top"), default="iso")
    preview.add_argument("--size", type=int, default=720)
    args = parser.parse_args()

    try:
        project = args.project.expanduser().resolve()
        if not project.is_dir():
            raise ValueError(f"Project folder does not exist: {project}")
        blender = find_blender(args.blender)
        if args.command == "doctor":
            model_directory = (project / args.models.expanduser()).resolve() if args.models is not None else None
            if model_directory is not None and not model_directory.is_dir():
                raise ValueError(f"Model directory does not exist: {model_directory}")
            result = {"project": str(project), "platform": platform.system(),
                      "python": sys.executable, "python_version": platform.python_version(),
                      "blender": str(blender) if blender is not None else None,
                      "model_directory": str(model_directory) if model_directory is not None else None,
                      "stack": runtime_stack(blender, args.verify, model_directory)}
        else:
            if not 128 <= args.size <= 2048:
                raise ValueError("Preview size must be between 128 and 2048 pixels")
            result = render_preview(project, blender, args)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
