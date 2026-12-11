"""Find locally usable tools for a modeling task and optionally exercise each candidate."""

from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


# A probe has fixed commands and no dependency on a user-supplied expression.
# Probes run in a private temporary directory and produce tiny representative outputs.
PROBES = {
    "step": {
        "CadQuery": (("cadquery",), None, """
import cadquery as cq
part = cq.Workplane("XY").box(1, 2, 3)
cq.exporters.export(part, "sample.step")
loaded = cq.importers.importStep("sample.step").val()
if not loaded.isValid() or abs(loaded.Volume() - 6) > 1e-6:
    raise RuntimeError("STEP round-trip failed")
"""),
        "build123d": (("build123d",), None, """
from build123d import Box, export_step, import_step
export_step(Box(1, 2, 3), "sample.step")
if abs(import_step("sample.step").volume - 6) > 1e-6:
    raise RuntimeError("STEP round-trip failed")
"""),
    },
    "mesh-check": {
        "NumPy": (("numpy",), None, """
import numpy as np
triangle = np.array([[0,0,0],[1,0,0],[0,1,0]], dtype=float)
assert np.allclose(np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0]), [0,0,1])
"""),
        "trimesh": (("trimesh",), None, """
import trimesh
assert trimesh.creation.box().is_watertight
"""),
    },
    "self-intersection": {
        "Open3D": (("open3d",), None, """
import open3d as o3d
assert not o3d.geometry.TriangleMesh.create_box().is_self_intersecting()
"""),
    },
    "color-3mf": {
        "lib3mf + NumPy": (("lib3mf", "numpy"), None, """
import numpy as np
import lib3mf
w = lib3mf.get_wrapper()
m = w.CreateModel()
mesh = m.AddMeshObject()
mesh.SetGeometry([lib3mf.Position(p) for p in [(0,0,0),(1,0,0),(0,1,0),(0,0,1)]],
                 [lib3mf.Triangle(f) for f in [(0,2,1),(0,1,3),(0,3,2),(1,2,3)]])
palette = m.AddBaseMaterialGroup()
red = palette.AddMaterial("red", w.RGBAToColor(255,0,0,255))
mesh.SetObjectLevelProperty(palette.GetResourceID(), red)
m.AddBuildItem(mesh, w.GetIdentityTransform())
m.QueryWriter("3mf").WriteToFile("sample.3mf")
restored = w.CreateModel()
restored.QueryReader("3mf").ReadFromFile("sample.3mf")
meshes = restored.GetMeshObjects()
assert meshes.MoveNext()
group, index, present = meshes.GetCurrentMeshObject().GetObjectLevelProperty()
assert present and restored.GetBaseMaterialGroupByID(group).GetDisplayColor(index).Red == 255
"""),
    },
    "preview": {
        "Blender": ((), "blender", None),
    },
    "scad-stl": {
        "OpenSCAD": ((), "openscad", None),
    },
}


def available_module(name):
    try:
        return find_spec(name) is not None
    except (ValueError, ImportError):
        return False


def exercise(directory, executable, source):
    if source is not None:
        command = [sys.executable, "-c", source]
    elif Path(executable).stem.lower() == "blender":
        renderer = Path(__file__).with_name("render_checkpoint.py").resolve()
        # A tiny known-good ASCII STL exercises the same renderer as real checkpoints.
        (directory / "sample.stl").write_text(
            "solid sample\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\n"
            "vertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid sample\n"
        )
        command = [executable, "-b", "--factory-startup", "--threads", "1",
                   "--python-exit-code", "1", "--python", str(renderer), "--",
                   "sample.stl", "sample.png", "--size", "128"]
    else:
        (directory / "sample.scad").write_text("cube([1, 2, 3]);\n")
        command = [executable, "--export-format", "binstl", "-o", "sample.stl", "sample.scad"]
    result = subprocess.run(command, cwd=directory, capture_output=True, text=True,
                            errors="replace", timeout=45)
    if result.returncode:
        lines = (result.stderr or result.stdout).strip().splitlines()
        raise RuntimeError(lines[-1][:240] if lines else f"Process exited with {result.returncode}")
    if source is None:
        filename = "sample.png" if Path(executable).stem.lower() == "blender" else "sample.stl"
        if not (directory / filename).is_file() or (directory / filename).stat().st_size == 0:
            raise RuntimeError(f"No {filename} was generated")


def discover(task, verify=False):
    candidates = []
    selected = None
    for name, (modules, cli, probe) in PROBES[task].items():
        executable = shutil.which(cli) if cli else None
        missing = [module for module in modules if not available_module(module)]
        if cli and executable is None:
            missing.append(cli)
        row = {"tool": name, "status": "missing" if missing else "detected"}
        if missing:
            row["missing"] = missing
        elif verify and selected is None:
            try:
                with tempfile.TemporaryDirectory() as work:
                    exercise(Path(work), executable, probe)
                row["status"] = "verified"
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
                row.update(status="failed", reason=str(error))
        if selected is None and row["status"] in ("detected", "verified"):
            selected = name
        candidates.append(row)
    return {"task": task, "selected": selected, "candidates": candidates}


def find_library(term, online=False):
    """Report module discovery, distribution metadata, and optional exact PyPI project data."""
    from importlib.metadata import PackageNotFoundError, version
    import re

    if not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9_.-]*[A-Za-z0-9])?", term):
        raise ValueError("Provide one Python module or PyPI project name")
    aliases = {"pillow": ("Pillow", "PIL"), "pil": ("Pillow", "PIL"),
               "cadquery-ocp": ("cadquery-ocp", "OCP"), "ocp": ("cadquery-ocp", "OCP")}
    for package in ("cadquery", "build123d", "numpy", "lib3mf", "open3d", "trimesh", "manifold3d"):
        aliases[package] = (package, package)
    project, module = aliases.get(term.casefold().replace("_", "-"), (term, term.replace("-", "_")))
    report = {"project": project, "module_candidate": module}
    # Restrict the fast module check to top-level names. Looking up dotted modules
    # can import their parent and defeat the lightweight detection.
    report["module_detected"] = available_module(module) if module.isidentifier() else None
    try:
        report["installed_version"] = version(project)
    except PackageNotFoundError:
        report["installed_version"] = None
    if online:
        import json
        from urllib.error import HTTPError, URLError
        from urllib.request import urlopen
        url = f"https://pypi.org/pypi/{project}/json"
        try:
            with urlopen(url, timeout=8) as response:
                info = json.load(response)["info"]
            report["pypi"] = {"status": "found", "url": info["package_url"],
                              "version": info["version"], "requires_python": info.get("requires_python")}
        except HTTPError as error:
            report["pypi"] = {"status": "not_found" if error.code == 404 else "unavailable",
                              "http_status": error.code}
        except (URLError, OSError, ValueError, KeyError) as error:
            report["pypi"] = {"status": "unavailable", "reason": str(error)}
    return report
