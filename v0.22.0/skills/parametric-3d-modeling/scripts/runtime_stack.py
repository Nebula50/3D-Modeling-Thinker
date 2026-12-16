"""Detect the optional vision, photogrammetry and CAD backends on the active host."""

from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


PYTHON_BACKENDS = {
    "OpenCV": ("cv2", ("opencv-python", "opencv-python-headless", "opencv-contrib-python",
                       "opencv-contrib-python-headless"), "Canny edge extraction on a synthetic image", """
import cv2, numpy as np
image = np.zeros((32, 32), dtype=np.uint8)
image[:, 16:] = 255
assert np.count_nonzero(cv2.Canny(image, 50, 150)) == 32
print(cv2.__version__)
"""),
    "PyCOLMAP": ("pycolmap", ("pycolmap", "pycolmap-cuda"), "Perspective projection with a COLMAP camera", """
import numpy as np, pycolmap
camera = pycolmap.Camera(model="SIMPLE_PINHOLE", width=100, height=100, params=[75, 50, 50])
assert np.allclose(camera.img_from_cam([0.1, 0.2, 1.0]), [57.5, 65.0])
print(pycolmap.__version__)
"""),
    "PyTorch3D": ("pytorch3d", ("pytorch3d",), "Nearest-neighbor geometry through the native extension", """
import torch, pytorch3d
from pytorch3d.ops import knn_points
source = torch.tensor([[[0.0, 0.0, 0.0]]])
target = torch.tensor([[[3.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
assert knn_points(source, target, K=1).idx.item() == 1
print(pytorch3d.__version__)
"""),
    "OpenCASCADE": ("OCP", ("cadquery-ocp", "cadquery-ocp-novtk", "ocp"),
                    "Create and validate a 1 × 2 × 3 CAD solid", """
import OCP
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.GProp import GProp_GProps
shape = BRepPrimAPI_MakeBox(1.0, 2.0, 3.0).Shape()
properties = GProp_GProps()
BRepGProp.VolumeProperties_s(shape, properties)
assert BRepCheck_Analyzer(shape).IsValid() and abs(properties.Mass() - 6.0) < 1e-8
print(OCP.__version__)
"""),
    "Open3D": ("open3d", ("open3d", "open3d-cpu"), "Create and inspect a closed triangle mesh", """
import open3d as o3d
mesh = o3d.geometry.TriangleMesh.create_box(width=1, height=2, depth=3)
assert mesh.is_watertight() and len(mesh.triangles) == 12
print(o3d.__version__)
"""),
    "PyTorch": ("torch", ("torch",), "CPU tensor sum and CUDA availability", """
import json, torch
assert torch.tensor([1, 2, 3], device="cpu").sum().item() == 6
print(json.dumps({"version": torch.__version__, "cuda_available": torch.cuda.is_available()}))
"""),
    "ONNX Runtime": ("onnxruntime", ("onnxruntime", "onnxruntime-gpu", "onnxruntime-directml"),
                     "Load ONNX Runtime and enumerate execution providers", """
import json, onnxruntime as ort
providers = ort.get_available_providers()
assert "CPUExecutionProvider" in providers
print(json.dumps({"version": ort.__version__, "providers": providers}))
"""),
}

MODEL_FILES = {
    "Depth Anything V2": ("depth-anything-v2-small.onnx",),
    "SAM 2": ("sam2/vision_encoder_quantized.onnx", "sam2/vision_encoder_quantized.onnx_data",
              "sam2/prompt_encoder_mask_decoder_quantized.onnx",
              "sam2/prompt_encoder_mask_decoder_quantized.onnx_data"),
}

OPENMVS_TOOLS = ("InterfaceCOLMAP", "DensifyPointCloud", "ReconstructMesh", "TextureMesh")


def distribution_version(names):
    for name in names:
        try:
            return version(name)
        except PackageNotFoundError:
            continue
    return None


def probe(command, *, timeout=45):
    try:
        with tempfile.TemporaryDirectory(prefix="3d-runtime-check-") as temp:
            return subprocess.run(command, cwd=temp, capture_output=True, encoding="utf-8",
                                  errors="replace", timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        return str(error)


def probe_result(report, result, *, accepted=None):
    if isinstance(result, str):
        report.update(status="failed", detail=result)
        return
    log = (result.stdout + "\n" + result.stderr).strip()
    okay = result.returncode == 0 if accepted is None else accepted(result.returncode, log)
    report.update(status="verified" if okay else "failed")
    if okay:
        return result.stdout.strip()
    report["detail"] = "\n".join(log.splitlines()[-4:])[-800:] or f"Exit code {result.returncode}"


def python_backends(verify):
    reports = {}
    for name, (module, distributions, check, source) in PYTHON_BACKENDS.items():
        present = find_spec(module) is not None
        report = {"status": "installed" if present else "not_found", "module": module,
                  "version": distribution_version(distributions) if present else None}
        reports[name] = report
        if not (verify and present):
            continue
        report["operation"] = check
        log = probe_result(report, probe([sys.executable, "-c", source]))
        if log:
            last_line = log.splitlines()[-1].strip()
            if name in {"PyTorch", "ONNX Runtime"}:
                report.update(json.loads(last_line))
            else:
                report["version"] = last_line
    return reports


def runtime_stack(blender: Path | None, verify=False, model_directory: Path | None = None):
    reports = python_backends(verify)
    onnx_status = reports["ONNX Runtime"]["status"]
    for name, filenames in MODEL_FILES.items():
        present = [] if model_directory is None else [
            filename for filename in filenames
            if (model_directory / filename).is_file() and (model_directory / filename).stat().st_size
        ]
        checkpoint = "not_checked"
        if model_directory is not None:
            checkpoint = "present" if len(present) == len(filenames) else "missing"
        status = "runtime_missing" if onnx_status in {"not_found", "failed"} else "model_required"
        if status == "model_required" and checkpoint == "present":
            status = "assets_present"
        reports[name] = {"status": status, "backend": "ONNX Runtime", "checkpoint": checkpoint,
                         "missing_files": [item for item in filenames if item not in present] if model_directory else None,
                         "inference_tested": False}

    colmap = shutil.which("colmap")
    reports["COLMAP CLI"] = {"status": "installed" if colmap else "not_found", "path": colmap}
    if verify and colmap:
        reports["COLMAP CLI"]["operation"] = "Read command help"
        probe_result(reports["COLMAP CLI"], probe([colmap, "-h"]))

    commands = {name: shutil.which(name) for name in OPENMVS_TOOLS}
    openmvs = reports["OpenMVS"] = {"status": "not_found", "commands": commands}
    if any(commands.values()):
        openmvs["status"] = "installed" if all(commands.values()) else "partial_installation"
    if verify and all(commands.values()):
        checks = {}
        openmvs["operation"] = "Read the photogrammetry commands' help"
        openmvs["checks"] = checks
        for name, tool in commands.items():
            check = checks[name] = {}
            log = probe_result(check, probe([tool, "--help"]),
                               accepted=lambda status, lines: status in (0, 1) and "--input-file" in lines)
            if log:
                check["banner"] = log.splitlines()[0].strip()
        openmvs["status"] = "verified" if all(check["status"] == "verified" for check in checks.values()) else "failed"

    report = reports["Blender"] = {"status": "installed" if blender else "not_found",
                                  "path": str(blender) if blender else None}
    if verify and blender:
        report["operation"] = "Create a cube via headless Blender Python"
        source = ("import bpy; bpy.ops.mesh.primitive_cube_add(); "
                  "assert len(bpy.context.object.data.polygons) == 6; "
                  "print('BLENDER_VERSION=' + bpy.app.version_string)")
        log = probe_result(report, probe([str(blender), "--background", "--factory-startup",
                                          "--disable-autoexec", "--threads", "2", "--python-exit-code", "1",
                                          "--python-expr", source]))
        if log:
            report["version"] = next((line.partition("=")[2] for line in log.splitlines()
                                      if line.startswith("BLENDER_VERSION=")), None)
    return reports
