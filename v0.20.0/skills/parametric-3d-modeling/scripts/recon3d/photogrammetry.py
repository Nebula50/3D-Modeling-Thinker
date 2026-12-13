"""Interoperate with COLMAP sparse cameras and run optional CPU structure from motion."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from . import util
from .camera import Camera


@dataclass
class ImagePose:
    name: str
    camera: Camera
    observations: np.ndarray


def _intrinsics(model, params):
    """Convert compatible COLMAP camera models without discarding lens terms."""
    p = tuple(map(float, params))
    lengths = {"SIMPLE_PINHOLE": 3, "PINHOLE": 4, "SIMPLE_RADIAL": 4, "RADIAL": 5, "OPENCV": 8}
    if model not in lengths:
        raise ValueError(f"{model} is not compatible with RECON3D. Undistort the COLMAP model first")
    if len(p) != lengths[model] or not np.isfinite(p).all():
        raise ValueError(f"Invalid intrinsics for COLMAP {model}")
    if model in {"PINHOLE", "OPENCV"}:
        fx, fy, cx, cy = p[:4]
    else:
        fx, cx, cy = p[:3]
        fy = fx
    dist = {
        "SIMPLE_RADIAL": (*p[3:], 0., 0., 0.),
        "RADIAL": (*p[3:], 0., 0.),
        "OPENCV": p[4:],
    }.get(model)
    return [[fx, 0., cx], [0., fy, cy], [0., 0., 1.]], dist


def _data_lines(path, keep_empty=False):
    with path.open(encoding="utf-8-sig") as source:
        for line in source:
            clean = line.strip()
            if not clean.startswith("#") and (clean or keep_empty):
                yield clean


def _read_text(folder):
    cameras = {}
    for line in _data_lines(folder / "cameras.txt"):
        identifier, model, width, height, *params = line.split()
        cameras[int(identifier)] = (model, (int(width), int(height)), params)
    records = []
    lines = iter(_data_lines(folder / "images.txt", keep_empty=True))
    for line in lines:
        if not line:
            continue
        _, qw, qx, qy, qz, tx, ty, tz, camera_id, name = line.split(maxsplit=9)
        coords = next(lines, None)
        if coords is None:
            raise ValueError(f"Missing COLMAP image observations for {name}")
        model, size, params = cameras[int(camera_id)]
        K, dist = _intrinsics(model, params)
        R = Rotation.from_quat([float(qx), float(qy), float(qz), float(qw)]).as_matrix()
        camera = Camera(K, R, [float(tx), float(ty), float(tz)], size, name=name, dist=dist)
        observations = []
        values = coords.split()
        if len(values) % 3:
            raise ValueError(f"Incomplete COLMAP point observation for {name}")
        for x, y, identifier in zip(values[::3], values[1::3], values[2::3]):
            point_id = int(identifier)
            if point_id >= 0:
                observations.append((float(x), float(y), point_id))
        records.append(ImagePose(name, camera, np.asarray(observations, float).reshape(-1, 3)))

    rows = []
    points_file = folder / "points3D.txt"
    if points_file.is_file():
        for line in _data_lines(points_file):
            identifier, x, y, z, red, green, blue, error, *track = line.split()
            rows.append((int(identifier), [float(x), float(y), float(z)],
                         [int(red), int(green), int(blue)], float(error), len(track) // 2))
    return records, rows


def _read_binary(folder):
    colmap = util.optional("pycolmap")
    if colmap is None:
        raise ValueError("A binary COLMAP model needs PyCOLMAP. COLMAP text export is also supported")
    reconstruction = colmap.Reconstruction(folder)
    records = []
    for identifier in reconstruction.reg_image_ids():
        image = reconstruction.image(identifier)
        intrinsic = reconstruction.camera(image.camera_id)
        K, dist = _intrinsics(intrinsic.model.name, intrinsic.params)
        transform = image.cam_from_world()
        camera = Camera(K, transform.rotation.matrix(), transform.translation,
                        (intrinsic.width, intrinsic.height), name=image.name, dist=dist)
        points = np.asarray([(point.x, point.y, point.point3D_id) for point in image.points2D
                             if point.has_point3D()], float).reshape(-1, 3)
        records.append(ImagePose(image.name, camera, points))

    rows = [(identifier, point.xyz, point.color, point.error, len(point.track.elements))
            for identifier, point in reconstruction.points3D.items()]
    return records, rows


def _image_path(root, record):
    name = Path(record.name)
    path = (root / name).resolve()
    if name.is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"COLMAP image is missing or outside its image directory: {record.name}")
    image = util.pil()
    if image is not None:
        with image.open(path) as file:
            if file.size != record.camera.size:
                raise ValueError(f"{record.name} has size {file.size}, expected {record.camera.size}")
            if file.getexif().get(274, 1) != 1:
                raise ValueError(f"Normalize EXIF orientation for {record.name} before using COLMAP")
    return path


def _reference(path, output_dir):
    try:
        return os.path.relpath(path, output_dir)
    except ValueError:  # Paths on separate Windows volumes require absolute paths.
        return str(path)


def _template_views(template, root, by_path, output_dir):
    if template is None:
        return {}, [({"photo": _reference(path, output_dir)}, record)
                    for path, record in sorted(by_path.items())]
    config = json.loads(template.read_text(encoding="utf-8"))
    project_root = template.parent.resolve()
    def rebase(container, keys):
        for key in keys:
            if container.get(key):
                path = (project_root / container[key]).resolve()
                container[key] = _reference(path, output_dir)

    jobs = []
    for item in config["views"]:
        image_path = (project_root / item["photo"]).resolve()
        record = by_path.get(image_path)
        if record is None:
            raise ValueError(f"{item['photo']} has no registered COLMAP pose below {root}")
        rebase(item, ("photo", "mask", "confidence"))
        rebase(item.get("parts") or {}, ("labels", "model"))
        rebase(item.get("depth") or {}, ("array", "model"))
        item.pop("landmarks", None)  # The imported camera is already calibrated.
        jobs.append((item, record))
    rebase(config, ("mesh", "surface"))
    for seam in config.get("seams", {}).values():
        rebase(seam, ("surface",))
    return config, jobs


def _foreground_ids(jobs, output_dir):
    """Keep 3D points observed in two or more masks and never marked background."""
    counts = {}
    outside = set()
    for item, image in jobs:
        path = item.get("mask")
        if not path or not len(image.observations):
            continue
        path = (output_dir / path).resolve()
        if path.suffix.lower() == ".npy":
            data = np.load(path, allow_pickle=False)
        elif util.pil() is not None:
            with util.pil().open(path) as file:
                data = np.asarray(file)
        else:
            raise ValueError("Use .npy foreground masks or install Pillow")
        if data.ndim == 3 and data.shape[2] >= 3 and np.array_equal(data[..., 0], data[..., 1]) and np.array_equal(
                data[..., 0], data[..., 2]):
            data = data[..., 0]
        if data.shape != image.camera.size[::-1]:
            raise ValueError(f"Mask size does not match COLMAP image {image.name}")
        obs = image.observations
        valid = (np.isfinite(obs).all(axis=1) & (obs[:, 0] >= 0) & (obs[:, 0] < data.shape[1])
                 & (obs[:, 1] >= 0) & (obs[:, 1] < data.shape[0]))
        x, y, identifiers = obs[valid].T.astype(np.int64)
        inside = data[y, x] > 0
        outside.update(identifiers[~inside].tolist())
        for identifier in np.unique(identifiers[inside]):
            counts[identifier] = counts.get(identifier, 0) + 1
    return {identifier for identifier, n in counts.items() if n >= 2 and identifier not in outside}


def import_colmap(model, image_root, output, *, template=None, mm_per_unit=None):
    """Write a RECON3D project and sparse observations from a COLMAP model."""
    model, image_root, output = (Path(path).resolve() for path in (model, image_root, output))
    template = None if template is None else Path(template).resolve()
    if output.exists():
        raise ValueError("Select a new COLMAP import output directory")
    if mm_per_unit is not None and (not np.isfinite(mm_per_unit) or mm_per_unit <= 0):
        raise ValueError("mm_per_unit must be positive finite")
    if (model / "cameras.txt").is_file() and (model / "images.txt").is_file():
        records, rows = _read_text(model)
    elif (model / "cameras.bin").is_file() and (model / "images.bin").is_file():
        records, rows = _read_binary(model)
    else:
        raise ValueError("Provide the COLMAP sparse directory containing cameras and images")
    by_path = {_image_path(image_root, record): record for record in records}
    if len(by_path) != len(records):
        raise ValueError("The COLMAP model has duplicate image paths")
    config, jobs = _template_views(template, image_root, by_path, output)
    if not 1 <= len(jobs) <= 12:
        raise ValueError("RECON3D accepts 1–12 registered views. Select a subset with a project template")
    if len({record.name for _, record in jobs}) != len(jobs):
        raise ValueError("Select each registered photograph once")
    if mm_per_unit is None and (config.get("scene_units") == "mm" or
                                any((item.get("depth") or {}).get("measured") for item, _ in jobs)):
        raise ValueError("A metric project or measured depth requires known --mm-per-unit for this COLMAP model")

    scale = 1.0 if mm_per_unit is None else mm_per_unit
    for item, pose in jobs:
        camera = pose.camera.to_dict()
        camera["t"] = (pose.camera.t * scale).tolist()
        item["camera"] = camera
    config["scene_units"] = "relative" if mm_per_unit is None else "mm"
    config["views"] = [item for item, _ in jobs]
    identifiers = np.asarray([row[0] for row in rows], np.int64)
    xyz = np.asarray([row[1] for row in rows], float).reshape(-1, 3) * scale
    rgb = np.asarray([row[2] for row in rows], np.uint8).reshape(-1, 3)
    error = np.asarray([row[3] for row in rows])
    lengths = np.asarray([row[4] for row in rows], np.int32)
    supported = _foreground_ids(jobs, output)
    foreground = np.isin(identifiers, list(supported)) & np.isfinite(xyz).all(axis=1)
    bounds_estimated = False
    if "bounds" not in config and foreground.sum() >= 15:
        lo, hi = np.quantile(xyz[foreground], [.025, .975], axis=0)
        extent = (hi - lo).max()
        if extent > 0:
            padding = np.maximum(.25 * (hi - lo), .10 * extent)
            config["bounds"] = [(lo - padding).tolist(), (hi + padding).tolist()]
            bounds_estimated = True
    stats = {"registered_images": len(records), "selected_views": len(jobs), "points": len(xyz),
             "foreground_points_with_multiple_masks": int(foreground.sum()),
             "bounds_estimated_from_masked_tracks": bounds_estimated, "scene_units": config["scene_units"],
             "model_unit_to_mm": mm_per_unit, "mean_colmap_reprojection_error_px":
                 float(error[np.isfinite(error) & (error >= 0)].mean())
                 if np.any(np.isfinite(error) & (error >= 0)) else None}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        draft = Path(temp) / "colmap-import"
        draft.mkdir()
        (draft / "project.json").write_text(util.dumps(config), encoding="utf-8")
        (draft / "import-report.json").write_text(util.dumps(stats), encoding="utf-8")
        np.savez_compressed(draft / "sparse-points.npz", xyz=xyz, rgb=rgb, point_id=identifiers,
                            reprojection_px=error, track_length=lengths, foreground=foreground)
        draft.rename(output)
    return stats


def run_colmap(image_root, output, *, max_image_size=1600, threads=2):
    """Estimate sparse poses and independent intrinsics with PyCOLMAP on CPU."""
    colmap = util.optional("pycolmap")
    if colmap is None:
        raise ValueError("COLMAP reconstruction needs a compatible PyCOLMAP wheel")
    image_root, output = (Path(path).resolve() for path in (image_root, output))
    if not image_root.is_dir() or output.exists():
        raise ValueError("Supply the photo directory and a new COLMAP output directory")
    if not 256 <= max_image_size <= 4096 or not 1 <= threads <= 32:
        raise ValueError("Choose max_image_size from 256–4096 and 1–32 threads")
    names = sorted(str(path.relative_to(image_root).as_posix()) for path in image_root.rglob("*")
                   if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"})
    if not 2 <= len(names) <= 200:
        raise ValueError("Provide between 2 and 200 overlapping images for CPU COLMAP")
    image = util.pil()
    if image is not None:
        for name in names:
            with image.open(image_root / name) as file:
                if file.getexif().get(274, 1) != 1:
                    raise ValueError(f"Normalize EXIF orientation for {name} before using COLMAP")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        draft = Path(temp) / "colmap"
        draft.mkdir()
        database = draft / "features.db"
        sparse = draft / "sparse"
        sparse.mkdir()
        extraction = colmap.FeatureExtractionOptions()
        extraction.max_image_size = max_image_size
        extraction.num_threads = threads
        matching = colmap.FeatureMatchingOptions()
        matching.num_threads = threads
        mapping = colmap.IncrementalPipelineOptions()
        mapping.num_threads = threads
        mapping.ba_use_gpu = False
        mapping.min_model_size = 2
        try:
            colmap.extract_features(database, image_root, image_names=names,
                                    camera_mode=colmap.CameraMode.PER_IMAGE,
                                    extraction_options=extraction, device=colmap.Device.cpu)
            colmap.match_exhaustive(database, matching_options=matching, device=colmap.Device.cpu)
            components = colmap.incremental_mapping(database, image_root, sparse, options=mapping)
        except RuntimeError as error:
            raise ValueError(f"COLMAP CPU reconstruction failed: {error}") from error
        if not components:
            raise ValueError("COLMAP could not register any overlapping photo set")
        best = max(components.values(), key=lambda model: (model.num_reg_images(), model.num_points3D()))
        if best.num_reg_images() < 2:
            raise ValueError("COLMAP needs at least two registered photos to recover an object")
        model = draft / "model"
        model.mkdir()
        best.write_text(model)
        report = {"backend": f"PyCOLMAP {colmap.__version__}", "device": "cpu",
                  "registered_images": best.num_reg_images(), "input_images": len(names),
                  "sparse_points": best.num_points3D(), "components": len(components),
                  "model": "model"}
        (draft / "colmap-report.json").write_text(util.dumps(report), encoding="utf-8")
        draft.rename(output)
    return report


def run_openmvs(model, image_root, output, *, densify=False, threads=2, timeout_s=900):
    """Undistort a COLMAP scene and build an OpenMVS project, optionally densifying it."""
    colmap = util.optional("pycolmap")
    if colmap is None:
        raise ValueError("OpenMVS scene preparation requires PyCOLMAP for image undistortion")
    interface = shutil.which("InterfaceCOLMAP")
    densifier = shutil.which("DensifyPointCloud") if densify else None
    if interface is None or (densify and densifier is None):
        raise ValueError("The required OpenMVS executables must be available on PATH")
    model, image_root, output = (Path(path).resolve() for path in (model, image_root, output))
    if not model.is_dir() or not image_root.is_dir() or output.exists():
        raise ValueError("Supply the COLMAP model, photo directory and a new OpenMVS output directory")
    if not 1 <= threads <= 32 or not 1 <= timeout_s <= 3600:
        raise ValueError("Choose 1–32 threads and a timeout from 1–3600 seconds")

    def execute(program, args, folder):
        try:
            completed = subprocess.run([program, *args], cwd=folder, text=True, capture_output=True,
                                       encoding="utf-8", errors="replace", timeout=timeout_s, check=True)
        except subprocess.CalledProcessError as error:
            detail = "\n".join((error.stdout + "\n" + error.stderr).splitlines()[-12:])
            raise ValueError(f"{Path(program).name} failed: {detail}") from error
        except subprocess.TimeoutExpired as error:
            raise ValueError(f"{Path(program).name} timed out after {timeout_s} s") from error
        return completed.stdout

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        draft = Path(temp) / "openmvs"
        draft.mkdir()
        try:
            colmap.undistort_images(draft, model, image_root, num_threads=threads)
        except RuntimeError as error:
            raise ValueError(f"COLMAP could not prepare undistorted images: {error}") from error
        options = ["--max-threads", str(threads)]
        message = execute(interface, ["-i", ".", "-o", "scene.mvs", "--image-folder", "images", *options],
                          draft)
        if not (draft / "scene.mvs").is_file():
            raise ValueError("OpenMVS did not produce the sparse scene")
        report = {"backend": message.splitlines()[0] if message else Path(interface).name,
                  "sparse_scene": "scene.mvs", "dense_scene": None, "dense_cloud": None,
                  "scene_units": "relative"}
        if densify:
            execute(densifier, ["-i", "scene.mvs", "-o", "dense.mvs", *options], draft)
            if not all((draft / name).is_file() for name in ("dense.mvs", "dense.ply")):
                raise ValueError("OpenMVS did not produce a dense scene and cloud")
            report.update(dense_scene="dense.mvs", dense_cloud="dense.ply")
        (draft / "openmvs-report.json").write_text(util.dumps(report), encoding="utf-8")
        draft.rename(output)
    return report
