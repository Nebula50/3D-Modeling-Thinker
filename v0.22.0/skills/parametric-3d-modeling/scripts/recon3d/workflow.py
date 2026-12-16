"""Reference-photo reconstruction workflow and reproducible export."""

import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial import cKDTree

from dimensional_precision import DEFAULT_PRECISION_MM, precision_mm

from . import backends, features, segment, util
from .camera import Camera, fit_camera
from .joinery import split_for_bed, split_with_dowels
from .mesh import PROV_NAMES, load_mesh, save_mesh, write_3mf
from .multiview import (disparity_depth, register_view, rotate_image_rays, stereo_disparity,
                        stereo_rectification, triangulate, two_view_pose)
from .dimensions import audit_dimensions, dimension_spec, scale_target
from .optimize import PhotoTracks, SurfaceLandmarks, View, detect_editable_vertices, global_fit, refine
from .printing import close_small_holes, print_report, split_closed_parts
from .render import preview_camera, rasterize, shade
from .volume import reconstruct_volume


def _read_map(path):
    if path.suffix.lower() == ".npy":
        data = np.load(path, allow_pickle=False)
    elif util.pil() is not None:
        with util.pil().open(path) as image:
            data = np.asarray(image)
        if data.ndim == 3 and np.array_equal(data[..., 0], data[..., 1]) and np.array_equal(
                data[..., 0], data[..., 2]):
            data = data[..., 0]
    else:
        raise ValueError("Use NumPy maps or install Pillow to read image masks")
    if data.ndim != 2:
        raise ValueError(f"{path.name} must be a scalar mask, label, confidence or depth map")
    return data


def _intrinsics(spec, size, focal_px=None):
    if spec is not None:
        return np.asarray(spec, float)
    w, h = size
    focal = focal_px if focal_px else .5 * w / np.tan(np.deg2rad(55 / 2))
    return np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]])


def _prepare_view(item, root, limit, index):
    image = segment.rgb8(util.load_image(root / item["photo"]))
    raw_size = image.shape[:2][::-1]
    ratio = min(1., limit / max(raw_size))
    size = tuple(max(8, round(x * ratio)) for x in raw_size)
    name = item.get("name", f"view-{index + 1}")
    camera_spec = item.get("camera")
    camera = Camera(**{"size": raw_size, "name": name, **camera_spec}) if camera_spec else None
    if camera is not None and camera.size != raw_size:
        raise ValueError(f"{name}: camera size must match the EXIF-oriented photo")
    cal = item.get("landmarks")
    calibration_error = None
    if cal:
        camera, calibration_error = fit_camera(cal["world"], cal["pixels"], raw_size,
                                               initial=camera, refine_focal=cal.get("refine_focal", False))
        camera.name = name
    distortion = item.get("dist")
    exif_focal = None if item.get("K") is not None else util.exif_focal_px(root / item["photo"], raw_size)
    K = _intrinsics(item.get("K"), raw_size, exif_focal)
    tested = camera or Camera(K, size=raw_size, name=name, dist=distortion)
    test_small = tested.scaled(size)
    rgb = test_small.rectify(backends.resize(image, size[::-1]))
    def read(key, order=0):
        data = _read_map(root / key)
        if data.shape != raw_size[::-1]:
            raise ValueError(f"{name}: map dimensions must match the EXIF-oriented photo")
        return test_small.rectify(backends.resize(data, size[::-1], order), order)
    if item.get("mask"):
        mask = read(item["mask"]) > 0
    else:
        mask = segment.foreground_mask(rgb, method=item.get("foreground", "auto"))
    if not np.any(mask) or mask.all():
        raise ValueError(f"{name}: foreground mask must distinguish the object from the background")
    conf = segment.reflection_confidence(rgb, mask)
    if item.get("confidence"):
        user_conf = read(item["confidence"], order=1).astype(float)
        if not np.isfinite(user_conf).all() or user_conf.min() < 0:
            raise ValueError(f"{name}: confidence must be finite and nonnegative")
        conf *= np.clip(user_conf / (255 if user_conf.max() > 1 else 1), 0, 1)
    parts = {}
    if item.get("parts"):
        spec = item["parts"]
        if "labels" in spec:
            label = read(spec["labels"])
        else:
            label = backends.model_labels(rgb, root / spec["model"], **spec.get("inference", {}))
        for part, value in spec["face_to_label"].items():
            region = (label == value) & mask
            if region.any():
                parts[int(part)] = region
    depth, metric_depth = None, False
    if item.get("depth"):
        source = item["depth"]
        if not isinstance(source, dict) or type(source.get("measured", False)) is not bool:
            raise ValueError(f"{name}: depth requires a configuration and a boolean measured flag")
        if "array" in source:
            depth = read(source["array"]).astype(float)
            depth = depth * source.get("scale", 1) + source.get("offset", 0)
            metric_depth = bool(source.get("measured", False))
        else:
            depth = backends.model_depth(rgb, root / source["model"], source["scale"],
                                         source.get("offset", 0), source.get("inverse", False),
                                         **source.get("inference", {}))
        depth[~np.isfinite(depth) | ~mask | (depth <= 0)] = np.nan
        if not np.isfinite(depth).any():
            raise ValueError(f"{name}: no valid depth overlaps the foreground")
    landmarks = None
    if item.get("surface_landmarks"):
        entries = item["surface_landmarks"]
        faces = np.array([anchor["face"] for anchor in entries])
        bary = np.array([anchor["bary"] for anchor in entries], float)
        pixels = np.array([anchor["pixel"] for anchor in entries], float)
        weights = np.array([anchor.get("weight", 1) for anchor in entries], float)
        if (pixels.shape != (len(entries), 2) or not np.isfinite(pixels).all()
                or np.any((pixels < 0) | (pixels >= np.array(raw_size)))):
            raise ValueError(f"{name}: surface landmark pixels must lie inside the original photo")
        if tested.dist is not None:
            world = tested.unproject(*pixels.T, 1)
            pixels = test_small.pinhole().project(world)[0]
        else:
            pixels = pixels * (np.asarray(size) / raw_size)
        landmarks = SurfaceLandmarks(faces, bary, pixels, weights)
    if camera_spec:
        label = "supplied camera"
    elif cal:
        label = "fitted from 3D landmarks"
    elif item.get("K") is not None:
        label = "supplied"
    elif exif_focal:
        label = "EXIF 35 mm equivalent"
    else:
        label = "assumed 55° horizontal field"
    view = View(test_small.pinhole(), mask, rgb, depth, conf, parts, calibration_error, landmarks)
    view.intrinsics = label
    return view, camera is not None, metric_depth, tested


def _working_pixels(pixels, original, working):
    """Convert observations from the original photo into its working render grid."""
    pixels = np.asarray(pixels, float)
    if pixels.ndim != 2 or pixels.shape[1] != 2 or not np.isfinite(pixels).all():
        raise ValueError("Image matches need a finite N×2 array of XY pixel coordinates")
    if original.dist is not None and len(pixels):
        rays = original.unproject(*pixels.T, 1.)
        return original.pinhole().scaled(working.size).project(rays)[0]
    return pixels * (np.asarray(working.size) / original.size)


def _image_pairs(views, originals, settings):
    matches = settings.get("matches", {})
    if matches.get("tracks") is not None:
        tracks = np.asarray(matches["tracks"], float)
        if tracks.ndim != 3 or tracks.shape[1:] != (len(views), 2):
            raise ValueError("matches.tracks needs shape (tracks, views, 2)")
        valid = np.isfinite(tracks)
        if np.any(valid.any(axis=2) != valid.all(axis=2)) or np.isinf(tracks).any():
            raise ValueError("Missing matches.tracks observations must have two null coordinates")
        for i in range(1, len(views)):
            pair = valid[:, [0, i]].all(axis=(1, 2))
            yield tuple(_working_pixels(tracks[pair, j], originals[j], views[j].camera)
                        for j in (0, i))
        return
    for i in range(1, len(views)):
        if i == 1 and matches.get("pixels_a") is not None:
            yield tuple(_working_pixels(matches[key], originals[j], views[j].camera)
                        for j, key in enumerate(("pixels_a", "pixels_b")))
        else:
            yield _matches(views[0], views[i])


def _refine_camera_bundle(cameras, pairs, originals, views, settings, options):
    from .bundle import bundle_adjust, shared_tracks

    max_tracks = options.get("max_tracks", 360)
    max_nfev = options.get("max_nfev", 45)
    if (type(max_tracks) is not int or not 16 <= max_tracks <= 1500
            or type(max_nfev) is not int or not 1 <= max_nfev <= 200):
        raise ValueError("Bundle adjustment needs max_tracks 16–1500 and max_nfev 1–200")
    points, tracks = shared_tracks(cameras, pairs, max_tracks=max_tracks)
    lens_free = [original.dist is None and not item.get("camera") and not item.get("landmarks")
                 and item.get("K") is None for original, item in zip(originals, settings["views"])]
    focal_flags = [bool(options.get("refine_focal", True)) and free for free in lens_free]
    radial_flags = [bool(options.get("refine_distortion", False)) and free for free in lens_free]
    try:
        fitted, revised, report = bundle_adjust(cameras, points, tracks, refine_focal=focal_flags,
                                                 refine_radial=radial_flags, max_nfev=max_nfev)
        if report["accepted"]:
            corrected = tracks.copy()
            for i, camera in enumerate(fitted):
                if camera.dist is not None:
                    valid = np.isfinite(tracks[:, i]).all(axis=1)
                    pixels = corrected[valid, i]
                    xyz = camera.unproject(*pixels.T, 1.)
                    corrected[valid, i] = camera.pinhole().project(xyz)[0]
                    if not camera.rectify(views[i].mask, order=0).any():
                        raise ValueError("Estimated lens correction removes the detected object")
            return fitted, revised, corrected, report
    except (ValueError, np.linalg.LinAlgError) as exc:
        report = {"accepted": False, "status": "initial calibration retained", "reason": str(exc)}
    return cameras, None, None, report


def _apply_camera_bundle(views, cameras, axis):
    for view, found in zip(views, cameras):
        if found.dist is not None:
            view.rgb = found.rectify(view.rgb)
            view.mask = found.rectify(view.mask, order=0)
            view.confidence = found.rectify(view.confidence) * view.mask
            view.parts = {k: found.rectify(mask, order=0) & view.mask for k, mask in view.parts.items()}
            if view.depth is not None:
                view.depth = found.rectify(view.depth, order=0)
                view.depth[~view.mask] = np.nan
            if view.surface_landmarks is not None:
                anchors = view.surface_landmarks
                xyz = found.unproject(*anchors.pixels.T, 1.)
                anchors.pixels = found.pinhole().project(xyz)[0]
        view.camera = Camera(found.K, found.R @ axis, found.t, found.size, name=view.camera.name)


def _camera_report(views, fitted, originals, observed):
    centre = None if observed is None or not len(observed) else np.median(observed, axis=0)
    return [{"name": view.camera.name, "focal_px": np.diag(view.camera.K)[:2].tolist(),
             "lens_distortion": (found.dist if found.dist is not None else original.dist),
             "lens_source": ("bundle_estimate" if found.dist is not None else
                             "provided" if original.dist is not None else "unspecified"),
             "world_to_camera": view.camera.to_dict(),
             "camera_center_scene_units": view.camera.eye.tolist(),
             "distance_to_triangulated_centre_scene_units": None if centre is None else
             float(np.linalg.norm(view.camera.eye - centre)),
             "landmark_reprojection_px": view.calibration_error_px}
            for view, found, original in zip(views, fitted, originals)]


class PhotoRegistrationError(ValueError):
    """Image geometry could not register the requested views."""


def _calibrate(views, configured, originals, settings, seed):
    try:
        return _calibrate_epipolar(views, configured, originals, settings, seed)
    except PhotoRegistrationError as error:
        from .silhouette_calibration import recover_silhouette_calibration

        return recover_silhouette_calibration(views, configured, originals, settings, seed, str(error))


def _calibrate_epipolar(views, configured, originals, settings, seed):
    option = settings.get("bundle_adjustment", True)
    if not isinstance(option, (bool, dict)):
        raise ValueError("bundle_adjustment must be true, false or an options object")
    options = option if isinstance(option, dict) else {}
    enabled = option is not False
    cameras = [view.camera for view in views]
    if all(configured):
        stats = {"method": "provided cameras or 3D landmarks"}
        stats["bundle_adjustment"] = {"status": "registered calibration retained", "accepted": False}
        # Registered poses and metric depth are independent observations. Only
        # refine a registered perspective set on explicit request.
        if (enabled and options.get("refine_registered", False) and len(views) >= 2
                and all(not cam.ortho for cam in cameras)
                and not any(item.get("landmarks") or (item.get("depth") or {}).get("measured")
                            for item in settings["views"])):
            pairs = list(_image_pairs(views, originals, settings))
            cameras, cloud, tracks, stats["bundle_adjustment"] = _refine_camera_bundle(
                cameras, pairs, originals, views, settings, options)
            _apply_camera_bundle(views, cameras, np.eye(3))
            stats["cameras"] = _camera_report(views, cameras, originals, cloud)
            return cloud, stats, _bundle_photo_tracks(tracks)
        stats["cameras"] = _camera_report(views, cameras, originals, None)
        return None, stats, ()
    if len(views) == 1 and not configured[0] and seed is None and views[0].depth is not None:
        return None, {"method": "one depth view in relative camera coordinates",
                      "intrinsics": views[0].intrinsics,
                      "cameras": _camera_report(views, cameras, originals, None)}, ()
    if len(views) < 2 or any(configured) or seed is not None:
        raise PhotoRegistrationError("Unregistered views need a shared pose frame when working with a seed "
                                     "or partly calibrated model")
    a, b = views[:2]
    pair_source = _image_pairs(views, originals, settings)
    pa, pb = next(pair_source)
    pairs = [(pa, pb)]
    baseline = settings.get("matches", {}).get("baseline")
    if baseline is not None and (type(baseline) not in (int, float) or not np.isfinite(baseline)
                                 or baseline <= 0):
        raise ValueError("matches.baseline must be a positive finite number")
    try:
        ca, cb, cloud, stats = two_view_pose(pa, pb, a.camera.K, b.camera.K, a.camera.size,
                                            b.camera.size, baseline=baseline)
    except ValueError as error:
        raise PhotoRegistrationError(str(error)) from error
    cameras = [ca, cb]
    clouds = [cloud]
    registrations = []
    xyz, errors, angles, valid = triangulate(pa, pb, ca, cb)
    keep = valid & (errors < 3) & (angles >= .7)
    for view, (first, target) in zip(views[2:], pair_source):
        try:
            pose, points, info = register_view(ca, pa[keep], xyz[keep], first, target,
                                               view.camera.K, view.camera.size)
        except ValueError as exc:
            raise PhotoRegistrationError(f"{view.camera.name}: {exc}") from exc
        cameras.append(pose)
        clouds.append(points)
        registrations.append(info)
        pairs.append((first, target))
    cloud = np.concatenate(clouds)
    photo_tracks = _photo_tracks(pa[keep], pb[keep])
    stats["bundle_adjustment"] = {"status": "disabled", "accepted": False}
    if enabled:
        cameras, revised, tracks, bundle_report = _refine_camera_bundle(
            cameras, pairs, originals, views, settings, options)
        stats["bundle_adjustment"] = bundle_report
        if revised is not None:
            cloud = revised
            photo_tracks = _bundle_photo_tracks(tracks)
            stats["reprojection_px"] = bundle_report["reprojection_px"]
    axis = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    _apply_camera_bundle(views, cameras, axis)
    observed = cloud @ axis
    stats["method"] = "anchored multi-view SfM" if registrations else "calibrated two-view pose"
    stats["additional_views"] = registrations
    intrinsic_report = stats["bundle_adjustment"].get("views", [{}] * len(views))
    stats["intrinsics"] = ["bundle estimate" if result.get("focal_adjusted") else view.intrinsics
                          for view, result in zip(views, intrinsic_report)]
    stats["cameras"] = _camera_report(views, cameras, originals, observed)
    return observed, stats, photo_tracks


def _photo_tracks(a, b, i=0, j=1):
    if not len(a):
        return ()
    stride = max(1, int(np.ceil(len(a) / 400)))
    return (PhotoTracks(i, j, a[::stride], b[::stride]),
            PhotoTracks(j, i, b[::stride], a[::stride]))


def _bundle_photo_tracks(tracks):
    if tracks is None:
        return ()
    directions = []
    for i in range(1, tracks.shape[1]):
        good = np.isfinite(tracks[:, [0, i]]).all(axis=(1, 2))
        directions.extend(_photo_tracks(tracks[good, 0], tracks[good, i], 0, i))
    return tuple(directions)


def _registered_photo_tracks(views):
    if len(views) < 2 or any(view.camera.ortho for view in views[:2]):
        return ()
    a, b = views[:2]
    pa, pb = _matches(a, b)
    if len(pa) < 8:
        return ()
    _, error, angle, valid = triangulate(pa, pb, a.camera, b.camera)
    keep = valid & (error < 3) & (angle >= .7)
    return _photo_tracks(pa[keep], pb[keep])


def _matches(a, b):
    return features.match_features(a.rgb, b.rgb, a.mask & (a.confidence > .48),
                                   b.mask & (b.confidence > .48))


def _stereo(views, config, units):
    i, j = config.get("views", [0, 1])
    if not (0 <= i < len(views) and 0 <= j < len(views) and i != j):
        raise ValueError("Stereo requires two different valid view indices")
    a, b = views[i], views[j]
    left, right = a.camera, b.camera
    baseline = left.R @ (right.eye - left.eye)
    already = (not (left.ortho or right.ortho) and left.size == right.size and baseline[0] > 0
               and np.allclose(left.R, right.R, atol=.0005)
               and np.linalg.norm(baseline[1:]) < baseline[0] * .001
               and np.allclose(left.K[:2, :2], right.K[:2, :2], atol=.05)
               and abs(left.K[1, 2] - right.K[1, 2]) < .1 and abs(left.K[0, 1]) < .01)
    la, rb = (left, right) if already else stereo_rectification(left, right)
    left_image, right_image = a.rgb, b.rgb
    lmask, rmask = a.mask, b.mask
    if not already:
        left_image = rotate_image_rays(left, la, a.rgb)[0]
        right_image = rotate_image_rays(right, rb, b.rgb)[0]
        lmask = rotate_image_rays(left, la, a.mask, order=0)[0]
        rmask = rotate_image_rays(right, rb, b.mask, order=0)[0]
    disp, confidence = stereo_disparity(left_image, right_image, tuple(config["disparities_px"]),
                                        window=config.get("window", 9))
    separation = np.linalg.norm(baseline)
    depth = disparity_depth(disp, la.K[0, 0], separation, la.K[0, 2] - rb.K[0, 2])
    sample = np.nan_to_num(disp, nan=0).astype(int)
    cols = np.clip(np.arange(disp.shape[1]) - sample, 0, disp.shape[1] - 1)
    depth[~(lmask & np.take_along_axis(rmask, cols, axis=1))] = np.nan
    if not already:
        depth, factor = rotate_image_rays(la, left, depth, order=0, fill=np.nan)
        depth = np.divide(depth, factor, out=np.full_like(depth, np.nan), where=factor > 0)
        confidence = rotate_image_rays(la, left, confidence, order=0)[0]
    depth[~(a.mask & (a.confidence > .4))] = np.nan
    if not np.isfinite(depth).any():
        raise ValueError("No consistent stereo depths overlap both foreground masks")
    if a.depth is not None:
        raise ValueError("Choose one depth source for the left view of each stereo pair")
    a.confidence *= np.where(np.isfinite(depth), confidence, 1)
    a.depth = depth
    return {"left": i, "right": j, "depth_pixels": int(np.isfinite(depth).sum()),
            "baseline": float(separation), "baseline_units": units,
            "rectification_applied": not already}


def _world_bounds(views, cloud):
    points = [] if cloud is None else [cloud]
    for view in views:
        if view.depth is None:
            continue
        y, x = np.nonzero(np.isfinite(view.depth) & (view.depth > 0))
        take = max(1, len(x) // 15000)
        if len(x):
            points.append(view.camera.unproject(x[::take] + .5, y[::take] + .5,
                                                view.depth[y[::take], x[::take]]))
    if not points or sum(map(len, points)) < 8:
        raise ValueError("Supply world-coordinate bounds or usable calibrated depth or two-view matches")
    low, high = np.percentile(np.concatenate(points), [1, 99], axis=0)
    pad = max(1e-8, .25 * (high - low).max())
    return np.stack((low - pad, high + pad))


def _project_parts(mesh, views, names):
    votes = {part: np.zeros(mesh.n_faces) for view in views for part in view.parts}
    for view in views:
        if not view.parts:
            continue
        buffers = rasterize(mesh, view.camera)
        for part, region in view.parts.items():
            support = region & buffers.mask
            votes[part] += np.bincount(buffers.face_id[support], weights=view.confidence[support],
                                       minlength=mesh.n_faces)
    if votes:
        parts = np.array(list(votes))
        matrix = np.stack(list(votes.values()))
        best = matrix.argmax(axis=0)
        valid = matrix.max(axis=0) > 0
        mesh.face_part[valid] = parts[best[valid]]
        mesh.part_names.update({int(part): names.get(str(part), f"part-{part}") for part in parts})


def _color(mesh, views, count, palette):
    if count is None and palette is None:
        return
    if count is not None and (not isinstance(count, int) or not 1 <= count <= 16):
        raise ValueError("Choose a color count between 1 and 16")
    if palette is not None:
        if (not 1 <= len(palette) <= 16 or (count is not None and len(palette) != count)
                or any(not isinstance(c, str) or len(c) != 7 or not c.startswith("#") for c in palette)):
            raise ValueError("Palette must contain the requested number of #RRGGBB entries")
        try:
            centers = np.array([list(bytes.fromhex(c[1:])) for c in palette])
        except ValueError as exc:
            raise ValueError("Palette colors require hex values #RRGGBB") from exc
    n = mesh.n_faces
    sums, mass = np.zeros((n, 3)), np.zeros(n)
    for view in views:
        data = rasterize(mesh, view.camera)
        covered = data.mask & view.mask & (view.confidence > .24)
        ids = data.face_id[covered]
        weight = view.confidence[covered]
        mass += np.bincount(ids, weights=weight, minlength=n)
        for i in range(3):
            sums[:, i] += np.bincount(ids, weights=weight * view.rgb[covered, i], minlength=n)
    seen = mass > 0
    colors = np.asarray(mesh.face_rgb, float).copy() if mesh.face_rgb is not None else np.tile([166., 175., 190.], (n, 1))
    colors[seen] = sums[seen] / mass[seen, None]
    if palette is None:
        centers = segment._cluster(colors[seen] if seen.any() else colors, count)
    mesh.face_rgb = np.rint(centers[cKDTree(centers).query(colors)[1]]).astype(np.uint8)


def _export_precision(source, reopened, target, requested_size=None):
    if source.units != "mm":
        return {"status": "scale_unavailable"}
    if (reopened.units != "mm" or source.v.shape != reopened.v.shape
            or not np.array_equal(source.f, reopened.f)):
        raise ValueError("Export does not preserve the metric mesh topology")
    vertex_error = float(np.linalg.norm(reopened.v - source.v, axis=1).max())
    dimensions = np.ptp(reopened.bounds, axis=0)
    extent_error = float(np.abs(dimensions - np.ptp(source.bounds, axis=0)).max())
    size_error = None if requested_size is None else abs(float(dimensions.max()) - requested_size)
    if max(vertex_error, extent_error, size_error or 0.) > target:
        raise ValueError(f"Reopened mesh exceeds the {target:.9g} mm numeric precision target")
    return {"status": "within_target", "max_vertex_shift_mm": vertex_error,
            "max_extent_error_mm": extent_error, "requested_size_abs_error_mm": size_error}


def _reference_precision(views, measured, uncertainties, depth_maps, output_scale, target):
    """Report observed axial residuals in output units and any trusted error bound."""
    details = []
    for view, metric, uncertainty, residual in zip(views, measured, uncertainties, depth_maps):
        if not metric:
            continue
        valid = np.isfinite(residual)
        measured_pixels = int(np.count_nonzero(valid))
        if not measured_pixels:
            details.append({"view": view.camera.name, "status": "no_overlap", "compared_pixels": 0})
            continue
        error_mm = np.abs(residual[valid]) * output_scale
        max_error = float(error_mm.max())
        scaled_uncertainty = None if uncertainty is None else uncertainty * output_scale
        upper = None if scaled_uncertainty is None else max_error + scaled_uncertainty
        if max_error > target or (upper is not None and upper > target):
            status = "target_not_verified"
        elif upper is None:
            status = "uncertainty_unspecified"
        else:
            status = "within_target_at_samples"
        focal_px = min(view.camera.K[0, 0], view.camera.K[1, 1])
        axial_distance = 1. if view.camera.ortho else float(np.median(view.depth[valid]))
        # Pixel pitch measures lateral sampling, not depth uncertainty.
        details.append({"view": view.camera.name, "compared_pixels": measured_pixels,
                        "max_abs_axial_error_mm": max_error,
                        "rms_axial_error_mm": float(np.sqrt(np.mean(error_mm**2))),
                        "median_working_pixel_pitch_mm": axial_distance * output_scale / focal_px,
                        "declared_measurement_uncertainty_mm": scaled_uncertainty,
                        "max_axial_error_plus_uncertainty_mm": upper,
                        "status": status})
    return {"whole_object_accuracy": "unverified", "metric_depth_views": details,
            "comparison_stage": "before_print_repairs"}


def _print_validation(detail):
    if (not detail["closed_edge_manifold"] or detail["signed_volume"] <= 0
            or detail.get("vertex_manifold") is False or detail.get("self_intersection") is True):
        return "failed_geometry"
    if (detail.get("vertex_manifold") is True and detail.get("self_intersection") is False
            and detail.get("self_intersection_method") == "open3d"):
        return "passed_geometry"
    return "blocked_incomplete_geometry_check"


def _export(mesh, directory, units, printer, goal_mm, requested_size):
    actual = mesh
    detail = {}
    if units == "mm":
        detail = print_report(mesh, nozzle_mm=printer.get("nozzle_mm", .4),
                              wall_mm=printer.get("wall_mm", .8), bed_mm=printer.get("bed_mm"),
                              check_intersections=printer.get("check_intersections", True))
        detail["validation_status"] = _print_validation(detail)
        # Preserve a reviewable mesh even when the manufacturing check is incomplete.
        if detail["validation_status"] != "failed_geometry":
            actual = write_3mf(directory / "model.3mf", mesh)
            detail["3mf_export"] = "model.3mf"
            if detail["validation_status"] == "passed_geometry":
                # Check the serialized geometry again after numeric conversion.
                post = print_report(actual, nozzle_mm=detail["nozzle_mm"], wall_mm=detail["requested_wall_mm"],
                                    bed_mm=printer.get("bed_mm"), check_intersections=True)
                detail["validation_status"] = _print_validation(post)
                if detail["validation_status"] != "passed_geometry":
                    raise ValueError("Reopened 3MF failed its independent geometry check")
                detail["round_trip_geometry"] = "passed"
                detail["print_package"] = "model.3mf"
    save_mesh(directory / "model.npz", mesh)
    if actual is mesh:
        actual = load_mesh(directory / "model.npz")
    precision = _export_precision(mesh, actual, goal_mm, requested_size)
    precision["file"] = detail.get("3mf_export", "model.npz")
    render = rasterize(actual, preview_camera(actual))
    util.save_image(directory / "preview.png", shade(actual, render))
    modes = [key for key in ("separate_parts", "split_for_bed", "dowels") if printer.get(key)]
    if len(modes) > 1:
        raise ValueError("Choose one print separation mode per job")
    if modes:
        if units != "mm":
            raise ValueError("Print separation needs size_mm or confirmed metric input")
        if detail["validation_status"] != "passed_geometry":
            raise ValueError("Print separation requires verified closed, oriented, intersection-free geometry")
        if modes[0] == "separate_parts":
            parts = split_closed_parts(mesh)
        elif modes[0] == "split_for_bed":
            if "bed_mm" not in printer:
                raise ValueError("Provide bed_mm with split_for_bed")
            parts = split_for_bed(mesh, printer["bed_mm"])
        else:
            parts = split_with_dowels(mesh, wall_mm=printer.get("wall_mm", .8), **printer["dowels"])
        for idx, (name, part) in enumerate(parts.items(), 1):
            filename = f"print-part-{idx:03d}"
            measured = print_report(part, nozzle_mm=printer.get("nozzle_mm", .4),
                                    wall_mm=printer.get("wall_mm", .8), check_intersections=True)
            if _print_validation(measured) != "passed_geometry":
                raise ValueError(f"Printed section {name} did not pass its independent geometry check")
            reopened = write_3mf(directory / f"{filename}.3mf", part)
            util.save_image(directory / f"{filename}.png",
                            shade(reopened, rasterize(reopened, preview_camera(reopened))))
            detail.setdefault("separate_parts", {})[filename] = {
                "name": name, "geometry": part.quality(),
                "export_precision": _export_precision(part, reopened, goal_mm)}
    return detail, precision


def run_job(job_path, destination):
    job_path, destination = Path(job_path), Path(destination)
    if destination.exists():
        raise ValueError("Choose a new output directory to keep previous revisions")
    settings = json.loads(job_path.read_text())
    goal_mm = precision_mm(settings.get("precision_mm", DEFAULT_PRECISION_MM))
    dimensions = dimension_spec(settings)
    target = settings.get("size_mm")
    if target is not None:
        target = precision_mm(target, name="size_mm")
    root = job_path.parent
    resolution = int(settings.get("max_image_side", 560))
    if not 96 <= resolution <= 1200 or not 1 <= len(settings["views"]) <= 12:
        raise ValueError("Use one to twelve reference views and max_image_side 96–1200")
    seed = load_mesh(root / settings["mesh"]) if settings.get("mesh") else None
    if seed is not None and not seed.n_faces:
        raise ValueError("Initial model must contain triangles")
    mesh_name = settings.get("mesh") or ""
    default_units = seed.units if Path(mesh_name).suffix.lower() in {".3mf", ".npz", ".glb"} and seed else "relative"
    units = settings.get("scene_units", default_units)
    if units not in {"mm", "relative"}:
        raise ValueError("scene_units must be mm or relative")
    prepared = [_prepare_view(item, root, resolution, i) for i, item in enumerate(settings["views"])]
    views, poses, measured, originals = map(list, zip(*prepared))
    if seed is None and any(view.surface_landmarks is not None for view in views):
        raise ValueError("Surface landmarks require an input mesh with fixed face indices")
    cloud, calibration, photo_tracks = _calibrate(views, poses, originals, settings, seed)
    if calibration.get("silhouette_only") or not settings.get("measure_photo_reprojection", True):
        photo_tracks = ()
    elif not photo_tracks:
        photo_tracks = _registered_photo_tracks(views)
    if units == "mm" and calibration.get("scale") == "relative":
        raise ValueError("Millimeter auto-calibration needs a known baseline in millimeters")
    if any(measured) and units != "mm":
        raise ValueError("Measured depth requires calibrated millimeter coordinates")
    uncertainties = []
    for item, metric in zip(settings["views"], measured):
        uncertainty = (item.get("depth") or {}).get("uncertainty_mm")
        if uncertainty is not None:
            if (not metric or isinstance(uncertainty, bool) or not isinstance(uncertainty, (int, float))
                    or not np.isfinite(uncertainty) or uncertainty < 0):
                raise ValueError("depth.uncertainty_mm requires measured metric depth and a finite nonnegative value")
        uncertainties.append(uncertainty)
    stereo_config = settings.get("stereo", [])
    if isinstance(stereo_config, dict):
        stereo_config = [stereo_config]
    if calibration.get("silhouette_only"):
        stereo = [{"status": "skipped", "reason": "camera poses are based on silhouettes"} for _ in stereo_config]
    else:
        stereo = [_stereo(views, pair, units) for pair in stereo_config]
    if seed is None:
        bounds = settings.get("bounds")
        if bounds is None:
            bounds = _world_bounds(views, cloud)
        mesh = reconstruct_volume([v.camera for v in views], [v.mask for v in views], bounds,
                                  resolution=settings.get("volume_resolution", 96),
                                  depths=[v.depth for v in views], weights=[v.confidence for v in views],
                                  metric_depth=measured, truncation=settings.get("tsdf_truncation"))
    else:
        mesh = seed
    mesh.units = units
    if seed is None or settings.get("assign_parts_from_photos"):
        _project_parts(mesh, views, settings.get("part_names", {}))
    if settings.get("editable_parts") is not None:
        unknown = set(settings["editable_parts"]) - set(mesh.face_part)
        if unknown:
            raise ValueError(f"Unknown editable parts: {sorted(unknown)}")
    scene_extent = float(np.ptp(mesh.bounds, axis=0).max())
    scene_diagonal = float(np.linalg.norm(np.ptp(mesh.bounds, axis=0)))
    if target is not None and scene_extent <= 0:
        raise ValueError("A positive model extent is required to set size_mm")
    goal_in_scene = goal_mm if target is None else goal_mm * (scene_extent / target)
    depth_tolerances = [max(goal_in_scene, u) if u is not None else scene_diagonal * .014
                        for u in uncertainties]
    objective_improvement = 1e-7
    if any(u is not None and u <= goal_in_scene for u in uncertainties):
        objective_improvement = max(1e-12, min(objective_improvement,
                                               .05 * goal_in_scene / max(scene_diagonal, 1e-12)))
    editable_vertices = settings.get("editable_vertices")
    selection = None
    global_fit_log = None
    unlocked = settings.get("editable_parts") is None and editable_vertices is None
    # Keep seed alignment fixed unless the user opts in to whole-object changes.
    if settings.get("global_fit", seed is None) is True and unlocked:
        mesh, global_fit_log = global_fit(mesh, views, time_budget=min(30, .25 * settings.get("time_budget_s", 90)))
    if seed is not None and unlocked:
        editable_vertices = detect_editable_vertices(mesh, views, settings.get("local_tolerance_px", 2.0),
                                                    depth_tolerances)
        selection = {"method": "localized automatic evidence", "editable_vertices": len(editable_vertices)}
    mesh, history, evidence = refine(mesh, views, iterations=settings.get("iterations", 6),
                                     editable_parts=settings.get("editable_parts"),
                                     editable_vertices=editable_vertices,
                                     time_budget=settings.get("time_budget_s", 90),
                                     soft_silhouette=settings.get("soft_silhouette", True),
                                     photo_tracks=photo_tracks,
                                     min_objective_improvement=objective_improvement)
    _color(mesh, views, settings.get("colors"), settings.get("palette"))
    printer = settings.get("printer", {})
    if target is None:
        target = scale_target(mesh, dimensions)
    output_scale = 1.
    if target is not None:
        output_scale = target / float(np.ptp(mesh.bounds, axis=0).max())
        mesh = mesh.scaled_to(target)
    filled = 0
    if printer.get("close_holes_mm") is not None:
        if mesh.units != "mm":
            raise ValueError("Hole size in millimeters requires a metric model")
        mesh, filled = close_small_holes(mesh, printer["close_holes_mm"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".recon3d-") as temp:
        draft = Path(temp) / "output"
        draft.mkdir()
        manufacturing, digital_precision = _export(mesh, draft, mesh.units, printer, goal_mm, target)
        for i, (view, error) in enumerate(zip(views, evidence.pop("error_images")), 1):
            util.save_image(draft / f"view-{i:02d}-errors.png", error)
            util.save_image(draft / f"view-{i:02d}-mask.png", view.mask.astype(np.uint8) * 255)
            util.save_image(draft / f"view-{i:02d}-confidence.png",
                            np.rint(view.confidence * 255).astype(np.uint8))
        depth_maps = evidence.pop("depth_maps")
        for i, depth_map in enumerate(depth_maps, 1):
            if depth_map is not None:
                np.save(draft / f"view-{i:02d}-depth-error.npy", depth_map)
        face_maps = evidence.pop("face_maps")
        if filled:
            for key, value in face_maps.items():
                face_maps[key] = np.pad(value, (0, filled),
                                        constant_values=np.nan if key == "depth_rmse_scene_units" else 0)
        np.savez_compressed(draft / "face-evidence.npz", **face_maps)
        if cloud is not None:
            np.save(draft / "triangulated-points.npy", cloud)
        colors_used = 0 if mesh.face_rgb is None else len(np.unique(mesh.face_rgb, axis=0))
        reference = _reference_precision(views, measured, uncertainties, depth_maps, output_scale, goal_mm)
        voxel_spacing = mesh.meta.get("grid_spacing_scene_units")
        precision = {"target_mm": goal_mm, "digital_export": digital_precision,
                     "reference": reference, "reference_dimensions": audit_dimensions(mesh, dimensions, goal_mm),
                     "print_repairs_added_faces": filled,
                     "scene_to_export_scale": output_scale if mesh.units == "mm" else None,
                     "grid_spacing_mm": ([float(s * output_scale) for s in voxel_spacing]
                                         if voxel_spacing is not None and mesh.units == "mm" else None)}
        report = {"calibration": calibration, "stereo": stereo, "automatic_local_selection": selection, "global_fit": global_fit_log,
                  "precision": precision,
                  "input_units": units, "export_units": mesh.units, "target_size_mm": target,
                  "cameras": [v.camera.to_dict() for v in views], "iterations": history,
                  "best": evidence, "geometry": mesh.quality(), "volume": mesh.meta,
                  "provenance": {label: int(np.count_nonzero(mesh.face_prov == i))
                                 for i, label in PROV_NAMES.items()},
                  "colors_used": colors_used, "filled_triangles": filled, "print": manufacturing}
        (draft / "report.json").write_text(util.dumps(report) + "\n", encoding="utf-8")
        draft.rename(destination)
    return report
