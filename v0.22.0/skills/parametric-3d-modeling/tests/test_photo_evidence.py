"""Cross-module evidence checks and optional real CPU inference."""
import json
import os
from pathlib import Path
import numpy as np
import pytest
from recon3d import control, photo_models as pm, util
from recon3d.photogrammetry import import_colmap
from recon3d.project_state import _rebase_project


def test_rebase_panel_and_asset_files(tmp_path):
    rebased = _rebase_project({"panels":[{"project":"hood.json"}], "parts":[{"mesh":"light.npz"}]},
                              tmp_path, tmp_path / "revision")
    assert Path(rebased["panels"][0]["project"]) == Path("../hood.json")
    assert Path(rebased["parts"][0]["mesh"]) == Path("../light.npz")


def test_anchors_and_inverted_depth():
    raw = np.arange(20, dtype=float).reshape(4,5)
    xyz = [[x+.5, y+.5, 1/(.4+.01*raw[y,x])] for x,y in [(0,0),(2,2),(4,3)]]
    depth, audit = pm.align_depth(raw, xyz)
    np.testing.assert_allclose(depth, 1/(.4+.01*raw))
    assert audit["sample_fit_rmse_scene_units"] < 1e-6
    with pytest.raises(ValueError):
        pm.align_depth(raw, [[x,y,1/z] for x,y,z in xyz])


def test_reject_ambiguous_measurements(tmp_path):
    job = tmp_path/"job.json"
    job.write_text(json.dumps({"mesh":"missing.stl","views":[{"photo":"a.png",
                       "depth":{"array":"a.npy","measured":"false"}}]}))
    errors = control.validate(job)["errors"]
    assert any("mesh file" in x for x in errors)
    assert any("measured" in x for x in errors)


def test_colmap_text_camera_and_unit_scaling(tmp_path):
    (tmp_path/"cameras.txt").write_text("1 SIMPLE_RADIAL 32 24 30 16 12 -0.02\n")
    (tmp_path/"images.txt").write_text("1 1 0 0 0 0 0 3 1 a.png\n16 12 1\n2 1 0 0 0 1 0 3 1 b.png\n18 12 1\n")
    (tmp_path/"points3D.txt").write_text("1 0 0 1 20 30 40 0.1 1 0 2 0\n")
    for name in ("a.png","b.png"):
        util.save_image(tmp_path/name, np.full((24,32,3),100,np.uint8))
    out = tmp_path/"import"
    report = import_colmap(tmp_path,tmp_path,out,mm_per_unit=20)
    job = json.loads((out/"project.json").read_text())
    assert report["points"]==1 and job["scene_units"]=="mm"
    assert job["views"][1]["camera"]["t"] == [20.,0.,60.]
    assert job["views"][0]["camera"]["dist"][0] == -.02
    with np.load(out/"sparse-points.npz") as points:
        assert points["xyz"][0,2]==20


@pytest.mark.skipif(not os.getenv("RECON3D_ONNX_MODELS") or not os.getenv("RECON3D_REAL_STEREO"),
                    reason="Needs the opt-in ONNX cache and real Aloe photos")
def test_real_onnx_inference():
    cache = Path(os.environ["RECON3D_ONNX_MODELS"])
    image = util.load_image(Path(os.environ["RECON3D_REAL_STEREO"])/"aloeL.jpg")
    depth = pm.depth_anything(image, cache/pm.DEPTH, side=392)
    assert depth.shape==image.shape[:2] and np.ptp(depth)>0 and np.isfinite(depth).all()
    hints={"regions":[{"id":3,"name":"central region","box":[260,210,970,940]}]}
    labels,masks,parts=pm.segment_parts(image,hints,cache/pm.SAM)
    assert 0 < masks[3].sum() < depth.size and labels.shape==depth.shape
    assert parts[0]["label_pixels_after_overlap_resolution"]==masks[3].sum()


def test_static_glb_transforms_and_units(tmp_path):
    tm = pytest.importorskip("trimesh")
    from recon3d.mesh import load_mesh
    scene = tm.Scene()
    for dx in (0, 3):
        scene.add_geometry(tm.creation.box(extents=[1, 2, 4]), node_name=f"box-{dx}",
                           transform=tm.transformations.translation_matrix([dx, 2, 0]))
    path = tmp_path / "blocks.glb"
    scene.export(str(path))
    mesh = load_mesh(path)
    assert mesh.part_names == {0:"box-0", 1:"box-3"}
    assert mesh.units=="mm" and mesh.n_faces==24
    np.testing.assert_allclose(mesh.bounds, [[-500,-2000,1000], [3500,2000,3000]])
    assert mesh.quality()["signed_volume"] > 0


def test_preflight_missing_input_precedes_calibration_advice():
    err = ValueError("photo file not found. Supply world-coordinate bounds or usable calibrated depth")
    assert control.error_report("pipeline", err)["code"] == "MISSING_INPUT"
