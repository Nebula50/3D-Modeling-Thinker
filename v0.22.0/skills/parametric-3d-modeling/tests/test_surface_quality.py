"""Surface fidelity, source protection and exported normals."""

import numpy as np
import pytest

cq = pytest.importorskip("cadquery")
pytest.importorskip("CGAL")
tm = pytest.importorskip("trimesh")

from production.design import generate, solid
from production.quality import topology
from production.__main__ import key_for
from production.export import verify_transfer, write_obj
from production.scan import denoise
from production.render import frame
from production.sculpt import vessel
from recon3d.mesh import load_mesh
from recon3d.normals import corners
import surface_mesh


def segments(m):
    return int(np.count_nonzero(m.vertices[:, 2] > 4))


def test_profiles_are_absolute_and_ignore_preview_cache():
    work = cq.Workplane("XY").circle(7.805).extrude(5)
    work.val().tessellate(0.1, 0.45)  # intentionally coarse kernel cache
    fine = solid("lens", work)
    macro = solid("lens", work, "macro")
    again = solid("lens", work)
    assert 300 <= segments(fine.mesh) < segments(macro.mesh)
    assert segments(fine.mesh) == segments(again.mesh)
    for p in (fine, macro):
        history = p.fidelity["attempts"][-1]
        measured = 7.805 * (1 - np.cos(np.pi / segments(p.mesh)))
        assert measured == pytest.approx(history["max_sampled_mm"], abs=1e-10)
        assert history["extent_error_mm"] <= 0.001
        assert topology(p.mesh)["valid"]
    with pytest.raises(ValueError):
        solid("lens", work, "magic")


def test_planar_budget_and_failed_refinement(monkeypatch):
    work = cq.Workplane("XY").box(70, 145, 7.85)
    assert len(solid("box", work).mesh.faces) == 12
    monkeypatch.setattr(surface_mesh, "MAX_TRIANGLES", 10)
    with pytest.raises(ValueError, match="triangles"):
        solid("box", work)


def test_refine_or_reject(monkeypatch):
    work = cq.Workplane("XY").circle(10).extrude(1)
    original = surface_mesh.surface_distances

    def error(face, tris):
        return np.maximum(original(face, tris), 0.010)

    monkeypatch.setattr(surface_mesh, "surface_distances", error)
    with pytest.raises(ValueError, match="fidelity check failed"):
        solid("too coarse", work)


def test_step_reopened_and_hash_invalidated(tmp_path):
    p = tmp_path / "test.step"
    job = dict(id="demo", step=p.name)
    shape = cq.Workplane("XY").box(9, 8, 7).edges("|Z").fillet(1)
    cq.exporters.export(shape, str(p))
    initial = key_for(job, tmp_path)
    parts, joint, info = generate(job, tmp_path, tmp_path)
    assert info["quality"] == "fine" and joint is None
    assert parts[0].fidelity["surfaces"]["CYLINDER"]["samples"] > 0
    shape = shape.union(cq.Workplane("XY").center(20, 0).circle(3).extrude(5))
    cq.exporters.export(shape, str(p))
    assert initial != key_for(job, tmp_path)
    with pytest.raises(ValueError, match="single"):
        generate(job, tmp_path, tmp_path)
    with pytest.raises(ValueError):
        generate(dict(job, denoise_mm=0.05), tmp_path, tmp_path)


def test_crease_normals_without_mesh_seams(tmp_path):
    m = tm.creation.cylinder(7.805, 4, sections=96)
    normals, ids = corners(m.vertices, m.faces, m.face_normals)
    corner_n = normals[ids]
    side = abs(m.face_normals[:, 2]) < 0.5
    xy = m.vertices[m.faces[side], :2]
    np.testing.assert_allclose(corner_n[side, :, :2], xy / 7.805, atol=1e-8)
    np.testing.assert_allclose(abs(corner_n[~side, :, 2]), 1)
    np.testing.assert_allclose(corner_n[side, :, 2], 0)
    path = tmp_path / "cylinder.obj"
    write_obj(m, path)
    data = load_mesh(path)
    assert np.array_equal(data.f, m.faces) and data.quality()["closed_edge_manifold"]
    assert path.read_text().count("vn ") == len(normals) > len(m.vertices)
    assert "//" in path.read_text()


def test_displacement_check_catches_local_dent():
    m = tm.creation.icosphere()
    damaged = m.copy()
    i = np.argmin(abs(m.vertices).max(axis=1))
    damaged.vertices[i] *= 0.98
    np.testing.assert_array_equal(m.bounds, damaged.bounds)
    with pytest.raises(ValueError, match="distortion"):
        verify_transfer(m, damaged)


def test_scan_bounded_and_no_move_on_sharp_box():
    m = tm.creation.icosphere(subdivisions=3, radius=10)
    m.vertices += (
        np.random.default_rng(42).normal(0, 0.015, (len(m.vertices), 1))
        * m.vertex_normals
    )
    original = m.vertices.copy()
    better, log = denoise(m, 0.035)
    assert log["accepted"] and log["final_rms_mm"] < log["initial_rms_mm"]
    assert 0 < np.linalg.norm(better.vertices - m.vertices, axis=1).max() <= 0.035000001
    np.testing.assert_array_equal(m.vertices, original)
    np.testing.assert_array_equal(m.bounds, better.bounds)
    assert topology(better)["valid"]
    box = tm.creation.box([6, 7, 9])
    fixed, log = denoise(box, 0.03)
    assert not log["accepted"]
    np.testing.assert_array_equal(box.vertices, fixed.vertices)
    with pytest.raises(ValueError):
        denoise(m, 1.0)


def test_curved_flutes_converge():
    def error(n, rows):
        m = vessel(n, rows)
        a = m.vertices[:n]
        chords = (a + np.roll(a, -1, axis=0)) / 2
        x, y, _ = chords.T
        ideal = 22 + 1.6 * np.cos(12 * np.arctan2(y, x))
        return abs(np.hypot(x, y) - ideal).max()

    assert error(384, 96) < 0.30 * error(192, 60)


def test_detail_camera_bounds(tmp_path):
    m = tm.creation.box([20, 20, 5])
    c = np.tile([160, 175, 180], (len(m.faces), 1))
    report = frame(
        m,
        c,
        "detail",
        (0, 0, 1),
        tmp_path / "detail.png",
        n=64,
        focus=dict(center_mm=[0, 0, 2.5], width_mm=4),
        supersample=2,
    )
    assert report["coverage"] == 1 and report["sample_size_px"] == 128
    with pytest.raises(ValueError):
        frame(
            m,
            c,
            "detail",
            (0, 0, 1),
            tmp_path / "bad.png",
            n=64,
            focus=dict(center_mm=[0, 0, 12], width_mm=4),
        )
