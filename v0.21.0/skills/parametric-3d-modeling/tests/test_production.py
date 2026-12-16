"""Regression cases for the optional production stack."""

from pathlib import Path
import json
import numpy as np
import pytest

pytest.importorskip("CGAL")
tm = pytest.importorskip("trimesh")
from production import design, quality, slicer, pipeline, images
from production.__main__ import batch, cached, key_for
from production.export import fit, plate
from production.joints import split, check_dowels
from production.recipes import create


def test_catalog():
    cases = json.loads((Path(__file__).parents[1] / "examples/p1s-30.json").read_text(encoding="utf-8"))
    assert len(cases) == len(design.CATALOG) == 30
    assert {design.analyze(case)[0] for case in cases} == set(design.CATALOG)
    assert len({m["category"] for m in design.CATALOG.values()}) == 10
    assert design.analyze(
        dict(prompt="Vytvor montážna príruba diameter=72mm bore=10")
    ) == ("flange", {"diameter": 72, "bore": 10})
    with pytest.raises(ValueError):
        design.analyze(dict(prompt="rabbit with moving legs"))
    with pytest.raises(ValueError):
        create("flange", dict(bore=145))
    with pytest.raises(ValueError):
        create("flange", dict(thickness=15))


def test_topology_and_repair():
    m = tm.creation.box([6, 7, 9])
    m.invert()
    assert not quality.topology(m)["valid"]
    m.faces = np.vstack([m.faces, m.faces[0]])
    assert quality.topology(m)["duplicate_faces"] == 1
    assert quality.topology(quality.repair(m))["valid"]
    m = tm.creation.box()
    m.update_faces(np.arange(11))
    assert quality.topology(m)["boundary_edges"] == 3
    assert not quality.topology(quality.repair(m))["valid"]


def test_intersections_and_islands():
    a = tm.creation.box([4, 4, 4])
    b = a.copy().apply_translation([2, 1, 1])
    bad = quality.topology(tm.util.concatenate([a, b]))
    assert bad["self_intersection"] and bad["components"] == 2
    b.apply_translation([5, 0, 0])
    result = quality.topology(tm.util.concatenate([a, b]))
    assert not result["valid"] and result["self_intersection"] is False


def test_vertex_fans():
    a = tm.creation.box()
    b = a.copy().apply_translation([1, 1, 1])
    bad = tm.util.concatenate([a, b])
    bad.merge_vertices()
    result = quality.topology(bad)
    assert result["nonmanifold_vertices"] == 1 and not result["valid"]


def test_wall_orientation_and_scale():
    assert not quality.wall_check(tm.creation.box([15, 20, 0.6]))["passed"]
    assert not any(
        o["fits"] for o in quality.orientations(tm.creation.box([257, 20, 20]))
    )
    m = tm.creation.box([30, 7, 18])
    o = quality.orientations(m)[0]
    assert o["stable"] and o["dimensions_mm"][2] == 7
    first = quality.signature([m])
    m.apply_transform(tm.transformations.rotation_matrix(0.32, [1, 2, 3]))
    assert quality.distance(first, quality.signature([m.apply_scale(1.02)])) < 1e-8


def test_dowel_planner():
    parts, joint = split(design.Part("body", tm.creation.box([300, 40, 18])))
    assert len(parts) == 4
    info = check_dowels([part.mesh for part in parts], joint)
    assert info["min_radial_mm"] == pytest.approx(0.25, abs=0.001)
    with pytest.raises(ValueError):
        split(design.Part("bad", tm.creation.box([90, 3, 3])))


@pytest.mark.parametrize("gap", [0.18, 0.32])
def test_fit_change(tmp_path, gap):
    parts, joint = create("bobbin", dict(clearance=gap))
    meshes = [plate(p, [0, 0, 1], tmp_path / p.name)[0] for p in parts]
    assert fit(meshes, joint)["min_radial_mm"] == pytest.approx(gap, abs=0.002)
    with pytest.raises(ValueError):
        fit(meshes, joint | dict(radial_clearance_mm=0.6))


def test_profile_merge_and_cycle(tmp_path):
    (tmp_path / "base.json").write_text('{"a":1,"b":2}')
    (tmp_path / "c.json").write_text('{"x":3}')
    (tmp_path / "p.json").write_text('{"inherits":"base","include":["c"],"b":4}')
    assert slicer.resolve(tmp_path, "p") == dict(a=1, b=4, x=3)
    (tmp_path / "base.json").write_text('{"inherits":"p"}')
    with pytest.raises(ValueError):
        slicer.resolve(tmp_path, "p")


def test_gcode_reject_bad_defaults(tmp_path):
    p = tmp_path / "plate.gcode"
    p.write_text(
        "; printer_model = Bambu Lab P1S\n; nozzle_diameter = 0.4\n; printable_area = 0x0,200x0,200x200,0x200\n"
    )
    with pytest.raises(ValueError, match="printable_area"):
        slicer.read_gcode(p, "PLA", 0.16, 15)


def test_quota_and_paths(tmp_path):
    source = tmp_path / "batch.json"
    for ids in (["x"] * 2, ["../x"], [str(i) for i in range(31)]):
        source.write_text(json.dumps([{"id": i} for i in ids]))
        with pytest.raises(ValueError):
            batch(source, tmp_path / "out", 1)


def test_no_slicer_no_draft_and_hash(tmp_path, monkeypatch):
    monkeypatch.setenv("BAMBU_STUDIO", str(tmp_path / "missing"))
    job = dict(id="holder", design="phone-rest")
    token = key_for(job, tmp_path)
    assert pipeline.run(job, tmp_path, tmp_path, token) == "unverified"
    folder = tmp_path / "holder"
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    assert not (folder / "makerworld-draft.md").exists()
    assert (
        report["slicing"]["status"] == "not_run"
        and report["slicing"]["seconds"] is None
    )
    assert report["score"]["efficiency"] == 0 and len(report["attempts"]) == 2
    assert cached(folder, token)
    (folder / "top.png").write_bytes(b"bad")
    assert not cached(folder, token)
    assert pipeline.run(job | dict(id="copy"), tmp_path, tmp_path, "x") == "duplicate"
    assert not list((tmp_path / "copy").rglob("*.3mf"))


def test_bad_input_no_export(tmp_path):
    job = dict(id="wrong", design="pulley", expected_mm={"z": 80})
    assert pipeline.run(job, tmp_path, tmp_path, "a") == "failed"
    assert not list((tmp_path / "wrong").rglob("*.3mf"))
    assert not (tmp_path / "wrong/makerworld-draft.md").exists()


def test_exhausted_score_isolated(tmp_path, monkeypatch):
    # Exercise the rejection path without claiming any real CLI result.
    monkeypatch.setattr(pipeline, "slice_plate", lambda *a: {"status": "not_run"})
    monkeypatch.setattr(pipeline, "summarize", lambda plates: {"status": "sliced"})
    monkeypatch.setattr(pipeline, "score", lambda *a: {"total": 84})
    monkeypatch.setattr(pipeline, "render", lambda *a: {})
    assert (
        pipeline.run(dict(id="low", design="sd-file"), tmp_path, tmp_path, "b")
        == "failed"
    )
    folder = tmp_path / "low"
    assert len(json.loads((folder / "report.json").read_text(encoding="utf-8"))["attempts"]) == 3
    assert {p.name for p in folder.iterdir()} == {"job.json", "report.json"}


def test_dxf_and_raster(tmp_path):
    import ezdxf
    from PIL import Image, ImageDraw

    doc = ezdxf.new()
    doc.units = 4
    doc.modelspace().add_circle((0, 0), radius=10)
    doc.modelspace().add_circle((0, 0), radius=4)
    doc.saveas(tmp_path / "test.dxf")
    part, _ = images.drawing(tmp_path / "test.dxf", dict(height_mm=5))
    assert part.shape.Volume() == pytest.approx(420 * np.pi)
    img = Image.new("L", (110, 60), 255)
    pen = ImageDraw.Draw(img)
    pen.rectangle((5, 5, 104, 54), fill=0)
    pen.ellipse((35, 15, 57, 37), fill=255)
    img.save(tmp_path / "plate.png")
    part, info = images.drawing(tmp_path / "plate.png", dict(height_mm=4, width_mm=40))
    assert info["holes"] == 1 and part.mesh.is_volume
    assert part.mesh.extents[0] == pytest.approx(40)


@pytest.mark.skipif(
    not all(slicer.discover()), reason="Bambu Studio with BBL profiles required"
)
@pytest.mark.parametrize("material,layer", [("PLA", 0.12), ("PETG", 0.20)])
def test_cli(tmp_path, material, layer):
    part = create("cable-comb", {})[0][0]
    plate(part, [0, 0, 1], tmp_path / "plate")
    r = slicer.slice_plate(
        tmp_path / "plate/model.3mf", part.mesh.extents, material, layer, 15
    )
    assert r["status"] == "sliced", r
    assert r["seconds"] > 0 and r["grams"] > 0 and r["layers"] > 0


def test_calibrated_reconstruction(tmp_path):
    from recon3d.camera import Camera
    from recon3d.util import save_image

    y, x = np.mgrid[-40:40, -40:40] + 0.5
    views = []
    for i, eye in enumerate(((0, -100, 0), (100, 0, 0), (0, 0, 100))):
        cam = Camera.look_at(eye, [0, 0, 0], size=(80, 80), ortho_scale=2)
        mask = (
            (abs(x) < (30 if i == 0 else 20)) & (abs(y) < 14)
            if i < 2
            else ((x / 30) ** 2 + (y / 20) ** 2 < 1)
        )
        file = f"source{i}.png"
        save_image(tmp_path / file, np.uint8(mask) * 255)
        views.append(dict(photo=file, mask=file, camera=cam.to_dict()))
    params = dict(bounds_mm=[[-20] * 3, [20] * 3], resolution=36)
    part, detail = images.reconstruct("views", views, params, tmp_path, tmp_path)
    assert detail["volume"]["silhouette_views"] == 3
    assert quality.topology(part.mesh)["valid"]
    np.testing.assert_allclose(part.mesh.extents, [30, 20, 14], atol=0.5)


def test_cad_operations(tmp_path):
    example = Path(__file__).parents[1] / "examples/bracket-operations.json"
    parts, joint, info = design.generate(
        dict(cad=example.name), example.parent, tmp_path
    )
    assert joint is None and info["cad"]["solids"] == 1
    assert quality.topology(parts[0].mesh)["valid"]


def test_recover_staging_and_invalid_independent_job(tmp_path, monkeypatch):
    monkeypatch.setenv("BAMBU_STUDIO", str(tmp_path / "missing"))
    out = tmp_path / "spool"
    (out / ".stage-plate").mkdir(parents=True)
    file = tmp_path / "jobs.json"
    file.write_text(
        json.dumps(
            [{"id": "plate", "design": "bit-rack"}, {"id": "bad", "prompt": "?"}]
        )
    )
    a = batch(file, out, 1)
    assert a["results"] == dict(plate="unverified", bad="failed")
    assert list(out.glob(".interrupted-plate-*"))
    assert not list(out.glob("*/makerworld-draft.md"))
    stamp = (out / "plate/report.json").stat().st_mtime_ns
    batch(file, out, 1)
    assert stamp == (out / "plate/report.json").stat().st_mtime_ns
