"""Small, explicit design language. Unknown constraints must never silently disappear."""

from dataclasses import dataclass
import re
from pathlib import Path
import unicodedata

import numpy as np
import trimesh as tm

from cad_operations import verify, build
from recon3d.mesh import load_mesh
from .quality import triangle_mesh


@dataclass
class Part:
    name: str
    mesh: tm.Trimesh
    shape: object = None


def solid(name, work):
    shape = work.val()
    report = verify(shape, name)
    if report["solids"] != 1:
        raise ValueError(f"{name} must be a single solid")
    v, f = shape.tessellate(0.015, 0.09)
    mesh = tm.Trimesh([p.toTuple() for p in v], f, process=False)
    mesh.merge_vertices(digits_vertex=7)
    mesh.remove_unreferenced_vertices()
    delta = np.max(abs(mesh.extents - report["bounds_mm"]))
    if delta > 0.08 or abs(mesh.volume / report["volume_mm3"] - 1) > 0.01:
        raise ValueError(f"Tessellation error {delta} mm or volume drift >1%")
    return Part(name, mesh, shape)


def normalize(text):
    return "".join(
        c
        for c in unicodedata.normalize("NFKD", text.lower())
        if not unicodedata.combining(c)
    ).strip()


CATALOG = {}
ALIASES = {}
for row in (
    Path(__file__).with_name("catalog.tsv").read_text(encoding="utf8").splitlines()
):
    key, category, title, slovak, en, sk = row.split("\t")
    CATALOG[key] = dict(category=category, title=title, sk_name=slovak, en=en, sk=sk)
    for alias in (key, key.replace("-", " "), slovak, title.split(" • ")[-1]):
        ALIASES[normalize(alias)] = key


def analyze(job):
    choices = set(job) & {
        "prompt",
        "design",
        "photo",
        "drawing",
        "views",
        "mesh",
        "cad",
        "recon",
    }
    if len(choices) != 1:
        raise ValueError(
            "Choose exactly one design, prompt, photo, views, drawing, mesh, cad or recon source"
        )
    mode = choices.pop()
    if mode not in ("prompt", "design"):
        return mode, job.get("parameters", {})
    text = normalize(job[mode])
    text = re.sub(
        r"^(?:vytvor|urob|chcem|make|create|design) (?:a |an |3d model )?", "", text
    )
    text = re.sub(r"\s*=\s*", "=", text)
    fields = text.split()
    params = dict(job.get("parameters", {}))
    while fields and "=" in fields[-1]:
        k, v = fields.pop().split("=")
        if k in params:
            raise ValueError("Duplicate parameter")
        params[k] = float(v.removesuffix("mm"))
    key = ALIASES.get(" ".join(fields))
    if not key:
        raise ValueError(
            "Unsupported brief. Supply explicit CAD operations or new detailed source geometry."
        )
    return key, params


def generate(job, root, folder):
    key, params = analyze(job)
    evidence = {"design": key, "parameters": params}
    if key in CATALOG:
        from .recipes import create

        parts, joint = create(key, params)
        return parts, joint, evidence
    if key in ("photo", "views", "drawing"):
        from .images import reconstruct

        part, info = reconstruct(key, job[key], params, root, folder)
        return [part], None, evidence | info
    if params:
        raise ValueError("Supply parameters inside the source CAD or RECON3D project")
    source = root / job[key]
    if key == "cad":
        import cadquery as cq

        path = folder / "source.step"
        evidence["cad"] = build(source, path)["reopened"]
        part = solid("body", cq.importers.importStep(str(path)))
    else:
        if key == "recon":
            from recon3d.workflow import run_job

            detail = run_job(source, folder / "reconstruction")
            if detail["export_units"] != "mm":
                raise ValueError("RECON3D needs a metric scale")
            source = folder / "reconstruction/model.npz"
        data = load_mesh(source)
        if data.units != "mm":
            raise ValueError("Metric mesh required")
        part = Part("body", triangle_mesh(data))
    return [part], None, evidence
