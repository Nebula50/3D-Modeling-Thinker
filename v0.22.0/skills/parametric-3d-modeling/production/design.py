"""Small, explicit design language. Unknown constraints must never silently disappear."""

from dataclasses import dataclass, field
import re
from pathlib import Path
import unicodedata

import numpy as np
import trimesh as tm

from surface_mesh import PROFILES, tessellate
from cad_operations import verify, build
from recon3d.mesh import load_mesh
from .quality import triangle_mesh


@dataclass
class Part:
    name: str
    mesh: tm.Trimesh
    shape: object = None
    fidelity: dict = field(default_factory=dict)


def solid(name, work, quality="fine"):
    if len(work.vals()) != 1:
        raise ValueError(f"{name} must be a single CAD object")
    shape = work.val()
    report = verify(shape, name)
    if report["solids"] != 1:
        raise ValueError(f"{name} must be a single solid")
    v, f, metrics = tessellate(shape, report, quality)
    mesh = tm.Trimesh(v, f, process=False)
    return Part(name, mesh, shape, metrics)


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
        "step",
        "recon",
    }
    if len(choices) != 1:
        raise ValueError(
            "Choose exactly one design, prompt, photo, views, drawing, mesh, cad, step or recon source"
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
    if "denoise_mm" in job and (key != "mesh" or "split" in job):
        raise ValueError(
            "Denoise only a standalone organic mesh without mechanical splits"
        )
    quality = job.get("quality", "fine")
    if quality not in PROFILES:
        raise ValueError("Choose fine or macro quality")
    evidence = {"design": key, "parameters": params, "quality": quality}
    if key in CATALOG:
        from .recipes import create

        parts, joint = create(key, params, quality)
        return parts, joint, evidence
    if key in ("photo", "views", "drawing"):
        from .images import reconstruct

        part, info = reconstruct(key, job[key], params, root, folder, quality)
        return [part], None, evidence | info
    if params:
        raise ValueError("Supply parameters inside the source CAD or RECON3D project")
    source = root / job[key]
    if key in ("cad", "step"):
        import cadquery as cq

        path = source
        if key == "cad":
            path = folder / "source.step"
            evidence["cad"] = build(source, path)["reopened"]
        part = solid("body", cq.importers.importStep(str(path)), quality)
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
        mesh = triangle_mesh(data)
        info = dict(method="source mesh", reference_surface_available=False)
        if "denoise_mm" in job:
            from .scan import denoise

            mesh, info = denoise(mesh, job["denoise_mm"])
        part = Part("body", mesh, fidelity=info)
    return [part], None, evidence
