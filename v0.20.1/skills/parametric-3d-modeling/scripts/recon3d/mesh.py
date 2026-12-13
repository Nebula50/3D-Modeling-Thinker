"""Triangle mesh container, topology queries and file I/O.

Conventions: right-handed, Z up, millimetres unless ``Mesh.units`` says otherwise.
Faces are counter-clockwise when seen from outside (outward normals).

Per-face *provenance* separates what the user supplied from what the system
measured or guessed:

    0 PRESERVED      - original geometry, not changed by evidence
    1 RECONSTRUCTED  - positioned from measured image/depth/multi-view evidence
    2 ESTIMATED      - inferred (symmetry, inflation, hole fill, unobserved side)
    3 MEASURED       - supported by an explicitly designated metric measurement
"""
from __future__ import annotations

import json
import struct
import xml.etree.ElementTree as ET
import zipfile
from pathlib import PurePosixPath
from pathlib import Path

import numpy as np
from scipy import sparse

from . import util

PRESERVED, RECONSTRUCTED, ESTIMATED, MEASURED = range(4)
PROV_NAMES = {0: "preserved", 1: "reconstructed", 2: "estimated", 3: "measured"}
PROV_COLORS = np.array([[150, 160, 178], [58, 168, 112], [240, 150, 48], [46, 113, 220]], dtype=np.uint8)


class MeshError(ValueError):
    pass


class Mesh:
    def __init__(self, vertices, faces, face_prov=None, face_part=None, face_rgb=None,
                 name="mesh", units="mm", part_names=None, meta=None):
        v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
        f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        if not np.isfinite(v).all():
            raise MeshError("Mesh vertices must be finite")
        if len(f) and (f.min() < 0 or f.max() >= len(v)):
            raise MeshError("Face index outside the vertex array")
        self.v = np.ascontiguousarray(v)
        self.f = np.ascontiguousarray(f)
        m = len(self.f)
        self.face_prov = np.zeros(m, np.uint8) if face_prov is None else np.asarray(face_prov, np.uint8).reshape(m)
        self.face_part = np.full(m, -1, np.int32) if face_part is None else np.asarray(face_part, np.int32).reshape(m)
        self.face_rgb = None if face_rgb is None else np.asarray(face_rgb, np.uint8).reshape(m, 3)
        self.name = name
        self.units = units
        self.part_names = dict(part_names or {})
        self.meta = dict(meta or {})
        self._cache: dict = {}

    # ------------------------------------------------------------------ basics
    def copy(self) -> "Mesh":
        return Mesh(self.v.copy(), self.f.copy(), self.face_prov.copy(), self.face_part.copy(),
                    None if self.face_rgb is None else self.face_rgb.copy(), self.name, self.units,
                    dict(self.part_names), json.loads(util.dumps(self.meta)) if self.meta else {})

    def touch(self):
        """Invalidate cached topology after changing ``v`` or ``f``."""
        self._cache.clear()

    def set_vertices(self, v):
        v = np.asarray(v, np.float64)
        if v.shape != self.v.shape or not np.isfinite(v).all():
            raise MeshError("Replacement vertices must have the same shape and be finite")
        self.v = np.ascontiguousarray(v)
        self._cache.pop("normals", None)
        self._cache.pop("fn", None)
        self._cache.pop("area", None)

    @property
    def n_vertices(self):
        return len(self.v)

    @property
    def n_faces(self):
        return len(self.f)

    @property
    def bounds(self):
        if not len(self.v):
            return np.zeros((2, 3))
        return np.array([self.v.min(0), self.v.max(0)])

    def face_vectors(self):
        if "fn" not in self._cache:
            a, b, c = self.v[self.f].transpose(1, 0, 2)
            self._cache["fn"] = np.cross(b - a, c - a)
        return self._cache["fn"]

    def face_normals(self):
        vectors = self.face_vectors()
        length = np.linalg.norm(vectors, axis=1)
        return vectors / np.maximum(length[:, None], 1e-30)

    def edges(self):
        if "edges" not in self._cache:
            directed = self.f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
            edges, inverse, counts = np.unique(np.sort(directed, axis=1), axis=0,
                                                return_inverse=True, return_counts=True)
            direction = np.bincount(inverse, weights=np.sign(directed[:, 1] - directed[:, 0]),
                                    minlength=len(edges))
            self._cache["edges"] = edges, counts, direction
        return self._cache["edges"]

    def adjacency(self):
        edges = self.edges()[0]
        ij = np.concatenate((edges, edges[:, ::-1])).T
        return sparse.csr_matrix((np.ones(ij.shape[1]), tuple(ij)), shape=(self.n_vertices,) * 2)

    def scaled_to(self, size_mm):
        extent = (self.bounds[1] - self.bounds[0]).max()
        if not np.isfinite(size_mm) or size_mm <= 0 or extent <= 0:
            raise MeshError("Expected a positive target size and a nonempty mesh extent")
        result = self.copy()
        result.set_vertices((self.v - self.bounds.mean(axis=0)) * (size_mm / extent))
        result.units = "mm"
        return result

    def quality(self):
        edges, counts, direction = self.edges()
        a, b, c = (self.v[self.f] - self.bounds.mean(axis=0)).transpose(1, 0, 2)
        bad_edges = int(np.count_nonzero(counts > 2))
        boundary = int(np.count_nonzero(counts == 1))
        inconsistent = int(np.count_nonzero((counts == 2) & (direction != 0)))
        degenerate = int(np.count_nonzero(np.linalg.norm(self.face_vectors(), axis=1) <= 1e-15))
        return dict(vertices=self.n_vertices, faces=self.n_faces, boundary_edges=boundary,
                    nonmanifold_edges=bad_edges, inconsistent_edges=inconsistent,
                    degenerate_faces=degenerate, closed_edge_manifold=bool(len(edges))
                    and not (boundary or bad_edges or inconsistent or degenerate),
                    signed_volume=float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6),
                    dimensions=(self.bounds[1] - self.bounds[0]).tolist())


CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
MODEL_REL = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
REL = "http://schemas.openxmlformats.org/package/2006/relationships"
UNITS = {"micron": .001, "millimeter": 1, "centimeter": 10, "inch": 25.4,
         "foot": 304.8, "meter": 1000}
STL_TRIANGLE = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])


def _tag(name):
    return f"{{{CORE}}}{name}"


def _transform(text):
    if text is None:
        return np.eye(4)
    values = np.asarray([float(value) for value in text.split()]).reshape(4, 3)
    return np.column_stack((values, [0, 0, 0, 1]))


def read_3mf(path):
    with zipfile.ZipFile(path) as package:
        rels = ET.fromstring(package.read("_rels/.rels"))
        target = next((r.get("Target") for r in rels.findall(f"{{{REL}}}Relationship")
                       if r.get("Type") == MODEL_REL), None)
        if not target:
            raise MeshError("No 3MF model relationship was found")
        root = ET.fromstring(package.read(str(PurePosixPath(target.lstrip("/")))))
    resources = root.find(_tag("resources"))
    build = root.find(_tag("build"))
    if resources is None or build is None:
        raise MeshError("The 3MF file needs resources and a build")
    factor = UNITS.get(root.get("unit", "millimeter"))
    if factor is None:
        raise MeshError("Unsupported 3MF unit")
    objects = {o.attrib["id"]: o for o in resources.findall(_tag("object"))}
    materials = {m.attrib["id"]: [tuple(bytes.fromhex(c.attrib["displaycolor"][1:7]))
                                   for c in m.findall(_tag("base"))]
                 for m in resources.findall(_tag("basematerials"))}
    vertices, faces, colors, parts, names = [], [], [], [], {}
    offset = 0

    def visit(identifier, matrix, ancestry):
        nonlocal offset
        if identifier in ancestry or len(ancestry) >= 64 or identifier not in objects:
            raise MeshError("Invalid or cyclic 3MF component reference")
        obj = objects[identifier]
        components = obj.find(_tag("components"))
        if components is not None:
            for item in components.findall(_tag("component")):
                visit(item.attrib["objectid"], _transform(item.get("transform")) @ matrix,
                      ancestry + (identifier,))
            return
        data = obj.find(_tag("mesh"))
        if data is None:
            raise MeshError("Unsupported 3MF object type")
        v = np.array([[float(e.attrib[k]) for k in ("x", "y", "z")]
                      for e in data.find(_tag("vertices"))], float).reshape(-1, 3)
        tris = list(data.find(_tag("triangles")))
        f = np.array([[int(e.attrib[k]) for k in ("v1", "v2", "v3")]
                      for e in tris], np.int64).reshape(-1, 3)
        if len(f) and (f.min() < 0 or f.max() >= len(v)):
            raise MeshError("3MF object has an invalid triangle index")
        if np.linalg.det(matrix[:3, :3]) < 0:
            f = f[:, ::-1]
        vertices.append((v @ matrix[:3, :3] + matrix[3, :3]) * factor)
        faces.append(f + offset)
        offset += len(v)
        part = len(names)
        names[part] = obj.get("name", f"object-{identifier}")
        parts.extend([part] * len(f))
        for triangle in tris:
            group = materials.get(triangle.get("pid", obj.get("pid")), ())
            index = int(triangle.get("p1", obj.get("pindex", "0")))
            colors.append(group[index] if 0 <= index < len(group) else None)

    for item in build.findall(_tag("item")):
        visit(item.attrib["objectid"], _transform(item.get("transform")), ())
    if not faces or not any(len(f) for f in faces):
        raise MeshError("No triangles were found in the 3MF build")
    rgb = [color if color is not None else (166, 175, 190) for color in colors]
    return Mesh(np.concatenate(vertices), np.concatenate(faces), face_part=parts,
                face_rgb=rgb if any(c is not None for c in colors) else None,
                name=path.stem, part_names=names)


def write_3mf(path, mesh):
    import tempfile

    model = ET.Element("model", {"xmlns": CORE, "unit": "millimeter", "xml:lang": "en-US"})
    resources = ET.SubElement(model, "resources")
    props = {}
    indices = None
    if mesh.face_rgb is not None:
        palette, indices = np.unique(mesh.face_rgb, axis=0, return_inverse=True)
        group = ET.SubElement(resources, "basematerials", id="2")
        for color in palette:
            value = "#" + bytes(color).hex().upper()
            ET.SubElement(group, "base", name=value, displaycolor=value)
        props = {"pid": "2", "pindex": "0"}
    obj = ET.SubElement(resources, "object", id="1", type="model", name=mesh.name, **props)
    data = ET.SubElement(obj, "mesh")
    vertices = ET.SubElement(data, "vertices")
    for x, y, z in mesh.v:
        ET.SubElement(vertices, "vertex", x=str(float(x)), y=str(float(y)), z=str(float(z)))
    triangles = ET.SubElement(data, "triangles")
    for i, (a, b, c) in enumerate(mesh.f):
        assignment = {} if indices is None else {"pid": "2", "p1": str(indices[i])}
        ET.SubElement(triangles, "triangle", v1=str(a), v2=str(b), v3=str(c), **assignment)
    ET.SubElement(ET.SubElement(model, "build"), "item", objectid="1")
    rels = ET.Element("Relationships", xmlns=REL)
    ET.SubElement(rels, "Relationship", Target="/3D/3dmodel.model", Id="r0", Type=MODEL_REL)
    content = ET.Element("Types", xmlns="http://schemas.openxmlformats.org/package/2006/content-types")
    ET.SubElement(content, "Default", Extension="rels",
                  ContentType="application/vnd.openxmlformats-package.relationships+xml")
    ET.SubElement(content, "Default", Extension="model", ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml")
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        draft = Path(temp) / path.name
        with zipfile.ZipFile(draft, "w", zipfile.ZIP_DEFLATED) as package:
            package.writestr("[Content_Types].xml", ET.tostring(content))
            package.writestr("_rels/.rels", ET.tostring(rels))
            package.writestr("3D/3dmodel.model", ET.tostring(model))
        reopened = read_3mf(draft)
        if (not np.array_equal(reopened.v, mesh.v) or not np.array_equal(reopened.f, mesh.f)
                or not np.array_equal(reopened.face_rgb, mesh.face_rgb)):
            raise MeshError("Exported 3MF did not preserve geometry or colors")
        draft.replace(path)
    return reopened


def _glb_geometry(path):
    """Import static GLB triangles into Z-up millimetres. Keep node instances separate."""
    tm = util.optional("trimesh")
    if tm is None:
        raise MeshError("GLB geometry requires trimesh")
    # Keep external resource resolution off for this single-file import.
    with path.open("rb") as source:
        scene = tm.load_scene(source, file_type="glb", process=False, allow_remote=False)
    chunks, faces, parts, names = [], [], [], {}
    offset = 0
    for node in sorted(scene.graph.nodes_geometry):
        transform, key = scene.graph[node]
        piece = scene.geometry[key]
        if not isinstance(piece, tm.Trimesh) or not len(piece.faces):
            continue
        coords = tm.transform_points(piece.vertices, transform)
        points = coords[:, [0, 2, 1]] * np.array([1000., -1000., 1000.])
        triangles = np.asarray(piece.faces, dtype=np.int64)
        if np.linalg.det(transform[:3, :3]) < 0:
            triangles = triangles[:, ::-1]
        idx = len(names)
        names[idx] = str(node)
        parts.append(np.full(len(triangles), idx, np.int32))
        faces.append(triangles + offset)
        chunks.append(points)
        offset += len(points)
    if not chunks:
        raise MeshError("GLB has no triangle geometry")
    return Mesh(np.vstack(chunks), np.vstack(faces), face_part=np.concatenate(parts),
                part_names=names, name=path.stem, units="mm",
                meta={"source":"static GLB", "materials":"geometry only", "coordinates":"Z up, mm"})


def load_mesh(path):
    path = Path(path)
    extension = path.suffix.lower()
    if extension == ".glb":
        return _glb_geometry(path)
    if extension == ".3mf":
        return read_3mf(path)
    if extension == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return Mesh(data["vertices"], data["faces"],
                        face_prov=data.get("face_prov"), face_part=data.get("face_part"),
                        face_rgb=data.get("face_rgb"), name=str(data.get("name", path.stem)),
                        units=str(data.get("units", "mm")),
                        part_names={int(k): v for k, v in json.loads(str(data.get("part_names", "{}"))).items()})
    if extension == ".obj":
        vertices, faces = [], []
        with path.open() as stream:
            for line in stream:
                row = line.partition("#")[0].split()
                if row and row[0] == "v":
                    vertices.append([float(value) for value in row[1:4]])
                if row and row[0] == "f":
                    if len(row) != 4:
                        raise MeshError("Triangulate the OBJ before loading it")
                    face = [int(value.split("/")[0]) for value in row[1:]]
                    faces.append([i - 1 if i > 0 else len(vertices) + i if i < 0 else -1 for i in face])
        if not faces:
            raise MeshError("No triangles were found in the OBJ")
        return Mesh(vertices, faces, name=path.stem)
    if extension != ".stl":
        raise MeshError("Supported mesh inputs are triangle OBJ, STL, 3MF and NPZ")
    with path.open("rb") as stream:
        header = stream.read(84)
        if len(header) == 84 and path.stat().st_size == 84 + 50 * struct.unpack_from("<I", header, 80)[0]:
            points = np.fromfile(stream, dtype=STL_TRIANGLE)["v"].reshape(-1, 3)
        else:
            stream.seek(0)
            rows = (line.split() for line in stream)
            points = np.array([[float(v) for v in row[1:]] for row in rows
                               if row and row[0].lower() == b"vertex"], float)
    if not len(points) or len(points) % 3:
        raise MeshError("Invalid or empty STL")
    v, indices = np.unique(points, axis=0, return_inverse=True)
    return Mesh(v, indices.reshape(-1, 3), name=path.stem)


def save_mesh(path, mesh):
    fields = dict(vertices=mesh.v, faces=mesh.f, face_prov=mesh.face_prov,
                  face_part=mesh.face_part, part_names=json.dumps(mesh.part_names),
                  units=mesh.units, name=mesh.name)
    if mesh.face_rgb is not None:
        fields["face_rgb"] = mesh.face_rgb
    np.savez_compressed(path, **fields)
