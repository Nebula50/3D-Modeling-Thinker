"""Generate and measure a fresh mesh against the source B-rep, in millimetres."""

import numpy as np

# Max sampled surface error, boundary deflection and angular setting (radians).
PROFILES = {"fine": (0.004, 0.0009, 0.038), "macro": (0.0015, 0.00045, 0.023)}
MAX_TRIANGLES = 420_000


def surface_distances(face, triangles):
    """Distances to the supporting surface at chord midpoints and facet centers."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface

    kind = face.geomType()
    if kind == "PLANE":
        return np.empty(0)
    adaptor = BRepAdaptor_Surface(face.wrapped)
    analytic = kind in ("CYLINDER", "SPHERE", "TORUS", "CONE")
    # Deterministic bounded sampling on expensive free-form patches.
    limit = 2048 if kind == "EXTRUSION" else 96
    if not analytic and len(triangles) > limit:
        triangles = triangles[np.linspace(0, len(triangles) - 1, limit, dtype=int)]
    a, b, c = triangles.transpose(1, 0, 2)
    points = np.vstack(((a + b) / 2, (b + c) / 2, (c + a) / 2, (a + b + c) / 3))
    if not analytic:
        from OCP.BRep import BRep_Tool
        from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
        from OCP.gp import gp_Pnt

        surface = BRep_Tool.Surface_s(face.wrapped)
        project = GeomAPI_ProjectPointOnSurf()
        project.Init(
            surface,
            adaptor.FirstUParameter(),
            adaptor.LastUParameter(),
            adaptor.FirstVParameter(),
            adaptor.LastVParameter(),
            1e-8,
        )
        errors = []
        for point in points:
            project.Perform(gp_Pnt(*point))
            if not project.NbPoints():
                raise ValueError(f"Cannot measure {kind} patch")
            errors.append(project.LowerDistance())
        return np.asarray(errors)
    geometry = getattr(adaptor, kind.title())()
    system = geometry.Position()
    delta = points - system.Location().Coord()
    if kind == "SPHERE":
        return abs(np.linalg.norm(delta, axis=1) - geometry.Radius())
    axis = np.asarray(system.Direction().Coord())
    height = delta @ axis
    radial = np.linalg.norm(delta - height[:, None] * axis, axis=1)
    if kind == "TORUS":
        return abs(
            np.hypot(radial - geometry.MajorRadius(), height) - geometry.MinorRadius()
        )
    if kind == "CONE":
        angle = geometry.SemiAngle()
        return abs(
            (radial - geometry.RefRadius()) * np.cos(angle) - height * np.sin(angle)
        )
    return abs(radial - geometry.Radius())


def refine_patch(face, poly, v, f, tolerance, budget):
    """Bisect high-error internal chords in UV. Keep every trim edge untouched.

    Both triangles sharing a chosen edge are split in the same pass. Splitting
    only mutually preferred edges gives one consistent diagonal per triangle.
    """
    from OCP.BRepAdaptor import BRepAdaptor_Surface

    surface = BRepAdaptor_Surface(face.wrapped)
    if not poly.HasUVNodes() or surface.IsUPeriodic() or surface.IsVPeriodic():
        return v, f
    uv = np.array([poly.UVNode(i).Coord() for i in range(1, len(v) + 1)])
    for _ in range(12):
        start = f.ravel()
        end = f[:, [1, 2, 0]].ravel()
        codes = np.minimum(start, end) * len(v) + np.maximum(start, end)
        key, inverse, counts = np.unique(codes, return_inverse=True, return_counts=True)
        a, b = np.divmod(key, len(v))
        inverse = inverse.ravel()
        mid = (uv[a] + uv[b]) * 0.5
        points = np.array([surface.Value(u, w).Coord() for u, w in mid])
        chord = v[b] - v[a]
        t = np.einsum("ij,ij->i", points - v[a], chord) / np.maximum(
            np.einsum("ij,ij->i", chord, chord), 1e-30
        )
        err = np.linalg.norm(points - v[a] - chord * np.clip(t, 0, 1)[:, None], axis=1)
        # Trim curves are shared between CAD faces, so only OCC can refine them.
        err[counts != 2] = 0
        if err.max(initial=0) <= tolerance:
            break
        # Tie-break equal errors by the same edge index on both incident faces.
        rank = np.argsort(np.argsort(err, kind="stable"))
        best = rank[inverse].reshape(-1, 3).argmax(axis=1)
        chosen = inverse.reshape(-1, 3)[np.arange(len(f)), best]
        use = (np.bincount(chosen, minlength=len(key)) == 2) & (err > tolerance)
        ids = np.flatnonzero(use)
        if not len(ids):
            break
        if len(f) + 2 * len(ids) > budget:
            raise ValueError("Surface refinement exceeded triangle budget")
        mask = use[chosen]
        i, j, k = f[
            np.nonzero(mask)[0][:, None], (best[mask, None] + np.arange(3)) % 3
        ].T
        m = np.searchsorted(ids, chosen[mask]) + len(v)
        f = np.vstack((f[~mask], np.c_[i, m, k], np.c_[m, j, k]))
        v = np.vstack((v, points[ids]))
        uv = np.vstack((uv, mid[ids]))
    return v, f


def triangulate(shape, boundary, interior, angle):
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.IMeshTools import IMeshTools_Parameters
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location

    fresh = shape.copy(mesh=False)
    parameters = IMeshTools_Parameters()
    parameters.Relative = False
    parameters.Deflection = boundary
    parameters.DeflectionInterior = interior
    parameters.Angle = angle
    parameters.AngleInterior = 3 * angle
    parameters.InParallel = False  # concurrency belongs to the job queue
    mesher = BRepMesh_IncrementalMesh(fresh.wrapped, parameters)
    if not mesher.IsDone():
        raise ValueError("Surface triangulation failed")
    vertices, faces, metrics = [], [], {}
    offset = count = 0
    for face in fresh.Faces():
        loc = TopLoc_Location()
        poly = BRep_Tool.Triangulation_s(face.wrapped, loc)
        if poly is None or not poly.NbTriangles():
            raise ValueError("Missing surface in triangulation")
        count += poly.NbTriangles()
        if count > MAX_TRIANGLES:
            raise ValueError(
                f"Surface exceeds {MAX_TRIANGLES} triangles. Separate large parts."
            )
        transform = loc.Transformation()
        v = np.array(
            [
                poly.Node(i).Transformed(transform).Coord()
                for i in range(1, poly.NbNodes() + 1)
            ]
        )
        f = np.array([t.Get() for t in poly.Triangles()], dtype=np.int64) - 1
        if face.wrapped.Orientation() == TopAbs_REVERSED:
            f = f[:, [0, 2, 1]]
        if face.geomType() in ("EXTRUSION", "BEZIER", "BSPLINE"):
            v, f = refine_patch(
                face, poly, v, f, interior, MAX_TRIANGLES - count + len(f)
            )
            count += len(f) - poly.NbTriangles()
        errors = surface_distances(face, v[f])
        if not np.isfinite(errors).all():
            raise ValueError("Invalid surface measurement")
        stat = metrics.setdefault(
            face.geomType(),
            dict(faces=0, triangles=0, added_triangles=0, samples=0, max_mm=0.0),
        )
        stat["faces"] += 1
        stat["triangles"] += len(f)
        stat["added_triangles"] += len(f) - poly.NbTriangles()
        stat["samples"] += len(errors)
        stat["max_mm"] = max(stat["max_mm"], float(errors.max(initial=0)))
        vertices.append(v)
        faces.append(f + offset)
        offset += len(v)
    raw = np.vstack(vertices)
    _, keep, inverse = np.unique(
        raw.round(7), axis=0, return_index=True, return_inverse=True
    )
    return raw[keep], inverse.ravel()[np.vstack(faces)], metrics


def tessellate(shape, reference, quality="fine", dimension_mm=0.001):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    if quality not in PROFILES:
        raise ValueError("Choose fine or macro quality")
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.wrapped, props, 1e-9, True)
    target, boundary, angle = PROFILES[quality]
    # OCC couples the two directions of toroidal fillets. A conservative
    # starting angle there avoids oversampling both directions quadratically.
    # Absolute edge and surface error gates stay identical.
    if any(f.geomType() == "TORUS" for f in shape.Faces()):
        angle = 0.060 if quality == "fine" else 0.035
    interior = 0.7 * target
    history = []
    for _ in range(3):
        v, f, surfaces = triangulate(
            shape, min(boundary, dimension_mm), interior, angle
        )
        # Exclude an assembly offset from the volume integral.
        a, b, c = (v - v.mean(axis=0))[f].transpose(1, 0, 2)
        volume = np.einsum("ij,ij->", a, np.cross(b, c)) / 6
        drift = abs(volume / props.Mass() - 1)
        extent = abs(np.ptp(v, axis=0) - reference["bounds_mm"]).max()
        corner = max(
            abs(v.min(axis=0) - reference["min_corner_mm"]).max(),
            abs(v.max(axis=0) - reference["max_corner_mm"]).max(),
        )
        error = max(t["max_mm"] for t in surfaces.values())
        history.append(
            dict(
                triangles=len(f),
                max_sampled_mm=error,
                extent_error_mm=float(extent),
                corner_error_mm=float(corner),
                relative_volume_error=float(drift),
                angle_rad=angle,
                boundary_mm=min(boundary, dimension_mm),
                interior_mm=interior,
            )
        )
        if error <= target and max(extent, corner) <= dimension_mm and drift <= 0.001:
            return (
                v,
                f,
                dict(
                    method="absolute CAD tessellation",
                    quality=quality,
                    target_sampled_mm=target,
                    dimension_mm=dimension_mm,
                    attempts=history,
                    surfaces=surfaces,
                ),
            )
        # Rebuild from the analytic source. Never relax the acceptance limits.
        boundary *= 0.45
        interior *= 0.45
        angle *= 0.75
    raise ValueError(f"CAD fidelity check failed: {history}")
