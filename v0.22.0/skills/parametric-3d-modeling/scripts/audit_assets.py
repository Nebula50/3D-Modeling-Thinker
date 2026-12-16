"""Audit visual asset exchange by exporting and reopening files in Blender."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile

import bpy
from mathutils import Vector


GEOMETRY_TOLERANCE = 2e-5
NORMAL_TOLERANCE = 2e-3
IMAGE_TOLERANCE = 2 / 255
PRECISION_TARGET_MM = .001


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        draft = Path(temp) / path.name
        draft.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        draft.replace(path)


def load_asset(path, obj_scale=1.0):
    if not path.is_file():
        raise ValueError(f"Asset file does not exist: {path}")
    if path.suffix.lower() not in (".glb", ".obj"):
        raise ValueError("Asset must be GLB or OBJ")
    clear_scene()
    if path.suffix.lower() == ".glb":
        status = bpy.ops.import_scene.gltf(filepath=str(path))
    else:
        status = bpy.ops.wm.obj_import(filepath=str(path), global_scale=obj_scale, forward_axis="NEGATIVE_Z", up_axis="Y")
    if "FINISHED" not in status:
        raise ValueError(f"Import failed: {path.name}")
    bpy.context.view_layer.update()
    if not any(obj.type == "MESH" for obj in bpy.context.scene.objects):
        raise ValueError(f"Imported file contains no mesh objects: {path.name}")


def image_texture(nodes, directory, name, samples, colorspace):
    path = directory / f"{name}.png"
    image = bpy.data.images.new(name, width=2, height=2, alpha=False)
    image.colorspace_settings.name = colorspace
    image.pixels[:] = [v for sample in samples for v in (*sample, 1)]
    image.filepath_raw = str(path)
    image.file_format = "PNG"
    image.save()
    bpy.data.images.remove(image)
    # Use the saved texels as the reference so the comparison uses identical PNG precision.
    image = bpy.data.images.load(str(path))
    image.colorspace_settings.name = colorspace
    image.pack()
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = image
    return texture


def fixture_scene(directory):
    clear_scene()
    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.scene.unit_settings.scale_length = 1

    paint = bpy.data.materials.new("Paint")
    paint.use_nodes = True
    painted = paint.node_tree.nodes.get("Principled BSDF")
    painted.inputs["Base Color"].default_value = (.31, .48, .67, 1)
    painted.inputs["Metallic"].default_value = .64
    painted.inputs["Roughness"].default_value = .23

    trim = bpy.data.materials.new("Trim")
    trim.use_nodes = True
    nodes = trim.node_tree.nodes
    connect = trim.node_tree.links.new
    shader = nodes.get("Principled BSDF")
    albedo = image_texture(nodes, directory, "albedo",
                           [(0.8, 0.3, 0.1), (0.2, 0.5, 0.8), (0.2, 0.7, 0.3), (0.9, 0.8, 0.4)], "sRGB")
    response = image_texture(nodes, directory, "roughness-metallic",
                             [(1, .32, .91), (1, .68, .12), (1, .51, .42), (1, .83, .4)], "Non-Color")
    normal = image_texture(nodes, directory, "normal",
                           [(.52, .48, .99), (.58, .51, .98), (.41, .5, .99), (.5, .56, .99)], "Non-Color")
    split = nodes.new("ShaderNodeSeparateColor")
    normal_map = nodes.new("ShaderNodeNormalMap")
    connect(albedo.outputs["Color"], shader.inputs["Base Color"])
    connect(response.outputs["Color"], split.inputs["Color"])
    connect(split.outputs["Green"], shader.inputs["Roughness"])
    connect(split.outputs["Blue"], shader.inputs["Metallic"])
    connect(normal.outputs["Color"], normal_map.inputs["Color"])
    connect(normal_map.outputs["Normal"], shader.inputs["Normal"])

    parent = bpy.data.objects.new("VehicleAssembly", None)
    bpy.context.scene.collection.objects.link(parent)
    parent.location = (1.2, -.8, .3)
    parent.rotation_euler = (.11, -.23, .42)
    for index, name in enumerate(("FrontPanel", "DoorPanel")):
        mesh = bpy.data.meshes.new(f"{name}Geometry")
        mesh.from_pydata(
            [(-.6, -.25, 0), (.6, -.25, .02), (.6, .25, .13), (-.6, .25, .01), (0, 0, .055)],
            [],
            [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)],
        )
        mesh.update()
        mesh.materials.append(paint)
        mesh.materials.append(trim)
        uv = mesh.uv_layers.new(name="PanelUV")
        uv_values = ((0, 0), (1, 0), (1, 1), (0, 1), (.46, .53))
        for loop in mesh.loops:
            uv.data[loop.index].uv = uv_values[loop.vertex_index]
        for face in mesh.polygons:
            face.material_index = face.index % 2
            face.use_smooth = True
        mesh.normals_split_custom_set(
            [Vector((-.03 * (loop.vertex_index + 1), -.09, 1)).normalized() for loop in mesh.loops]
        )
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        obj.parent = parent
        obj.location = (index * 1.4, .18 * index, .23 * index)
        obj.rotation_euler = (index * .05, -.13, .08)
        obj.scale = (.84 + .15 * index, 1.13, .94)
    bpy.context.view_layer.update()


def _channel_node(socket):
    """Trace one Principled input to its image texture, including packed channels."""
    packed = None
    for _ in range(5):
        if not socket.is_linked:
            break
        link = socket.links[0]
        node = link.from_node
        if node.type == "TEX_IMAGE":
            return node.image, packed
        if node.type in {"SEPARATE_COLOR", "SEPRGB"}:
            packed = link.from_socket.name
            socket = node.inputs[0]
        elif node.type == "NORMAL_MAP":
            socket = node.inputs["Color"]
        else:
            break
    return None, None


def appearance(material):
    if not material.use_nodes:
        return {}
    shader = next((node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
    if shader is None:
        return {}
    result = {}
    for key in ("Base Color", "Roughness", "Metallic", "Normal"):
        socket = shader.inputs[key]
        image, packed_channel = _channel_node(socket)
        if image is not None:
            result[key] = {"image": image.name, "size": list(image.size),
                           "color_space": image.colorspace_settings.name, "packed_channel": packed_channel}
        elif socket.is_linked:
            result[key] = {"link": socket.links[0].from_node.type}
        elif key != "Normal":
            value = socket.default_value
            result[key] = {"value": list(value) if key == "Base Color" else value}
    return result


def corners(obj):
    mesh = obj.data
    mesh.calc_loop_triangles()
    normal_transform = obj.matrix_world.to_3x3().inverted_safe().transposed()
    uv = mesh.uv_layers.active
    result = []
    for triangle in mesh.loop_triangles:
        material = mesh.materials[triangle.material_index]
        points = []
        for loop in triangle.loops:
            position = obj.matrix_world @ mesh.vertices[mesh.loops[loop].vertex_index].co
            normal = (normal_transform @ mesh.corner_normals[loop].vector).normalized()
            texcoord = uv.data[loop].uv if uv else ()
            points.append((tuple(position), tuple(texcoord), tuple(normal)))
        points.sort(key=lambda point: tuple(round(x, 6) for x in point[0]))
        result.append((points, material.name if material else None))
    result.sort(key=lambda face: tuple(round(x, 6) for vertex in face[0] for x in vertex[0]))
    return result


def inventory(include_corners=False):
    bpy.context.view_layer.update()
    meshes, hierarchy, materials = {}, {}, {}
    low, high = [float("inf")] * 3, [-float("inf")] * 3
    has_vertices = False
    for obj in bpy.context.scene.objects:
        hierarchy[obj.name] = {"type": obj.type, "parent": obj.parent.name if obj.parent else None,
                               "world_matrix": [list(row) for row in obj.matrix_world]}
        if obj.type != "MESH":
            continue
        mesh = obj.data
        mesh.calc_loop_triangles()
        transform = obj.matrix_world
        for vertex in mesh.vertices:
            has_vertices = True
            point = transform @ vertex.co
            for axis, value in enumerate(point):
                low[axis] = min(low[axis], value)
                high[axis] = max(high[axis], value)
        assignments = Counter(
            mesh.materials[face.material_index].name
            if mesh.materials and mesh.materials[face.material_index] else None
            for face in mesh.loop_triangles
        )
        meshes[obj.name] = {"triangles": len(mesh.loop_triangles), "uv_sets": [uv.name for uv in mesh.uv_layers],
                            "corner_normals": len(mesh.corner_normals), "material_triangles": dict(assignments)}
        if include_corners:
            meshes[obj.name]["corners"] = corners(obj)
        materials.update((material.name, appearance(material)) for material in mesh.materials if material)
    if not has_vertices:
        raise ValueError("Scene contains no mesh geometry")
    unit_scale = bpy.context.scene.unit_settings.scale_length
    return {
        "meshes": meshes, "materials": materials, "hierarchy": hierarchy,
        "bounds_in_blender_units": [low, high],
        "meters_per_blender_unit": unit_scale,
    }


def _asset_document(path):
    """Read GLB 2.0 metadata and identify which texture bytes are embedded."""
    with path.open("rb") as stream:
        header = stream.read(20)
        if len(header) != 20:
            raise ValueError("GLB header is truncated")
        magic, version, length, chunk_size, chunk_type = struct.unpack("<4sIIII", header)
        if magic != b"glTF" or version != 2 or length != path.stat().st_size or chunk_type != 0x4E4F534A:
            raise ValueError("File is not a valid GLB 2.0 container")
        if chunk_size > length - 20:
            raise ValueError("GLB metadata chunk is truncated")
        doc = json.loads(stream.read(chunk_size))
        binary = stream.read(8)
        offset = stream.tell()
        if binary:
            byte_size, tag = struct.unpack("<I4s", binary)
            if tag != b"BIN\x00" or offset + byte_size != length:
                raise ValueError("GLB binary chunk is invalid")
        embedded = {}
        for index, image in enumerate(doc.get("images", [])):
            view_id = image.get("bufferView")
            if view_id is None:
                continue
            view = doc["bufferViews"][view_id]
            start = view.get("byteOffset", 0)
            size = view["byteLength"]
            if not binary or view["buffer"] != 0 or start < 0 or size <= 0 or start + size > byte_size:
                raise ValueError("GLB contains an invalid embedded image range")
            stream.seek(offset + start)
            embedded[index] = {"mime": image["mimeType"], "bytes": size,
                               "sha256": hashlib.sha256(stream.read(size)).hexdigest()}
    return doc, embedded


def _texture_channels(path):
    doc, images = _asset_document(path)
    result = {}
    for definition in doc.get("materials", []):
        pbr = definition.get("pbrMetallicRoughness", {})
        channels = {"albedo": pbr.get("baseColorTexture"), "normal": definition.get("normalTexture"),
                    "roughness_metallic": pbr.get("metallicRoughnessTexture")}
        result[definition.get("name")] = {
            channel: {"uv_set": info.get("texCoord", 0),
                      "embedded_image": images.get(doc["textures"][info["index"]].get("source"))}
            for channel, info in channels.items() if info is not None
        }
    return result


def _image_values(material):
    shader = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    result = {}
    for name in ("Base Color", "Normal", "Roughness", "Metallic"):
        image, channel = _channel_node(shader.inputs[name])
        if image is None:
            continue
        pixels = list(image.pixels)
        if channel is not None:
            pixels = pixels[{"Red": 0, "Green": 1, "Blue": 2, "R": 0, "G": 1, "B": 2}[channel]::4]
        result[name] = pixels
    return result


def _maxdiff(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def _extent(scene):
    low, high = scene["bounds_in_blender_units"]
    return [b - a for a, b in zip(low, high, strict=True)]


def _compare_geometry(source, reopened):
    fresh = reopened["meshes"]
    if set(source["meshes"]) != set(fresh):
        raise ValueError("Mesh object names changed on exchange")
    errors = {"position": 0.0, "uv": 0.0, "corner_normal": 0.0}
    assignments_match = True
    for name, old in source["meshes"].items():
        new = fresh[name]
        assignments_match &= old["material_triangles"] == new["material_triangles"]
        for (c1, m1), (c2, m2) in zip(old["corners"], new["corners"], strict=True):
            assignments_match &= m1 == m2
            for first, second in zip(c1, c2, strict=True):
                for key, a, b in zip(errors, first, second, strict=True):
                    errors[key] = max(errors[key], _maxdiff(a, b))
    vertex_error_mm = errors["position"] * 1000
    extent_error_mm = _maxdiff(_extent(source), _extent(reopened)) * 1000
    return {"max_absolute_component_error": errors, "material_assignments_preserved": assignments_match,
            "digital_precision": {"target_mm": PRECISION_TARGET_MM, "max_vertex_component_error_mm": vertex_error_mm,
                                  "max_extent_error_mm": extent_error_mm,
                                  "within_target": max(vertex_error_mm, extent_error_mm) <= PRECISION_TARGET_MM},
            "passed": (assignments_match and errors["position"] <= GEOMETRY_TOLERANCE
                       and errors["uv"] <= GEOMETRY_TOLERANCE and errors["corner_normal"] <= NORMAL_TOLERANCE)}


def _compare_hierarchy(source, reopened):
    old, new = source["hierarchy"], reopened["hierarchy"]
    hierarchy_preserved = set(old) == set(new) and all(old[key]["parent"] == new[key]["parent"] for key in old)
    error = None
    if hierarchy_preserved:
        error = max(_maxdiff(row1, row2) for key in old
                    for row1, row2 in zip(old[key]["world_matrix"], new[key]["world_matrix"], strict=True))
    return {"hierarchy_preserved": hierarchy_preserved, "max_world_matrix_component_error": error,
            "passed": hierarchy_preserved and error is not None and error <= GEOMETRY_TOLERANCE}


def run_fixture(destination):
    if destination.exists():
        raise ValueError(f"Choose a new output directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        work = Path(temp) / "asset-audit"
        work.mkdir()
        fixture_scene(work)
        source = inventory(include_corners=True)
        trim_before = source["materials"]["Trim"]
        reference_images = _image_values(bpy.data.materials["Trim"])
        glb = work / "visual-fixture.glb"
        obj = work / "visual-fixture.obj"
        bpy.ops.wm.save_as_mainfile(filepath=str(work / "visual-fixture.blend"))
        bpy.ops.export_scene.gltf(filepath=str(glb), export_format="GLB", export_animations=False,
                                  export_texcoords=True, export_materials="EXPORT", export_normals=True)
        bpy.ops.wm.obj_export(filepath=str(obj), global_scale=1000.0, export_materials=True, export_pbr_extensions=True,
                              export_uv=True, export_normals=True, forward_axis="NEGATIVE_Z", up_axis="Y",
                              path_mode="STRIP")

        load_asset(glb)
        reopened = inventory(include_corners=True)
        result_glb = _compare_geometry(source, reopened)
        transforms = _compare_hierarchy(source, reopened)
        channels = _texture_channels(glb)
        embedded = channels.get("Trim", {})
        maps_verified = set(embedded) == {"albedo", "normal", "roughness_metallic"} and all(
            item["embedded_image"] is not None and item["uv_set"] == 0 for item in embedded.values()
        )
        actual_images = _image_values(bpy.data.materials["Trim"])
        image_errors = {key: _maxdiff(reference_images[key], actual_images[key]) for key in reference_images
                        if key in actual_images}
        image_check = set(image_errors) == {"Base Color", "Normal", "Metallic", "Roughness"} and all(
            error <= IMAGE_TOLERANCE for error in image_errors.values()
        )
        trim_after = reopened["materials"]["Trim"]
        color_spaces_match = {
            key: trim_after.get(key, {}).get("color_space") == channel["color_space"]
            for key, channel in trim_before.items()
        }
        packing_match = all(trim_after.get(key, {}).get("packed_channel") == trim_before[key]["packed_channel"]
                            for key in ("Metallic", "Roughness"))
        glb_paint = reopened["materials"]["Paint"]
        paint_error = {name: (_maxdiff(ch["value"], glb_paint[name]["value"]) if name == "Base Color"
                             else abs(ch["value"] - glb_paint[name]["value"]))
                       for name, ch in source["materials"]["Paint"].items()}
        paint_check = max(paint_error.values()) <= GEOMETRY_TOLERANCE

        load_asset(obj, obj_scale=.001)
        imported_obj = inventory(include_corners=True)
        result_obj = _compare_geometry(source, imported_obj)
        mtl = obj.with_suffix(".mtl").read_text(encoding="utf-8")
        mtl_channels = sorted({line.split()[0] for line in mtl.splitlines()
                               if line.startswith(("map_", "bump", "norm", "Pr ", "Pm "))})
        mtl_images = [line.split()[-1] for line in mtl.splitlines() if line.startswith(("map_", "bump ", "norm "))]
        portable_mtl = len(mtl_images) >= 2 and all(Path(name).name == name and (work / name).is_file()
                                                    for name in mtl_images)
        obj_trim = imported_obj["materials"]["Trim"]
        obj_images = [key for key, channel in obj_trim.items() if "image" in channel]
        report = {
            "blender": bpy.app.version_string,
            "source": {"mesh_objects": len(source["meshes"]), "triangles": sum(m["triangles"] for m in source["meshes"].values()),
                       "materials": sorted(source["materials"]), "millimeters_per_unit": 1000},
            "glb": {**result_glb, "passed": all((result_glb["passed"], result_glb["digital_precision"]["within_target"], transforms["passed"], maps_verified,
                                                   image_check, paint_check, all(color_spaces_match.values()), packing_match)),
                    "transforms": transforms, "texture_channels": channels,
                    "max_imported_texel_error": image_errors, "max_scalar_material_error": paint_error,
                    "texture_color_spaces_match": color_spaces_match, "texture_packing_preserved": packing_match,
                    "bounds_in_meters": reopened["bounds_in_blender_units"]},
            "obj": {**result_obj, "passed": result_obj["passed"] and portable_mtl and result_obj["digital_precision"]["within_target"],
                    "hierarchy_preserved": _compare_hierarchy(source, imported_obj)["hierarchy_preserved"],
                    "bounds_in_fixture_units": imported_obj["bounds_in_blender_units"],
                    "mtl_records": mtl_channels, "mtl_image_references_portable": portable_mtl,
                    "reimported_texture_channels": obj_images,
                    "reimported_texture_color_spaces": {key: obj_trim[key]["color_space"] for key in obj_images},
                    "scale_convention": "OBJ coordinates in mm, imported to Blender at 0.001 m per unit"},
        }
        save_json(work / "visual-asset-audit.json", report)
        work.rename(destination)
    return report["glb"]["passed"] and report["obj"]["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fixture = commands.add_parser("fixture", help="Export, reopen and compare the Blender regression asset")
    fixture.add_argument("output", type=Path)
    inspect = commands.add_parser("inspect", help="Report metadata from a GLB or OBJ opened in Blender")
    inspect.add_argument("input", type=Path)
    inspect.add_argument("report", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if args.command == "fixture":
        if not run_fixture(args.output.resolve()):
            raise ValueError("Asset exchange fixture failed validation. See visual-asset-audit.json")
    else:
        source = args.input.resolve()
        load_asset(source)
        report = {"blender": bpy.app.version_string, "input": str(source), **inventory()}
        if source.suffix.lower() == ".glb":
            report["embedded_pbr_maps"] = _texture_channels(source)
        save_json(args.report.resolve(), report)


if __name__ == "__main__":
    main()
