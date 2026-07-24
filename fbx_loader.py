"""
fbx_loader.py - minimal binary FBX reader for static meshes.

Reads exactly what this viewer needs: positions, polygon indices, normals, UVs
and per-polygon material assignment. Not a general FBX importer -- no
animation, skinning, cameras, lights or scene graph transforms.

WHY HAND-ROLLED
    The alternatives are heavyweight for a tool meant to stay portable enough to
    embed in a 32-bit host. This is ~250 lines with no dependency beyond numpy.

FORMAT NOTES (binary FBX)
    Header  : "Kaydara FBX Binary  \\x00" + 2 bytes + uint32 version at offset 23.
    Records : [EndOffset][NumProperties][PropertyListLen][NameLen][Name]
              [properties...][nested records...][null terminator]
              Offsets are uint32 below version 7500 and uint64 from 7500 up --
              getting this wrong desynchronises the whole parse.
    Arrays  : [length][encoding][compressedLength][data], zlib-deflated when
              encoding == 1.

    Polygons are variable-length fans. The end of a polygon is flagged by
    NEGATIVE index, encoded as ~i (bitwise NOT), so a quad reads 3, 7, 5, ~2.
"""

from __future__ import annotations

import os
import struct
import zlib
from dataclasses import dataclass, field

import numpy as np

_HEADER = b"Kaydara FBX Binary"


@dataclass
class Mesh:
    """Triangulated mesh, ready to upload to a GPU buffer."""
    positions: np.ndarray                       # (n, 3) float32
    normals: np.ndarray                         # (n, 3) float32
    uvs: np.ndarray                             # (n, 2) float32
    material_ids: np.ndarray                    # (n // 3,) int32, per triangle
    materials: list = field(default_factory=list)

    @property
    def triangle_count(self) -> int:
        return len(self.positions) // 3

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.positions.min(axis=0), self.positions.max(axis=0)


class _Node:
    __slots__ = ("name", "props", "children")

    def __init__(self, name: str):
        self.name = name
        self.props: list = []
        self.children: list[_Node] = []

    def find(self, name: str) -> "_Node | None":
        for child in self.children:
            if child.name == name:
                return child
        return None

    def find_all(self, name: str) -> list["_Node"]:
        return [c for c in self.children if c.name == name]

    def descend(self, *names: str) -> "_Node | None":
        node = self
        for name in names:
            node = node.find(name) if node else None
        return node


class FBXError(RuntimeError):
    pass


def _read_props(buf: bytes, pos: int, count: int) -> tuple[list, int]:
    props = []
    for _ in range(count):
        code = chr(buf[pos]); pos += 1
        if code == "Y":
            props.append(struct.unpack_from("<h", buf, pos)[0]); pos += 2
        elif code in "CB":
            props.append(buf[pos] != 0); pos += 1
        elif code == "I":
            props.append(struct.unpack_from("<i", buf, pos)[0]); pos += 4
        elif code == "F":
            props.append(struct.unpack_from("<f", buf, pos)[0]); pos += 4
        elif code == "D":
            props.append(struct.unpack_from("<d", buf, pos)[0]); pos += 8
        elif code == "L":
            props.append(struct.unpack_from("<q", buf, pos)[0]); pos += 8
        elif code in "SR":
            n = struct.unpack_from("<I", buf, pos)[0]; pos += 4
            props.append(buf[pos:pos + n]); pos += n
        elif code in "fdlib":
            length, encoding, comp_len = struct.unpack_from("<III", buf, pos)
            pos += 12
            payload = buf[pos:pos + comp_len]; pos += comp_len
            if encoding == 1:
                payload = zlib.decompress(payload)
            dtype = {"f": "<f4", "d": "<f8", "l": "<i8",
                     "i": "<i4", "b": "|i1"}[code]
            props.append(np.frombuffer(payload, dtype=dtype, count=length))
        else:
            raise FBXError(f"unknown property code {code!r} at {pos}")
    return props, pos


def _parse(buf: bytes) -> _Node:
    if not buf.startswith(_HEADER):
        raise FBXError("not a binary FBX (ASCII FBX is not supported; "
                       "re-export as binary)")
    version = struct.unpack_from("<I", buf, 23)[0]
    wide = version >= 7500
    off_fmt, off_size = ("<Q", 8) if wide else ("<I", 4)
    sentinel = 25 if wide else 13

    root = _Node("root")
    root.props = [version]

    def walk(pos: int, limit: int, parent: _Node) -> None:
        while pos < limit:
            end_off = struct.unpack_from(off_fmt, buf, pos)[0]; pos += off_size
            nprop = struct.unpack_from(off_fmt, buf, pos)[0]; pos += off_size
            struct.unpack_from(off_fmt, buf, pos)[0]; pos += off_size    # plen
            nlen = buf[pos]; pos += 1
            if end_off == 0:                       # null record = end of list
                return
            name = buf[pos:pos + nlen].decode("utf-8", "replace"); pos += nlen
            node = _Node(name)
            node.props, pos = _read_props(buf, pos, nprop)
            parent.children.append(node)
            if pos < end_off - sentinel:
                walk(pos, end_off - sentinel, node)
            pos = end_off

    walk(27, len(buf), root)
    return root


def _direct_or_indexed(layer: _Node, values_key: str,
                       index_key: str) -> tuple[np.ndarray, np.ndarray | None]:
    values_node = layer.find(values_key)
    if values_node is None or not len(values_node.props):
        return np.empty(0, dtype=np.float32), None
    values = np.asarray(values_node.props[0], dtype=np.float32)
    index_node = layer.find(index_key)
    indices = None
    if index_node is not None and len(index_node.props):
        indices = np.asarray(index_node.props[0], dtype=np.int32)
    return values, indices


def load(path: str) -> Mesh:
    """Load the first mesh in `path`, triangulated and flattened."""
    with open(path, "rb") as handle:
        root = _parse(handle.read())

    objects = root.find("Objects")
    if objects is None:
        raise FBXError("no Objects node")

    geometries = [g for g in objects.find_all("Geometry") if g.find("Vertices")]
    if not geometries:
        raise FBXError("no Geometry with Vertices")

    # EVERY mesh is loaded, not just the biggest. An earlier version took
    # max(...) by vertex count, which silently dropped separate objects --
    # a model split into enclosure + connector + screws rendered as the
    # enclosure alone, looking like a featureless slab.
    transforms = _model_transforms(root, objects)
    meshes = []
    for geom in geometries:
        mesh = _load_geometry(geom, root, objects)
        geom_id = geom.props[0] if geom.props else None
        matrix = transforms.get(geom_id)
        if matrix is not None:
            _apply_transform(mesh, matrix)
        meshes.append(mesh)
    if len(meshes) == 1:
        return meshes[0]
    return _merge(meshes)


def _model_transforms(root: _Node, objects: _Node) -> dict:
    """Map geometry id -> 4x4 object transform from its parent Model node.

    WHY THIS MATTERS
        Blender exports the object's Lcl Translation/Rotation/Scaling on the
        Model node and leaves the Geometry vertices un-transformed unless the
        artist applies the transform first. Ignoring it renders raw mesh data:
        a ReXgen 2 exported with scale (0.372, 0.063, 0.318) came through
        stretched 10x along Y, and a 179.97 deg Z rotation would have silently
        swapped the X and Y axes -- on the one tool whose job is showing which
        way the axes point.
    """
    connections = root.find("Connections")
    if connections is None:
        return {}

    models = {}
    for model in objects.find_all("Model"):
        if model.props:
            models[model.props[0]] = model

    # Connections are ("OO", childId, parentId).
    child_to_parent = {}
    for entry in connections.find_all("C"):
        if len(entry.props) >= 3 and entry.props[0] == b"OO":
            child_to_parent[entry.props[1]] = entry.props[2]

    out = {}
    for geom in objects.find_all("Geometry"):
        if not geom.props:
            continue
        parent = child_to_parent.get(geom.props[0])
        model = models.get(parent)
        if model is None:
            continue
        matrix = _local_matrix(model)
        if matrix is not None:
            out[geom.props[0]] = matrix
    return out


def _is_export_convention(rotation, scaling) -> bool:
    """True for Blender's axis/unit conversion rather than an artist transform.

    Blender writes Lcl Rotation (-90, 0, 0) and uniform Lcl Scaling (100 or 1)
    on export: the first converts its Z-up world to FBX's Y-up, the second
    metres to centimetres. The Geometry vertices stay in BLENDER space.

    This renderer is Z-up like Blender, so applying that conversion is actively
    wrong -- it swaps Y and Z and inflates everything 100x. An artist transform
    (a real non-uniform scale or an arbitrary rotation) is a different thing
    entirely and must be applied.
    """
    rotation_is_conversion = (
        abs(rotation[0] + 90.0) < 0.01
        and abs(rotation[1]) < 0.01
        and abs(rotation[2]) < 0.01)
    uniform = (abs(scaling[0] - scaling[1]) < 1e-6
               and abs(scaling[1] - scaling[2]) < 1e-6)
    scale_is_conversion = uniform and (abs(scaling[0] - 100.0) < 1e-6
                                       or abs(scaling[0] - 1.0) < 1e-6)
    return rotation_is_conversion and scale_is_conversion


def _local_matrix(model: _Node):
    """Compose Lcl Scaling -> Lcl Rotation (XYZ Euler) -> Lcl Translation."""
    props = model.find("Properties70")
    if props is None:
        return None
    translation = [0.0, 0.0, 0.0]
    rotation = [0.0, 0.0, 0.0]
    scaling = [1.0, 1.0, 1.0]
    found = False
    for entry in props.find_all("P"):
        if not entry.props or not isinstance(entry.props[0], bytes):
            continue
        key = entry.props[0]
        numbers = [p for p in entry.props if isinstance(p, float)]
        if len(numbers) < 3:
            continue
        if key == b"Lcl Translation":
            translation = numbers[:3]; found = True
        elif key == b"Lcl Rotation":
            rotation = numbers[:3]; found = True
        elif key == b"Lcl Scaling":
            scaling = numbers[:3]; found = True
    if not found:
        return None
    if _is_export_convention(rotation, scaling):
        return None                  # geometry is already in the space we want

    import warnings
    warnings.warn(
        f"FBX carries an unapplied object transform "
        f"(rotation={[round(a, 3) for a in rotation]}, "
        f"scaling={[round(s, 4) for s in scaling]}). Applying it. Prefer "
        f"Object > Apply > All Transforms in Blender before exporting.",
        stacklevel=2)

    rx, ry, rz = (np.radians(a) for a in rotation)
    cos, sin = np.cos, np.sin
    mx = np.array([[1, 0, 0], [0, cos(rx), -sin(rx)], [0, sin(rx), cos(rx)]])
    my = np.array([[cos(ry), 0, sin(ry)], [0, 1, 0], [-sin(ry), 0, cos(ry)]])
    mz = np.array([[cos(rz), -sin(rz), 0], [sin(rz), cos(rz), 0], [0, 0, 1]])
    linear = mz @ my @ mx @ np.diag(scaling)

    matrix = np.eye(4)
    matrix[:3, :3] = linear
    matrix[:3, 3] = translation
    return matrix


def _apply_transform(mesh: Mesh, matrix) -> None:
    """Transform positions, and normals by the inverse transpose.

    Normals need the inverse transpose specifically because the scale here is
    non-uniform -- transforming them by the same matrix would leave them
    non-perpendicular to the surface and wreck the lighting.
    """
    positions = mesh.positions.astype(np.float64)
    homogeneous = np.hstack([positions, np.ones((len(positions), 1))])
    mesh.positions = (homogeneous @ matrix.T)[:, :3].astype(np.float32)

    if len(mesh.normals):
        linear = matrix[:3, :3]
        try:
            normal_matrix = np.linalg.inv(linear).T
        except np.linalg.LinAlgError:
            normal_matrix = linear
        normals = mesh.normals.astype(np.float64) @ normal_matrix.T
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.divide(normals, np.where(lengths == 0, 1, lengths))
        mesh.normals = normals.astype(np.float32)


def _merge(meshes: list[Mesh]) -> Mesh:
    """Concatenate meshes, keeping material indices distinct per source."""
    positions, normals, uvs, material_ids, materials = [], [], [], [], []
    for mesh in meshes:
        offset = len(materials)
        positions.append(mesh.positions)
        normals.append(mesh.normals)
        uvs.append(mesh.uvs)
        material_ids.append(mesh.material_ids + offset)
        materials.extend(mesh.materials)
    return Mesh(
        positions=np.concatenate(positions),
        normals=np.concatenate(normals),
        uvs=np.concatenate(uvs),
        material_ids=np.concatenate(material_ids),
        materials=materials,
    )


def _load_geometry(geom: _Node, root: _Node, objects: _Node) -> Mesh:
    raw_verts = np.asarray(geom.find("Vertices").props[0],
                           dtype=np.float64).reshape(-1, 3)
    raw_index = np.asarray(geom.find("PolygonVertexIndex").props[0],
                           dtype=np.int32)

    # --- normals / uvs / materials, if present ---
    normal_layer = geom.find("LayerElementNormal")
    uv_layer = geom.find("LayerElementUV")
    mat_layer = geom.find("LayerElementMaterial")

    normals = uvs = None
    normal_mapping = uv_mapping = "ByPolygonVertex"
    if normal_layer is not None:
        vals, idx = _direct_or_indexed(normal_layer, "Normals", "NormalsIndex")
        if len(vals):
            vals = vals.reshape(-1, 3)
            normals = vals[idx] if idx is not None else vals
            node = normal_layer.find("MappingInformationType")
            if node and node.props:
                normal_mapping = node.props[0].decode("ascii", "ignore")
    if uv_layer is not None:
        vals, idx = _direct_or_indexed(uv_layer, "UV", "UVIndex")
        if len(vals):
            vals = vals.reshape(-1, 2)
            uvs = vals[idx] if idx is not None else vals
            node = uv_layer.find("MappingInformationType")
            if node and node.props:
                uv_mapping = node.props[0].decode("ascii", "ignore")

    poly_materials = None
    if mat_layer is not None:
        node = mat_layer.find("Materials")
        if node is not None and len(node.props):
            poly_materials = np.asarray(node.props[0], dtype=np.int32)

    # --- triangulate the polygon fans ---
    positions, out_normals, out_uvs, tri_material = [], [], [], []
    poly_start = 0
    poly_number = 0
    for cursor, value in enumerate(raw_index):
        if value >= 0:
            continue
        # Negative value closes the polygon; real index is ~value.
        corner_slots = list(range(poly_start, cursor + 1))
        corner_verts = [raw_index[s] if raw_index[s] >= 0 else ~raw_index[s]
                        for s in corner_slots]

        material = 0
        if poly_materials is not None and len(poly_materials):
            material = int(poly_materials[poly_number
                                          if len(poly_materials) > 1 else 0])

        for k in range(1, len(corner_verts) - 1):     # fan: 0, k, k+1
            for corner in (0, k, k + 1):
                slot = corner_slots[corner]
                positions.append(raw_verts[corner_verts[corner]])
                if normals is not None:
                    source = (corner_verts[corner]
                              if normal_mapping == "ByVertice" else slot)
                    out_normals.append(normals[source]
                                       if source < len(normals) else (0, 0, 1))
                if uvs is not None:
                    source = (corner_verts[corner]
                              if uv_mapping == "ByVertice" else slot)
                    out_uvs.append(uvs[source]
                                   if source < len(uvs) else (0, 0))
            tri_material.append(material)

        poly_start = cursor + 1
        poly_number += 1

    positions = np.asarray(positions, dtype=np.float32)
    if not len(positions):
        raise FBXError("no triangles produced -- unexpected polygon encoding")

    if out_normals:
        normal_array = np.asarray(out_normals, dtype=np.float32)
    else:
        normal_array = _face_normals(positions)

    uv_array = (np.asarray(out_uvs, dtype=np.float32) if out_uvs
                else np.zeros((len(positions), 2), dtype=np.float32))

    # LayerElementMaterial indices address materials CONNECTED TO THIS
    # GEOMETRY'S PARENT MODEL, in connection order -- not the global Objects
    # material list. Using the global list made secondary meshes (connectors,
    # screws) pick up the wrong colour/texture after a multi-geometry merge.
    materials = _materials_for_geometry(geom, root, objects)

    return Mesh(positions=positions, normals=normal_array, uvs=uv_array,
                material_ids=np.asarray(tri_material, dtype=np.int32),
                materials=materials)


def _material_entry(node: _Node, textures: dict) -> dict:
    name = ""
    for prop in node.props:
        if isinstance(prop, bytes) and prop:
            name = prop.split(b"\x00")[0].decode("utf-8", "ignore")
            break
    material_id = node.props[0] if node.props else None
    return {
        "name": name,
        "colour": _material_colour(node),
        "texture": textures.get(material_id),
    }


def _all_material_entries(objects: _Node, textures: dict) -> list:
    return [_material_entry(node, textures)
            for node in objects.find_all("Material") if node.props]


def _materials_for_geometry(geom: _Node, root: _Node, objects: _Node) -> list:
    """Materials bound to this geometry's parent Model, in connection order.

    Falls back to the full Objects material list when the scene graph has no
    usable Connections (some minimal exporters omit them).
    """
    textures = _material_textures(root, objects)
    connections = root.find("Connections")
    geom_id = geom.props[0] if geom.props else None
    if connections is None or geom_id is None:
        return _all_material_entries(objects, textures)

    materials_by_id = {
        node.props[0]: node for node in objects.find_all("Material") if node.props
    }
    models = {
        node.props[0] for node in objects.find_all("Model") if node.props
    }

    child_to_parent = {}
    model_material_ids: dict = {}
    for entry in connections.find_all("C"):
        if len(entry.props) < 3 or entry.props[0] != b"OO":
            continue
        child, parent = entry.props[1], entry.props[2]
        child_to_parent[child] = parent
        if child in materials_by_id and parent in models:
            model_material_ids.setdefault(parent, []).append(child)

    model_id = child_to_parent.get(geom_id)
    mat_ids = model_material_ids.get(model_id, []) if model_id is not None else []
    if not mat_ids:
        return _all_material_entries(objects, textures)

    return [_material_entry(materials_by_id[mid], textures) for mid in mat_ids
            if mid in materials_by_id]


# BASE-COLOUR TEXTURE SLOTS ONLY. Normal/bump, roughness and metallic maps are
# deliberately ignored -- this renderer has no PBR shader, and a normal map fed
# in as colour renders as blue-violet noise.
_COLOUR_SLOTS = (b"DiffuseColor", b"BaseColor", b"Maya|baseColor",
                 b"Maya|base_color", b"3dsMax|Parameters|base_color")


def _material_textures(root: _Node, objects: _Node) -> dict:
    """Map material id -> base-colour image path declared in the FBX.

    An FBX stores only the PATH unless media is embedded, so a texture moved or
    renamed since export will not resolve. Callers should report that rather
    than silently rendering untextured.
    """
    texture_paths = {}
    for texture in objects.find_all("Texture"):
        if not texture.props:
            continue
        best = None
        for key in ("FileName", "RelativeFilename"):
            node = texture.find(key)
            if node and node.props and isinstance(node.props[0], bytes):
                candidate = node.props[0].split(b"\x00")[0]
                if candidate:
                    best = candidate.decode("utf-8", "ignore")
                    break            # FileName (absolute) wins when present
        if best:
            texture_paths[texture.props[0]] = best

    connections = root.find("Connections")
    if connections is None:
        return {}

    out = {}
    for entry in connections.find_all("C"):
        # ("OP", childId, parentId, propertyName)
        if len(entry.props) < 4 or entry.props[0] != b"OP":
            continue
        slot = entry.props[3]
        if isinstance(slot, bytes) and slot.split(b"\x00")[0] in _COLOUR_SLOTS:
            path = texture_paths.get(entry.props[1])
            if path:
                out[entry.props[2]] = path
    return out


def resolve_texture(path: str, model_path: str) -> str | None:
    """Locate a texture: as given, then beside the model, then in Downloads."""
    if not path:
        return None
    candidates = [path]
    name = os.path.basename(path.replace("\\", "/"))
    candidates.append(os.path.join(os.path.dirname(os.path.abspath(model_path)),
                                   name))
    candidates.append(os.path.join(os.path.expanduser("~"), "Downloads", name))
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


def _face_normals(positions: np.ndarray) -> np.ndarray:
    """Flat normals, used when the file carries none."""
    tri = positions.reshape(-1, 3, 3)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = np.divide(normal, np.where(length == 0, 1, length))
    return np.repeat(normal, 3, axis=0).astype(np.float32)


def _material_colour(node: _Node) -> tuple[float, float, float]:
    """Diffuse colour from Properties70, defaulting to mid grey."""
    props = node.find("Properties70")
    if props:
        for entry in props.find_all("P"):
            if not entry.props:
                continue
            key = entry.props[0]
            if isinstance(key, bytes) and key in (b"DiffuseColor", b"Diffuse"):
                numbers = [p for p in entry.props if isinstance(p, float)]
                if len(numbers) >= 3:
                    return tuple(float(c) for c in numbers[:3])
    return (0.62, 0.64, 0.68)


def main() -> int:
    import sys
    if len(sys.argv) < 2:
        print("usage: fbx_loader.py <file.fbx>")
        return 2
    mesh = load(sys.argv[1])
    low, high = mesh.bounds()
    print(f"triangles   : {mesh.triangle_count:,}")
    print(f"vertices    : {len(mesh.positions):,} (flattened)")
    print(f"has normals : {bool(len(mesh.normals))}")
    print(f"has uvs     : {bool(mesh.uvs.any())}")
    print(f"materials   : {len(mesh.materials)}")
    for i, material in enumerate(mesh.materials[:10]):
        print(f"   [{i}] {material['name']!r} colour={material['colour']}")
    print(f"bounds min  : {low}")
    print(f"bounds max  : {high}")
    print(f"size        : {high - low}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
