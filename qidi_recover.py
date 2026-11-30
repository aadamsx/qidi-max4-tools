"""Build a fresh geometry-only 3MF from the objects excluded from a print."""

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import posixpath
import re
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

from qidi_box import JobError
from qidi_objects import ACTIVE_STATES


MODEL = "3D/3dmodel.model"
MODEL_SETTINGS = "Metadata/model_settings.config"
SLICE_INFO = "Metadata/slice_info.config"
CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
PRODUCTION = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
PACKAGE_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
MODEL_REL = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
CONTENT_TYPES = "http://schemas.openxmlformats.org/package/2006/content-types"
UNIT_MM = {"micron": 0.001, "millimeter": 1, "centimeter": 10, "inch": 25.4, "foot": 304.8, "meter": 1000}
BUILD_VOLUME_MM = (390, 390, 340)
HISTORY_STATES = {
    "complete": "completed", "cancelled": "cancelled", "error": "error",
}
ORCA_SUFFIX = re.compile(r"_id_\d+_copy_\d+$", re.IGNORECASE)
ORCA_SPECIAL = re.compile(r"""[ !@#$%^&*()=+\[\]{};:",']+""")


@dataclass(frozen=True)
class Exclusions:
    filename: str
    origin: str
    names: tuple[str, ...]
    centers: dict


@dataclass(frozen=True)
class BuildItem:
    object_id: str
    identifier: str | None
    names: tuple[str, ...]
    transform: str | None
    path: str


def _dictionary(value):
    return value if isinstance(value, dict) else {}


def _names(value, field):
    if not isinstance(value, list) or any(not isinstance(name, str) or not name for name in value):
        raise JobError(f"{field} is not a valid list of excluded object names.")
    if len({name.casefold() for name in value}) != len(value):
        raise JobError(f"{field} contains duplicate excluded object names.")
    return tuple(value)


def _read_names(registry):
    names = _names(registry.get("excluded_objects"), "Klipper exclude_object.excluded_objects")
    objects = registry.get("objects")
    registered = {
        obj["name"]: obj for obj in objects
        if isinstance(obj, dict) and isinstance(obj.get("name"), str)
    } if isinstance(objects, list) else {}
    if any(name not in registered for name in names):
        raise JobError("Klipper's excluded names do not match its registered objects. Check qidi objects.")
    return names, {name: _object_center(registered[name]) for name in names}


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _point(value):
    return isinstance(value, (list, tuple)) and len(value) == 2 and all(map(_finite, value))


def _object_center(obj):
    # Use the polygon bounds center, as in qidi objects. Concave polygons' geometric
    # centroids can differ from the midpoint of the local mesh's bounding box.
    polygon = obj.get("polygon")
    if isinstance(polygon, list) and polygon and all(map(_point, polygon)):
        return tuple((min(values) + max(values)) / 2 for values in zip(*polygon))
    center = obj.get("center")
    return tuple(center) if _point(center) else None


def _same_terminal_job(live, history):
    if (
        live.get("state") not in HISTORY_STATES
        or live.get("filename") != history["filename"]
        or history.get("status") != HISTORY_STATES[live["state"]]
    ):
        return False
    first, second = live.get("total_duration"), history.get("total_duration")
    return (_finite(first) and _finite(second) and first >= 0 and second >= 0
            and math.isclose(first, second, abs_tol=2, rel_tol=0))


def read_exclusions(status, read_history):
    """Prefer the active job, then the latest history entry and its retained live state."""
    live = _dictionary(status.get("print_stats"))
    registry = _dictionary(status.get("exclude_object"))
    state = live.get("state")
    if state in ACTIVE_STATES:
        filename = live.get("filename")
        if not isinstance(filename, str) or not filename:
            raise JobError("Moonraker did not report the active print filename.")
        if not registry:
            raise JobError("Klipper did not report exclude_object. Check that [exclude_object] is enabled.")
        names, centers = _read_names(registry)
        if not names:
            raise JobError(f"Active job {filename!r} has no excluded objects.")
        return Exclusions(filename, "active print", names, centers)

    jobs = read_history().get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise JobError("Moonraker did not return a latest print history entry.")
    latest = _dictionary(jobs[0])
    filename = latest.get("filename")
    if not isinstance(filename, str) or not filename:
        raise JobError("The latest Moonraker history entry has no print filename.")
    if latest.get("status") == "in_progress":
        raise JobError(f"Moonraker history shows {filename!r} in progress but Klipper did not. Retry when status agrees.")

    explicit = "excluded_objects" in latest
    if explicit:
        names = _names(latest["excluded_objects"], "Moonraker history excluded_objects")
        if not names:
            raise JobError(f"Latest Moonraker job {filename!r} has no excluded objects.")
        return Exclusions(filename, "Moonraker history", names, {})

    if _same_terminal_job(live, latest) and registry:
        names, centers = _read_names(registry)
        if not names:
            raise JobError(f"Latest Moonraker job {filename!r} has no excluded objects in retained Klipper status.")
        return Exclusions(filename, "latest job's retained Klipper state", names, centers)

    raise JobError(
        f"Moonraker history has no excluded-object record for {filename!r}, and retained Klipper state "
        "could not be verified for that job. Retained state requires matching filenames, terminal states, "
        "and total_duration values. Recover while the affected job is still active or its state is retained."
    )


def _metadata(element):
    return {field.get("key"): field.get("value") for field in element.findall("metadata")}


def _normalize_path(path, model_path=""):
    if path.startswith("/"):
        return posixpath.normpath(path.lstrip("/"))
    return posixpath.normpath(posixpath.join(posixpath.dirname(model_path), path))


def _read_xml(archive, path, *, optional=False):
    try:
        return ET.fromstring(archive.read(path))
    except KeyError as error:
        if optional:
            return ET.Element("missing")
        raise JobError(f"The 3MF archive is missing {path}.") from error
    except ET.ParseError as error:
        raise JobError(f"Invalid XML in 3MF member {path}: {error}") from error


def _model_path(archive):
    root = _read_xml(archive, "_rels/.rels", optional=True)
    target = next((item.get("Target") for item in root if item.get("Type") == MODEL_REL), None)
    return _normalize_path(target) if target else MODEL


def _resource_index(model):
    objects = model.findall("{*}resources/{*}object")
    resources = {obj.get("id"): obj for obj in objects}
    if None in resources or len(resources) != len(objects):
        raise JobError("The 3MF has missing or duplicate object IDs.")
    return resources


def _plate_items(model, settings, path):
    occupied = [plate for plate in settings.findall("plate") if plate.findall("model_instance")]
    if len(occupied) > 1:
        raise JobError("This 3MF has multiple populated plates. Supply the arranged source for one plate.")
    instances = {}
    if occupied:
        for element in occupied[0].findall("model_instance"):
            info = _metadata(element)
            key = (info.get("object_id"), info.get("instance_id"))
            if key in instances:
                raise JobError("The 3MF contains duplicate Orca model-instance metadata.")
            instances[key] = info.get("identify_id")
    config = {obj.get("id"): obj for obj in settings.findall("object")}
    model_objects = _resource_index(model)
    item_counts = Counter()
    items = []
    for item in model.findall("{*}build/{*}item"):
        object_id = item.get("objectid")
        if not object_id:
            raise JobError("The 3MF has a build item without an object ID.")
        key = (object_id, str(item_counts[object_id]))
        item_counts[object_id] += 1
        if item.get("printable") in {"0", "false"}:
            continue
        item_path = item.get(f"{{{PRODUCTION}}}path")
        resource = model_objects.get(object_id) if not item_path else None
        core_name = resource.get("name") if resource is not None else None
        config_name = _metadata(config[object_id]).get("name") if object_id in config else None
        names = tuple(dict.fromkeys(name for name in (config_name, core_name) if name))
        items.append(BuildItem(
            object_id, instances.get(key), names, item.get("transform"),
            _normalize_path(item_path, path) if item_path else path,
        ))
    if not items:
        raise JobError("The 3MF has no printable build items.")
    return items, config


def _orca_name(name):
    return ORCA_SPECIAL.sub("_", name).strip("_").casefold()


def _plate_labels(archive):
    labels = {}
    for obj in _read_xml(archive, SLICE_INFO, optional=True).findall("plate/object"):
        if label := obj.get("name"):
            identifier = obj.get("identify_id")
            if identifier and identifier != "0":
                labels.setdefault(label.casefold(), set()).add(identifier)
    return labels


def _candidates(name, items, labels):
    label = name.casefold()
    if label in labels:
        explicit = [item for item in items if item.identifier in labels[label]]
        if explicit:
            return explicit
    exact = [item for item in items if any(value.casefold() == label for value in item.names)]
    if exact:
        return exact
    base = ORCA_SUFFIX.sub("", name)
    return [item for item in items if any(_orca_name(value) == _orca_name(base) for value in item.names)]


def _apply_transform(vertices, triangles, transform):
    if transform is None:
        return vertices, triangles
    matrix = tuple(map(float, transform.split()))
    if len(matrix) != 12 or not all(map(math.isfinite, matrix)):
        raise JobError("The 3MF has an invalid build or component transform.")
    a, b, c, d, e, f, g, h, i, tx, ty, tz = matrix
    determinant = a * (e*i - f*h) - b * (d*i - f*g) + c * (d*h - e*g)
    if not math.isfinite(determinant) or determinant == 0:
        raise JobError("The 3MF has a singular build or component transform.")
    transformed = [(a*x + d*y + g*z + tx, b*x + e*y + h*z + ty, c*x + f*y + i*z + tz)
                   for x, y, z in vertices]
    if determinant < 0:
        triangles = [(a_index, c_index, b_index) for a_index, b_index, c_index in triangles]
    return transformed, triangles


def _mesh_geometry(mesh):
    vertices = [tuple(float(vertex.attrib[axis]) for axis in "xyz") for vertex in mesh.findall("{*}vertices/{*}vertex")]
    triangles = [tuple(int(triangle.attrib[axis]) for axis in ("v1", "v2", "v3"))
                 for triangle in mesh.findall("{*}triangles/{*}triangle")]
    if any(len(set(face)) != 3 or min(face) < 0 or max(face) >= len(vertices) for face in triangles):
        raise JobError("The 3MF contains invalid triangle vertex indices.")
    return vertices, triangles


def _object_geometry(archive, models, path, resource_id, visited):
    key = (path, resource_id)
    if key in visited:
        raise JobError("The 3MF references a circular component.")
    model, resources = models[path]
    if resource_id not in resources:
        raise JobError(f"The 3MF references missing object ID {resource_id!r} in {path}.")
    obj = resources[resource_id]
    if obj.get("type") not in (None, "model"):
        raise JobError(f"Object {resource_id} has unsupported 3MF type {obj.get('type')!r}.")
    mesh = obj.find("{*}mesh")
    if mesh is not None:
        return _mesh_geometry(mesh)
    vertices, triangles = [], []
    for component in obj.findall("{*}components/{*}component"):
        reference = component.get(f"{{{PRODUCTION}}}path")
        component_path = _normalize_path(reference, path) if reference else path
        if component_path not in models:
            child_model = _read_xml(archive, component_path)
            models[component_path] = (child_model, _resource_index(child_model))
        if models[component_path][0].get("unit", "millimeter") != model.get("unit", "millimeter"):
            raise JobError("The 3MF references a component with different length units.")
        component_vertices, component_faces = _object_geometry(
            archive, models, component_path, component.get("objectid"), visited | {key},
        )
        component_vertices, component_faces = _apply_transform(
            component_vertices, component_faces, component.get("transform"),
        )
        start = len(vertices)
        vertices.extend(component_vertices)
        triangles.extend(tuple(index + start for index in face) for face in component_faces)
    return vertices, triangles


def _item_geometry(archive, models, item, config, scale):
    if item.object_id in config:
        for part in config[item.object_id].findall("part"):
            if part.get("subtype") not in (None, "normal_part"):
                raise JobError(f"Object {item.names[0] if item.names else item.object_id!r} contains "
                               f"unsupported Orca part type {part.get('subtype')!r}.")
    if item.path not in models:
        model = _read_xml(archive, item.path)
        models[item.path] = (model, _resource_index(model))
    model = models[item.path][0]
    if UNIT_MM.get(model.get("unit", "millimeter")) != scale:
        raise JobError("The 3MF references a build item with different length units.")
    vertices, triangles = _object_geometry(archive, models, item.path, item.object_id, set())
    vertices, triangles = _apply_transform(vertices, triangles, item.transform)
    vertices = [tuple(value * scale for value in point) for point in vertices]
    if not vertices or not triangles or not all(math.isfinite(value) for point in vertices for value in point):
        raise JobError(f"Object {item.names[0] if item.names else item.object_id!r} has invalid or missing triangle geometry.")
    return vertices, triangles


def _bounds(vertices):
    return tuple((min(axis), max(axis)) for axis in zip(*vertices))


def _pick_item(name, candidates, center, geometry):
    if not candidates:
        raise JobError(f"Excluded object {name!r} does not match a printable object in the source 3MF.")
    if len(candidates) == 1:
        return candidates[0]
    if center is not None:
        located = []
        for item in candidates:
            bounds = _bounds(geometry(item)[0])
            origin = tuple((low + high) / 2 for low, high in bounds[:2])
            if math.dist(origin, center) <= 1.0:
                located.append(item)
        if len(located) == 1:
            return located[0]
    raise JobError(f"Excluded object {name!r} matches more than one source instance. "
                   "Supply the exact arranged source 3MF with Orca instance data or spatially distinct objects.")


def _load_selected(source, exclusions):
    with ZipFile(source) as archive:
        path = _model_path(archive)
        root = _read_xml(archive, path)
        unit = root.get("unit", "millimeter")
        if (scale := UNIT_MM.get(unit)) is None:
            raise JobError(f"Unsupported 3MF length unit {unit!r}.")
        settings = _read_xml(archive, MODEL_SETTINGS, optional=True)
        items, config = _plate_items(root, settings, path)
        labels = _plate_labels(archive)
        models = {path: (root, _resource_index(root))}
        cached = {}

        def geometry(item):
            if item not in cached:
                cached[item] = _item_geometry(archive, models, item, config, scale)
            return cached[item]

        selected = {}
        for name in exclusions.names:
            item = _pick_item(name, _candidates(name, items, labels), exclusions.centers.get(name), geometry)
            if item in selected:
                raise JobError(f"Excluded objects {selected[item]!r} and {name!r} resolve to the same source instance.")
            selected[item] = name
        return [(name, *geometry(item)) for item, name in selected.items()]


def _xml_member(archive, path, root):
    archive.writestr(path, ET.tostring(root, encoding="utf-8", xml_declaration=True))


def _write_3mf(archive, selected, offset):
    model = ET.Element("model", xmlns=CORE, unit="millimeter")
    resources = ET.SubElement(model, "resources")
    build = ET.SubElement(model, "build")
    settings = ET.Element("config")
    plate = ET.SubElement(settings, "plate")
    ET.SubElement(plate, "metadata", key="plater_id", value="1")
    for index, (name, vertices, triangles) in enumerate(selected, 1):
        object_id = str(index)
        obj = ET.SubElement(resources, "object", id=object_id, name=name, type="model")
        mesh = ET.SubElement(obj, "mesh")
        points = ET.SubElement(mesh, "vertices")
        for point in vertices:
            ET.SubElement(points, "vertex", {
                axis: f"{value + shift:.12g}" for axis, value, shift in zip("xyz", point, offset)
            })
        faces = ET.SubElement(mesh, "triangles")
        for face in triangles:
            ET.SubElement(faces, "triangle", dict(zip(("v1", "v2", "v3"), map(str, face))))
        ET.SubElement(build, "item", objectid=object_id)
        item = ET.SubElement(plate, "model_instance")
        ET.SubElement(item, "metadata", key="object_id", value=object_id)
        ET.SubElement(item, "metadata", key="instance_id", value="0")

    manifest = ET.Element("Types", xmlns=CONTENT_TYPES)
    ET.SubElement(manifest, "Default", Extension="rels",
                  ContentType="application/vnd.openxmlformats-package.relationships+xml")
    ET.SubElement(manifest, "Default", Extension="model", ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml")
    ET.SubElement(manifest, "Default", Extension="config", ContentType="application/xml")
    relations = ET.Element("Relationships", xmlns=PACKAGE_REL)
    ET.SubElement(relations, "Relationship", Id="rel0", Type=MODEL_REL, Target=f"/{MODEL}")
    _xml_member(archive, "[Content_Types].xml", manifest)
    _xml_member(archive, "_rels/.rels", relations)
    _xml_member(archive, MODEL, model)
    _xml_member(archive, MODEL_SETTINGS, settings)


def validate_paths(source, output):
    if source.suffix.lower() != ".3mf" or not source.is_file():
        raise JobError(f"Supply an existing source .3mf plate. Received {source}.")
    if output.suffix.lower() != ".3mf":
        raise JobError("--out must name a new .3mf file.")
    if not output.parent.is_dir():
        raise JobError(f"Recovery output directory does not exist: {output.parent}.")
    if output.exists() or output.is_symlink():
        raise JobError(f"Recovery output already exists: {output}.")


def recover_plate(source: Path, output: Path, exclusions: Exclusions):
    validate_paths(source, output)
    if not exclusions.names:
        raise JobError(f"Job {exclusions.filename!r} has no excluded objects.")
    try:
        selected = _load_selected(source, exclusions)
    except (BadZipFile, KeyError, ValueError, OverflowError, RecursionError) as error:
        raise JobError(f"Could not read valid 3MF geometry from {source}: {error}.") from error
    bounds = _bounds(point for _, vertices, _ in selected for point in vertices)
    size = tuple(high - low for low, high in bounds)
    if any(span <= 0 for span in size):
        raise JobError("The selected 3MF geometry has no printable 3D extent.")
    if any(span > limit for span, limit in zip(size, BUILD_VOLUME_MM)):
        raise JobError(f"Recovered objects span {' × '.join(f'{span:.2f}' for span in size)} mm "
                       "and exceed the Max4's nominal 390 × 390 × 340 mm build volume.")
    xy_offset = tuple(limit / 2 - (low + span / 2)
                      for limit, (low, _), span in zip(BUILD_VOLUME_MM[:2], bounds, size))
    offset = (*xy_offset, -bounds[2][0])
    with output.open("xb") as target:
        try:
            with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
                _write_3mf(archive, selected, offset)
        except BaseException:
            output.unlink()
            raise
    return size
