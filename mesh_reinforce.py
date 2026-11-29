#!/usr/bin/env python3
"""Add STL features inside named TOML regions with optional keep-outs."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
import math
from pathlib import Path
import tomllib

import numpy as np
import trimesh


XYZ = tuple[float, float, float]
STL_COORDINATE_LIMIT = float(np.finfo(np.float32).max)


@dataclass(frozen=True)
class Region:
    name: str
    min_xyz: XYZ
    max_xyz: XYZ
    addition: Path


@dataclass(frozen=True)
class KeepOut:
    name: str
    box: tuple[XYZ, XYZ] | None = None
    stl: Path | None = None
    margin_mm: float = 0.0


@dataclass(frozen=True)
class Recipe:
    source: Path
    output: Path
    report: Path
    regions: list[Region]
    keepouts: tuple[KeepOut, ...] = ()


def require_fields(table: dict, fields: set[str], label: str, *, optional: set[str] | None = None) -> None:
    missing = fields - table.keys()
    unknown = table.keys() - fields - (optional or set())
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing {', '.join(sorted(missing))}")
        if unknown:
            details.append(f"unexpected {', '.join(sorted(unknown))}")
        raise ValueError(f"{label}: {' and '.join(details)}.")


def recipe_path(folder: Path, value: object, extension: str, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a path.")
    path = folder / Path(value).expanduser()
    if path.suffix.lower() != extension:
        raise ValueError(f"{label} must be a {extension} path: {path}")
    # Resolve directory aliases and preserve the final name for exclusive output creation.
    return path.parent.resolve() / path.name


def xyz(value: object, label: str) -> XYZ:
    if not isinstance(value, list) or len(value) != 3 or any(
        type(coordinate) not in (int, float) for coordinate in value
    ):
        raise ValueError(f"{label} must contain three numeric XYZ coordinates.")
    coordinates = tuple(map(float, value))
    if any(not math.isfinite(v) or abs(v) > STL_COORDINATE_LIMIT for v in coordinates):
        raise ValueError(f"{label} must contain finite XYZ coordinates representable in STL.")
    return coordinates


def box_bounds(table: dict, label: str) -> tuple[XYZ, XYZ]:
    lower = xyz(table["min_xyz"], f"{label} min_xyz")
    upper = xyz(table["max_xyz"], f"{label} max_xyz")
    if any(low >= high for low, high in zip(lower, upper)):
        raise ValueError(f"{label} min_xyz must be strictly below max_xyz on every axis.")
    return lower, upper


def unique_name(table: dict, names: set[str], label: str) -> str:
    name = table["name"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{label} must have a nonempty name.")
    if name in names:
        raise ValueError(f"Duplicate {label.split()[0].lower()} name: {name!r}.")
    names.add(name)
    return name


def parse_keepouts(tables: object, folder: Path) -> tuple[KeepOut, ...]:
    if not isinstance(tables, list):
        raise ValueError("keepouts must be an array of [[keepouts]] tables.")
    keepouts = []
    names = set()
    for index, table in enumerate(tables, 1):
        label = f"Keep-out {index}"
        if not isinstance(table, dict):
            raise ValueError(f"{label} must be a [[keepouts]] table.")
        if "stl" in table:
            require_fields(table, {"name", "stl"}, label)
            name = unique_name(table, names, label)
            path = recipe_path(folder, table["stl"], ".stl", f"Keep-out {name!r} STL")
            keepouts.append(KeepOut(name, stl=path))
        else:
            require_fields(table, {"name", "min_xyz", "max_xyz"}, label, optional={"margin_mm"})
            name = unique_name(table, names, label)
            bounds = box_bounds(table, f"Keep-out {name!r}")
            margin = table.get("margin_mm", 0.0)
            if type(margin) not in (int, float) or not math.isfinite(margin) or margin < 0:
                raise ValueError(f"Keep-out {name!r} margin_mm must be finite and nonnegative.")
            keepouts.append(KeepOut(name, box=bounds, margin_mm=float(margin)))
    return tuple(keepouts)


def parse_recipe(data: bytes, folder: Path) -> Recipe:
    config = tomllib.loads(data.decode("utf-8"))
    require_fields(config, {"source", "output", "report", "regions"}, "Recipe", optional={"keepouts"})
    boxes = config["regions"]
    if not isinstance(boxes, list) or not boxes:
        raise ValueError("Provide at least one [[regions]] table.")

    regions = []
    names = set()
    for index, box in enumerate(boxes, 1):
        label = f"Region {index}"
        if not isinstance(box, dict):
            raise ValueError(f"{label} must be a [[regions]] table.")
        require_fields(box, {"name", "min_xyz", "max_xyz", "addition"}, label)
        name = unique_name(box, names, label)
        label = f"Region {name!r}"
        lower, upper = box_bounds(box, label)
        addition = recipe_path(folder, box["addition"], ".stl", f"{label} addition")
        regions.append(Region(name, lower, upper, addition))

    return Recipe(
        source=recipe_path(folder, config["source"], ".stl", "Source"),
        output=recipe_path(folder, config["output"], ".stl", "Output"),
        report=recipe_path(folder, config["report"], ".json", "Report"),
        regions=regions,
        keepouts=parse_keepouts(config.get("keepouts", []), folder),
    )


def read_solid(data: bytes, label: str) -> trimesh.Trimesh:
    mesh = trimesh.load_mesh(BytesIO(data), file_type="stl")
    if mesh.is_empty or not np.isfinite(mesh.vertices).all() or (
        np.abs(mesh.vertices) > STL_COORDINATE_LIMIT
    ).any():
        raise ValueError(f"{label} must contain finite STL geometry.")
    if not mesh.is_volume:
        raise ValueError(f"{label} must be watertight with consistent outward winding and positive volume.")
    return mesh


def file_record(path: Path, data: bytes) -> dict:
    return {"path": str(path), "sha256": sha256(data).hexdigest()}


def solid_record(path: Path, data: bytes, mesh: trimesh.Trimesh) -> dict:
    return {
        **file_record(path, data),
        "bounds_mm": mesh.bounds.tolist(),
        "volume_mm3": float(mesh.volume),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
    }


def load_keepout(keepout: KeepOut) -> tuple[trimesh.Trimesh, dict]:
    label = f"Keep-out {keepout.name!r}"
    if keepout.stl is not None:
        data = keepout.stl.read_bytes()
        mesh = read_solid(data, label)
        if mesh.body_count != 1:
            raise ValueError(f"{label} STL must be a single connected solid.")
        return mesh, {"name": keepout.name, "type": "stl", **solid_record(keepout.stl, data, mesh)}

    nominal = np.array(keepout.box, dtype=np.float64)
    low, high = nominal
    expanded = np.array([low - keepout.margin_mm, high + keepout.margin_mm])
    if not np.isfinite(expanded).all() or np.any(np.abs(expanded) > STL_COORDINATE_LIMIT):
        raise ValueError(f"{label} expanded bounds must be representable in binary STL.")
    actual = expanded.astype(np.float32)
    if np.any(actual[0] >= actual[1]):
        raise ValueError(f"{label} box collapses at float32 STL precision.")
    if keepout.margin_mm > 0:
        nominal_stl = nominal.astype(np.float32)
        if np.any(actual[0] >= nominal_stl[0]) or np.any(actual[1] <= nominal_stl[1]):
            raise ValueError(f"{label} margin_mm is too small at float32 STL precision.")
    mesh = trimesh.creation.box(bounds=actual.astype(np.float64))
    if not mesh.is_volume:
        raise ValueError(f"{label} box must enclose positive volume.")
    return mesh, {
        "name": keepout.name, "type": "box", "min_xyz": low.tolist(), "max_xyz": high.tolist(),
        "margin_mm": keepout.margin_mm, "bounds_mm": mesh.bounds.tolist(),
    }


def check_clearance(mesh: trimesh.Trimesh, keepouts: list[tuple[trimesh.Trimesh, dict]], label: str) -> None:
    for cutter, record in keepouts:
        overlap = trimesh.boolean.intersection([mesh, cutter], engine="manifold")
        if overlap.is_empty:
            continue
        # A shared face can produce zero volume and an undefined center of mass.
        with np.errstate(divide="ignore", invalid="ignore"):
            volume = float(overlap.volume)
        if not math.isfinite(volume) or abs(volume) > 0:
            raise ValueError(f"{label} overlaps keep-out {record['name']!r} with positive volume.")


def add_feature(
    base: trimesh.Trimesh, region: Region, keepouts: tuple[trimesh.Trimesh, ...] = (),
) -> tuple[trimesh.Trimesh, dict]:
    label = f"Region {region.name!r}"
    data = region.addition.read_bytes()
    feature = read_solid(data, f"{label} addition")
    if feature.body_count != 1:
        raise ValueError(f"{label} addition must be a single connected solid.")
    # Compare bounds at binary STL precision, including decimal coordinates such as 0.3.
    minimum, maximum = np.asarray([region.min_xyz, region.max_xyz], dtype=np.float32)
    feature_min, feature_max = feature.bounds.astype(np.float32)
    if (feature_min < minimum).any() or (feature_max > maximum).any():
        raise ValueError(f"{label} addition extends outside its bounding box.")

    addition_record = solid_record(region.addition, data, feature)
    try:
        if keepouts:
            feature = trimesh.boolean.difference([feature, *keepouts], engine="manifold")
            if feature.is_empty:
                raise ValueError("keep-outs removed the entire addition.")
            if not feature.is_volume or feature.body_count != 1:
                raise ValueError("keep-outs must leave a single connected watertight addition.")
        overlap = trimesh.boolean.intersection([base, feature], engine="manifold")
        overlap_volume = 0.0 if overlap.is_empty else float(overlap.volume)
        if not math.isfinite(overlap_volume) or overlap_volume <= 0:
            raise ValueError("addition must overlap the current solid with positive volume.")
        combined = trimesh.boolean.union([base, feature], engine="manifold")
    except (ValueError, RuntimeError) as error:
        raise ValueError(f"{label}: {error}") from error

    added_volume = float(combined.volume) - float(base.volume)
    if not combined.is_volume or not math.isfinite(added_volume) or added_volume <= 0:
        raise ValueError(f"{label} must produce a watertight solid with positive added volume.")
    record = {
        "name": region.name,
        "min_xyz": region.min_xyz,
        "max_xyz": region.max_xyz,
        "addition": addition_record,
        "overlap_mm3": overlap_volume,
        "added_volume_mm3": added_volume,
    }
    if keepouts:
        record["trimmed_volume_mm3"] = max(0.0, addition_record["volume_mm3"] - float(feature.volume))
    return combined, record


def write_outputs(outputs: dict[Path, bytes]) -> None:
    created = []
    try:
        for path, contents in outputs.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                created.append(path)
                stream.write(contents)
    except BaseException:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise


def reinforce(config_path: Path) -> dict:
    config_path = config_path.expanduser().resolve()
    config_bytes = config_path.read_bytes()
    recipe = parse_recipe(config_bytes, config_path.parent)
    for destination in (recipe.output, recipe.report):
        if destination.exists() or destination.is_symlink():
            raise ValueError(f"Destination already exists: {destination}. Choose a new path.")
    if "manifold" not in trimesh.boolean.engines_available:
        raise ValueError("The Manifold3D boolean engine is required. Use the modeling virtual environment.")

    source_bytes = recipe.source.read_bytes()
    source = read_solid(source_bytes, f"Source {recipe.source}")
    keepouts = [load_keepout(keepout) for keepout in recipe.keepouts]
    check_clearance(source, keepouts, "Source STL")
    cutters = tuple(mesh for mesh, _ in keepouts)
    combined = source
    region_reports = []
    for region in recipe.regions:
        combined, region_report = add_feature(combined, region, cutters)
        region_reports.append(region_report)

    output_bytes = trimesh.exchange.stl.export_stl(combined)
    exported = read_solid(output_bytes, "Exported STL")
    if exported.volume <= source.volume:
        raise ValueError("The exported STL must retain positive added volume.")
    if keepouts and exported.body_count != 1:
        raise ValueError("The exported STL must be a single connected solid when keep-outs are used.")
    check_clearance(exported, keepouts, "Exported STL")
    report = {
        "units": "mm",
        "report_path": str(recipe.report),
        "recipe": file_record(config_path, config_bytes),
        "engine": {
            "name": "manifold",
            "manifold3d_version": version("manifold3d"),
            "trimesh_version": trimesh.__version__,
        },
        "source": solid_record(recipe.source, source_bytes, source),
        "regions": region_reports,
        "output": solid_record(recipe.output, output_bytes, exported),
    }
    if keepouts:
        report["keepouts"] = [record for _, record in keepouts]
    report_bytes = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
    write_outputs({recipe.output: output_bytes, recipe.report: report_bytes})
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example from the tools directory\n"
            "  ./modeling-venv/bin/python -B mesh_reinforce.py /path/to/reinforcement.toml"
        ),
    )
    parser.add_argument("recipe", type=Path, help="TOML recipe with named regions, STL paths, and optional keep-outs")
    args = parser.parse_args()
    try:
        report = reinforce(args.recipe)
    except (OSError, ValueError, RuntimeError, OverflowError) as error:
        parser.error(str(error))

    for entry in report["regions"]:
        print(f"{entry['name']}: added {entry['added_volume_mm3']:.6g} mm³")
    print(f"Wrote STL: {report['output']['path']}")
    print(f"Wrote JSON report: {report['report_path']}")


if __name__ == "__main__":
    main()
