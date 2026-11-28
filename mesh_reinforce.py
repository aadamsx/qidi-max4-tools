#!/usr/bin/env python3
"""Add explicit STL features inside named TOML regions and record the result."""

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
class Recipe:
    source: Path
    output: Path
    report: Path
    regions: list[Region]


def require_fields(table: dict, fields: set[str], label: str) -> None:
    missing = fields - table.keys()
    unknown = table.keys() - fields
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


def parse_recipe(data: bytes, folder: Path) -> Recipe:
    config = tomllib.loads(data.decode("utf-8"))
    require_fields(config, {"source", "output", "report", "regions"}, "Recipe")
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
        name = box["name"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{label} must have a nonempty name.")
        if name in names:
            raise ValueError(f"Duplicate region name: {name!r}.")
        names.add(name)
        label = f"Region {name!r}"
        lower = xyz(box["min_xyz"], f"{label} min_xyz")
        upper = xyz(box["max_xyz"], f"{label} max_xyz")
        if any(low >= high for low, high in zip(lower, upper)):
            raise ValueError(f"{label} min_xyz must be strictly below max_xyz on every axis.")
        addition = recipe_path(folder, box["addition"], ".stl", f"{label} addition")
        regions.append(Region(name, lower, upper, addition))

    return Recipe(
        source=recipe_path(folder, config["source"], ".stl", "Source"),
        output=recipe_path(folder, config["output"], ".stl", "Output"),
        report=recipe_path(folder, config["report"], ".json", "Report"),
        regions=regions,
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


def add_feature(base: trimesh.Trimesh, region: Region) -> tuple[trimesh.Trimesh, dict]:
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

    try:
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
    return combined, {
        "name": region.name,
        "min_xyz": region.min_xyz,
        "max_xyz": region.max_xyz,
        "addition": solid_record(region.addition, data, feature),
        "overlap_mm3": overlap_volume,
        "added_volume_mm3": added_volume,
    }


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
    combined = source
    region_reports = []
    for region in recipe.regions:
        combined, region_report = add_feature(combined, region)
        region_reports.append(region_report)

    output_bytes = trimesh.exchange.stl.export_stl(combined)
    exported = read_solid(output_bytes, "Exported STL")
    if exported.volume <= source.volume:
        raise ValueError("The exported STL must retain positive added volume.")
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
    report_bytes = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
    write_outputs({recipe.output: output_bytes, recipe.report: report_bytes})
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path, help="TOML recipe with named regions and STL paths")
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
