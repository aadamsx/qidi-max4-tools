#!/usr/bin/env python3
"""Scan recurring mesh holes and optionally export bounding-box plug candidates."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import trimesh

from mesh_audit import bounds_overlap, load_mesh, parse_z_list, reciprocal_matches, section_feature_bounds
from mesh_reinforce import STL_COORDINATE_LIMIT, parse_recipe, read_solid, write_outputs


@dataclass
class HoleBand:
    xy: dict[str, float]
    last_xy: dict[str, float]
    indices: list[int]

    def extend(self, bounds: dict[str, float], index: int) -> None:
        self.last_xy = bounds
        self.indices.append(index)
        for axis in "xy":
            lower, upper = f"{axis}_min", f"{axis}_max"
            self.xy[lower] = min(self.xy[lower], bounds[lower])
            self.xy[upper] = max(self.xy[upper], bounds[upper])


def match_score(first: dict[str, float], second: dict[str, float], xy_tol: float) -> float:
    overlap = bounds_overlap(first, second)
    if overlap > 0:
        return 1 + overlap
    deltas = [
        ((first[f"{axis}_min"] - second[f"{axis}_min"]) + (first[f"{axis}_max"] - second[f"{axis}_max"])) / 2
        for axis in "xy"
    ]
    distance = math.hypot(*deltas)
    within_tolerance = distance <= xy_tol or math.isclose(distance, xy_tol, rel_tol=1e-12)
    return 1 / (1 + distance) if within_tolerance else 0.0


def find_hole_bands(
    mesh: trimesh.Trimesh, z_values: list[float], xy_tol: float,
) -> tuple[list[HoleBand], int]:
    bands = []
    active = []
    unclassifiable = 0
    mesh_min, mesh_max = mesh.bounds[:, 2]
    for index, z in enumerate(z_values):
        if not mesh_min <= z <= mesh_max:
            active = []
            continue
        section = mesh.section(plane_origin=[0.0, 0.0, z], plane_normal=[0.0, 0.0, 1.0])
        if section is None or len(section.vertices) == 0:
            active = []
            continue
        _, holes = section_feature_bounds(section)
        if holes is None:
            unclassifiable += 1
            active = []
            continue

        # Match only the last observation of each band. Stops, gaps and
        # ambiguous pairings must not join separated regions.
        candidates = {
            (first, second): score
            for first, band in enumerate(active)
            for second, hole in enumerate(holes)
            if (score := match_score(band.last_xy, hole, xy_tol)) > 0
        }
        matches, _, _ = reciprocal_matches(candidates)
        previous = {second: active[first] for first, second in matches.items()}
        active = []
        for second, hole in enumerate(holes):
            band = previous.get(second)
            if band is None:
                band = HoleBand(hole.copy(), hole, [index])
                bands.append(band)
            else:
                band.extend(hole, index)
            active.append(band)
    return bands, unclassifiable


def estimated_z_bounds(
    band: HoleBand, z_values: list[float], scan_max: float, mesh_bounds: np.ndarray,
) -> tuple[float, float]:
    first, last = band.indices[0], band.indices[-1]
    low = z_values[0] if first == 0 else z_values[first - 1] / 2 + z_values[first] / 2
    high = scan_max if last == len(z_values) - 1 else z_values[last] / 2 + z_values[last + 1] / 2
    return max(low, float(mesh_bounds[0, 2])), min(high, float(mesh_bounds[1, 2]))


def padded_bounds(
    band: HoleBand, z_bounds: tuple[float, float], pad_xy: float, pad_z: float,
) -> tuple[list[float], list[float]]:
    xy = band.xy
    return (
        [xy["x_min"] - pad_xy, xy["y_min"] - pad_xy, z_bounds[0] - pad_z],
        [xy["x_max"] + pad_xy, xy["y_max"] + pad_xy, z_bounds[1] + pad_z],
    )


def plug_stl(low: list[float], high: list[float], margin: float, label: str) -> bytes:
    outer = np.array([low, high], dtype=np.float64)
    if not np.isfinite(outer).all() or np.any(np.abs(outer) > STL_COORDINATE_LIMIT):
        raise ValueError(f"{label}: candidate bounds must be representable in binary STL.")
    inner = np.array([outer[0] + margin, outer[1] - margin])
    if np.any(inner[0] >= inner[1]):
        raise ValueError(f"{label}: --float32-margin leaves no positive plug extent on one or more axes.")
    outer_stl, inner_stl = outer.astype(np.float32), inner.astype(np.float32)
    if np.any(inner_stl[0] >= inner_stl[1]):
        raise ValueError(f"{label}: plug extent collapses at binary STL precision.")
    data = trimesh.creation.box(bounds=inner_stl.astype(np.float64)).export(file_type="stl")
    actual = read_solid(data, label).bounds.astype(np.float32)
    if np.any(actual[0] < outer_stl[0]) or np.any(actual[1] > outer_stl[1]):
        raise ValueError(f"{label}: exported plug extends outside its candidate bounds.")
    if margin > 0 and (np.any(actual[0] <= outer_stl[0]) or np.any(actual[1] >= outer_stl[1])):
        raise ValueError(f"{label}: --float32-margin is too small at binary STL precision.")
    return data


def emit_candidates(
    folder: Path, source: Path, boxes: list[tuple[int, list[float], list[float]]], margin: float,
) -> Path:
    if source.suffix.lower() != ".stl" or not source.is_file():
        raise ValueError("Candidate recipes require an existing STL source. Supply --source-for-toml if needed.")
    read_solid(source.read_bytes(), f"Source {source}")
    recipe_path = folder / "candidate-reinforcement.toml"
    paths = [f"source = {json.dumps(str(source), ensure_ascii=False)}", 'output = "reinforced-out.stl"',
             'report = "reinforced-report.json"']
    outputs = {}
    for index, low, high in boxes:
        filename = f"plug-{index}.stl"
        outputs[folder / filename] = plug_stl(low, high, margin, f"Hole band {index}")
        paths.extend([
            "", "[[regions]]", f'name = "hole-band-{index}"', f"min_xyz = {low}",
            f"max_xyz = {high}", f'addition = "{filename}"',
        ])
    recipe_data = ("\n".join(paths) + "\n").encode("utf-8")
    parse_recipe(recipe_data, folder)
    outputs[recipe_path] = recipe_data
    try:
        folder.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise ValueError(f"Output directory already exists: {folder}. Choose a new directory.") from None
    try:
        write_outputs(outputs)
    except BaseException:
        # Only remove the directory we created, and only if it is still empty.
        try:
            folder.rmdir()
        except OSError:
            pass
        raise
    return recipe_path


def nonnegative_mm(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("must be a finite nonnegative number in mm")
    return value


def format_z(value: float) -> str:
    return str(value).removesuffix(".0")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples from the tools directory\n"
            "  ./modeling-venv/bin/python -B mesh_hole_fill.py frame.stl --z-list 2,3,4\n"
            "  ./modeling-venv/bin/python -B mesh_hole_fill.py frame.stl --z-list 2,3,4 \\\n"
            "    --hole 1 --emit-dir /tmp/new-plug-candidates"
        ),
    )
    parser.add_argument("mesh_path", help="Input mesh in model-space millimeters")
    parser.add_argument("--z-list", help="Comma-separated Z samples in mm, sorted and deduplicated")
    parser.add_argument("--z-min", type=float, default=0.0, help="Range start in mm (default: 0)")
    parser.add_argument("--z-max", type=float, default=100.0, help="Range end in mm (default: 100)")
    parser.add_argument("--z-step", type=float, default=1.0, help="Positive range increment in mm (default: 1)")
    parser.add_argument("--xy-tol", type=nonnegative_mm, default=0.5,
                        help="Maximum XY center distance for linking nonoverlapping cuts (default: 0.5 mm)")
    parser.add_argument("--min-hits", type=int, default=2, help="Minimum consecutive hits in a band (default: 2)")
    parser.add_argument("--hole", type=int, action="append", metavar="INDEX",
                        help="Retain this one-based band index. Repeat to select more than one.")
    parser.add_argument("--pad-xy", type=nonnegative_mm, default=1.0, help="XY padding per side (default: 1 mm)")
    parser.add_argument("--pad-z", type=nonnegative_mm, default=0.5, help="Z padding per side (default: 0.5 mm)")
    parser.add_argument("--float32-margin", "--margin", type=nonnegative_mm, default=0.01,
                        help="Inset the plug inside its padded box on all sides (default: 0.01 mm)")
    parser.add_argument("--emit-dir", type=Path, help="Export candidate STL files and TOML to a new directory")
    parser.add_argument("--source-for-toml", type=Path, help="Use an STL in the scanned mesh's coordinate frame")
    args = parser.parse_args()

    if args.min_hits < 1:
        parser.error("--min-hits must be at least 1.")
    if args.hole and min(args.hole) < 1:
        parser.error("--hole indices start at 1.")
    if args.source_for_toml is not None and args.emit_dir is None:
        parser.error("--source-for-toml requires --emit-dir.")
    try:
        z_values = sorted(set(parse_z_list(args.z_list, args.z_min, args.z_max, args.z_step)))
        scan_max = z_values[-1] if args.z_list is not None else min(args.z_max, z_values[-1] + args.z_step / 2)
        src, mesh = load_mesh(args.mesh_path)
        bands, unclassifiable = find_hole_bands(mesh, z_values, args.xy_tol)
        bands = [band for band in bands if len(band.indices) >= args.min_hits]
        selected = set(args.hole or range(1, len(bands) + 1))
        if selected and max(selected) > len(bands):
            raise ValueError(f"--hole index {max(selected)} is out of range. Found {len(bands)} hole band(s).")

        print(f"Found {len(bands)} hole band(s) in {src.name} from {len(z_values)} Z sample(s).")
        if unclassifiable:
            print(f"Unclassifiable sections: {unclassifiable}. Each breaks band continuity.")
        boxes = []
        for index in sorted(selected):
            band = bands[index - 1]
            z_low, z_high = estimated_z_bounds(band, z_values, scan_max, mesh.bounds)
            hits = [z_values[hit] for hit in band.indices]
            low, high = padded_bounds(band, (z_low, z_high), args.pad_xy, args.pad_z)
            xy = band.xy
            print(f"  [{index}] X[{xy['x_min']:.2f}, {xy['x_max']:.2f}] Y[{xy['y_min']:.2f}, {xy['y_max']:.2f}]"
                  f" | observed Z[{format_z(hits[0])}, {format_z(hits[-1])}]"
                  f" | estimated Z[{format_z(z_low)}, {format_z(z_high)}] | hits={len(hits)}")
            print("    slices: " + ", ".join(map(format_z, hits)))
            print(f"    candidate box min {low} max {high}")
            boxes.append((index, low, high))

        if args.emit_dir is not None:
            if not boxes:
                print("No candidates to export.")
                return
            source = src if args.source_for_toml is None else args.source_for_toml.expanduser().resolve()
            folder = args.emit_dir.expanduser().absolute()
            recipe = emit_candidates(folder, source, boxes, args.float32_margin)
            print(f"Wrote {len(boxes)} plug STL(s) and {recipe}")
    except (OSError, ValueError, RuntimeError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
