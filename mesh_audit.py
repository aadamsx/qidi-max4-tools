#!/usr/bin/env python3
import argparse
import json
import math
import stat
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import trimesh


AXES = "xyz"
PROBE_TOLERANCE_MM = 1e-8
SECTION_TOLERANCE_MM = 1e-8
SECTION_COUNTS = ("closed_loops", "islands", "holes")
SECTION_BOUND_FIELDS = (("Island", "island_bounds_mm"), ("Hole", "hole_bounds_mm"))


def parse_z_list(raw: str | None, z_min: float, z_max: float, step: float) -> list[float]:
    if raw is not None:
        try:
            heights = [float(value) for value in raw.split(",") if value.strip()]
        except ValueError:
            raise ValueError("--z-list must contain comma-separated numbers.") from None
        if not heights or not all(math.isfinite(height) for height in heights):
            raise ValueError("--z-list must contain at least one height, and all heights must be finite.")
        return heights

    if not all(math.isfinite(value) for value in (z_min, z_max, step)):
        raise ValueError("--z-min, --z-max, and --z-step must be finite.")
    if step <= 0:
        raise ValueError("--z-step must be greater than zero.")
    if z_max < z_min:
        raise ValueError("--z-max must be greater than or equal to --z-min.")

    # Decimal fractions keep aligned endpoints such as 0.3 with a step of 0.1.
    start, stop, increment = (Fraction(str(value)) for value in (z_min, z_max, step))
    count = (stop - start) // increment + 1
    if count > sys.maxsize:
        raise ValueError("The Z range requests too many samples. Increase --z-step or use --z-list.")
    return [float(start + index * increment) for index in range(count)]


def parse_probe(axis: str, coordinates: list[str], flag: str) -> tuple[int, list[float]]:
    if axis not in tuple(AXES):
        raise ValueError(f"{flag} AXIS must be x, y, or z.")
    try:
        values = [float(coordinate) for coordinate in coordinates]
    except ValueError:
        raise ValueError(f"{flag} coordinates must be finite numbers in mm.") from None
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{flag} coordinates must be finite numbers in mm.")
    return AXES.index(axis), values


def cross_2d(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return left[..., 0] * right[..., 1] - left[..., 1] * right[..., 0]


def probe_mesh(mesh: trimesh.Trimesh, axis: int, point: list[float]) -> dict:
    transverse = [index for index in range(3) if index != axis]
    result = {
        "at_mm": {AXES[index]: value for index, value in zip(transverse, point)},
        "status": "empty",
        "spans": [],
    }
    tolerance = PROBE_TOLERANCE_MM
    triangles = mesh.triangles
    projection = triangles[:, :, transverse]
    candidates = np.all((projection.min(axis=1) - tolerance <= point)
                        & (point <= projection.max(axis=1) + tolerance), axis=1)
    if not candidates.any():
        return result

    # Intersect the axis line with triangles by treating it as a point in the
    # plane of the other two axes. Interpolate along the axis at each crossing.
    projection = projection[candidates]
    edges = np.roll(projection, -1, axis=1) - projection
    side_areas = cross_2d(edges, point - projection)
    lengths = np.linalg.norm(edges, axis=2)
    areas = cross_2d(edges[:, 0], edges[:, 1])
    longest = lengths.argmax(axis=1)
    rows = np.arange(len(projection))
    area_tolerance = tolerance * lengths[rows, longest]
    parallel = np.abs(areas) <= area_tolerance
    if np.any(parallel & (np.abs(side_areas[rows, longest]) <= area_tolerance)):
        return dict(result, status="ambiguous")

    inside = np.all(side_areas * np.sign(areas[:, None]) >= -tolerance * lengths, axis=1)
    hit = inside & ~parallel
    if not hit.any():
        return result
    weights = np.roll(side_areas[hit], -1, axis=1) / areas[hit, None]
    positions = np.sum(weights * triangles[candidates][hit, :, axis], axis=1)
    normals = mesh.face_normals[candidates][hit, axis]

    # Shared triangle edges can report the same crossing twice. A coincident
    # entry and exit indicates a tangent, where there is no unique wall span.
    crossings = []
    for index in np.argsort(positions):
        position, direction = float(positions[index]), np.sign(normals[index])
        if crossings and position - crossings[-1][0] <= tolerance:
            if direction != crossings[-1][1]:
                return dict(result, status="ambiguous")
        else:
            crossings.append((position, direction))

    entries, exits = crossings[::2], crossings[1::2]
    if len(entries) != len(exits) or any(
        entry[1] != -1 or exit_[1] != 1 for entry, exit_ in zip(entries, exits)
    ):
        return dict(result, status="ambiguous")
    spans = [
        {"min_mm": round(start, 8), "max_mm": round(end, 8), "thickness_mm": round(end - start, 8)}
        for (start, _), (end, _) in zip(entries, exits)
    ]
    return dict(result, status="measured", spans=spans)


def measure_step(mesh: trimesh.Trimesh, axis: int, side: str, coordinates: list[float]) -> dict:
    samples = []
    for point in (coordinates[:2], coordinates[2:]):
        probe = probe_mesh(mesh, axis, point)
        spans = probe.pop("spans")
        position = None
        if spans:
            position = spans[0]["min_mm"] if side == "min" else spans[-1]["max_mm"]
        samples.append(dict(probe, position_mm=position))
    first, second = samples
    delta = None
    if first["position_mm"] is not None and second["position_mm"] is not None:
        delta = round(second["position_mm"] - first["position_mm"], 8)
    return {"axis": AXES[axis], "side": side, "first": first, "second": second, "delta_mm": delta}


def format_point(point: dict) -> str:
    return ", ".join(f"{axis.upper()}={value:g}" for axis, value in point.items()) + " mm"


def load_mesh(path: str) -> tuple[Path, trimesh.Trimesh]:
    try:
        source = Path(path).expanduser().resolve()
        file_type = source.suffix.lower().lstrip(".")
        if file_type in {"step", "stp"} and file_type not in trimesh.available_formats():
            raise ValueError("STEP/STP requires an optional Trimesh loader. Export an STL in millimeters and audit that file.")
        if not stat.S_ISREG(source.stat().st_mode):
            raise ValueError("Expected a regular mesh file.")
        mesh = trimesh.load_mesh(source)
    except FileNotFoundError:
        raise ValueError(f"Mesh file not found: {path}") from None
    except (OSError, ValueError, ImportError, RuntimeError, EOFError) as error:
        raise ValueError(f"Could not load mesh {path!r}: {error}") from None

    if mesh.is_empty or not len(mesh.faces):
        raise ValueError(f"Mesh has no faces: {source}")
    if not np.isfinite(mesh.vertices).all():
        raise ValueError(f"Mesh has non-finite coordinates: {source}")
    return source, mesh


def boundaries_intersect(rings: list[np.ndarray]) -> bool:
    tolerance = SECTION_TOLERANCE_MM
    sizes = np.array([len(ring) - 1 for ring in rings])
    starts = np.concatenate([ring[:-1] for ring in rings])
    ends = np.concatenate([ring[1:] for ring in rings])
    low = np.minimum(starts, ends)
    high = np.maximum(starts, ends)
    order = np.argsort(low[:, 0], kind="stable")
    starts, ends, low, high = (values[order] for values in (starts, ends, low, high))
    ring_ids = np.repeat(np.arange(len(rings)), sizes)[order]
    edge_numbers = np.concatenate([np.arange(size) for size in sizes])[order]
    vectors = ends - starts
    side_tolerances = tolerance * np.linalg.norm(vectors, axis=1)
    limits = np.searchsorted(low[:, 0], high[:, 0] + tolerance, side="right")

    # Compare only overlapping edge boxes, ignoring adjacent edges of the
    # same contour, which are expected to share a vertex.
    for i, stop in enumerate(limits):
        neighbors = slice(i + 1, stop)
        separation = np.abs(edge_numbers[neighbors] - edge_numbers[i])
        adjacent = (ring_ids[neighbors] == ring_ids[i]) & (
            (separation == 1) | (separation == sizes[ring_ids[i]] - 1)
        )
        overlap = ((low[neighbors, 1] <= high[i, 1] + tolerance)
                   & (high[neighbors, 1] >= low[i, 1] - tolerance))
        candidates = np.flatnonzero(overlap & ~adjacent) + i + 1
        if not len(candidates):
            continue

        # Closed segments intersect or touch when neither lies strictly on
        # one side of the other's supporting line.
        left = cross_2d(vectors[i], starts[candidates] - starts[i])
        right = cross_2d(vectors[i], ends[candidates] - starts[i])
        crosses_first = ((np.minimum(left, right) <= side_tolerances[i])
                         & (np.maximum(left, right) >= -side_tolerances[i]))
        left = cross_2d(vectors[candidates], starts[i] - starts[candidates])
        right = cross_2d(vectors[candidates], ends[i] - starts[candidates])
        crosses_second = ((np.minimum(left, right) <= side_tolerances[candidates])
                          & (np.maximum(left, right) >= -side_tolerances[candidates]))
        if np.any(crosses_first & crosses_second):
            return True
    return False


def point_in_contour(point: np.ndarray, ring: np.ndarray) -> bool:
    # Horizontal ray with half-open Y intervals to count a vertex only once.
    x, y = point
    crosses = (ring[:-1, 1] > y) != (ring[1:, 1] > y)
    start, end = ring[:-1][crosses], ring[1:][crosses]
    x_intersections = start[:, 0] + (y - start[:, 1]) * (end[:, 0] - start[:, 0]) / (end[:, 1] - start[:, 1])
    return bool(np.count_nonzero(x_intersections > x) % 2)


def section_feature_bounds(
    section: trimesh.path.Path3D,
) -> tuple[list[dict[str, float]] | None, list[dict[str, float]] | None]:
    if not section.paths or not section.is_closed:
        return None, None
    rings = [path[:, :2] for path in section.discrete]
    for ring in rings:
        if len(ring) < 4 or not np.array_equal(ring[0], ring[-1]):
            return None, None
        centered = ring - ring[0]
        if np.sum(cross_2d(centered[:-1], centered[1:])) == 0:
            return None, None
    if boundaries_intersect(rings):
        return None, None

    minima = np.array([ring.min(axis=0) for ring in rings])
    maxima = np.array([ring.max(axis=0) for ring in rings])
    bounds_by_kind = ([], [])
    for index, ring in enumerate(rings):
        encloses_bounds = np.all((minima <= minima[index]) & (maxima >= maxima[index]), axis=1)
        encloses_bounds[index] = False
        # With disjoint boundaries, any vertex can test ring containment.
        # Every enclosing contour toggles whether the interior is solid.
        depth = sum(point_in_contour(ring[0], rings[outer]) for outer in np.flatnonzero(encloses_bounds))
        bounds_by_kind[depth % 2].append((*minima[index], *maxima[index]))

    island_bounds, hole_bounds = (
        [
            {
                "x_min": round(float(x_min), 2),
                "x_max": round(float(x_max), 2),
                "y_min": round(float(y_min), 2),
                "y_max": round(float(y_max), 2),
            }
            for x_min, y_min, x_max, y_max in sorted(group)
        ]
        for group in bounds_by_kind
    )
    return island_bounds, hole_bounds


def summarize_mesh(mesh: trimesh.Trimesh, z_values: list[float], y_band_mm: float = 2.0) -> dict:
    bounds = mesh.bounds
    extents = mesh.extents
    slices = []

    for z in z_values:
        sec = mesh.section(plane_origin=[0.0, 0.0, z], plane_normal=[0.0, 0.0, 1.0])
        if sec is None or len(sec.vertices) == 0:
            slices.append({"z_mm": z, "present": False})
            continue

        verts = sec.vertices
        smin = verts.min(axis=0)
        smax = verts.max(axis=0)
        island_bounds, hole_bounds = section_feature_bounds(sec)
        entry = {
            "z_mm": z,
            "present": True,
            "entities": len(sec.entities),
            "closed_loops": len(sec.paths),
            "islands": None if island_bounds is None else len(island_bounds),
            "holes": None if hole_bounds is None else len(hole_bounds),
            "island_bounds_mm": island_bounds,
            "hole_bounds_mm": hole_bounds,
            "x_min": round(float(smin[0]), 2),
            "x_max": round(float(smax[0]), 2),
            "x_span": round(float(smax[0] - smin[0]), 2),
            "y_min": round(float(smin[1]), 2),
            "y_max": round(float(smax[1]), 2),
            "y_span": round(float(smax[1] - smin[1]), 2),
        }

        # Measure X-band width around midpoint Y (useful for checking pocket/wall span)
        mid_y = 0.5 * (smin[1] + smax[1])
        band_mask = np.abs(verts[:, 1] - mid_y) <= y_band_mm
        if np.any(band_mask):
            bx = verts[band_mask, 0]
            entry["mid_y_mm"] = round(float(mid_y), 2)
            entry["mid_y_x_span_mm"] = round(float(bx.max() - bx.min()), 2)

        slices.append(entry)

    return {
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "faces": int(len(mesh.faces)),
        "vertices": int(len(mesh.vertices)),
        "bounds_mm": {
            "min": [round(float(v), 2) for v in bounds[0]],
            "max": [round(float(v), 2) for v in bounds[1]],
            "extents_xyz": [round(float(v), 2) for v in extents],
        },
        "z_slices": slices,
    }


def bounds_overlap(first: dict, second: dict) -> float:
    """Return intersection over union for two reported XY bounds."""
    width = min(first["x_max"], second["x_max"]) - max(first["x_min"], second["x_min"])
    height = min(first["y_max"], second["y_max"]) - max(first["y_min"], second["y_min"])
    if width <= 0 or height <= 0:
        return 0.0
    first_area = (first["x_max"] - first["x_min"]) * (first["y_max"] - first["y_min"])
    second_area = (second["x_max"] - second["x_min"]) * (second["y_max"] - second["y_min"])
    intersection = width * height
    return intersection / (first_area + second_area - intersection)


def unique_best_overlap(options: dict[int, list[tuple[int, float]]]) -> dict[int, int]:
    best = {}
    for index, choices in options.items():
        candidate, score = max(choices, key=lambda choice: choice[1])
        if sum(math.isclose(value, score, rel_tol=1e-12) for _, value in choices) == 1:
            best[index] = candidate
    return best


def match_feature_bounds(baseline: list[dict], compared: list[dict]) -> dict:
    candidates = {
        (first, second): overlap
        for first, before in enumerate(baseline, start=1)
        for second, after in enumerate(compared, start=1)
        if (overlap := bounds_overlap(before, after)) > 0
    }
    matches = {}
    while candidates:
        baseline_options = defaultdict(list)
        compared_options = defaultdict(list)
        for (first, second), overlap in candidates.items():
            baseline_options[first].append((second, overlap))
            compared_options[second].append((first, overlap))
        baseline_best = unique_best_overlap(baseline_options)
        compared_best = unique_best_overlap(compared_options)
        # A match must be the unique best choice on both sides. Recheck the
        # remaining candidates after removing each round's confirmed pairs.
        reciprocal = {first: second for first, second in baseline_best.items() if compared_best.get(second) == first}
        if not reciprocal:
            break
        matches.update(reciprocal)
        assigned = set(reciprocal.values())
        candidates = {
            (first, second): overlap for (first, second), overlap in candidates.items()
            if first not in reciprocal and second not in assigned
        }

    unresolved_baseline = {first for first, _ in candidates}
    unresolved_compared = {second for _, second in candidates}
    return {
        "matches": [
            {
                "baseline_index": first,
                "compared_index": second,
                "bounds_delta_mm": {
                    edge: round(compared[second - 1][edge] - value, 2) or 0.0
                    for edge, value in baseline[first - 1].items()
                },
            }
            for first, second in sorted(matches.items())
        ],
        "added": sorted(set(range(1, len(compared) + 1)) - set(matches.values()) - unresolved_compared),
        "removed": sorted(set(range(1, len(baseline) + 1)) - matches.keys() - unresolved_baseline),
        "unresolved_baseline": sorted(unresolved_baseline),
        "unresolved_compared": sorted(unresolved_compared),
    }


def compare_reports(baseline: dict, compared: dict) -> dict:
    bounds_delta = {
        key: [round(after - before, 2) for before, after in zip(values, compared["bounds_mm"][key], strict=True)]
        for key, values in baseline["bounds_mm"].items()
    }
    slices = []
    for before, after in zip(baseline["z_slices"], compared["z_slices"], strict=True):
        delta = {"z_mm": before["z_mm"], "x_span_delta_mm": None, "y_span_delta_mm": None}
        for field in SECTION_COUNTS:
            first, second = before.get(field), after.get(field)
            delta[f"{field}_delta"] = second - first if first is not None and second is not None else None
        features = {}
        for name, field in SECTION_BOUND_FIELDS:
            first = before[field] if before["present"] else []
            second = after[field] if after["present"] else []
            features[f"{name.lower()}s"] = (
                match_feature_bounds(first, second) if first is not None and second is not None else None
            )
        delta["feature_matches"] = features
        if before["present"] and after["present"]:
            delta.update(
                x_span_delta_mm=round(after["x_span"] - before["x_span"], 2),
                y_span_delta_mm=round(after["y_span"] - before["y_span"], 2),
            )
        slices.append(delta)
    return dict(compared, bounds_delta_mm=bounds_delta, z_slice_deltas=slices)


def describe_section(section: dict) -> str:
    if not section["present"]:
        return "no section"
    mid_y = ""
    if "mid_y_x_span_mm" in section:
        mid_y = f" | midY({section['mid_y_mm']}) Xspan={section['mid_y_x_span_mm']}mm"
    topology = "islands and holes unavailable"
    if section["islands"] is not None:
        topology = f"islands={section['islands']} | holes={section['holes']}"
    return (
        f"X[{section['x_min']:6.2f}, {section['x_max']:6.2f}] (span {section['x_span']:5.2f}) "
        f"| Y[{section['y_min']:6.2f}, {section['y_max']:6.2f}] (span {section['y_span']:5.2f}) "
        f"| ent={section['entities']} | closed_loops={section['closed_loops']} | {topology}{mid_y}"
    )


def describe_xy_bounds(bounds: dict[str, float], *, signed: bool = False) -> str:
    spec = "+.2f" if signed else ".2f"
    return (
        f"X[{bounds['x_min']:{spec}}, {bounds['x_max']:{spec}}] "
        f"Y[{bounds['y_min']:{spec}}, {bounds['y_max']:{spec}}]"
    )


def missing_feature_bounds(section: dict, field: str) -> str:
    if not section["present"]:
        return "no section"
    return "unavailable" if section[field] is None else "none"


def print_feature_comparison(before: dict, after: dict, features: dict) -> None:
    rows = [("XY bounds (mm)", "Baseline", "Compared", "Delta")]
    for name, field in SECTION_BOUND_FIELDS:
        baseline_bounds = before.get(field) or []
        compared_bounds = after.get(field) or []
        group = features[f"{name.lower()}s"]
        if group is None:
            for number, bounds in enumerate(baseline_bounds, start=1):
                rows.append((f"{name} {number} (baseline)", describe_xy_bounds(bounds), "unavailable", "-"))
            for number, bounds in enumerate(compared_bounds, start=1):
                rows.append((f"{name} {number} (compared)", "unavailable", describe_xy_bounds(bounds), "-"))
            continue

        for match in group["matches"]:
            first, second = match["baseline_index"], match["compared_index"]
            rows.append((
                f"{name} {first} -> {second}",
                describe_xy_bounds(baseline_bounds[first - 1]),
                describe_xy_bounds(compared_bounds[second - 1]),
                describe_xy_bounds(match["bounds_delta_mm"], signed=True),
            ))
        for number in group["removed"]:
            rows.append((f"{name} {number} removed", describe_xy_bounds(baseline_bounds[number - 1]),
                         missing_feature_bounds(after, field), "-"))
        for number in group["added"]:
            rows.append((f"{name} {number} added", missing_feature_bounds(before, field),
                         describe_xy_bounds(compared_bounds[number - 1]), "-"))
        for number in group["unresolved_baseline"]:
            rows.append((f"{name} {number} unresolved (baseline)", describe_xy_bounds(baseline_bounds[number - 1]),
                         "unresolved", "-"))
        for number in group["unresolved_compared"]:
            rows.append((f"{name} {number} unresolved (compared)", "unresolved",
                         describe_xy_bounds(compared_bounds[number - 1]), "-"))
    if len(rows) > 1:
        labels, baseline_width, compared_width, _ = (max(map(len, cells)) for cells in zip(*rows))
        for label, first, second, delta in rows:
            print(f"    {label:<{labels}} | {first:<{baseline_width}} | {second:<{compared_width}} | {delta}")


def print_comparison(baseline: dict, compared: dict) -> None:
    print(f"Compared file: {Path(compared['source_file']).name} | watertight={compared['watertight']} | faces={compared['faces']}")
    print("Bounds XYZ (mm) | Baseline | Compared | Delta [dx, dy, dz]")
    for label, key in (("Extents", "extents_xyz"), ("Min", "min"), ("Max", "max")):
        print(f"  {label}: {baseline['bounds_mm'][key]} | {compared['bounds_mm'][key]} | {compared['bounds_delta_mm'][key]}")
    for before, after, delta in zip(baseline["z_slices"], compared["z_slices"], compared["z_slice_deltas"], strict=True):
        print(f"  Z={before['z_mm']:6.2f} mm")
        print(f"    Baseline: {describe_section(before)}")
        print(f"    Compared: {describe_section(after)}")
        if delta["x_span_delta_mm"] is None:
            print("    Delta unavailable: both meshes must have a section at this height")
        else:
            topology = "island and hole deltas unavailable"
            if delta["islands_delta"] is not None:
                topology = f"islands {delta['islands_delta']:+d} | holes {delta['holes_delta']:+d}"
            print(f"    Delta span: X {delta['x_span_delta_mm']:+g} mm, Y {delta['y_span_delta_mm']:+g} mm"
                  f" | closed loops {delta['closed_loops_delta']:+d} | {topology}")
        print_feature_comparison(before, after, delta["feature_matches"])


def write_report(path: Path, report: dict) -> None:
    contents = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        output = path.open("x", encoding="utf-8")
    except FileExistsError:
        raise ValueError(f"Destination already exists: {path}. Choose a new path.") from None
    try:
        with output:
            output.write(contents)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect mesh cross-sections, XYZ bounds, wall spans, and surface steps.")
    parser.add_argument(
        "mesh_path",
        help="Path to an STL file. STEP/STP needs an optional Trimesh loader. "
             "Export to STL if that loader is unavailable.",
    )
    parser.add_argument(
        "--compare", metavar="PATH",
        help="Compare sections at the same Z heights and match islands and holes by XY bounds overlap. "
             "Deltas are compared minus baseline. Wall and step probes use the baseline mesh.",
    )
    parser.add_argument("--z-list", help="Comma-separated finite Z heights in mm, e.g. '10,25,47.5,60'")
    parser.add_argument("--z-min", type=float, default=5.0, help="Start Z in mm when --z-list is omitted")
    parser.add_argument("--z-max", type=float, default=80.0, help="Upper Z limit in mm when --z-list is omitted")
    parser.add_argument("--z-step", type=float, default=10.0, help="Positive Z step in mm when --z-list is omitted")
    parser.add_argument("--y-band", type=float, default=2.0, help="Half-band width (mm) around mid-Y for X span check")
    parser.add_argument(
        "--wall-thickness", nargs=3, action="append", default=[], metavar=("AXIS", "U", "V"),
        help="Measure solid spans along x, y, or z at U and V (mm). Repeatable. "
             "U and V are the other two axes in XYZ order.",
    )
    parser.add_argument(
        "--step", nargs=6, action="append", default=[], metavar=("AXIS", "SIDE", "U1", "V1", "U2", "V2"),
        help="Measure the signed change in the min or max surface along AXIS from probe 1 to 2. "
             "Repeatable. U and V are the other two axes in XYZ order (mm).",
    )
    parser.add_argument("--json-out", help="Write the full JSON report to a new file")
    args = parser.parse_args()

    try:
        z_values = parse_z_list(args.z_list, args.z_min, args.z_max, args.z_step)
        walls = [parse_probe(axis, coordinates, "--wall-thickness")
                 for axis, *coordinates in args.wall_thickness]
        steps = []
        for axis, side, *coordinates in args.step:
            if side not in {"min", "max"}:
                raise ValueError("--step SIDE must be min or max.")
            axis_index, point_pair = parse_probe(axis, coordinates, "--step")
            steps.append((axis_index, side, point_pair))
        src, mesh = load_mesh(args.mesh_path)
        compared_mesh = load_mesh(args.compare) if args.compare is not None else None
    except ValueError as error:
        parser.error(str(error))

    if (walls or steps) and not mesh.is_volume:
        parser.error("Wall thickness and step probes require a watertight mesh with consistent outward winding.")
    report = summarize_mesh(mesh, z_values, y_band_mm=args.y_band)
    report["source_file"] = str(src)
    if compared_mesh is not None:
        other_source, other_mesh = compared_mesh
        other_report = summarize_mesh(other_mesh, z_values, y_band_mm=args.y_band)
        other_report["source_file"] = str(other_source)
        report["compare"] = compare_reports(report, other_report)
    if walls:
        report["wall_thickness"] = [dict(probe_mesh(mesh, axis, point), axis=AXES[axis])
                                    for axis, point in walls]
    if steps:
        report["steps"] = [measure_step(mesh, axis, side, point_pair) for axis, side, point_pair in steps]

    print(f"File: {src.name} | watertight={report['watertight']} | faces={report['faces']}")
    if "compare" in report:
        print_comparison(report, report["compare"])
    else:
        bounds = report["bounds_mm"]
        print(f"Bounds XYZ: {bounds['extents_xyz']} mm | min={bounds['min']} | max={bounds['max']}")
        for section in report["z_slices"]:
            print(f"  Z={section['z_mm']:6.2f} mm: {describe_section(section)}")
            for name, field in SECTION_BOUND_FIELDS:
                for number, feature_bounds in enumerate(section.get(field) or [], start=1):
                    print(f"    {name} {number}: {describe_xy_bounds(feature_bounds)} mm")

    for wall in report.get("wall_thickness", []):
        location = format_point(wall["at_mm"])
        spans = ", ".join(f"{span['thickness_mm']:g} mm [{span['min_mm']:g}, {span['max_mm']:g}]"
                          for span in wall["spans"])
        print(f"  Wall thickness along {wall['axis'].upper()} at {location}: {spans or wall['status']}")
    for step in report.get("steps", []):
        first, second = step["first"], step["second"]
        locations = f"({format_point(first['at_mm'])}) to ({format_point(second['at_mm'])})"
        if step["delta_mm"] is None:
            change = f"unavailable ({first['status']} to {second['status']})"
        else:
            change = f"{first['position_mm']:g} to {second['position_mm']:g} mm ({step['delta_mm']:+g} mm)"
        print(f"  Step along {step['axis'].upper()} ({step['side']}) {locations}: {change}")

    if args.json_out:
        out_path = Path(args.json_out).expanduser().absolute()
        try:
            write_report(out_path, report)
        except (OSError, ValueError) as error:
            parser.error(f"Could not write the JSON report: {error}")
        print(f"Wrote JSON report: {out_path}")


if __name__ == "__main__":
    main()
