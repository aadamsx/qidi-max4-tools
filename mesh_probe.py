#!/usr/bin/env python3
"""Read-only measurements of STL surfaces and internal air gaps."""

import argparse
from fractions import Fraction
import math

import numpy as np

from mesh_audit import AXES, PROBE_TOLERANCE_MM, load_mesh, probe_mesh


MAX_PROFILE_BINS = 10_000


def axis_bounds(triangles, axis, start, stop):
    """Bound the triangle surfaces inside a closed slab, clipping its edges."""
    coordinates = triangles[:, :, axis]
    intersects = (coordinates.max(axis=1) >= start) & (coordinates.min(axis=1) <= stop)
    triangles, coordinates = triangles[intersects], coordinates[intersects]
    if len(triangles) == 0:
        return None

    points = [triangles[(coordinates >= start) & (coordinates <= stop)]]
    next_vertices = np.roll(triangles, -1, axis=1)
    next_coordinates = next_vertices[:, :, axis]
    for plane in (start, stop):
        crosses = (((coordinates < plane) & (next_coordinates > plane))
                   | ((coordinates > plane) & (next_coordinates < plane)))
        edge_start, edge_end = triangles[crosses], next_vertices[crosses]
        edge = edge_end - edge_start
        fraction = (plane - edge_start[:, axis]) / edge[:, axis]
        clipped = edge_start + fraction[:, None] * edge
        clipped[:, axis] = plane
        points.append(clipped)
    vertices = np.concatenate(points)
    return np.stack((vertices.min(axis=0), vertices.max(axis=0)))


def profile_bins(start, stop, step):
    """Build evenly spaced bin limits with a possibly shorter final bin."""
    lower, upper, width = (Fraction(str(value)) for value in (start, stop, step))
    count = math.ceil((upper - lower) / width)
    if count > MAX_PROFILE_BINS:
        raise ValueError(f"Profile requests more than {MAX_PROFILE_BINS:,} bins. Increase --step.")
    boundaries = [float(lower + index * width) for index in range(count)] + [stop]
    bins = list(zip(boundaries, boundaries[1:]))
    if any(last <= first for first, last in bins):
        raise ValueError("--step is too small to distinguish adjacent profile bin limits.")
    return bins


def scan_protrusion(mesh, axis, side, reference):
    """Measure the outward-facing surface past a plane perpendicular to axis."""
    direction = 1 if side == "max" else -1
    projections = direction * mesh.face_normals[:, axis]
    facing = projections > 0
    triangles = mesh.triangles[facing]
    if not len(triangles):
        raise ValueError("Mesh has no faces pointing toward the selected side.")

    coordinates = triangles[:, :, axis]
    if reference is None:
        positions = coordinates.mean(axis=1)
        weights = mesh.area_faces[facing] * projections[facing]
        order = np.argsort(positions, kind="stable")
        cumulative_weight = np.cumsum(weights[order])
        halfway = np.searchsorted(cumulative_weight, cumulative_weight[-1] / 2)
        reference = float(positions[order[halfway]])

    peak = float(direction * (direction * coordinates).max())
    height = max(0.0, direction * (peak - reference))
    bounds = None
    if height > PROBE_TOLERANCE_MM:
        beyond_reference = (direction * (coordinates - reference)).max(axis=1) > PROBE_TOLERANCE_MM
        bounds = axis_bounds(triangles[beyond_reference], axis, *sorted((reference, peak)))
    return reference, peak, height, bounds


def window_wall(position, start, stop):
    if position is None:
        return "open"
    if not start - PROBE_TOLERANCE_MM <= position <= stop + PROBE_TOLERANCE_MM:
        return "outside window"
    return f"{position:.9g}"


def measure_cavity(mesh, window):
    """Find the nearest inner surface on either side of the window center."""
    center = [start / 2 + stop / 2 for start, stop in window]
    bounds = {}
    for axis, (start, stop) in enumerate(window):
        probe = probe_mesh(mesh, axis, [center[index] for index in range(3) if index != axis])
        name = AXES[axis].upper()
        if probe["status"] == "ambiguous":
            bounds[name] = ("ambiguous", "ambiguous")
            continue

        position = center[axis]
        spans = probe["spans"]
        tolerance = PROBE_TOLERANCE_MM
        if any(span["min_mm"] - tolerance <= position <= span["max_mm"] + tolerance for span in spans):
            raise ValueError("The cavity window midpoint is on or inside material. Place it in the air gap.")
        lower = [span["max_mm"] for span in spans if span["max_mm"] < position]
        upper = [span["min_mm"] for span in spans if span["min_mm"] > position]
        bounds[name] = (
            window_wall(lower[-1] if lower else None, start, stop),
            window_wall(upper[0] if upper else None, start, stop),
        )
    return center, bounds


def checked_range(values, option):
    if values is None:
        raise ValueError(f"{option} MIN MAX is required for this measurement.")
    start, stop = values
    if not all(map(math.isfinite, values)) or stop <= start:
        raise ValueError(f"{option} requires finite limits with MIN smaller than MAX.")
    return start, stop


def vector_text(values):
    return "[" + ", ".join(f"{value:.9g}" for value in values) + "]"


def bounds_text(bounds):
    return f"min={vector_text(bounds[0])} | max={vector_text(bounds[1])}"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Measure STL bounds, surface profiles, protrusions, and interior air gaps in model-space mm.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  mesh_probe.py box.stl --bounds
  mesh_probe.py enclosure.stl --profile-axis z --range 0 20 --step 2
  mesh_probe.py enclosure.stl --protrusion --face-axis x --face-side max --face-reference 12
  mesh_probe.py enclosure.stl --cavity --x 1 19 --y 1 9 --z 1 7

Use the modeling Python environment with NumPy and Trimesh. This tool reads
the STL without writing files. STL coordinates are treated as millimeters.
Protrusion and cavity measurements require a watertight mesh with outward winding.""",
    )
    parser.add_argument("mesh_path", metavar="STL", help="input mesh path")
    parser.add_argument("--bounds", action="store_true", help="report overall XYZ min, max, and extents (default)")
    parser.add_argument(
        "--profile-axis", choices=tuple(AXES),
        help="report XYZ surface bounds for bins along the selected axis; needs --range and --step",
    )
    parser.add_argument("--range", nargs=2, type=float, metavar=("MIN", "MAX"), help="profile scan limits in mm")
    parser.add_argument("--step", type=float, metavar="MM", help="positive profile bin width in mm")
    parser.add_argument(
        "--protrusion", action="store_true",
        help="report peak outward depth and bounds of outward-facing surfaces past a reference plane",
    )
    parser.add_argument("--face-axis", choices=tuple(AXES), help="protrusion face normal axis (default: z)")
    parser.add_argument("--face-side", choices=("min", "max"), help="side of the mesh to scan (default: max)")
    parser.add_argument(
        "--face-reference", type=float, metavar="MM",
        help="reference plane coordinate; default estimates it from the projected-area-weighted median "
             "coordinate of outward-facing triangle centroids",
    )
    parser.add_argument(
        "--cavity", action="store_true",
        help="measure inner walls on three axis lines through the window midpoint; needs --x, --y, and --z",
    )
    for axis in AXES:
        parser.add_argument(
            f"--{axis}", nargs=2, type=float, metavar=("MIN", "MAX"),
            help=f"{axis.upper()} limits of the cavity probe window in mm; put its midpoint in the cavity",
        )
    args = parser.parse_args(argv)

    bins = []
    window = None
    face_options = (args.face_axis, args.face_side, args.face_reference)
    cavity_ranges = (args.x, args.y, args.z)
    try:
        if args.profile_axis:
            start, stop = checked_range(args.range, "--range")
            if args.step is None or not math.isfinite(args.step) or args.step <= 0:
                raise ValueError("A profile requires --step with a finite bin width greater than zero.")
            bins = profile_bins(start, stop, args.step)
        elif args.range is not None or args.step is not None:
            raise ValueError("--range and --step require --profile-axis.")
        if not args.protrusion and any(value is not None for value in face_options):
            raise ValueError("--face-axis, --face-side, and --face-reference require --protrusion.")
        if args.face_reference is not None and not math.isfinite(args.face_reference):
            raise ValueError("--face-reference must be finite.")
        if args.cavity:
            window = [checked_range(limits, f"--{axis}") for axis, limits in zip(AXES, cavity_ranges)]
        elif any(limits is not None for limits in cavity_ranges):
            raise ValueError("--x, --y, and --z require --cavity.")

        source, mesh = load_mesh(args.mesh_path)
        if (args.protrusion or args.cavity) and not mesh.is_volume:
            raise ValueError("--protrusion and --cavity require a watertight mesh with outward winding.")
        if args.protrusion:
            face_axis, face_side = args.face_axis or "z", args.face_side or "max"
            protrusion = scan_protrusion(mesh, AXES.index(face_axis), face_side, args.face_reference)
        if args.cavity:
            center, cavity = measure_cavity(mesh, window)
    except (ValueError, TypeError, IndexError) as error:
        parser.error(str(error))

    print(f"File: {source.name}")
    if args.bounds or not (bins or args.protrusion or args.cavity):
        print(f"Bounds XYZ (mm): {bounds_text(mesh.bounds)} | extents={vector_text(mesh.extents)}")
    if bins:
        axis = args.profile_axis.upper()
        axis_index = AXES.index(args.profile_axis)
        triangles = mesh.triangles
        print(f"Surface profile along {axis} (mm):")
        for start, stop in bins:
            bounds = axis_bounds(triangles, axis_index, start, stop)
            measurement = "empty" if bounds is None else bounds_text(bounds)
            print(f"  {axis}=[{start:.9g}, {stop:.9g}] | {measurement}")
    if args.protrusion:
        reference, peak, height, bounds = protrusion
        reference_source = "estimated" if args.face_reference is None else "given"
        print(f"Surface protrusion toward {face_side} {face_axis.upper()} (mm):")
        print(f"  Reference={reference:.9g} ({reference_source}) | peak={peak:.9g} | protrusion={height:.9g}")
        if bounds is not None:
            print(f"  Protruding surface bounds XYZ: {bounds_text(bounds)}")
    if args.cavity:
        print(f"Cavity wall probes through window midpoint XYZ={vector_text(center)} (mm):")
        for axis, (lower, upper) in cavity.items():
            print(f"  {axis}: min={lower} | max={upper}")


if __name__ == "__main__":
    main()
