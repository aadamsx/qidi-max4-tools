#!/usr/bin/env python3
"""Build an STL prism with linearly interpolated endpoint heights."""

import argparse
from collections.abc import Sequence
import math
from pathlib import Path

import numpy as np
import trimesh

from mesh_reinforce import box_bounds, read_solid, write_outputs


AXES = ("x", "y", "z")


def build_ramp(
    min_xyz: Sequence[float],
    max_xyz: Sequence[float],
    *,
    start_height: float,
    end_height: float,
    axis: str = "x",
    height_axis: str = "z",
) -> trimesh.Trimesh:
    """Return a solid ramp in model-space millimeters, snapped to STL precision."""
    if axis not in AXES or height_axis not in AXES or axis == height_axis:
        raise ValueError("Run and height axes must be distinct members of x, y, z.")
    lower, upper = box_bounds({"min_xyz": list(min_xyz), "max_xyz": list(max_xyz)}, "Ramp bounds")
    heights = (start_height, end_height)
    if any(not math.isfinite(height) or height < 0 for height in heights) or max(heights) == 0:
        raise ValueError("Endpoint heights must be finite and nonnegative, with at least one positive height.")

    run, vertical = AXES.index(axis), AXES.index(height_axis)
    height_limit = upper[vertical] - lower[vertical]
    if max(heights) > height_limit and not math.isclose(max(heights), height_limit, rel_tol=1e-12):
        raise ValueError("Endpoint heights must fit within the height-axis span of the bounds.")

    box = np.array([lower, upper], dtype=np.float32).astype(np.float64)
    if np.any(box[0] >= box[1]):
        raise ValueError("Ramp bounds collapse at float32 STL precision.")
    floor = box[0, vertical]
    top = np.array([min(lower[vertical] + height, upper[vertical]) for height in heights], dtype=np.float32)
    if any(height > 0 and coordinate <= floor for height, coordinate in zip(heights, top, strict=True)):
        raise ValueError("A positive endpoint height collapses at float32 STL precision.")

    # Triangulate the profile in (run, height) coordinates. A zero-height
    # endpoint uses its floor vertex, so a wedge has one triangle.
    start, end = box[:, run]
    profile = [(start, floor), (end, floor)]
    if end_height > 0:
        profile.append((end, float(top[1])))
    if start_height > 0:
        profile.append((start, float(top[0])))
    triangles = [(0, index, index + 1) for index in range(1, len(profile) - 1)]

    run_vector, height_vector = np.eye(3)[[run, vertical]]
    depth_vector = np.cross(run_vector, height_vector)
    depth = int(np.flatnonzero(depth_vector)[0])
    forward = depth_vector[depth] > 0
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack((run_vector, height_vector, depth_vector))
    mesh = trimesh.creation.extrude_triangulation(profile, triangles, height=1.0, transform=transform)
    depth_start, depth_end = box[:, depth] if forward else box[::-1, depth]
    # Snap the two depth planes directly rather than adding the depth span
    # to a world coordinate, which can lose precision at large offsets.
    mesh.vertices[:, depth] = np.where(mesh.vertices[:, depth] == 0, depth_start, depth_end)
    if not mesh.is_volume or mesh.body_count != 1:
        raise ValueError("The ramp must form one watertight solid with positive volume.")
    return mesh


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example from the tools directory\n"
            "  ./modeling-venv/bin/python -B mesh_ramp.py --min-xyz 0 0 0 \\\n"
            "    --max-xyz 20 12 8 --axis x --height-axis z --start-height 2 \\\n"
            "    --end-height 8 --output /tmp/new-ramp.stl"
        ),
    )
    parser.add_argument("--min-xyz", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"),
                        help="Lower bound in mm, including the floor on the height axis")
    parser.add_argument("--max-xyz", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"),
                        help="Upper permitted bound in mm")
    parser.add_argument("--axis", choices=AXES, default="x", help="Run axis for the slope (default: x)")
    parser.add_argument("--height-axis", choices=AXES, default="z", help="Height axis (default: z)")
    parser.add_argument("--start-height", type=float, required=True, metavar="MM",
                        help="Height above the floor at the lower end of the run axis")
    parser.add_argument("--end-height", type=float, required=True, metavar="MM",
                        help="Height above the floor at the upper end of the run axis")
    parser.add_argument("--output", type=Path, required=True, metavar="PATH", help="Write to a new .stl file")
    args = parser.parse_args()

    try:
        target = args.output.expanduser().absolute()
        if target.suffix.lower() != ".stl":
            raise ValueError("--output must be an .stl path.")
        mesh = build_ramp(
            args.min_xyz, args.max_xyz, start_height=args.start_height, end_height=args.end_height,
            axis=args.axis, height_axis=args.height_axis,
        )
        data = trimesh.exchange.stl.export_stl(mesh)
        exported = read_solid(data, "Exported ramp")
        if exported.body_count != 1:
            raise ValueError("The exported ramp must be a single connected solid.")
        if not np.array_equal(exported.bounds.astype(np.float32), mesh.bounds.astype(np.float32)):
            raise ValueError("The exported ramp does not retain the generated bounds at STL precision.")
        write_outputs({target: data})
    except FileExistsError:
        parser.error(f"Destination already exists: {target}. Choose a new path.")
    except (OSError, ValueError, RuntimeError, OverflowError) as error:
        parser.error(str(error))

    print(f"Wrote STL: {target}")
    print(f"Bounds XYZ (mm): {exported.bounds.tolist()}")
    print(f"watertight={exported.is_watertight} | body_count={exported.body_count} | volume={exported.volume:.6g} mm³")


if __name__ == "__main__":
    main()
