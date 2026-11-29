#!/usr/bin/env python3
"""Compose local STL edits in model-space millimeters using Manifold booleans."""

import argparse
from collections.abc import Sequence
import math
from pathlib import Path

import numpy as np
import trimesh

from mesh_audit import compare_reports, load_mesh, parse_z_list, summarize_mesh
from mesh_ramp import build_ramp
from mesh_reinforce import STL_COORDINATE_LIMIT, read_solid, write_outputs


def _coordinates(values: Sequence[float], size: int, label: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if (array.shape != (size,) or not np.isfinite(array).all()
            or np.any(np.abs(array) > STL_COORDINATE_LIMIT)):
        raise ValueError(f"{label} must contain {size} finite coordinates representable in STL.")
    return array


def _require_volume(mesh: trimesh.Trimesh, label: str) -> None:
    if (not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty
            or not np.isfinite(mesh.vertices).all()
            or np.any(np.abs(mesh.vertices) > STL_COORDINATE_LIMIT)
            or not mesh.is_volume or not math.isfinite(mesh.volume)):
        raise ValueError(f"{label} must be a finite watertight solid with outward winding and positive volume.")


def _solid_after_edit(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    _require_volume(mesh, "Boolean result")
    return mesh


def make_box(min_xyz: Sequence[float], max_xyz: Sequence[float]) -> trimesh.Trimesh:
    """Make a closed axis-aligned box at STL precision from its two XYZ corners."""
    lower = _coordinates(min_xyz, 3, "min_xyz")
    upper = _coordinates(max_xyz, 3, "max_xyz")
    if np.any(lower >= upper):
        raise ValueError("min_xyz must be strictly below max_xyz on every axis.")
    lower, upper = np.asarray([lower, upper], dtype=np.float32).astype(float)
    if np.any(lower >= upper):
        raise ValueError("Box bounds collapse at float32 STL precision.")
    box = trimesh.creation.box()
    box.vertices = np.where(box.vertices < 0, lower, upper)
    return box


def shift_thicken(
    mesh: trimesh.Trimesh, delta: Sequence[float], clip_box: trimesh.Trimesh, steps: int = 1,
) -> trimesh.Trimesh:
    """Union copies of the original shifted by fractions of delta and clipped to clip_box."""
    _require_volume(mesh, "Source mesh")
    _require_volume(clip_box, "Clip box")
    shift = _coordinates(delta, 3, "Delta")
    if not shift.any():
        raise ValueError("Delta must be nonzero.")
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("Steps must be a positive integer.")

    additions = []
    for index in range(1, steps + 1):
        shifted = mesh.copy().apply_translation(shift * (index / steps))
        if np.any(np.abs(shifted.vertices) > STL_COORDINATE_LIMIT):
            raise ValueError("Shifted geometry exceeds the STL coordinate range.")
        clipped = trimesh.boolean.intersection([shifted, clip_box], engine="manifold")
        if not clipped.is_empty and clipped.volume > 0:
            additions.append(clipped)
    if not additions:
        return mesh.copy()
    return _solid_after_edit(trimesh.boolean.union([mesh, *additions], engine="manifold"))


def relocate_feature(
    mesh: trimesh.Trimesh, cut_box: trimesh.Trimesh, copy_box: trimesh.Trimesh, delta: Sequence[float],
) -> trimesh.Trimesh:
    """Snapshot the original material in copy_box, remove cut_box, and add the shifted snapshot."""
    _require_volume(mesh, "Source mesh")
    _require_volume(cut_box, "Cut box")
    _require_volume(copy_box, "Copy box")
    shift = _coordinates(delta, 3, "Delta")
    feature = trimesh.boolean.intersection([mesh, copy_box], engine="manifold")
    _require_volume(feature, "Material in the copy box")
    feature.apply_translation(shift)
    _require_volume(feature, "Shifted feature")

    remainder = trimesh.boolean.difference([mesh, cut_box], engine="manifold")
    if remainder.is_empty:
        return feature
    return _solid_after_edit(trimesh.boolean.union([remainder, feature], engine="manifold"))


def fill_box(mesh: trimesh.Trimesh, min_xyz: Sequence[float], max_xyz: Sequence[float]) -> trimesh.Trimesh:
    """Union an axis-aligned solid box into the source."""
    _require_volume(mesh, "Source mesh")
    return _solid_after_edit(trimesh.boolean.union([mesh, make_box(min_xyz, max_xyz)], engine="manifold"))


def angled_plane_cut(
    mesh: trimesh.Trimesh,
    y1: float,
    z1: float,
    y2: float,
    z2: float,
    x_range: Sequence[float],
    y_range: Sequence[float],
) -> trimesh.Trimesh:
    """Remove material above the YZ line within the stated X and Y ranges."""
    _require_volume(mesh, "Source mesh")
    y1, z1, y2, z2 = _coordinates([y1, z1, y2, z2], 4, "YZ line")
    if y1 == y2:
        raise ValueError("The two Y coordinates must differ.")
    x_min, x_max = _coordinates(x_range, 2, "X range").tolist()
    y_min, y_max = _coordinates(y_range, 2, "Y range").tolist()
    if x_min >= x_max or y_min >= y_max:
        raise ValueError("X and Y ranges must each have a lower bound below the upper bound.")

    (mesh_x_min, mesh_y_min, _), (mesh_x_max, mesh_y_max, mesh_z_max) = mesh.bounds.tolist()
    x_min, x_max = max(x_min, mesh_x_min), min(x_max, mesh_x_max)
    y_min, y_max = max(y_min, mesh_y_min), min(y_max, mesh_y_max)
    if x_min >= x_max or y_min >= y_max:
        return mesh.copy()

    slope = (float(z2) - float(z1)) / (float(y2) - float(y1))
    z_start = float(z1) + slope * (float(y_min) - float(y1))
    z_end = float(z1) + slope * (float(y_max) - float(y1))
    _coordinates([z_start, z_end], 2, "Plane heights at the Y range endpoints")
    top = max(mesh_z_max, z_start, z_end)
    if min(z_start, z_end) >= mesh_z_max:
        return mesh.copy()

    # Build a ramp upside down in negative Z, then reflect it to make the cutter.
    cutter = build_ramp(
        [x_min, y_min, -top], [x_max, y_max, -min(z_start, z_end)],
        start_height=top - z_start, end_height=top - z_end, axis="y",
    )
    cutter.apply_transform(np.diag([1.0, 1.0, -1.0, 1.0]))
    return _solid_after_edit(trimesh.boolean.difference([mesh, cutter], engine="manifold"))


def export_and_validate(
    mesh: trimesh.Trimesh,
    out_stl: str | Path,
    baseline_stl: str | Path | None = None,
    z_list: Sequence[float] | str | None = None,
) -> dict:
    """Validate an STL round trip, optionally audit Z sections, then write a fresh STL."""
    _require_volume(mesh, "Output mesh")
    target = Path(out_stl).expanduser().absolute()
    if target.suffix.lower() != ".stl":
        raise ValueError("Output must be an .stl path.")
    if mesh.body_count != 1:
        raise ValueError("Output mesh must be a single connected body.")

    data = trimesh.exchange.stl.export_stl(mesh)
    exported = read_solid(data, "Exported STL")
    if exported.body_count != 1:
        raise ValueError("Exported STL must be a single connected body.")
    baseline_path, baseline = (None, None) if baseline_stl is None else load_mesh(str(baseline_stl))
    if baseline is not None:
        _require_volume(baseline, "Baseline mesh")

    report = {
        "output": str(target),
        "baseline": str(baseline_path) if baseline_path is not None else None,
        "bounds_mm": exported.bounds.tolist(),
        "watertight": bool(exported.is_watertight),
        "body_count": int(exported.body_count),
        "volume_mm3": float(exported.volume),
        "volume_delta_mm3": float(exported.volume - baseline.volume) if baseline is not None else None,
    }
    if z_list is not None:
        raw = z_list if isinstance(z_list, str) else ",".join(map(str, z_list))
        heights = parse_z_list(raw, 0.0, 0.0, 1.0)
        after_contours = [] if baseline is not None else None
        after = summarize_mesh(exported, heights, section_contours=after_contours)
        after["source_file"] = str(target)
        if baseline is None:
            report["audit"] = after
        else:
            before_contours = []
            before = summarize_mesh(baseline, heights, section_contours=before_contours)
            before["source_file"] = str(baseline_path)
            before["compare"] = compare_reports(before, after, before_contours, after_contours)
            report["audit"] = before
    write_outputs({target: data})
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Python helpers (XYZ coordinates and distances in millimeters):
  make_box(min_xyz, max_xyz)                      Build an axis-aligned solid.
  shift_thicken(mesh, delta, clip_box, steps=1)   Shift, clip, and union copies.
  relocate_feature(mesh, cut_box, copy_box, delta)
                                                  Cut and replace with shifted material.
  fill_box(mesh, min_xyz, max_xyz)                Union a solid box.
  angled_plane_cut(mesh, y1, z1, y2, z2, x_range, y_range)
                                                  Cut above a line within XY bounds.
  export_and_validate(mesh, out_stl, baseline_stl=None, z_list=None)
                                                  Validate a fresh STL and return a report.

This entry point prints the library reference. Import the functions from Python.
Examples (from the tools directory):
  ./modeling-venv/bin/python -B mesh_ops.py --help
  ./modeling-venv/bin/python -B -c 'from mesh_ops import make_box; print(make_box([0, 0, 0], [2, 3, 4]).volume)'
""",
    )
    parser.parse_args()
    parser.print_help()


if __name__ == "__main__":
    main()
