#!/usr/bin/env python3
"""Compose local STL edits in model-space millimeters using Manifold booleans."""

import argparse
from collections.abc import Iterable, Sequence
import math
from pathlib import Path

import numpy as np
import trimesh

from mesh_audit import AXES, compare_reports, load_mesh, parse_z_list, summarize_mesh
from mesh_reinforce import STL_COORDINATE_LIMIT, read_solid, write_outputs


UNDERSIDE_ANGLES_DEG = (-180, -150, -120, -90, -60, -30, 0)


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


def inspect_bodies(mesh: trimesh.Trimesh) -> list[dict]:
    """Describe connected face components in order of decreasing absolute volume."""
    bodies = mesh.split(only_watertight=False, repair=False)
    ordered = sorted(bodies, key=lambda body: abs(body.volume), reverse=True)
    return [
        {
            "index": index,
            "volume_mm3": float(body.volume),
            "watertight": bool(body.is_watertight),
            "bounds_mm": np.round(body.bounds, decimals=3).tolist(),
        }
        for index, body in enumerate(ordered, start=1)
    ]


def format_body_report(mesh: trimesh.Trimesh, limit: int = 8) -> str:
    """Format the body count and up to limit ranked components."""
    if isinstance(limit, bool) or not isinstance(limit, (int, np.integer)) or limit < 0:
        raise ValueError("Body report limit must be a nonnegative integer.")
    bodies = inspect_bodies(mesh)
    lines = [f"Connected bodies: {len(bodies)}"]
    for body in bodies[:limit]:
        lines.append(
            f"  #{body['index']} | volume={body['volume_mm3']:.6g} mm³ | "
            f"watertight={body['watertight']} | bounds_mm={body['bounds_mm']}"
        )
    if len(bodies) > limit:
        lines.append(f"  ... {len(bodies) - limit} more")
    return "\n".join(lines)


def clean_slivers(mesh: trimesh.Trimesh, max_sliver_volume_mm3: float = 1e-3) -> trimesh.Trimesh:
    """Remove sub-threshold components only when one validated solid remains."""
    if not math.isfinite(max_sliver_volume_mm3) or max_sliver_volume_mm3 < 0:
        raise ValueError("Sliver volume threshold must be finite and nonnegative.")
    if mesh.body_count > 1:
        bodies = mesh.split(only_watertight=False, repair=False)
        survivors = [body for body in bodies if not (abs(body.volume) < max_sliver_volume_mm3)]
        if len(survivors) != 1:
            raise ValueError(
                f"Sliver cleanup would leave {len(survivors)} bodies at threshold "
                f"{max_sliver_volume_mm3:g} mm³. Exactly one must remain.\n{format_body_report(mesh)}"
            )
        result = survivors[0]
    else:
        result = mesh.copy()

    try:
        return _solid_after_edit(result)
    except ValueError as error:
        raise ValueError(f"{error}\n{format_body_report(mesh)}") from error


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


def _validate_steps(steps: int) -> None:
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("Steps must be a positive integer.")


def _shifted_copies(
    mesh: trimesh.Trimesh, shifts: Iterable[np.ndarray],
) -> Iterable[trimesh.Trimesh]:
    for delta in shifts:
        shifted = mesh.copy().apply_translation(delta)
        if np.any(np.abs(shifted.vertices) > STL_COORDINATE_LIMIT):
            raise ValueError("Shifted geometry exceeds the STL coordinate range.")
        yield shifted


def shift_thicken(
    mesh: trimesh.Trimesh, delta: Sequence[float], clip_box: trimesh.Trimesh, steps: int = 1,
) -> trimesh.Trimesh:
    """Union copies of the original shifted by fractions of delta and clipped to clip_box."""
    _require_volume(mesh, "Source mesh")
    _require_volume(clip_box, "Clip box")
    shift = _coordinates(delta, 3, "Delta")
    if not shift.any():
        raise ValueError("Delta must be nonzero.")
    _validate_steps(steps)
    shifts = (shift * (index / steps) for index in range(1, steps + 1))
    additions = []
    for shifted in _shifted_copies(mesh, shifts):
        clipped = trimesh.boolean.intersection([shifted, clip_box], engine="manifold")
        if not clipped.is_empty and clipped.volume > 0:
            additions.append(clipped)
    if not additions:
        return mesh.copy()
    return _solid_after_edit(trimesh.boolean.union([mesh, *additions], engine="manifold"))


def radial_thicken(
    mesh: trimesh.Trimesh,
    radius_mm: float,
    clip_box: trimesh.Trimesh,
    angles_deg: Sequence[float] = UNDERSIDE_ANGLES_DEG,
    steps: int = 1,
    *,
    mask: trimesh.Trimesh | None = None,
) -> trimesh.Trimesh:
    """Union clipped copies offset at sampled XZ angles and radii up to radius_mm.

    Angles start at +X and increase toward +Z. The mask clips additions only.
    """
    _require_volume(mesh, "Source mesh")
    _require_volume(clip_box, "Clip box")
    if not 0 < radius_mm <= STL_COORDINATE_LIMIT:
        raise ValueError("Radius must be positive and finite at STL precision.")
    _validate_steps(steps)
    angles = np.asarray(angles_deg, dtype=float)
    if angles.ndim != 1 or not angles.size or not np.isfinite(angles).all():
        raise ValueError("Angles must be a nonempty sequence of finite values in degrees.")
    radians = np.deg2rad(np.unique(angles % 360))
    directions = np.column_stack((np.cos(radians), np.zeros_like(radians), np.sin(radians)))
    # Keep nominally axial shifts on their axis despite trigonometric round-off.
    directions[np.abs(directions) < 4 * np.finfo(float).eps] = 0

    clips = [clip_box]
    if mask is not None:
        _require_volume(mask, "Mask")
        clips.append(mask)
    shifts = (
        direction * (radius_mm * (index / steps))
        for index in range(1, steps + 1)
        for direction in directions
    )
    # A shared intersection clips every shifted copy. Union first to avoid
    # triangulating the same clip boundaries in each intermediate solid.
    swept = trimesh.boolean.union(list(_shifted_copies(mesh, shifts)), engine="manifold")
    clipped = trimesh.boolean.intersection([swept, *clips], engine="manifold")
    if clipped.is_empty or clipped.volume <= 0:
        result = mesh.copy()
    else:
        result = _solid_after_edit(trimesh.boolean.union([mesh, clipped], engine="manifold"))
    if result.body_count != 1:
        raise ValueError(
            "Radial thickening must leave one connected body. Check the clip and radial steps.\n"
            f"{format_body_report(result)}"
        )
    return result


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


def flush_trim_axis(
    mesh: trimesh.Trimesh,
    axis: str,
    keep_range: Sequence[float],
    clip_bounds: Sequence[Sequence[float]],
) -> trimesh.Trimesh:
    """Trim outside keep_range along axis, confined to the clip box in millimeters."""
    _require_volume(mesh, "Source mesh")
    if axis not in ("x", "y", "z"):
        raise ValueError("Trim axis must be x, y, or z.")
    index = AXES.index(axis)
    keep_low, keep_high = _coordinates(keep_range, 2, "Keep range")
    if keep_low >= keep_high:
        raise ValueError("Keep range must be strictly increasing.")
    if len(clip_bounds) != 2:
        raise ValueError("Clip bounds must contain the minimum and maximum XYZ corners.")
    lower = _coordinates(clip_bounds[0], 3, "Clip minimum")
    upper = _coordinates(clip_bounds[1], 3, "Clip maximum")
    if np.any(lower >= upper):
        raise ValueError("Clip minimum must be strictly below clip maximum on every axis.")

    lower = np.maximum(lower, mesh.bounds[0])
    upper = np.minimum(upper, mesh.bounds[1])
    cutters = []
    if np.all(lower < upper):
        if lower[index] < keep_low:
            low_cut_end = upper.copy()
            low_cut_end[index] = min(keep_low, upper[index])
            cutters.append(make_box(lower, low_cut_end))
        if upper[index] > keep_high:
            high_cut_start = lower.copy()
            high_cut_start[index] = max(keep_high, lower[index])
            cutters.append(make_box(high_cut_start, upper))

    if cutters:
        result = trimesh.boolean.difference([mesh, *cutters], engine="manifold")
        if result.is_empty:
            raise ValueError("The trim removes the entire source solid.")
        _require_volume(result, "Trimmed mesh")
    else:
        result = mesh.copy()
    if result.body_count != 1:
        raise ValueError(
            "The trim must leave one connected body.\n"
            f"{format_body_report(result)}"
        )
    return result


def angled_plane_cut(
    mesh: trimesh.Trimesh,
    y1: float,
    z1: float,
    y2: float,
    z2: float,
    x_range: Sequence[float],
    y_range: Sequence[float],
    side: str = "above",
) -> trimesh.Trimesh:
    """Remove material on the chosen Z side of the YZ line, within the X and Y ranges."""
    _require_volume(mesh, "Source mesh")
    if side not in ("above", "below"):
        raise ValueError("Cut side must be 'above' or 'below'.")
    y1, z1, y2, z2 = _coordinates([y1, z1, y2, z2], 4, "YZ line").tolist()
    if y1 == y2:
        raise ValueError("The two Y coordinates must differ.")
    x_min, x_max = _coordinates(x_range, 2, "X range").tolist()
    y_min, y_max = _coordinates(y_range, 2, "Y range").tolist()
    if x_min >= x_max or y_min >= y_max:
        raise ValueError("X and Y ranges must each have a lower bound below the upper bound.")

    (mesh_x_min, mesh_y_min, mesh_z_min), (mesh_x_max, mesh_y_max, mesh_z_max) = mesh.bounds.tolist()
    x_min, x_max = max(x_min, mesh_x_min), min(x_max, mesh_x_max)
    y_min, y_max = max(y_min, mesh_y_min), min(y_max, mesh_y_max)
    if x_min >= x_max or y_min >= y_max:
        return mesh.copy()

    slope = (z2 - z1) / (y2 - y1)
    line = [z1 + slope * (y_min - y1), z1 + slope * (y_max - y1)]
    _coordinates(line, 2, "Plane heights at the Y range endpoints")
    above = side == "above"
    if (above and min(line) >= mesh_z_max) or (not above and max(line) <= mesh_z_min):
        return mesh.copy()

    # Extend the flat cap past the line and source to keep eight distinct corners.
    z_edge = max(mesh_z_max, *line) if above else min(mesh_z_min, *line)
    direction = 1 if above else -1
    padding = max(mesh_z_max - mesh_z_min, abs(z_edge) * np.finfo(np.float32).eps)
    cap = float(np.clip(z_edge + direction * padding, -STL_COORDINATE_LIMIT, STL_COORDINATE_LIMIT))
    xyz_low = [x_min, y_min, min(*line, cap)]
    xyz_high = [x_max, y_max, max(*line, cap)]
    cutter = make_box(xyz_low, xyz_high)
    vertices = cutter.vertices.copy()
    line_heights = np.where(vertices[:, 1] == cutter.bounds[0, 1], line[0], line[1])
    sloped_face = vertices[:, 2] == cutter.bounds[0 if above else 1, 2]
    vertices[sloped_face, 2] = line_heights[sloped_face]
    cutter.vertices = vertices.astype(np.float32).astype(float)
    _require_volume(cutter, "Plane cutter at float32 STL precision")
    return _solid_after_edit(trimesh.boolean.difference([mesh, cutter], engine="manifold"))


def chamfer_outside_edge(
    mesh: trimesh.Trimesh, edge_axis: str, sides: Sequence[str], size_mm: float,
) -> trimesh.Trimesh:
    """Cut a 45-degree chamfer along a straight exterior bounding-box edge.

    Choose min or max on each of the other two axes in XYZ order. Size is
    measured along each adjacent face. The cut spans the full edge axis.
    """
    _require_volume(mesh, "Source mesh")
    if edge_axis not in ("x", "y", "z"):
        raise ValueError("Edge axis must be x, y, or z.")
    if len(sides) != 2 or any(side not in ("min", "max") for side in sides):
        raise ValueError("Sides must be two min/max selectors in XYZ order, omitting the edge axis.")
    axis = AXES.index(edge_axis)
    face_axes = [index for index in range(3) if index != axis]
    size = _coordinates([size_mm], 1, "Chamfer size")[0]
    if not 0 < size < min(mesh.extents[face_axes]):
        raise ValueError("Chamfer size must be positive and smaller than both adjacent dimensions.")

    bounds = mesh.bounds
    face_indices = [int(side == "max") for side in sides]
    corner = bounds[face_indices, face_axes]
    inward = np.array([1 - 2 * index for index in face_indices])
    if np.any(corner.astype(np.float32) == (corner + size * inward).astype(np.float32)):
        raise ValueError("Chamfer size collapses at float32 STL precision.")

    transform = np.eye(4)
    transform[:3, :3] = np.eye(3)[:, [*face_axes, axis]]
    transform[:3, :2] *= inward
    transform[face_axes, 3] = corner
    transform[axis, 3] = bounds[0, axis] - size
    # The diagonal u + v = size crosses both exterior planes. The other
    # prism faces extend outside the source to avoid coplanar contact.
    cutter = trimesh.creation.extrude_triangulation(
        np.array([[-1, -1], [2, -1], [-1, 2]]) * size,
        np.array([[0, 1, 2]]),
        height=mesh.extents[axis] + 2 * size,
        transform=transform,
    )
    _require_volume(cutter, "Chamfer cutter")
    result = _solid_after_edit(trimesh.boolean.difference([mesh, cutter], engine="manifold"))
    if result.body_count != 1:
        raise ValueError(
            "Chamfer must leave one connected body.\n"
            f"{format_body_report(result)}"
        )
    return result


def _make_sloped_band(
    y1: float,
    z1: float,
    y2: float,
    z2: float,
    x_min: float,
    x_max: float,
    band_height: float,
) -> trimesh.Trimesh:
    """Build a solid prism of height band_height directly above (y1, z1) -> (y2, z2)."""
    eps = 0.05
    verts = np.array(
        [
            [x_min, y1, z1 - eps],
            [x_min, y2, z2 - eps],
            [x_min, y2, z2 + band_height],
            [x_min, y1, z1 + band_height],
            [x_max, y1, z1 - eps],
            [x_max, y2, z2 - eps],
            [x_max, y2, z2 + band_height],
            [x_max, y1, z1 + band_height],
        ],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 1, 2], [0, 2, 3],
            [4, 6, 5], [4, 7, 6],
            [0, 4, 5], [0, 5, 1],
            [2, 6, 7], [2, 7, 3],
            [0, 3, 7], [0, 7, 4],
            [1, 5, 6], [1, 6, 2],
        ],
        dtype=int,
    )
    prism = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    prism.fix_normals()
    return prism


def sloped_flange(
    mesh: trimesh.Trimesh,
    y1: float,
    z1: float,
    y2: float,
    z2: float,
    offset_x_mm: float,
    band_height_mm: float,
    x_range: Sequence[float],
    steps: int = 2,
) -> trimesh.Trimesh:
    """Add a stepped outward X-flange along the sloped bottom edge (y1, z1) -> (y2, z2)."""
    if offset_x_mm <= 0 or band_height_mm <= 0 or steps < 1:
        raise ValueError("offset_x_mm, band_height_mm must be > 0 and steps >= 1")
    x_min, x_max = float(x_range[0]), float(x_range[1])
    x_mid = 0.5 * (x_min + x_max)
    parts: list[trimesh.Trimesh] = [mesh]

    for i in range(1, steps + 1):
        # Tallest band gets smallest X offset; lowest band gets full offset_x_mm
        x_frac = i / steps
        h_frac = (steps - i + 1) / steps
        h = band_height_mm * h_frac
        for sign, (bx0, bx1) in ((-1.0, (x_min, x_mid)), (1.0, (x_mid, x_max))):
            band = trimesh.boolean.intersection(
                [mesh, _make_sloped_band(y1, z1, y2, z2, bx0, bx1, h)],
                engine="manifold",
            )
            if band.is_empty:
                continue
            shifted = band.copy()
            shifted.apply_translation([sign * offset_x_mm * x_frac, 0.0, 0.0])
            parts.append(shifted)

    result = trimesh.boolean.union(parts, engine="manifold")
    if result.body_count > 1:
        bodies = [b for b in result.split(only_watertight=False) if abs(b.volume) >= 1e-3]
        if len(bodies) == 1:
            result = bodies[0]
    return _solid_after_edit(result)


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
        raise ValueError(
            "Output mesh must be a single connected body.\n"
            f"{format_body_report(mesh)}"
        )

    data = trimesh.exchange.stl.export_stl(mesh)
    exported = read_solid(data, "Exported STL")
    if exported.body_count != 1:
        raise ValueError(
            "Exported STL must be a single connected body.\n"
            f"{format_body_report(exported)}"
        )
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
  flush_trim_axis(mesh, axis, keep_range, clip_bounds)
                                                  Cut outside the keep range inside an XYZ box.
                                                  Use axis x, y, or z and model-space millimeters.
  angled_plane_cut(mesh, y1, z1, y2, z2, x_range, y_range, side='above')
                                                  Cut above or below a line within XY bounds.
  radial_thicken(mesh, radius_mm, clip_box, angles_deg=..., steps=1, *, mask=None)
                                                  Add clipped XZ shifts at sampled angles and radii.
                                                  Default angles cover -180 to 0 in 30° increments.
                                                  A solid mask limits the added material.
  chamfer_outside_edge(mesh, edge_axis, sides, size_mm)
                                                  Trim one straight exterior edge at 45°.
                                                  Choose min/max on the other axes in XYZ order.
  inspect_bodies(mesh)                            Report volume-ranked components and bounds.
  format_body_report(mesh, limit=8)               Format a compact report with one-based indices.
  clean_slivers(mesh, max_sliver_volume_mm3=1e-3)
                                                  Drop smaller components only if one solid remains.
  export_and_validate(mesh, out_stl, baseline_stl=None, z_list=None)
                                                  Validate a fresh STL and return a report.

Bounded trim example in Python
  from mesh_ops import flush_trim_axis, make_box
  box = make_box((0, 0, 0), (10, 6, 4))
  trimmed = flush_trim_axis(box, "x", (2, 8), ((0, 0, 0), (10, 6, 4)))

Chamfer example in Python (box is a solid mesh):
  chamfer_outside_edge(box, edge_axis="x", sides=("min", "max"), size_mm=1)
  Cuts the edge at minimum Y and maximum Z, taking 1 mm from each face.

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
