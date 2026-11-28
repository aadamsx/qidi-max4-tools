#!/usr/bin/env python3
import argparse
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import trimesh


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
        entry = {
            "z_mm": z,
            "present": True,
            "entities": len(sec.entities),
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


def write_report(path: Path, report: dict) -> None:
    contents = json.dumps(report, indent=2, allow_nan=False) + "\n"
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
    parser = argparse.ArgumentParser(description="Inspect mesh cross-sections and XYZ bounds.")
    parser.add_argument(
        "mesh_path",
        help="Path to an STL file. STEP/STP needs an optional Trimesh loader. "
             "Export to STL if that loader is unavailable.",
    )
    parser.add_argument("--z-list", help="Comma-separated finite Z heights in mm, e.g. '10,25,47.5,60'")
    parser.add_argument("--z-min", type=float, default=5.0, help="Start Z in mm when --z-list is omitted")
    parser.add_argument("--z-max", type=float, default=80.0, help="Upper Z limit in mm when --z-list is omitted")
    parser.add_argument("--z-step", type=float, default=10.0, help="Positive Z step in mm when --z-list is omitted")
    parser.add_argument("--y-band", type=float, default=2.0, help="Half-band width (mm) around mid-Y for X span check")
    parser.add_argument("--json-out", help="Write the full JSON report to a new file")
    args = parser.parse_args()

    try:
        z_values = parse_z_list(args.z_list, args.z_min, args.z_max, args.z_step)
    except ValueError as error:
        parser.error(str(error))

    src = Path(args.mesh_path).expanduser().resolve()
    file_type = src.suffix.lower().lstrip(".")
    if file_type in {"step", "stp"} and file_type not in trimesh.available_formats():
        parser.error("STEP/STP requires an optional Trimesh loader. Export an STL in millimeters and audit that file.")
    loaded = trimesh.load(src, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        mesh = trimesh.util.concatenate(meshes)
    else:
        mesh = loaded

    report = summarize_mesh(mesh, z_values, y_band_mm=args.y_band)
    report["source_file"] = str(src)

    print(f"File: {src.name} | watertight={report['watertight']} | faces={report['faces']}")
    b = report["bounds_mm"]
    print(f"Bounds XYZ: {b['extents_xyz']} mm | min={b['min']} | max={b['max']}")
    for s in report["z_slices"]:
        if not s["present"]:
            print(f"  Z={s['z_mm']:6.2f} mm: no section")
            continue
        mid_str = f" | midY({s['mid_y_mm']}) Xspan={s['mid_y_x_span_mm']}mm" if "mid_y_x_span_mm" in s else ""
        print(
            f"  Z={s['z_mm']:6.2f} mm: X[{s['x_min']:6.2f}, {s['x_max']:6.2f}] (span {s['x_span']:5.2f}) "
            f"| Y[{s['y_min']:6.2f}, {s['y_max']:6.2f}] (span {s['y_span']:5.2f}) | ent={s['entities']}{mid_str}"
        )

    if args.json_out:
        out_path = Path(args.json_out).expanduser().absolute()
        try:
            write_report(out_path, report)
        except (OSError, ValueError) as error:
            parser.error(f"Could not write the JSON report: {error}")
        print(f"Wrote JSON report: {out_path}")


if __name__ == "__main__":
    main()
