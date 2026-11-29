#!/usr/bin/env python3
"""Thicken an STL wall outward via shift-clip-union while preserving parallel holes."""
import argparse
import json
import sys
from pathlib import Path
import trimesh


def make_box(min_xyz: list[float], max_xyz: list[float]) -> trimesh.Trimesh:
    extents = [hi - lo for lo, hi in zip(min_xyz, max_xyz)]
    center = [(lo + hi) * 0.5 for lo, hi in zip(min_xyz, max_xyz)]
    box = trimesh.creation.box(extents=extents)
    box.apply_translation(center)
    return box


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Thicken an STL wall outward along an axis via shift-clip-union."
    )
    parser.add_argument("--source", required=True, help="Input STL path")
    parser.add_argument("--output", required=True, help="Output STL path")
    parser.add_argument("--axis", required=True, choices=("x", "y", "z"), help="Shift axis")
    parser.add_argument("--offset", required=True, type=float, help="Signed shift distance in mm")
    parser.add_argument("--min-xyz", required=True, nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument("--max-xyz", required=True, nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument("--steps", type=int, default=1, help="Incremental shift steps (default: 1)")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting output STL")
    parser.add_argument("--report", help="Optional JSON report path")
    args = parser.parse_args()

    if args.offset == 0.0:
        parser.error("--offset must be non-zero")
    if args.steps < 1:
        parser.error("--steps must be >= 1")

    src_path = Path(args.source)
    out_path = Path(args.output)
    if out_path.exists() and not args.overwrite:
        parser.error(f"Output exists (pass --overwrite): {out_path}")

    src = trimesh.load(src_path, force="mesh")
    clip_box = make_box(args.min_xyz, args.max_xyz)
    axis_idx = {"x": 0, "y": 1, "z": 2}[args.axis]

    meshes_to_union = [src]
    for step in range(1, args.steps + 1):
        delta = [0.0, 0.0, 0.0]
        delta[axis_idx] = args.offset * (step / args.steps)
        shifted = src.copy()
        shifted.apply_translation(delta)
        clipped = trimesh.boolean.intersection([shifted, clip_box], engine="manifold")
        if len(clipped.faces) > 0:
            meshes_to_union.append(clipped)

    result = trimesh.boolean.union(meshes_to_union, engine="manifold")
    result.export(out_path)

    reloaded = trimesh.load(out_path, force="mesh")
    body_count = len(reloaded.split(only_watertight=False))
    vol_delta = float(reloaded.volume - src.volume)

    print(f"Wrote: {out_path}")
    print(
        f"watertight={reloaded.is_watertight} | bodies={body_count} | "
        f"vol={reloaded.volume:.1f} mm³ (delta={vol_delta:+.1f} mm³)"
    )
    print(f"bounds={reloaded.bounds.tolist()}")

    if args.report:
        report = {
            "source": str(src_path),
            "output": str(out_path),
            "axis": args.axis,
            "offset_mm": args.offset,
            "steps": args.steps,
            "clip_min_xyz": args.min_xyz,
            "clip_max_xyz": args.max_xyz,
            "watertight": bool(reloaded.is_watertight),
            "body_count": body_count,
            "source_volume_mm3": float(src.volume),
            "output_volume_mm3": float(reloaded.volume),
            "volume_delta_mm3": vol_delta,
            "bounds_mm": reloaded.bounds.tolist(),
        }
        Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")

    if not reloaded.is_watertight or body_count != 1:
        print(
            f"ERROR: validation failed (watertight={reloaded.is_watertight}, bodies={body_count})",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
