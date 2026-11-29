#!/usr/bin/env python3
"""Screen selected Orca overhang layers for gaps in direct backing."""

import argparse
from collections import defaultdict
import math
from pathlib import Path
import re
import sys
from typing import NamedTuple


SAMPLE_MM = 0.15
MODEL_RADIUS_MM = 0.60
SUPPORT_RADIUS_MM = 0.80
Z_TOLERANCE_MM = 0.001
SUPPORT_ROLES = {b"Support", b"Support interface"}
NON_MODEL_ROLES = SUPPORT_ROLES | {b"Brim", b"Skirt", b"Wipe tower", b"Custom", b"Mixed"}
COORDINATES = re.compile(rb"([XYZE])([-+]?(?:\d+(?:\.\d*)?|\.\d+))")
COPY_SUFFIX = re.compile(rb"_id_\d+_copy_\d+$")
REQUIRED_SETTINGS = {
    b"enable_arc_fitting",
    b"layer_height",
    b"support_top_z_distance",
    b"support_type",
    b"use_relative_e_distances",
}


class AuditError(Exception):
    """The input cannot support this audit."""


class Move(NamedTuple):
    start: tuple[float, float]
    end: tuple[float, float]
    line: int
    run: int


def same_height(a, b):
    return abs(a - b) <= Z_TOLERANCE_MM


def read_layer_settings(gcode):
    settings = {}
    heights = []
    with gcode.open("rb") as source:
        for raw in source:
            if raw.startswith(b";Z:"):
                z = float(raw[3:].strip())
                if not math.isfinite(z) or (heights and z <= heights[-1]):
                    raise AuditError("Expected increasing Orca layer heights.")
                heights.append(z)
            elif raw.startswith(b"; "):
                key, _, value = raw[2:].partition(b" = ")
                if key in REQUIRED_SETTINGS:
                    settings[key] = value.strip()

    if not REQUIRED_SETTINGS <= settings.keys():
        raise AuditError("Expected Orca layer markers and the effective settings footer.")
    if settings[b"enable_arc_fitting"] not in {b"disabled", b"0"}:
        raise AuditError("Arc-fitted paths are outside this audit.")
    if settings[b"use_relative_e_distances"] != b"1":
        raise AuditError("This audit requires relative E extrusion.")
    if not settings[b"support_type"].startswith(b"tree("):
        raise AuditError("This audit requires an Orca tree-support preset.")

    height = float(settings[b"layer_height"])
    gap = float(settings[b"support_top_z_distance"])
    if not math.isfinite(height) or not math.isfinite(gap) or height <= 0 or gap < 0:
        raise AuditError("Invalid layer height or support clearance.")
    if len(heights) < 2:
        raise AuditError("Expected Orca layer markers.")
    return heights, height, gap


def read_paths(gcode, part, target_layers, prior_layers, support_layers):
    selected_layers = target_layers | prior_layers | support_layers
    first_layer = min(selected_layers)
    last_layer = max(selected_layers)
    model_layers = target_layers | prior_layers
    overhangs = defaultdict(list)
    model = defaultdict(list)
    supports = defaultdict(list)
    labels = set()
    x = y = z = None
    layer = -1
    name = role = b""
    run = 0
    relative_e = False
    absolute_xyz = True
    with gcode.open("rb") as source:
        for line_number, raw in enumerate(source, 1):
            if raw.startswith(b";Z:"):
                layer += 1
                run += 1
                if layer > last_layer:
                    break
            elif raw.startswith(b"EXCLUDE_OBJECT_START NAME="):
                name = raw.split(b"=", 1)[1].split()[0]
                run += 1
            elif raw.startswith(b"EXCLUDE_OBJECT_END"):
                name = b""
                run += 1
            elif raw.startswith(b";TYPE:"):
                role = raw[6:].strip()
                run += 1
            elif raw.startswith((b"M82", b"M83", b"G90", b"G91")):
                command = raw.split(None, 1)[0]
                if command in {b"M82", b"M83"}:
                    relative_e = command == b"M83"
                elif command in {b"G90", b"G91"}:
                    absolute_xyz = command == b"G90"
            elif layer >= max(0, first_layer - 1) and raw.startswith((b"G0 ", b"G1 ", b"G2 ", b"G3 ", b"G92 ")):
                # Parse positions one layer before the sampled range so travel supplies the first XY point.
                match_part = name == part or COPY_SUFFIX.sub(b"", name) == part
                relevant = (match_part and layer in model_layers) or (
                    role in SUPPORT_ROLES and layer in support_layers
                )
                words = dict(COORDINATES.findall(raw.split(b";", 1)[0]))
                if relevant and raw.startswith((b"G2 ", b"G3 ")):
                    raise AuditError(f"Unsupported arc motion at G-code line {line_number}.")
                if raw.startswith(b"G92 ") and words.keys() & {b"X", b"Y", b"Z"}:
                    raise AuditError(f"Unsupported motion at G-code line {line_number}.")
                if not raw.startswith((b"G0 ", b"G1 ")):
                    continue
                a = float(words[b"X"]) if b"X" in words else x
                b = float(words[b"Y"]) if b"Y" in words else y
                z = float(words[b"Z"]) if b"Z" in words else z
                if not absolute_xyz and words.keys() & {b"X", b"Y", b"Z"}:
                    raise AuditError(f"Relative XYZ motion at G-code line {line_number}.")
                extruding = b"E" in words and float(words[b"E"]) > 0
                if relevant and extruding and words.keys() & {b"X", b"Y"}:
                    if not relative_e or None in (x, y, a, b):
                        raise AuditError(f"Unknown deposition start or E mode at G-code line {line_number}.")
                    if (a, b) != (x, y):
                        move = Move((x, y), (a, b), line_number, run)
                        if role in SUPPORT_ROLES and layer in support_layers:
                            supports[layer].append((move, z))
                        if match_part:
                            labels.add(name)
                            if role == b"Overhang wall" and layer in target_layers:
                                overhangs[layer].append((move, z))
                            if role and role not in NON_MODEL_ROLES and layer in prior_layers:
                                model[layer].append((move, z))
                elif words.keys() & {b"X", b"Y", b"E"}:
                    run += 1
                x, y = a, b

    if len(labels) > 1:
        raise AuditError("Multiple copies match the part name. Pass one exact Orca object label.")
    return overhangs, model, supports


def sample(move):
    x, y = move.start
    dx, dy = move.end[0] - x, move.end[1] - y
    length = math.hypot(dx, dy)
    count = max(1, math.ceil(length / SAMPLE_MM))
    return [(x + dx * i / count, y + dy * i / count) for i in range(count + 1)], length / count


def footprint_grid(paths, layer_z=None):
    grid = defaultdict(list)
    for move, z in paths:
        if z is None or (layer_z is not None and not same_height(z, layer_z)):
            raise AuditError(f"Deposition differs from the marked layer at G-code line {move.line}.")
        points, _ = sample(move)
        for x, y in points:
            grid[math.floor(x), math.floor(y)].append((x, y))
    return grid


def nearby(grid, x, y, radius):
    return any(
        (a - x) ** 2 + (b - y) ** 2 <= radius ** 2
        for column in range(math.floor(x - radius), math.floor(x + radius) + 1)
        for row in range(math.floor(y - radius), math.floor(y + radius) + 1)
        for a, b in grid.get((column, row), ())
    )


def longest_gap(walls, layer_z, prior_grid, support_grid):
    longest = current = sampled_length = tree_backed = 0.0
    longest_line = current_line = run = None
    for move, z in walls:
        if z is None or not same_height(z, layer_z):
            raise AuditError(f"Deposition differs from the marked layer at G-code line {move.line}.")
        if move.run != run:
            current = 0
            run = move.run
        points, distance = sample(move)
        for (a, b), (c, d) in zip(points, points[1:]):
            x, y = (a + c) / 2, (b + d) / 2
            sampled_length += distance
            near_tree = nearby(support_grid, x, y, SUPPORT_RADIUS_MM)
            if near_tree:
                tree_backed += distance
            if near_tree or nearby(prior_grid, x, y, MODEL_RADIUS_MM):
                current = 0
                continue
            if current == 0:
                current_line = move.line
            current += distance
            if current > longest:
                longest, longest_line = current, current_line
    return longest, longest_line, tree_backed / sampled_length


def audit(run_dir, part, target_z):
    gcode = run_dir / "sliced" / "plate_1.gcode"
    logs = (run_dir / "orca.stdout.log", run_dir / "orca.stderr.log")
    warnings = None
    if not all(path.is_file() for path in logs):
        print("Branch warnings unavailable (expected both Orca logs).")
    else:
        warnings = 0
        for path in logs:
            with path.open("rb") as source:
                warnings += sum(line.count(b"Potentially lost branch!") for line in source)
        print(f"Potentially lost branch! diagnostics {warnings}")

    heights, height, gap = read_layer_settings(gcode)
    layers = {}
    support_bands = {}
    support = set()
    def matching_layer(z):
        matches = [i for i, actual in enumerate(heights) if same_height(z, actual)]
        return matches[0] if len(matches) == 1 else None

    for z in dict.fromkeys(target_z):
        if not math.isfinite(z):
            raise AuditError("Target heights must be finite.")
        target = matching_layer(z)
        prior = matching_layer(z - height)
        if target is None or prior is None:
            raise AuditError(f"No matching target and prior-layer marks at Z {z:g} mm.")
        layers[z] = target, prior
        top = heights[prior] - gap
        bottom = top - height
        support_bands[z] = bottom, top
        # Hybrid trees can add support-only layers. Use the actual Z on each
        # move below to bound its contribution, even near a layer marker.
        support.update(i for i, actual in enumerate(heights)
                       if bottom - height <= actual <= min(top + height, heights[target]))

    walls, model, trees = read_paths(
        gcode, part.encode(), {target for target, _ in layers.values()},
        {prior for _, prior in layers.values()}, support,
    )
    print(f"Part {part}. Sampling step up to {SAMPLE_MM:.2f} mm.")
    print(f"Backing search: {MODEL_RADIUS_MM:.2f} mm in prior-layer model or {SUPPORT_RADIUS_MM:.2f} mm in tree paths at the configured top clearance and one layer below.")
    unknown = warnings is None
    gaps = False
    for z, (index, prior) in layers.items():
        if not walls[index]:
            print(f"Z {z:g} mm UNKNOWN (no labelled Overhang wall extrusion).")
            unknown = True
            continue
        prior_grid = footprint_grid(model[prior], heights[prior])
        bottom, top = support_bands[z]
        tree_paths = []
        for paths in trees.values():
            for move, deposition_z in paths:
                if deposition_z is None:
                    raise AuditError(f"Unknown support deposition Z at G-code line {move.line}.")
                if bottom - Z_TOLERANCE_MM <= deposition_z <= top + Z_TOLERANCE_MM:
                    tree_paths.append((move, deposition_z))
        support_grid = footprint_grid(tree_paths)
        length, line, tree_backed = longest_gap(walls[index], heights[index], prior_grid, support_grid)
        runs = len({move.run for move, _ in walls[index]})
        line_detail = f", from G-code line {line}" if line is not None else ""
        print(f"Z {z:g} mm: {runs} overhang runs, {len(walls[index])} moves, longest sampled direct gap {length:.2f} mm{line_detail}.")
        print(f"  {tree_backed:.1%} of sampled wall length near tree extrusion at Z {bottom:g}–{top:g} mm.")
        gaps |= length > 0
    print("This screen measures direct backing. Same-layer adhesion and physical printability require separate review.")
    if unknown:
        return 2
    return int(gaps or warnings > 0)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example\n  python3 audit_tree_support.py /path/to/run --part sample.stl --z 5 10\n"
            "Exit status 0 means no sampled gaps or branch warnings, 1 means findings, and 2 means unknown."
        ),
    )
    parser.add_argument("run_dir", type=Path, help="Existing run containing sliced/plate_1.gcode and Orca logs")
    parser.add_argument("--part", required=True, help="STL basename or exact Orca object label")
    parser.add_argument("--z", required=True, nargs="+", type=float, help="Layer heights in mm to audit")
    args = parser.parse_args()
    try:
        return audit(args.run_dir, args.part, args.z)
    except (AuditError, OSError, ValueError) as exc:
        print(f"UNKNOWN: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
