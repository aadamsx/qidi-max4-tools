#!/opt/homebrew/bin/python3
"""Initialize a QIDI Max4 project from local mesh and preset files."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import stat
import sys


PROJECTS_DIR = Path(__file__).resolve().parents[1] / "projects"
DEFAULT_PROJECT = "022-ergonomic-handle"
DEFAULT_SOURCE_DIR = Path("/Users/aaron/Downloads/ergonomic-airsoft-handle-v1")
PROTECTED_PROJECT = "021-ergonomic-cheek-rest-assembly"
RECIPE_NAME = "max4-auto-slice.toml"
BED_TYPES = ("Cool Plate", "Engineering Plate", "High Temp Plate", "Textured PEI Plate")
PRESET_NAMES = {
    "machine": "printer.json",
    "process": "process.json",
    "filament": "filament.json",
}
INPUTS = {
    "mesh": ("--mesh", "one STL or arranged Orca 3MF"),
    "machine": ("--printer-json", "a flattened Qidi X-Max 4 machine preset JSON"),
    "process": ("--process-json", "a flattened process preset JSON"),
    "filament": ("--filament-json", "a flattened filament preset JSON"),
}


def warn(message):
    print(message, file=sys.stderr)


def is_protected(path, protected):
    # The workspace can be on a case-insensitive macOS volume.
    return Path(str(path).casefold()).is_relative_to(Path(str(protected).casefold()))


def resolve_input(path, protected):
    expanded = path.expanduser()
    if is_protected(Path(os.path.abspath(expanded)), protected):
        raise ValueError("Input paths must be outside the protected project.")
    resolved = expanded.resolve()
    if is_protected(resolved, protected):
        raise ValueError("Input paths must be outside the protected project.")
    return resolved


def is_mesh(path):
    return path.suffix.lower() in {".stl", ".3mf"} and not path.name.lower().endswith(".gcode.3mf")


def require_nonempty_file(path):
    info = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode) or not info.st_size:
        raise ValueError("Expected a nonempty regular file.")


def validate_preset(settings, kind):
    if not isinstance(settings, dict) or settings.get("type") != kind or settings.get("inherits"):
        raise ValueError(f"Expected a flattened {kind} preset with no inherits value.")
    if kind == "machine" and settings.get("printer_model") != "Qidi X-Max 4":
        raise ValueError("Expected printer_model 'Qidi X-Max 4'.")


def discover(source_dir, needed, protected):
    matches = {kind: [] for kind in needed}
    try:
        source_dir = resolve_input(source_dir, protected)
    except (OSError, ValueError, RuntimeError) as error:
        warn(f"Could not scan {source_dir} ({error}).")
        return matches

    def report_scan_error(error):
        warn(f"Could not scan {error.filename or source_dir} ({error.strerror}).")

    find_presets = bool(matches.keys() & PRESET_NAMES.keys())
    for directory, subdirs, files in source_dir.walk(on_error=report_scan_error):
        subdirs[:] = sorted(name for name in subdirs if not is_protected(directory / name, protected))
        for name in sorted(files):
            path = directory / name
            try:
                if "mesh" in matches and is_mesh(path):
                    require_nonempty_file(path)
                    matches["mesh"].append(path)
                elif find_presets and path.suffix.lower() == ".json":
                    require_nonempty_file(path)
                    settings = json.loads(path.read_text(encoding="utf-8"))
                    kind = settings.get("type") if isinstance(settings, dict) else None
                    if isinstance(kind, str) and kind in PRESET_NAMES and kind in matches:
                        validate_preset(settings, kind)
                        matches[kind].append(path)
            except (OSError, ValueError) as error:
                warn(f"Skipped {path} ({error}).")
    return matches


def select_inputs(source_dir, overrides, protected):
    needed = [kind for kind, path in overrides.items() if path is None]
    matches = discover(source_dir, needed, protected) if needed else {}
    selected = {}
    for kind, override in overrides.items():
        flag, label = INPUTS[kind]
        if override is not None:
            try:
                path = resolve_input(override, protected)
                require_nonempty_file(path)
                if kind == "mesh":
                    if not is_mesh(override):
                        raise ValueError("Expected an STL or unsliced 3MF file.")
                else:
                    if override.suffix.lower() != ".json":
                        raise ValueError("Expected a JSON file.")
                    validate_preset(json.loads(path.read_text(encoding="utf-8")), kind)
                selected[kind] = (path, override.name)
            except (OSError, ValueError, RuntimeError) as error:
                warn(f"Could not use {flag} {override} ({error}).")
        elif len(matches[kind]) == 1:
            path = matches[kind][0]
            selected[kind] = (path, path.name)
        elif len(matches[kind]) > 1:
            warn(f"Multiple files match {label}. Choose one with {flag}.")
            for path in matches[kind]:
                warn(f"  {path}")
    return selected


@contextmanager
def new_file(path, mode, *, encoding=None):
    stream = path.open(mode, encoding=encoding)
    try:
        with stream:
            yield stream
    except (OSError, ValueError, KeyboardInterrupt):
        path.unlink()
        raise


def copy_input(source, destination, kind):
    with source.open("rb") as input_file, new_file(destination, "xb") as output_file:
        if kind == "mesh":
            shutil.copyfileobj(input_file, output_file)
        else:
            contents = input_file.read()
            validate_preset(json.loads(contents.decode("utf-8")), kind)
            output_file.write(contents)


def toml_value(value):
    # JSON string and array syntax works here once DEL is escaped for TOML.
    return json.dumps(value, ensure_ascii=False).replace("\x7f", r"\u007f")


def write_recipe(project, bed_type, mesh):
    source_files = [mesh.name] if mesh is not None else []
    lines = ["# Paths are relative to this TOML."]
    if mesh is None:
        lines.append("# Add one STL or arranged Orca 3MF to source_files before slicing.")
    lines.append(f"source_files = {toml_value(source_files)}")
    lines.extend(f'{kind}_preset = "sliced/profiles/{name}"' for kind, name in PRESET_NAMES.items())
    lines.append(f"bed_type = {toml_value(bed_type)}")
    path = project / RECIPE_NAME
    with new_file(path, "x", encoding="utf-8") as recipe:
        recipe.write("\n".join(lines) + "\n")
    return path


def initialize(args, projects_dir):
    name = args.project
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("--project must be a single directory name.")
    projects_dir = projects_dir.resolve()
    project = projects_dir / name
    protected = projects_dir / PROTECTED_PROJECT
    if is_protected(project, protected):
        raise ValueError("Choose a name outside the protected project.")
    try:
        project.mkdir()
    except FileExistsError as error:
        raise ValueError(f"{project} already exists. Choose a new --project name.") from error

    profiles = project / "sliced" / "profiles"
    profiles.mkdir(parents=True)
    overrides = {
        "mesh": args.mesh,
        "machine": args.printer_json,
        "process": args.process_json,
        "filament": args.filament_json,
    }
    selected = select_inputs(args.source_dir, overrides, protected)
    copied = {}
    for kind, (source, filename) in selected.items():
        if kind == "mesh":
            # The slicer expands a leading tilde in recipe paths.
            destination = project / (f"mesh-{filename}" if filename.startswith("~") else filename)
        else:
            destination = profiles / PRESET_NAMES[kind]
        try:
            copy_input(source, destination, kind)
        except (OSError, ValueError) as error:
            warn(f"Could not copy {source} ({error}).")
        else:
            copied[kind] = destination
            print(f"Copied {source} to {destination}.")

    recipe = write_recipe(project, args.bed_type, copied.get("mesh"))
    print(f"Created {recipe}.")
    missing = INPUTS.keys() - copied.keys()
    for kind, (flag, label) in INPUTS.items():
        if kind in missing:
            warn(f"Still needed. Supply {label} with {flag}.")
    if missing:
        warn("The recipe is incomplete. Add the required files before slicing.")
    return 1 if missing else 0


def main(argv=None, *, projects_dir=PROJECTS_DIR):
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples\n"
            "  python3 init_grip_project.py --project demo-enclosure --source-dir /path/to/inputs\n"
            "  python3 init_grip_project.py --project demo-copy --source-dir /path/to/inputs --mesh /path/to/part.stl"
        ),
    )
    parser.add_argument("--project", default=DEFAULT_PROJECT, metavar="NAME",
                        help="New directory name under projects/ (default %(default)s)")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR,
                        help="Search this directory and its subdirectories (default %(default)s)")
    parser.add_argument("--bed-type", choices=BED_TYPES, default="Textured PEI Plate",
                        help="Bed type to write in the recipe (default %(default)s)")
    for flag, label in INPUTS.values():
        parser.add_argument(flag, type=Path, metavar="PATH", help=f"Path to {label}")
    args = parser.parse_args(argv)
    try:
        return initialize(args, projects_dir)
    except (OSError, ValueError) as error:
        warn(str(error))
        return 1
    except KeyboardInterrupt:
        warn("Initialization interrupted.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
