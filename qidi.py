#!/opt/homebrew/bin/python3
"""Run QIDI Max4 jobs and printer controls from one command."""

import argparse
from datetime import datetime
from decimal import Decimal
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import BadZipFile, ZipFile

from auto_slice import passes_gate
from print_max4 import CURL, ORCA, WORKSPACE, JobError, Printer, format_measurement, require_file


TOOLS = WORKSPACE / "tools"
DEFAULT_RECIPE = "max4-auto-slice.toml"
LIVE_OBJECTS = {
    "extruder": ["temperature", "target"],
    "heater_bed": ["temperature", "target"],
    "gcode_move": ["speed_factor", "extrude_factor"],
    "save_variables": ["variables"],
}
HISTORY_OBJECTS = {
    "print_stats": ["state", "filename", "total_duration", "print_duration", "filament_used", "info"],
    "virtual_sdcard": ["progress"],
}
TUNING = {
    "temp": ("M104", "Nozzle target", "extruder", "target", " °C", 1),
    "speed": ("M220", "Speed factor", "gcode_move", "speed_factor", "%", 100),
    "bed": ("M140", "Bed target", "heater_bed", "target", " °C", 1),
    "flow": ("M221", "Extrude factor", "gcode_move", "extrude_factor", "%", 100),
}
PREVIEW_MEMBERS = ("Metadata/plate_1.png", "Metadata/top_1.png")
GCODE_EXTENSIONS = (".gcode", ".gcode.3mf", ".gco", ".g", ".ufp", ".nc")


def run_tool(script, *arguments):
    argv = [sys.executable, "-B", str(TOOLS / script), *map(str, arguments)]
    return subprocess.run(argv, check=False).returncode


def project_directory(name):
    if not name:
        raise JobError("Choose a project with --project NAME or supply an explicit path.")
    root = (WORKSPACE / "projects").resolve()
    if Path(name).name != name or name in {".", ".."}:
        raise JobError("--project must be a project directory name.")
    project = (root / name).resolve()
    if project.parent != root or not project.is_dir():
        raise JobError(f"No project directory at {project}.")
    return project


def saved_attempt(run):
    result = json.loads((run / "result.json").read_text(encoding="utf-8"))
    name = result.get("accepted_attempt") if isinstance(result, dict) else None
    if not isinstance(name, str) or not name.startswith("tier-") or Path(name).name != name:
        raise JobError(f"No accepted tier recorded in {run}.")
    attempt = run / name
    if attempt.resolve() != attempt or not attempt.is_dir():
        raise JobError(f"Missing or redirected accepted tier at {attempt}.")
    report = json.loads((attempt / "audit.json").read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("status") != "accepted" or not passes_gate(report):
        raise JobError(f"The audit record does not mark {attempt} as passing.")
    return attempt


def latest_accepted(project):
    runs = project / "print-runs"
    candidates = []
    for result in runs.glob("auto-*/result.json"):
        if result.parent.resolve() != result.parent:
            continue
        try:
            attempt = saved_attempt(result.parent)
            candidates.append((result.stat().st_mtime_ns, result.parent.name, attempt))
        except (OSError, ValueError, JobError):
            # An unfinished or rejected run can sit beside earlier accepted runs.
            continue
    if not candidates:
        raise JobError(f"No accepted auto_slice.py tier under {runs}.")
    return max(candidates)[2]


def choose_run(args):
    if args.run_dir is None:
        return latest_accepted(project_directory(args.project))
    run = args.run_dir.expanduser().resolve()
    return saved_attempt(run) if run.name.startswith("auto-") else run


def slice_job(args):
    config = args.config
    if config is None:
        config = project_directory(args.project) / DEFAULT_RECIPE
        if not config.is_file():
            raise JobError(f"No recipe at {config}. Select a recipe with --config PATH.")
    flags = ["--print"] if args.start_print else []
    return run_tool("auto_slice.py", "--config", config.expanduser().resolve(), *flags)


def audit_job(args):
    return run_tool("audit_gcode.py", choose_run(args))


def box_refill_summary(live):
    variables = object_value(live, "save_variables", "variables")
    if not isinstance(variables, dict) or not variables.get("enable_box"):
        return None
    active = variables.get("last_load_slot") or variables.get("slot_sync") or "slot0"
    idx = (
        int(active.removeprefix("slot"))
        if isinstance(active, str) and active.startswith("slot") and active[4:].isdigit()
        else 0
    )
    sig = (
        variables.get(f"filament_slot{idx}"),
        variables.get(f"color_slot{idx}"),
        variables.get(f"vendor_slot{idx}"),
    )
    backups = []
    for n in range(4):
        if n == idx:
            continue
        if variables.get(f"slot{n}") in (1, 2) and (
            variables.get(f"filament_slot{n}"),
            variables.get(f"color_slot{n}"),
            variables.get(f"vendor_slot{n}"),
        ) == sig:
            backups.append(f"slot{n} (Slot {n + 1})")
    return {
        "active": f"{active} (Slot {idx + 1})",
        "auto_refill": bool(variables.get("auto_reload_detect")),
        "backups": backups,
    }


def upload_job(args):
    if args.require_refill:
        box = box_refill_summary(query_objects(Printer(), {"save_variables": ["variables"]}))
        if not box or not box["auto_refill"] or not box["backups"]:
            raise JobError(
                "QIDI Box auto-refill check failed. Enable Auto-Refill on the printer "
                "and make sure another inserted slot matches the active spool."
            )
    attempt = choose_run(args)
    print(f"Selected tier {attempt}", flush=True)
    flags = ["--print"] if args.start_print else []
    return run_tool("auto_slice.py", "--upload-only", attempt, *flags)


def query_objects(printer, objects):
    result = printer.call("moonraker_objects_query", {"objects": objects}, timeout=8)
    status = result.get("status")
    if not isinstance(status, dict):
        raise JobError("Moonraker did not return the requested printer objects.")
    return status


def object_value(status, name, field):
    obj = status.get(name)
    return obj.get(field) if isinstance(obj, dict) else None


def show_measurement(label, value, unit, scale=1):
    print(f"{label:<16}{format_measurement(value, unit, scale)}")


def status_job(_args):
    code = run_tool("print_max4.py", "status")
    if code:
        return code
    live = query_objects(Printer(), LIVE_OBJECTS)
    show_measurement("Nozzle actual", object_value(live, "extruder", "temperature"), " °C")
    show_measurement("Bed actual", object_value(live, "heater_bed", "temperature"), " °C")
    show_measurement("Speed factor", object_value(live, "gcode_move", "speed_factor"), "%", 100)
    show_measurement("Extrude factor", object_value(live, "gcode_move", "extrude_factor"), "%", 100)
    box = box_refill_summary(live)
    if box:
        print(f"{'Box active':<16}{box['active']}")
        print(f"{'Auto-refill':<16}{'ON' if box['auto_refill'] else 'OFF'}")
        print(f"{'Backup slots':<16}{', '.join(box['backups']) if box['backups'] else '(none matching)'}")
    return 0


def history_text(value, missing="—"):
    if not isinstance(value, str) or not value:
        return missing
    return "".join(char if char.isprintable() else ascii(char)[1:-1] for char in value)


def history_date(value):
    if type(value) not in (int, float):
        return "—"
    try:
        return datetime.fromtimestamp(value).strftime("%Y-%m-%d %H:%M:%S")
    except (OSError, OverflowError, ValueError):
        return "—"


def job_elapsed(job):
    seconds = job.get("total_duration")
    if seconds is None:
        seconds = job.get("print_duration")
    if type(seconds) not in (int, float) or not 0 <= seconds < math.inf:
        return "—"
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}"


def layer_number(value):
    return str(value) if type(value) is int and value >= 0 else "—"


def show_current_job(printer):
    status = query_objects(printer, HISTORY_OBJECTS)
    job = status.get("print_stats")
    if not isinstance(job, dict):
        raise JobError("Moonraker did not report print_stats.")
    name = history_text(job.get("filename"), "(none)")
    state = history_text(job.get("state"))
    progress = format_measurement(object_value(status, "virtual_sdcard", "progress"), "%", 100)
    filament = format_measurement(job.get("filament_used"), " mm")
    current_layer = layer_number(object_value(job, "info", "current_layer"))
    total_layers = layer_number(object_value(job, "info", "total_layer"))
    print(f"{state}  {name}")
    print(f"  Progress {progress}  Elapsed {job_elapsed(job)}  Filament {filament}  Layers {current_layer}/{total_layers}")


def show_print_history(printer, limit):
    # The installed MCP tool set has no job-history reader.
    url = f"{printer.url}/server/history/list?limit={limit}&order=desc"
    jobs = moonraker_get(url, "Moonraker job history").get("jobs")
    if not isinstance(jobs, list) or any(not isinstance(job, dict) for job in jobs):
        raise JobError("Moonraker did not return a job history list.")
    if not jobs:
        print("No jobs recorded.")
        return
    print(f"{'Started (local)':19}  {'Ended (local)':19}  {'Status':17}  {'Elapsed':>9}  "
          f"{'Filament':>12}  {'Layers':>6}  Filename")
    for job in jobs[:limit]:
        started = history_date(job.get("start_time"))
        ended = history_date(job.get("end_time"))
        state = history_text(job.get("status"))
        filament = format_measurement(job.get("filament_used"), " mm")
        layers = layer_number(object_value(job, "metadata", "layer_count"))
        name = history_text(job.get("filename"), "(none)")
        print(f"{started:19}  {ended:19}  {state:17}  {job_elapsed(job):>9}  "
              f"{filament:>12}  {layers:>6}  {name}")


def show_uploaded_files(printer, limit):
    result = printer.call("moonraker_files_list", {"root": "gcodes"}, timeout=8)
    files = result.get("files")
    if "files" not in result or (files is not None and not isinstance(files, list)):
        raise JobError("Moonraker did not return a gcodes file list.")
    records = []
    for entry in files or []:
        name = entry.get("path") if isinstance(entry, dict) else None
        if isinstance(name, str) and name.lower().endswith(GCODE_EXTENSIONS):
            modified = entry.get("modified")
            timestamp = modified if type(modified) in (int, float) and -math.inf < modified < math.inf else -math.inf
            records.append((timestamp, name))
    if not records:
        print("No uploaded G-code files found.")
    for modified, name in sorted(records, reverse=True)[:limit]:
        print(f"{history_date(modified):19}  gcodes/{history_text(name)}")


def show_local_runs(project, limit, show_files):
    if project is None:
        paths = (WORKSPACE / "projects").glob("*/print-runs/*")
    else:
        paths = (project / "print-runs").glob("*")
    runs = []
    for run in paths:
        if run.is_symlink() or not run.is_dir():
            continue
        try:
            runs.append((run.stat().st_mtime, run))
        except FileNotFoundError:
            continue
    if not runs:
        print("No local print-runs found.")
    for modified, run in sorted(runs, reverse=True)[:limit]:
        files = sorted(
            path for pattern in ("*", "sliced/*", "tier-*/sliced/*") for path in run.glob(pattern)
            if path.name.lower().endswith(GCODE_EXTENSIONS) and path.is_file()
        )
        if run.name.startswith("auto-"):
            try:
                tier = saved_attempt(run)
            except (JobError, OSError, ValueError):
                status = "No passing tier recorded"
            else:
                status = f"Accepted {tier.name}"
        else:
            status = "G-code saved" if files else "No G-code found"
        print(f"{history_date(modified):19}  {status}  {history_text(str(run))}")
        if show_files:
            for path in files:
                print(f"  {history_text(str(path))}")


def history_job(args):
    project = project_directory(args.project) if args.project else None
    code = 0
    try:
        printer = Printer()
    except (JobError, OSError, ValueError, KeyError) as error:
        print(f"Moonraker unavailable. {error}")
        code = 1
    else:
        sections = [
            ("Current or last job", show_current_job, (printer,)),
            ("Moonraker print history", show_print_history, (printer, args.limit)),
        ]
        if args.files:
            sections.append(("Uploaded G-code", show_uploaded_files, (printer, args.limit)))
        for label, show, arguments in sections:
            print(label)
            try:
                show(*arguments)
            except (JobError, OSError, ValueError) as error:
                print(f"Unavailable. {error}")
                code = 1
            print()
    print("Local print-runs")
    show_local_runs(project, args.limit, args.files)
    return code


def tune_job(args):
    requested = [(getattr(args, option), spec) for option, spec in TUNING.items()
                 if getattr(args, option) is not None]
    if not requested:
        raise JobError("Supply at least one of --temp, --speed, --bed, or --flow.")
    for option in ("speed", "flow"):
        if getattr(args, option) == 0:
            raise JobError(f"--{option} must be greater than zero.")
    commands = [f"{spec[0]} S{Decimal(str(value)).normalize():f}" for value, spec in requested]

    printer = Printer()
    state = query_objects(printer, {"webhooks": ["state"]})
    if object_value(state, "webhooks", "state") != "ready":
        raise JobError("Klipper must be ready to apply live tuning.")
    error = None
    try:
        result = printer.call("moonraker_gcode_script", {"script": "\n".join(commands)}, timeout=30)
        if result.get("ok") is not True:
            raise JobError("Moonraker did not acknowledge the tuning request.")
    except (JobError, OSError) as exc:
        error = exc
        print(f"{exc} Checking current values.", file=sys.stderr)

    live = query_objects(printer, LIVE_OBJECTS)
    unconfirmed = []
    for value, (_, label, name, field, unit, scale) in requested:
        actual = object_value(live, name, field)
        show_measurement(label, actual, unit, scale)
        if type(actual) not in (int, float) or not math.isclose(actual * scale, value, abs_tol=1e-6):
            unconfirmed.append(label)
    if unconfirmed:
        raise JobError(f"Could not confirm requested values for {', '.join(unconfirmed)}.")
    if error is not None:
        return 1
    print("Verified the requested settings from Klipper.")
    return 0


def refill_job(args):
    target = 1 if args.state == "on" else 0
    printer = Printer()
    result = printer.call(
        "moonraker_gcode_script",
        {"script": f"SAVE_VARIABLE VARIABLE=auto_reload_detect VALUE={target}"},
        timeout=15,
    )
    if result.get("ok") is not True:
        raise JobError("Moonraker did not acknowledge the auto-refill update.")
    box = box_refill_summary(query_objects(printer, {"save_variables": ["variables"]}))
    if not box or box["auto_refill"] != bool(target):
        raise JobError("Could not confirm auto_reload_detect from Klipper.")
    print(f"{'Auto-refill':<16}{'ON' if box['auto_refill'] else 'OFF'}")
    print(f"{'Backup slots':<16}{', '.join(box['backups']) if box['backups'] else '(none matching)'}")
    return 0


def control_job(args):
    arguments = ["--filename", args.filename] if args.command == "cancel" else []
    return run_tool("print_max4.py", args.command, *arguments)


def preview_job(args):
    source = require_file(choose_run(args) / "sliced" / "preview.3mf")
    if args.orca:
        return subprocess.run(["/usr/bin/open", "-a", str(ORCA.parents[2]), str(source)],
                              check=False).returncode
    try:
        with ZipFile(source) as archive:
            images = [(Path(member).name, archive.read(member)) for member in PREVIEW_MEMBERS]
    except (BadZipFile, KeyError) as error:
        raise JobError(f"Could not read both plate images from {source}. {error}") from error
    directory = Path(tempfile.mkdtemp(prefix="qidi-preview-", dir="/tmp"))
    outputs = []
    for name, data in images:
        path = directory / name
        path.write_bytes(data)
        outputs.append(str(path))
    print(f"Plate images {directory}", flush=True)
    return subprocess.run(["/usr/bin/open", "-a", "Preview", *outputs], check=False).returncode


def moonraker_get(url, expected):
    reply = subprocess.run(
        [CURL, "--disable", "--noproxy", "*", "--silent", "--show-error", "--fail",
         "--connect-timeout", "3", "--max-time", "8", "--write-out", "\n%{http_code}", url],
        capture_output=True, text=True, check=False,
    )
    if reply.returncode:
        detail = reply.stderr.strip() or f"curl exited with status {reply.returncode}"
        raise JobError(f"{url} ({detail})")
    payload, _, code = reply.stdout.rpartition("\n")
    try:
        response = json.loads(payload)
    except ValueError:
        response = None
    if code != "200" or not isinstance(response, dict) or not isinstance(response.get("result"), dict):
        raise JobError(f"{url} (HTTP {code or 'unknown'}, expected {expected})")
    return response["result"]


def ping_job(_args):
    try:
        url = f"{Printer().url}/server/info"
    except (JobError, OSError, ValueError, KeyError) as error:
        raise JobError(f"FAIL Moonraker configuration ({error})") from error
    try:
        moonraker_get(url, "Moonraker server info")
    except (JobError, OSError) as error:
        raise JobError(f"FAIL {error}") from error
    print(f"PASS {url} (HTTP 200)")
    return 0


def nonnegative(raw):
    try:
        number = float(raw)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Enter a finite nonnegative number.") from error
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("Enter a finite nonnegative number.")
    return number


def positive_int(raw):
    try:
        number = int(raw)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Enter a positive integer.") from error
    if number < 1:
        raise argparse.ArgumentTypeError("Enter a positive integer.")
    return number


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples (with the qidi alias)\n"
            "  qidi status\n"
            "  qidi slice --project demo-enclosure\n"
            "  qidi preview --project demo-enclosure --orca\n"
            "Use qidi COMMAND --help for command-specific examples."
        ),
    )
    projects = argparse.ArgumentParser(add_help=False)
    projects.add_argument("--project", metavar="NAME", default=argparse.SUPPRESS,
                          help="Project directory name under QIDI Max4/projects")
    parser.add_argument("--project", metavar="NAME", help="Project used by job commands")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name, help_text, handler, *, example_args="", project=False, run=False):
        example = f"qidi {name} {example_args}".rstrip()
        sub = commands.add_parser(name, help=help_text, description=help_text, allow_abbrev=False,
                                  parents=[projects] if project else [], formatter_class=argparse.RawDescriptionHelpFormatter,
                                  epilog=f"Example\n  {example}")
        sub.set_defaults(handler=handler)
        if run:
            sub.add_argument("run_dir", nargs="?", type=Path, metavar="RUN_DIR",
                             help="Run or tier directory. Otherwise select the project's latest accepted tier.")
        return sub

    add("status", "Show printer state, progress, temperatures, overrides, and QIDI Box status when enabled.", status_job)
    add("ping", "Check the configured Moonraker /server/info endpoint.", ping_job)
    history = add("history", "Show print history, the current job, and local runs.", history_job,
                  example_args="--limit 5 --files", project=True)
    history.add_argument("--limit", metavar="N", type=positive_int, default=10,
                         help="Maximum entries per list (default %(default)s).")
    history.add_argument("--files", action="store_true", help="Include uploaded and local G-code paths.")
    slice_parser = add("slice", "Slice and audit a job with auto_slice.py. Runs locally unless --print is given.",
                       slice_job, example_args="--project demo-enclosure", project=True)
    slice_parser.add_argument("--config", type=Path, metavar="PATH",
                              help=f"Job TOML. Defaults to {DEFAULT_RECIPE} within the selected project.")
    upload = add("upload", "Re-audit, upload, and verify an accepted tier.", upload_job,
                 example_args="--project demo-enclosure --require-refill", project=True, run=True)
    upload.add_argument("--require-refill", action="store_true",
                        help="Require QIDI Box Auto-Refill ON and an inserted backup spool "
                             "matching the active spool's filament, color, and vendor.")
    for sub in (slice_parser, upload):
        sub.add_argument("--print", dest="start_print", action="store_true",
                         help="Start printing after the verified upload and readiness check.")

    add("audit", "Audit existing Orca toolpaths and logs locally.", audit_job,
        example_args="--project demo-enclosure", project=True, run=True)
    preview = add("preview", "Open a saved plate preview.", preview_job,
                  example_args="--project demo-enclosure --orca", project=True, run=True)
    preview.add_argument("--orca", action="store_true", help="Open the 3MF in OrcaSlicer.")

    tune = add("tune", "Apply and verify at least one live Klipper override.", tune_job, example_args="--speed 100")
    tune.add_argument("--temp", metavar="C", type=nonnegative, help="Nozzle target in degrees Celsius")
    tune.add_argument("--speed", metavar="PCT", type=nonnegative, help="Speed override as a positive percentage")
    tune.add_argument("--bed", metavar="C", type=nonnegative, help="Bed target in degrees Celsius")
    tune.add_argument("--flow", metavar="PCT", type=nonnegative, help="Extrusion override as a positive percentage")

    refill = add("refill", "Set QIDI Box Auto-Refill and verify the setting.", refill_job, example_args="on")
    refill.add_argument("state", choices=("on", "off"), help="Turn auto-refill on or off.")

    add("pause", "Pause the current job.", control_job)
    add("resume", "Resume the paused job.", control_job)
    cancel = add("cancel", "Cancel the specified active job.", control_job,
                 example_args="--yes --filename demo.gcode")
    cancel.add_argument("--yes", required=True, action="store_true", help="Confirm cancellation.")
    cancel.add_argument("--filename", required=True, help="Exact active filename shown by status.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (JobError, OSError, ValueError, KeyError) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. Check printer status before repeating a printer command.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())