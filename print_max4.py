#!/usr/bin/env python3
"""Prepare one plate or control the current job on the configured QIDI Max4."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
from urllib.parse import quote, urlsplit

from qidi_box import BoxRequirements, JobError, add_preflight_options, box_requirements, require_box_preflight


WORKSPACE = Path(__file__).resolve().parents[1]
ORCA = Path("/Applications/OrcaSlicer.app/Contents/MacOS/OrcaSlicer")
PRINTER_HELPER = WORKSPACE / "tools/printer_mcp.py"
CURL = "/usr/bin/curl"
BED_TYPES = ("Cool Plate", "Engineering Plate", "High Temp Plate", "Textured PEI Plate")
PRESET_TYPES = ("machine", "process", "filament")
STATUS_OBJECTS = {
    "objects": {
        "webhooks": ["state"],
        "print_stats": ["state", "filename"],
        "virtual_sdcard": ["is_active"],
    }
}
CONTROL_STATUS_OBJECTS = {
    "objects": {
        "webhooks": ["state"],
        "print_stats": ["state", "filename", "total_duration", "filament_used"],
        "virtual_sdcard": ["is_active", "progress"],
        "extruder": ["target"],
        "heater_bed": ["target"],
    }
}
CONTROL_TRANSITIONS = {
    "pause": ({"printing"}, "paused"),
    "resume": ({"paused"}, "printing"),
    "cancel": ({"printing", "paused"}, "cancelled"),
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def require_file(path):
    path = path.expanduser().resolve()
    if not path.is_file() or not path.stat().st_size:
        raise JobError(f"Expected a nonempty file at {path}")
    return path


def load_recipe(path):
    recipe = tomllib.loads(path.read_text(encoding="utf-8"))
    required = {f"{kind}_preset" for kind in PRESET_TYPES} | {"bed_type"}
    if required - recipe.keys() or any(not isinstance(recipe[key], str) for key in required):
        raise JobError(f"Job TOML must define {', '.join(sorted(required))} as strings.")
    unknown = recipe.keys() - required - {"source_files"}
    if unknown:
        raise JobError(f"Unsupported job TOML fields: {', '.join(sorted(unknown))}.")
    if recipe["bed_type"] not in BED_TYPES:
        raise JobError(f"Unknown bed type {recipe['bed_type']!r}.")

    source_files = recipe.get("source_files", [])
    if not isinstance(source_files, list) or any(
        not isinstance(source, str) or not source.strip() for source in source_files
    ):
        raise JobError("source_files must be an array of nonempty path strings.")

    presets = {}
    for kind in PRESET_TYPES:
        source = require_file(path.parent / recipe[f"{kind}_preset"])
        settings = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(settings, dict) or settings.get("type") != kind or settings.get("inherits"):
            raise JobError(f"{source} must be a flattened {kind} preset.")
        if kind == "machine" and settings.get("printer_model") != "Qidi X-Max 4":
            raise JobError(f"{source} must be a Qidi X-Max 4 machine preset.")
        presets[kind] = source
    return recipe["bed_type"], presets, source_files


def run_process(command, output, errors, label, timeout, progress=False):
    began = time.monotonic()
    with subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=output, stderr=errors, start_new_session=True
    ) as process:
        try:
            while True:
                remaining = timeout - (time.monotonic() - began)
                if remaining <= 0:
                    raise JobError(f"{label} timed out.")
                try:
                    return process.wait(timeout=min(10, remaining))
                except subprocess.TimeoutExpired:
                    if progress and remaining > 10:
                        print(f"  Still working ({int(time.monotonic() - began)} seconds).", flush=True)
        except (JobError, KeyboardInterrupt):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise


def run_logged(command, stdout, stderr, label, timeout):
    print(label, flush=True)
    with stdout.open("wb") as output, stderr.open("wb") as errors:
        try:
            code = run_process(command, output, errors, label, timeout, progress=True)
        except JobError as error:
            raise JobError(f"{error} See {stderr}") from error
    if code:
        raise JobError(f"{label} exited with status {code}. See {stderr}")


def slice_plate(models, bed_type, presets, run, *, arrange=None):
    data = run / "orca-config"
    data.mkdir()
    profiles = run / "profiles"
    profiles.mkdir()
    for kind, source in presets.items():
        shutil.copy2(source, profiles / f"{kind}.json")
    sliced = run / "sliced"
    sliced.mkdir()
    if arrange is None:
        arrange = models[0].suffix.lower() != ".3mf"
    command = [
        str(ORCA), "--datadir", str(data),
        "--load-settings", f"{profiles / 'machine.json'};{profiles / 'process.json'}",
        "--load-filaments", str(profiles / "filament.json"),
        "--curr-bed-type", bed_type,
        "--arrange", "1" if arrange else "0",
        "--slice", "0", "--outputdir", str(sliced), "--export-3mf", "preview.3mf",
        "--export-settings", str(run / "effective-settings.json"),
        *map(str, models),
    ]
    write_json(run / "orca-command.json", command)
    run_logged(command, run / "orca.stdout.log", run / "orca.stderr.log", "Slicing with Orca", 600)
    gcode = sliced / "plate_1.gcode"
    plates = sorted(sliced.glob("plate_*.gcode"))
    if plates != [gcode]:
        raise JobError(f"Expected one plate. Orca produced {len(plates)} G-code files in {sliced}.")
    return require_file(gcode), require_file(sliced / "preview.3mf")


class Printer:
    def __init__(self, run=None):
        config_path = Path.home() / ".codex/config.toml"
        bridge = tomllib.loads(config_path.read_text(encoding="utf-8"))["mcp_servers"]["qidi_max4"]
        self.url = bridge.get("env", {}).get("MOONRAKER_URL", "").rstrip("/")
        url = urlsplit(self.url)
        if url.scheme not in ("http", "https") or not url.hostname or url.path or url.query or url.fragment:
            raise JobError("Set MOONRAKER_URL on the configured qidi_max4 bridge.")
        self.run = run

    def call(self, tool, params, record=None, timeout=220, argument_file=None):
        command = [sys.executable, str(PRINTER_HELPER), tool]
        command += ["--arguments-file", str(argument_file)] if argument_file else [json.dumps(params)]
        if record is None:
            projects = WORKSPACE / "projects"
            with tempfile.TemporaryFile(dir=projects) as output, tempfile.TemporaryFile(dir=projects) as errors:
                code = run_process(command, output, errors, tool, timeout)
                if code:
                    errors.seek(0)
                    lines = errors.read().decode("utf-8", errors="replace").strip().splitlines()
                    detail = f" {lines[-1]}" if lines else ""
                    raise JobError(f"{tool} exited with status {code}.{detail}")
                output.seek(0)
                raw = output.read()
            response_location = f"from {tool}"
        else:
            stdout = self.run / f"{record}.json"
            run_logged(command, stdout, self.run / f"{record}.stderr.log", record.replace("-", " ").capitalize(), timeout)
            response_location = f"at {stdout}"
            try:
                raw = stdout.read_bytes()
            except OSError as error:
                raise JobError(f"Could not read the Moonraker response {response_location}.") from error

        try:
            reply = json.loads(raw)
            if not isinstance(reply, dict):
                raise ValueError("Expected an MCP response object.")
            if reply.get("isError"):
                raise JobError(f"Moonraker returned an error {response_location}.")
            result = reply.get("structuredContent")
            if result is None:
                result = json.loads(reply["content"][0]["text"])
            if not isinstance(result, dict):
                raise ValueError("Expected an MCP result object.")
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise JobError(f"Could not read the Moonraker response {response_location}.") from error
        return result

    def upload(self, gcode, name):
        with tempfile.TemporaryDirectory(prefix="upload-", dir=self.run) as scratch:
            payload = Path(scratch) / "arguments.json"
            write_json(payload, {
                "filename": name,
                "content": gcode.read_bytes().decode("utf-8"),
                "start_print": False,
            })
            result = self.call("moonraker_files_upload", {}, "upload-response", argument_file=payload)
        if result.get("ok") is not True:
            raise JobError(f"Moonraker did not acknowledge the upload. See {self.run / 'upload-response.json'}")

    def verify_upload(self, gcode, name):
        with gcode.open("rb") as source:
            local_sha = hashlib.file_digest(source, "sha256").hexdigest()
        url = f"{self.url}/server/files/gcodes/{quote(name, safe='')}"
        print("Verifying the stored G-code against the local file.", flush=True)
        with subprocess.Popen(
            [CURL, "--disable", "--noproxy", "*", "--silent", "--show-error", "--fail",
             "--connect-timeout", "3", "--max-time", "180", url],
            stdout=subprocess.PIPE,
        ) as curl:
            remote_sha = hashlib.file_digest(curl.stdout, "sha256").hexdigest()
            if curl.wait():
                raise JobError(f"Could not read back gcodes/{name} for verification.")
        if local_sha != remote_sha:
            raise JobError(f"Stored G-code differs from the local file for gcodes/{name}.")
        write_json(self.run / "upload-verification.json", {
            "filename": name, "bytes": gcode.stat().st_size, "sha256": local_sha,
        })
        print(f"Uploaded and byte-verified gcodes/{name}.", flush=True)

    def start(self, name, *, requirements: BoxRequirements | None = None):
        reply = self.call("moonraker_objects_query", STATUS_OBJECTS, "pre-start-status", timeout=15)
        status = reply.get("status")
        status_file = self.run / "pre-start-status.json"
        if not isinstance(status, dict) or any(
            not isinstance(status.get(key), dict) for key in STATUS_OBJECTS["objects"]
        ):
            raise JobError(f"Moonraker did not report printer readiness. See {status_file}")
        if (status["webhooks"].get("state") != "ready"
                or status["print_stats"].get("state") not in ("standby", "complete", "cancelled")
                or status["virtual_sdcard"].get("is_active") is not False):
            raise JobError(f"The printer is not idle and ready. See {status_file}")
        if requirements:
            require_box_preflight(self, requirements)

        try:
            result = self.call("moonraker_print_start", {"filename": name}, "start-response", timeout=45)
            if result.get("ok") is not True:
                print("Moonraker did not acknowledge the start. Checking the live job.", flush=True)
        except (JobError, OSError) as error:
            print(f"{error} Checking the live job.", flush=True)

        for attempt in range(1, 6):
            try:
                result = self.call("moonraker_objects_query", STATUS_OBJECTS, f"start-status-{attempt}", timeout=8)
                job = result["status"]["print_stats"]
                if job.get("filename") == name and job.get("state") in {"printing", "paused", "complete"}:
                    print(f"Confirmed {name}. Printer state is {job['state']}.", flush=True)
                    return
            except (JobError, KeyError, ValueError):
                pass
            if attempt < 5:
                time.sleep(2)
        raise JobError(f"Start was not confirmed for {name}. Check the live job before sending another start.")


def transfer_job(printer, gcode, name, *, start=False, requirements: BoxRequirements | None = None):
    """Upload and verify G-code, then optionally start with a fresh Box check."""
    printer.call("moonraker_server_info", {}, "moonraker-info", timeout=15)
    if requirements:
        require_box_preflight(printer, requirements)
    printer.upload(gcode, name)
    printer.verify_upload(gcode, name)
    if start:
        if requirements:
            printer.start(name, requirements=requirements)
        else:
            printer.start(name)


def control_status(printer):
    result = printer.call("moonraker_objects_query", CONTROL_STATUS_OBJECTS, timeout=8)
    status = result.get("status")
    if not isinstance(status, dict) or any(
        not isinstance(status.get(key), dict) for key in ("webhooks", "print_stats", "virtual_sdcard")
    ):
        raise JobError("Moonraker did not report the current printer and job states.")
    job = status["print_stats"]
    if not isinstance(job.get("state"), str) or not isinstance(job.get("filename"), str):
        raise JobError("Moonraker did not report a print state and filename.")
    return status


def format_measurement(value, unit, scale=1):
    return f"{value * scale:.1f}{unit}" if type(value) in (int, float) else "unavailable"


def show_status(status):
    job = status["print_stats"]
    print(f"Printer state   {status['webhooks'].get('state', 'unavailable')}")
    print(f"Print state     {job['state']}")
    print(f"Filename        {job['filename'] or '(none)'}")
    print(f"Progress        {format_measurement(status['virtual_sdcard'].get('progress'), '%', 100)}")
    print(f"Elapsed         {format_measurement(job.get('total_duration'), ' s')}")
    print(f"Filament used   {format_measurement(job.get('filament_used'), ' m', 0.001)}")
    for key, label in (("extruder", "Nozzle target"), ("heater_bed", "Bed target")):
        heater = status.get(key)
        target = heater.get("target") if isinstance(heater, dict) else None
        print(f"{label:<16}{format_measurement(target, ' °C')}")


def run_control(action, filename=None):
    printer = Printer()
    status = control_status(printer)
    if action == "status":
        show_status(status)
        return

    allowed, expected = CONTROL_TRANSITIONS[action]
    job = status["print_stats"]
    active_name = job["filename"]
    if status["webhooks"].get("state") != "ready" or job["state"] not in allowed or not active_name:
        raise JobError(f"Cannot {action} with print state {job['state']!r} and filename {active_name!r}. Run status for details.")
    if action == "cancel" and filename != active_name:
        raise JobError(f"Filename confirmation must match the active job exactly. Current filename is {active_name!r}.")

    print(f"Requesting {action} for {active_name}.", flush=True)
    try:
        result = printer.call(f"moonraker_print_{action}", {}, timeout=45)
        if result.get("ok") is not True:
            print("Moonraker did not acknowledge the request. Checking the live job.", file=sys.stderr)
    except (JobError, OSError) as error:
        print(f"{error} Checking the live job.", file=sys.stderr)

    latest = None
    for attempt in range(5):
        try:
            latest = control_status(printer)
        except (JobError, OSError):
            pass
        else:
            job = latest["print_stats"]
            same_job = job["filename"] == active_name
            if action == "cancel":
                same_job = ((same_job or job["filename"] == "")
                            and latest["virtual_sdcard"].get("is_active") is False)
            if same_job and job["state"] == expected:
                print(f"Confirmed {expected} for {active_name}.")
                show_status(latest)
                return
            if job["filename"] and job["filename"] != active_name:
                break
        if attempt < 4:
            time.sleep(2)
    if latest is not None:
        show_status(latest)
    raise JobError(f"Could not confirm {action} for {active_name}. Check status before sending another command.")


def run_job(args):
    requirements = box_requirements(args)
    if args.slice_only and requirements:
        raise JobError("QIDI Box preflight options require an upload. Omit --slice-only.")
    config = require_file(args.config)
    if not config.is_relative_to(WORKSPACE / "projects"):
        raise JobError("Keep the job TOML in a project under the QIDI Max4 projects folder.")
    bed_type, presets, source_files = load_recipe(config)
    source_paths = args.files or [config.parent / Path(source).expanduser() for source in source_files]
    if not source_paths:
        raise JobError("Set source_files in the job TOML or pass file paths on the command line.")
    inputs = [require_file(path) for path in source_paths]
    formats = {source.suffix.lower() for source in inputs}
    if formats != {".stl"} and not (len(inputs) == 1 and formats in ({".3mf"}, {".gcode"})):
        raise JobError("Pass one or more STLs, one Orca 3MF project, or one reviewed G-code file.")
    if args.start and not sys.stdin.isatty():
        raise JobError("Run --start from an interactive terminal to confirm the plate and filament.")
    if args.slice_only and formats == {".gcode"}:
        raise JobError("This input is already G-code. Omit --slice-only to upload it.")
    runs = config.parent / "print-runs"
    runs.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=runs))
    print(f"Run folder {run}", flush=True)
    write_json(run / "job.json", {"config": str(config), "inputs": list(map(str, inputs)), "start": args.start})
    if formats == {".gcode"}:
        gcode = run / "plate_1.gcode"
        shutil.copy2(inputs[0], gcode)
        print(f"Using the existing G-code {gcode}.", flush=True)
    else:
        gcode, preview = slice_plate(inputs, bed_type, presets, run)
        print(f"Plate preview {preview}\nLocal G-code {gcode}", flush=True)
    if args.slice_only:
        return

    label = re.sub(r"[^A-Za-z0-9_-]+", "-", inputs[0].stem).strip("-_")[:48] or "job"
    name = f"{label}-{run.name}.gcode"
    if args.start:
        print(f"Review the toolpaths for {name} and verify the bed is clear with the correct plate and filament.", flush=True)
        if input("Type START to upload, verify, and start. ").strip() != "START":
            raise JobError("Start declined. The G-code is available locally.")

    transfer_job(Printer(run), gcode, name, start=args.start, requirements=requirements)


def parse_job_args(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Omit --slice-only and --start to upload and verify without starting a print.\n"
            "Box preflight options are checked before upload and again before --start.\n"
            "Examples\n"
            "  python3 print_max4.py --config ../projects/demo-enclosure/max4-print.toml --slice-only\n"
            "  python3 print_max4.py --config ../projects/demo-enclosure/max4-print.toml --require-slot 1 --require-refill\n"
            "  python3 print_max4.py status\n"
            "Use COMMAND --help for status, pause, resume, and cancel options."
        ),
    )
    parser.add_argument("--config", type=Path, required=True, help="Job TOML in a QIDI Max4 project")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--slice-only", action="store_true", help="Create local outputs without contacting Moonraker")
    mode.add_argument("--start", action="store_true", help="Review and confirm, then upload, verify, and start")
    add_preflight_options(parser)
    parser.add_argument("files", type=Path, nargs="*", metavar="FILE", help="Optional file paths that replace the TOML source_files list")
    return parser.parse_args(argv)


def parse_control_args(action, argv):
    descriptions = {
        "status": "Read the current printer and job status.",
        "pause": "Pause the current printing job and verify its paused state.",
        "resume": "Resume the current paused job and verify its printing state.",
        "cancel": "Cancel the active print after matching its exact filename.",
    }
    command = f"{Path(sys.argv[0]).name} {action}"
    example_args = " --filename demo.gcode" if action == "cancel" else ""
    parser = argparse.ArgumentParser(
        prog=command, description=descriptions[action], allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"Example\n  python3 {command}{example_args}",
    )
    if action == "cancel":
        parser.add_argument("--filename", required=True, help="Exact active filename reported by status")
    return parser.parse_args(argv)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    try:
        if argv and argv[0] in ("status", *CONTROL_TRANSITIONS):
            action = argv[0]
            args = parse_control_args(action, argv[1:])
            run_control(action, getattr(args, "filename", None))
        else:
            run_job(parse_job_args(argv))
    except (JobError, OSError, ValueError, KeyError, EOFError) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. Check printer status before repeating any printer command.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
