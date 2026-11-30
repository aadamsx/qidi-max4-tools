#!/opt/homebrew/bin/python3
"""Run QIDI Max4 jobs and printer controls from one command."""

import argparse
from datetime import datetime
from decimal import Decimal
from itertools import count
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from zipfile import BadZipFile, ZipFile

from auto_slice import passes_gate
from print_max4 import CONTROL_STATUS_OBJECTS, CURL, ORCA, WORKSPACE, JobError, Printer, format_measurement, require_file
from qidi_box import (
    BACKUP_VARIABLE, BOX_OBJECTS, TOOLHEAD_SENSOR, add_preflight_options, box_requirements, match_slot_metadata, parse_box_state,
    physical_slot, read_box_snapshot, require_backups, require_inserted, save_variable,
    slot_label, slot_name, task_step_name, write_box_and_verify,
)
from qidi_objects import exclude_object, read_objects, show_objects


TOOLS = WORKSPACE / "tools"
DEFAULT_RECIPE = "max4-auto-slice.toml"
DEFAULT_WATCH_INTERVAL = 60
CHAMBER_HEATER = "heater_generic chamber"
CHAMBER_SENSOR = "temperature_sensor chamber"
CHAMBER_LIMIT_MACRO = "gcode_macro heater_temp_limit"
CHAMBER_SCALING_MACRO = "gcode_macro set_heater_scaling"
MAX4_CHAMBER_LIMIT = 65
CHAMBER_OBJECTS = {
    CHAMBER_HEATER: ["temperature", "target"],
    CHAMBER_SENSOR: ["temperature"],
}
FAN_LABELS = {
    "fan_generic chamber_circulation_fan": "Chamber circulation fan",
    "controller_fan chamber_fan": "Chamber heater fan",
    "fan_generic auxiliary_cooling_fan": "Auxiliary fan",
    "fan_generic auxiliary_cooling_fan2": "Auxiliary fan 2",
}
CHAMBER_AND_FANS = {**CHAMBER_OBJECTS, **{name: ["speed", "rpm"] for name in FAN_LABELS}}
LIVE_OBJECTS = {
    "extruder": ["temperature", "target"],
    "heater_bed": ["temperature", "target"],
    "gcode_move": ["speed_factor", "extrude_factor"],
    **CHAMBER_AND_FANS,
    **BOX_OBJECTS,
}
HISTORY_OBJECTS = {
    "print_stats": ["state", "filename", "total_duration", "print_duration", "filament_used", "info"],
    "virtual_sdcard": ["progress"],
}
TUNING = {
    "temp": ("M104", "Nozzle target", "extruder", "target", " °C", 1),
    "speed": ("M220", "Speed factor", "gcode_move", "speed_factor", "%", 100),
    "bed": ("M140", "Bed target", "heater_bed", "target", " °C", 1),
    "chamber": ("M141", "Chamber target", CHAMBER_HEATER, "target", " °C", 1),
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


def upload_flags(args):
    requirements = box_requirements(args)
    flags = ["--print"] if args.start_print else []
    if requirements.slot is not None:
        flags.extend(("--require-slot", requirements.slot))
    for number in requirements.backups:
        flags.extend(("--require-backup", number))
    if requirements.refill:
        flags.append("--require-refill")
    return flags


def slice_job(args):
    if box_requirements(args) and not args.start_print:
        raise JobError("Box preflight options require --print with qidi slice.")
    config = args.config
    if config is None:
        config = project_directory(args.project) / DEFAULT_RECIPE
        if not config.is_file():
            raise JobError(f"No recipe at {config}. Select a recipe with --config PATH.")
    return run_tool("auto_slice.py", "--config", config.expanduser().resolve(), *upload_flags(args))


def audit_job(args):
    return run_tool("audit_gcode.py", choose_run(args))


def show_box(box):
    active = slot_label(box.active_slot) if box.active_slot else "unconfirmed"
    if box.selected_slot:
        active += " via T0"
    elif box.selected_external:
        active = "external feed via T0"
    loaded = slot_label(box.loaded_slot) if box.loaded_slot else "unconfirmed"
    if box.external_feed:
        loaded = "external feed"
    if (box.loaded_slot or box.external_feed) and not box.loaded_confirmed:
        loaded += " (saved)"
    matches = ", ".join(slot_label(number) for number in box.matching_backups) or "(none matching)"
    configured = ", ".join(slot_label(number) for number in box.configured_backups or ()) or "(automatic)"
    if box.configured_backups is None:
        configured = "(invalid saved preferences)"
    print(f"{'Box active':<16}{active}")
    print(f"{'Box loaded':<16}{loaded}")
    refill = {True: "ON", False: "OFF", None: "unconfirmed"}[box.auto_refill]
    print(f"{'Auto-refill':<16}{refill}")
    print(f"{'Backup slots':<16}{matches}")
    print(f"{'Backup prefs':<16}{configured}")


def slot_sensor_text(sensors):
    values = {True: "detected", False: "clear", None: "unknown"}
    runout = {True: "triggered", False: "clear", None: "unknown"}
    return (f"intake {values[sensors['intake_inserted']]} | "
            f"filament path {values[sensors['filament_inserted']]} | "
            f"runout button {runout[sensors['runout_button']]}")


def box_job(args):
    snapshot = read_box_snapshot(Printer())
    report = snapshot.report()
    if args.json_output:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    print(f"{'Box readiness':<16}{'ready' if report['ready'] else 'blocked'}")
    if snapshot.box is not None:
        show_box(snapshot.box)
    else:
        print("Box inventory unavailable.")
    for slot in report["slots"]:
        inserted = {True: "inserted", False: "empty", None: "unconfirmed"}[slot["inserted"]]
        if slot.get("online") is False:
            inserted = "offline"
        materials = []
        if inserted != "empty":
            for kind in ("live", "saved"):
                fields = slot[f"{kind}_material"]
                values = ", ".join(f"{name}={json.dumps(value)}" for name, value in fields.items() if value is not None)
                if values:
                    materials.append(f"{kind} {values}")
        suffix = f" ({' | '.join(materials)})" if materials else ""
        print(f"{slot_label(slot['physical_slot']):<16}{inserted}{suffix} | {slot_sensor_text(slot)}")
    task = report["task"]
    if queue := task.get("current_queue"):
        queue_text = " -> ".join(history_text(task_step_name(item)) if task_step_name(item) else json.dumps(item)
                                 for item in queue) if isinstance(queue, list) else json.dumps(queue)
        print(f"{'Box task queue':<16}{queue_text}")
    if step := task.get("current_step"):
        step_text = history_text(task_step_name(step)) if task_step_name(step) else json.dumps(step)
        print(f"{'Box task step':<16}{step_text}")
    print("Firmware state")
    print(snapshot.details(report["blockers"]))
    return 0


def upload_job(args):
    attempt = choose_run(args)
    print(f"Selected tier {attempt}", flush=True)
    return run_tool("auto_slice.py", "--upload-only", attempt, *upload_flags(args))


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


def finite_measurement(value):
    return value if type(value) in (float, int) and math.isfinite(value) else None


def chamber_readings(status):
    actual = finite_measurement(object_value(status, CHAMBER_HEATER, "temperature"))
    if actual is None:
        actual = finite_measurement(object_value(status, CHAMBER_SENSOR, "temperature"))
    return actual, finite_measurement(object_value(status, CHAMBER_HEATER, "target"))


def status_job(args):
    if args.json_output:
        extra = {**CONTROL_STATUS_OBJECTS["objects"], **{key: LIVE_OBJECTS[key]
                 for key in ("extruder", "heater_bed", "gcode_move")}}
        snapshot = read_box_snapshot(Printer(), extra_objects={**extra, **CHAMBER_AND_FANS})
        data = {name: snapshot.status.get(name) for name in extra}
        data.update({name: snapshot.status[name] for name, fields in CHAMBER_AND_FANS.items()
                     if any(finite_measurement(object_value(snapshot.status, name, field)) is not None
                            for field in fields)})
        data["box"] = snapshot.report()
        print(json.dumps(data, indent=2, sort_keys=True))
        return 0
    code = run_tool("print_max4.py", "status")
    if code:
        return code
    live = query_objects(Printer(), LIVE_OBJECTS)
    show_measurement("Nozzle actual", object_value(live, "extruder", "temperature"), " °C")
    show_measurement("Bed actual", object_value(live, "heater_bed", "temperature"), " °C")
    actual, target = chamber_readings(live)
    if actual is not None:
        show_measurement("Chamber actual", actual, " °C")
    if target is not None:
        show_measurement("Chamber target", target, " °C")
    for name, label in FAN_LABELS.items():
        speed = finite_measurement(object_value(live, name, "speed"))
        rpm = finite_measurement(object_value(live, name, "rpm"))
        if speed is not None or rpm is not None:
            readings = []
            if speed is not None:
                readings.append(format_measurement(speed, "%", 100))
            if rpm is not None:
                readings.append(f"{rpm:.0f} RPM")
            print(f"{label:<24}{' / '.join(readings)}")
    show_measurement("Speed factor", object_value(live, "gcode_move", "speed_factor"), "%", 100)
    show_measurement("Extrude factor", object_value(live, "gcode_move", "extrude_factor"), "%", 100)
    box = parse_box_state(live)
    if box is not None:
        show_box(box)
        for number, slot in box.slots.items():
            print(f"{slot_label(number):<16}{slot_sensor_text(slot.sensor_report())}")
        toolhead = object_value(live, TOOLHEAD_SENSOR, "filament_detected")
        if type(toolhead) in (bool, int) and toolhead in (0, 1):
            print(f"{'Toolhead sensor':<16}{'detected' if toolhead else 'clear'}")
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


def watch_temperature(actual, target):
    if target is None:
        return format_measurement(actual, " °C")
    return f"{format_measurement(actual, '')}/{format_measurement(target, ' °C')}"


def watch_warnings(job, firmware_message, box_warning):
    messages = []
    for value in (job.get("message"), firmware_message):
        if isinstance(value, str) and (message := value.strip()) and message != "Printer is ready":
            messages.append(history_text(message))
    if box_warning:
        if isinstance(box_warning, str):
            detail = history_text(box_warning)
        else:
            detail = json.dumps(box_warning, sort_keys=True, separators=(",", ":"))
        messages.append(f"QIDI Box {detail}")
    return tuple(dict.fromkeys(messages))


def watch_job(args):
    from qidi_resume import box_warning, console_messages, console_tail, number

    interval = resolve_watch_interval(args.interval)
    objects = {
        **HISTORY_OBJECTS,
        "print_stats": [*HISTORY_OBJECTS["print_stats"], "message"],
        "webhooks": ["state", "state_message"],
        **{key: LIVE_OBJECTS[key] for key in ("extruder", "heater_bed")},
        **CHAMBER_OBJECTS,
        TOOLHEAD_SENSOR: ["filament_detected"],
        "multi_color_controller": ["box_warning_info"],
        "box_extras": ["box_warning_info"],
    }
    printer = Printer()
    filename, elapsed = "", None
    last_summary = ""
    previous = None
    for poll in count(1):
        status = query_objects(printer, objects)
        job = status.get("print_stats")
        state = job.get("state") if isinstance(job, dict) else None
        if not isinstance(state, str) or not state:
            raise JobError("Moonraker did not report a print state for the watch.")
        observed_name = job.get("filename")
        if state == "printing" and (not isinstance(observed_name, str) or not observed_name):
            raise JobError("Moonraker did not report the active print filename for the watch.")
        duration = number(job.get("total_duration"))
        restarted = (state == "printing" and elapsed is not None and duration is not None
                     and duration < elapsed - 1)
        if filename and (observed_name and filename != observed_name or restarted):
            print(f"Watch stopped because the active print changed. Last observed {last_summary}", flush=True)
            return 0
        if isinstance(observed_name, str) and observed_name:
            filename = observed_name
        elapsed = duration

        progress = format_measurement(object_value(status, "virtual_sdcard", "progress"), "%", 100)
        filament = object_value(status, TOOLHEAD_SENSOR, "filament_detected")
        sensor = "unavailable"
        if type(filament) in (bool, int) and filament in (0, 1):
            sensor = "detected" if filament else "clear"
        label = history_text(state)
        klipper_state = object_value(status, "webhooks", "state")
        firmware_fault = klipper_state if klipper_state in ("error", "shutdown") else None
        failed = state == "error" or firmware_fault is not None
        warnings = watch_warnings(job, object_value(status, "webhooks", "state_message"), box_warning(status))
        current = (progress, state, sensor, firmware_fault, warnings)
        if not args.on_change or current != previous:
            nozzle = watch_temperature(object_value(status, "extruder", "temperature"),
                                       object_value(status, "extruder", "target"))
            bed = watch_temperature(object_value(status, "heater_bed", "temperature"),
                                    object_value(status, "heater_bed", "target"))
            chamber = watch_temperature(*chamber_readings(status))
            timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
            detail = f" | Warning {' / '.join(warnings)}" if state == "printing" and not failed and warnings else ""
            print(f"{timestamp} | Progress {progress} | Print state {label} | Nozzle {nozzle} | "
                  f"Bed {bed} | Chamber {chamber} | Toolhead sensor {sensor}{detail}", flush=True)
        previous = current

        name = history_text(filename, "(no job)")
        used = format_measurement(job.get("filament_used"), " mm")
        last_summary = f"job {name} | {label} | Progress {progress} | Elapsed {job_elapsed(job)} | Filament {used}"
        if state != "printing" or failed or poll == args.max_polls:
            if state == "printing" and not failed:
                print(f"Watch reached the {poll}-poll limit.")
            print(f"Final observed {last_summary}", flush=True)
            if firmware_fault:
                print(f"Klipper state: {firmware_fault}.", flush=True)
            for warning in warnings:
                print(f"Printer message: {warning}", flush=True)
            if state == "paused" or failed:
                print(console_tail(console_messages(printer)), flush=True)
            return 1 if failed else 0
        time.sleep(interval)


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


def validate_chamber_target(status, target):
    if finite_measurement(object_value(status, CHAMBER_HEATER, "target")) is None:
        raise JobError("Klipper did not report a controllable chamber heater.")
    settings = object_value(status, "configfile", "settings")
    if not isinstance(settings, dict):
        raise JobError("Klipper did not report configured chamber temperature limits.")
    minimum = finite_measurement(object_value(settings, CHAMBER_HEATER, "min_temp"))
    maximum = finite_measurement(object_value(settings, CHAMBER_HEATER, "max_temp"))
    if minimum is None or maximum is None or minimum >= maximum:
        raise JobError("Klipper did not report valid configured chamber temperature limits.")

    macro_min = finite_measurement(object_value(status, CHAMBER_LIMIT_MACRO, "chamber_min"))
    macro_max = finite_measurement(object_value(status, CHAMBER_LIMIT_MACRO, "chamber_max"))
    minimum = max(0, minimum, macro_min if macro_min is not None else 0)
    # The stock Max4 macro target limit is 65 °C. The heater's shutdown limit is separate.
    maximum = min(MAX4_CHAMBER_LIMIT, maximum, macro_max if macro_max is not None else MAX4_CHAMBER_LIMIT)

    scaling = object_value(status, CHAMBER_SCALING_MACRO, "scaled_heaters")
    chamber_scaling = scaling.get("chamber") if isinstance(scaling, dict) else None
    if chamber_scaling is not None and target > 0:
        if not isinstance(chamber_scaling, dict):
            raise JobError("Klipper did not report valid chamber heater scaling.")
        scale, bump, scaled_min, scaled_max = (finite_measurement(chamber_scaling.get(name))
                                               for name in ("scale", "bump", "minimum", "maximum"))
        if None in (scale, bump, scaled_min, scaled_max) or scale <= 0 or scaled_min >= scaled_max:
            raise JobError("Klipper did not report valid chamber heater scaling.")
        minimum = max(minimum, scaled_min)
        maximum = min(maximum, scaled_max)
        effective = min(scaled_max, max(scaled_min, (target + bump) * scale))
    else:
        effective = target

    if minimum > maximum or maximum <= 0:
        raise JobError("Klipper did not report a valid chamber heating range.")
    if target != 0 and not minimum <= target <= maximum:
        raise JobError(f"Chamber target must be 0 °C (off) or within {minimum:g}–{maximum:g} °C.")
    if not math.isclose(effective, target, abs_tol=1e-6):
        raise JobError(f"Klipper chamber heater scaling would change {target:g} °C to {effective:g} °C.")


def tune_job(args):
    requested = [(getattr(args, option), spec) for option, spec in TUNING.items()
                 if getattr(args, option) is not None]
    if not requested:
        raise JobError("Supply at least one of --temp, --speed, --bed, --chamber, or --flow.")
    for option in ("speed", "flow"):
        if getattr(args, option) == 0:
            raise JobError(f"--{option} must be greater than zero.")
    commands = [f"{spec[0]} S{Decimal(str(value)).normalize():f}" for value, spec in requested]

    printer = Printer()
    preflight = {"webhooks": ["state"]}
    if args.chamber is not None:
        preflight.update({
            CHAMBER_HEATER: ["target"],
            "configfile": ["settings"],
            CHAMBER_LIMIT_MACRO: ["chamber_min", "chamber_max"],
            CHAMBER_SCALING_MACRO: ["scaled_heaters"],
        })
    state = query_objects(printer, preflight)
    if object_value(state, "webhooks", "state") != "ready":
        raise JobError("Klipper must be ready to apply live tuning.")
    if args.chamber is not None:
        validate_chamber_target(state, args.chamber)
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


def slot_job(args):
    number = args.slot
    if number is None and (args.load or args.match_slot is not None):
        raise JobError("--load and --match-slot require a physical target slot number.")
    printer = Printer()
    snapshot = read_box_snapshot(printer)
    if number is None:
        show_box(snapshot.for_inspection())
        return 0
    if args.match_slot is not None:
        box = match_slot_metadata(printer, snapshot, number, args.match_slot)
        print(f"Verified saved metadata for {slot_label(number)} from {slot_label(args.match_slot)}.")
        show_box(box)
        return 0

    box = snapshot.require_ready(idle=True, action="slot selection")
    require_inserted(box, number)
    load_tool = number - 1
    targets = {0: number}
    if args.load:
        targets[load_tool] = number
    updates = [save_variable(f"value_t{tool}", slot_name(slot))
               for tool, slot in targets.items() if box.tool_slots.get(tool) != slot]
    routing = {f"save_variables.variables.value_t{tool}": slot_name(slot) for tool, slot in targets.items()}
    if updates:
        box = write_box_and_verify(printer, "\n".join(updates), f"Box tool routing to {slot_label(number)}", routing)

    if args.load:
        require_inserted(box, number)
        loaded_field = ("box_extras.loaded_slot" if isinstance(snapshot.value("box_extras.boxes"), list)
                        and not isinstance(snapshot.value("multi_color_controller.slots"), dict)
                        else "multi_color_controller.slots.last_loaded")
        expected = {**routing, loaded_field: slot_name(number)}
        box = write_box_and_verify(printer, f"T{load_tool}", f"T{load_tool} filament load from {slot_label(number)}",
                                   expected, timeout=220)
    show_box(box)
    return 0


def backup_job(args):
    numbers = tuple(args.slots)
    if args.clear and numbers:
        raise JobError("Use either --clear or a list of backup slots.")
    if len(set(numbers)) != len(numbers):
        raise JobError("List each backup slot only once.")
    changing = args.clear or bool(numbers)
    printer = Printer()
    snapshot = read_box_snapshot(printer)
    box = snapshot.require_ready(idle=True, action="backup update") if changing else snapshot.for_inspection()
    if changing:
        require_backups(box, numbers)
        slots = [slot_name(slot) for slot in numbers]
        box = write_box_and_verify(printer, save_variable(BACKUP_VARIABLE, slots), "Box backup preferences update",
                                   {f"save_variables.variables.{BACKUP_VARIABLE}": slots})
        require_backups(box, numbers)
    show_box(box)
    candidates = {index for index, slot in box.slots.items() if index != box.active_slot and slot.inserted is True}
    candidates.update(box.configured_backups or ())
    for number in numbers or sorted(candidates):
        print(box.backup_comparison(number))
    return 0


def refill_job(args):
    printer = Printer()
    changing = args.state is not None
    snapshot = read_box_snapshot(printer)
    box = snapshot.require_ready(idle=True, action="Auto-Refill update") if changing else snapshot.for_inspection()
    field = "save_variables.variables.auto_reload_detect"
    if changing:
        target = int(args.state == "on")
        box = write_box_and_verify(printer, save_variable("auto_reload_detect", target), "Box Auto-Refill update",
                                   {field: target})
    elif box.auto_refill is None:
        raise JobError(f"Could not confirm {field}. Observed {json.dumps(snapshot.value(field))}.\n"
                       "Run qidi box --json to inspect the current state.")
    show_box(box)
    return 0


def control_job(args):
    arguments = ["--filename", args.filename] if args.command == "cancel" else []
    return run_tool("print_max4.py", args.command, *arguments)


def objects_job(args):
    printer = Printer()
    snapshot = read_objects(printer)
    excluded = None
    if args.command == "exclude" and not args.list_objects:
        mode = "name" if args.name is not None else "index" if args.index is not None else None
        target = str(getattr(args, mode)) if mode is not None else args.target
        excluded, snapshot = exclude_object(printer, snapshot, target, mode=mode)
    if args.json_output:
        report = snapshot.report()
        if excluded is not None:
            report["excluded"] = excluded
        print(json.dumps(report, indent=2, sort_keys=True))
    elif excluded is not None:
        print(f"Verified exclusion of {excluded!r} from {snapshot.filename!r}.")
    else:
        show_objects(snapshot)
    return 0


def recover_excluded_job(args):
    from qidi_objects import OBJECT_FIELDS
    from qidi_recover import read_exclusions, recover_plate, validate_paths

    source = args.plate.expanduser()
    output = args.out.expanduser() if args.out else source.with_name(f"{source.stem}-excluded.3mf")
    validate_paths(source, output)
    printer = Printer()
    status = query_objects(printer, OBJECT_FIELDS)
    exclusions = read_exclusions(status, lambda: moonraker_get(
        f"{printer.url}/server/history/list?limit=1&order=desc", "Moonraker print history",
    ))
    width, depth, height = recover_plate(source, output, exclusions)
    print(f"Job {exclusions.filename!r} ({exclusions.origin})")
    print(f"Recovered {len(exclusions.names)} object(s): {', '.join(map(repr, exclusions.names))}")
    print(f"Centered on the Max4 bed at Z=0; span {width:.2f} × {depth:.2f} × {height:.2f} mm.")
    print(f"Recovery plate {output}")
    return 0


def reload_job(args):
    from qidi_reload import reload_paused

    number = reload_paused(Printer(), slot=args.slot, temperature=args.temp, purge=args.purge)
    print(f"Verified reload from {slot_label(number)}. The print is still paused.")
    return 0


def resume_job(args):
    from qidi_resume import resume_print

    resume_print(Printer(), args.temp)
    return 0


def restart_job(_args):
    printer = Printer()
    before = read_box_snapshot(printer)
    state = before.value("print_stats.state")
    active = before.value("virtual_sdcard.is_active")
    if state != "standby" or active is not False:
        raise JobError("Firmware restart requires standby and an inactive virtual SD card. "
                       f"Observed print_stats.state={state!r}, virtual_sdcard.is_active={active!r}.")
    box_expected = before.box is not None or before.value("save_variables.variables.enable_box") in (True, 1)
    online_before = {number for number, slot in before.box.slots.items() if slot.online is True} if before.box else set()
    acknowledged = False
    detail = "Moonraker did not acknowledge the firmware restart."
    try:
        result = printer.call("moonraker_gcode_script", {"script": "FIRMWARE_RESTART"}, timeout=12)
        acknowledged = result.get("ok") is True
    except (JobError, OSError) as error:
        detail = str(error)
    confirmations = 0
    observed_restart = False
    deadline = time.monotonic() + 90
    for _ in range(30):
        if time.monotonic() >= deadline:
            break
        time.sleep(2)
        try:
            snapshot = read_box_snapshot(printer)
        except (JobError, OSError) as error:
            confirmations = 0
            detail = str(error)
            continue
        webhooks = snapshot.value("webhooks.state")
        if webhooks in ("startup", "shutdown", "disconnected", "initializing"):
            observed_restart = True
        blockers = snapshot.blockers()
        box_ready = not blockers if box_expected or snapshot.box is not None else True
        online_now = {number for number, slot in snapshot.box.slots.items() if slot.online is True} if snapshot.box else set()
        missing = online_before - online_now
        if missing:
            box_ready = False
        idle = snapshot.value("print_stats.state") == "standby" and snapshot.value("virtual_sdcard.is_active") is False
        if webhooks == "ready" and idle and box_ready and (acknowledged or observed_restart):
            confirmations += 1
            if confirmations == 2:
                print("Firmware restart confirmed. Klipper is ready.")
                if snapshot.box is not None:
                    print("Box readiness   ready")
                    show_box(snapshot.box)
                return 0
        else:
            confirmations = 0
            observations = snapshot.details(blockers)
            if missing:
                observations += f"\nPreviously online physical slots still unavailable: {sorted(missing)}."
            detail = observations or detail
    raise JobError(f"Could not confirm firmware restart and settled Box readiness. {detail}\n"
                   "Check qidi status and qidi box before issuing another restart.")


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


def parse_watch_interval(raw):
    error_message = "Enter a positive, finite interval such as 30s, 2m, or 120."
    if type(raw) not in (str, int, float):
        raise argparse.ArgumentTypeError(error_message)
    value = str(raw).strip().lower()
    suffix = value[-1:]
    multiplier = 60 if suffix == "m" else 1
    if suffix in ("s", "m"):
        value = value[:-1]
    try:
        seconds = float(value) * multiplier
    except ValueError as error:
        raise argparse.ArgumentTypeError(error_message) from error
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError(error_message)
    return seconds


def resolve_watch_interval(explicit):
    if explicit is not None:
        return explicit
    if "QIDI_WATCH_INTERVAL" in os.environ:
        value = os.environ["QIDI_WATCH_INTERVAL"]
        source = "QIDI_WATCH_INTERVAL"
    else:
        path = Path.home() / ".qidi-max4.json"
        try:
            settings = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return DEFAULT_WATCH_INTERVAL
        except (OSError, ValueError) as error:
            raise JobError(f"Could not read {path}. {error}") from error
        if not isinstance(settings, dict):
            raise JobError(f"Expected a JSON object in {path}.")
        if "watch_interval" not in settings:
            return DEFAULT_WATCH_INTERVAL
        value = settings["watch_interval"]
        source = f"watch_interval in {path}"
    try:
        return parse_watch_interval(value)
    except argparse.ArgumentTypeError as error:
        raise JobError(f"Invalid {source}. {error}") from error


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples (with the qidi alias)\n"
            "  qidi status\n"
            "  qidi box --json\n"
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

    status = add("status", "Show printer state, progress, temperatures, fans, overrides, and QIDI Box status when enabled.",
                 status_job)
    status.add_argument("--json", dest="json_output", action="store_true", help="Emit printer status and Box diagnostics as JSON.")
    diagnostics = add("box", "Read QIDI Box inventory, firmware activity, and mutation blockers.", box_job,
                      example_args="--json")
    diagnostics.add_argument("--json", dest="json_output", action="store_true",
                             help="Emit a JSON snapshot, including observed firmware fields and blocking conditions.")
    objects = add("objects", "List registered Klipper objects in the active or paused print.",
                  objects_job, example_args="--json")
    exclude = add("exclude", "Stop printing one registered object and verify the exclusion.",
                  objects_job, example_args="BRACKET_RIGHT")
    selection = exclude.add_mutually_exclusive_group(required=True)
    selection.add_argument("target", nargs="?", metavar="NAME_OR_INDEX",
                           help="Exact object name or 1-based index from qidi objects.")
    selection.add_argument("--name", metavar="NAME", help="Select by exact name when the label is also an index.")
    selection.add_argument("--index", metavar="N", type=positive_int, help="Select the 1-based index explicitly.")
    selection.add_argument("--list", dest="list_objects", action="store_true", help="List objects without changing the print.")
    for sub in (objects, exclude):
        sub.add_argument("--json", dest="json_output", action="store_true", help="Emit the object snapshot as JSON.")
    recover = add("recover-excluded", "Create a centered 3MF of the excluded objects from one print.",
                  recover_excluded_job, example_args="--3mf original.3mf --out recovery.3mf")
    recover.add_argument("--3mf", dest="plate", type=Path, required=True, metavar="PATH",
                         help="Original arranged 3MF for the active or latest print.")
    recover.add_argument("--out", type=Path, metavar="PATH",
                         help="New geometry-only 3MF (default: SOURCE-excluded.3mf beside the source).")
    watch = add("watch", "Watch live print progress until the print stops or pauses.", watch_job,
                example_args="--interval 2m --on-change")
    watch.add_argument("--interval", type=parse_watch_interval, metavar="DURATION",
                       help="Seconds between polls, or a duration such as 30s or 2m. "
                            "Defaults to QIDI_WATCH_INTERVAL, then watch_interval in ~/.qidi-max4.json, "
                            f"then {DEFAULT_WATCH_INTERVAL}s.")
    watch.add_argument("--on-change", action="store_true",
                       help="After the first poll, show status lines only when rounded progress, state, "
                            "the toolhead sensor, or a warning changes. Always show the final summary.")
    watch.add_argument("--max-polls", type=positive_int, metavar="N", help="Stop after this many status polls.")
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
    slice_parser.epilog += (
        "\n\nBox preflight options require --print.\n"
        "  qidi slice --project demo-enclosure --print --require-slot 1 --require-refill"
    )
    upload = add("upload", "Re-audit, upload, and verify an accepted tier.", upload_job,
                 example_args="--project demo-enclosure --require-refill", project=True, run=True)
    for sub in (slice_parser, upload):
        add_preflight_options(sub)
        sub.add_argument("--print", dest="start_print", action="store_true",
                         help="Start printing after the verified upload and readiness check.")

    add("audit", "Audit existing Orca toolpaths and logs locally.", audit_job,
        example_args="--project demo-enclosure", project=True, run=True)
    preview = add("preview", "Open a saved plate preview.", preview_job,
                  example_args="--project demo-enclosure --orca", project=True, run=True)
    preview.add_argument("--orca", action="store_true", help="Open the 3MF in OrcaSlicer.")

    tune = add("tune", "Apply and verify at least one live Klipper override.", tune_job, example_args="--chamber 55")
    tune.add_argument("--temp", metavar="C", type=nonnegative, help="Nozzle target in degrees Celsius")
    tune.add_argument("--speed", metavar="PCT", type=nonnegative, help="Speed override as a positive percentage")
    tune.add_argument("--bed", metavar="C", type=nonnegative, help="Bed target in degrees Celsius")
    tune.add_argument("--chamber", metavar="C", type=nonnegative,
                      help="Chamber target in degrees Celsius within the configured Max4 bounds, or 0 to turn it off")
    tune.add_argument("--flow", metavar="PCT", type=nonnegative, help="Extrusion override as a positive percentage")

    refill = add("refill", "Inspect or set QIDI Box Auto-Refill.", refill_job, example_args="on")
    refill.add_argument("state", nargs="?", choices=("on", "off"),
                        help="Set Auto-Refill with readback. Omit to inspect.")

    slot = add("slot", "Inspect the QIDI Box or select a physical slot for T0.", slot_job, example_args="3")
    slot.add_argument("slot", nargs="?", type=physical_slot, metavar="SLOT",
                      help="1-based physical slot. The range is detected from the connected Box count.")
    slot_action = slot.add_mutually_exclusive_group()
    slot_action.add_argument("--load", action="store_true",
                      help="Also map and run T(SLOT-1) to physically load the selected spool.")
    slot_action.add_argument("--match-slot", type=physical_slot, metavar="SOURCE_SLOT",
                             help="Copy verified saved filament, color, and vendor IDs from this slot while on standby.")

    backup = add("backup", "Inspect or configure backup slots for CLI preflight.", backup_job, example_args="2 3")
    backup.add_argument("slots", nargs="*", type=physical_slot, metavar="SLOT",
                        help="Save these matching physical slots as CLI preferences. Omit to inspect.")
    backup.add_argument("--clear", action="store_true",
                        help="Clear saved CLI preferences and use automatic match discovery.")

    add("pause", "Pause the current job.", control_job)
    reload = add("reload", "Load filament from the QIDI Box while keeping the job paused.", reload_job,
                 example_args="--slot 2 --temp 220")
    reload.add_argument("--slot", type=physical_slot, metavar="SLOT", help="Physical Box slot. Omit to use the current job slot.")
    reload.add_argument("--temp", type=nonnegative, metavar="C", help="Requested nozzle temperature in Celsius.")
    reload.add_argument("--purge", action="store_true", help="Purge only at the verified firmware purge position.")
    resume = add("resume", "Resume the paused job with nozzle heat and firmware confirmation.", resume_job,
                 example_args="--temp 220")
    resume.add_argument("--temp", type=nonnegative, metavar="C", help="Override the recovered nozzle target in Celsius.")
    restart = add("restart", "Restart Klipper firmware and verify readiness while on standby.", restart_job,
                  example_args="--firmware")
    restart.add_argument("--firmware", action="store_true", required=True, help="Request a firmware restart.")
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
