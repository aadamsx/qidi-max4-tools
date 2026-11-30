"""Reheat and verify a paused Max4 job through the stock RESUME macro."""

import math
import re
import time

from qidi_box import JobError


RESUME_MACRO = "gcode_macro RESUME_PRINT"
RESUME_OBJECTS = {
    "webhooks": ["state", "state_message"],
    "print_stats": ["state", "filename", "message"],
    "print_stats_manager": ["main_status", "sub_status"],
    "pause_resume": ["is_paused"],
    "virtual_sdcard": ["is_active"],
    "extruder": ["target", "temperature", "can_extrude"],
    "multi_color_controller": ["operation", "box_warning_info"],
    "box_extras": ["operation", "box_warning_info"],
    RESUME_MACRO: ["saved_extruder_temp"],
}
POLL_INTERVAL = 2
HEAT_TIMEOUT = 150
RESUME_TIMEOUT = 90
NOZZLE_TOLERANCE = 2
CONSOLE_FAULT = re.compile(r"(?:^|^//\s*)(?:!!|QD[EWF]_\d+_\d+|please load filament\b|cannot resume\b)", re.I)


def field(status, name, key):
    values = status.get(name)
    return values.get(key) if isinstance(values, dict) else None


def box_warning(status):
    return (field(status, "multi_color_controller", "box_warning_info")
            or field(status, "box_extras", "box_warning_info"))


def read_resume_status(printer, *, include_limits=False):
    objects = RESUME_OBJECTS
    if include_limits:
        objects = {**objects, "configfile": ["settings"]}
    reply = printer.call("moonraker_objects_query", {"objects": objects}, timeout=8)
    status = reply.get("status")
    if not isinstance(status, dict) or not isinstance(status.get("print_stats"), dict):
        raise JobError("Moonraker did not report the active job.")
    return status


def number(value):
    if type(value) in (int, float) and math.isfinite(value):
        return float(value)
    return None


def same_target(actual, expected):
    actual = number(actual)
    return actual is not None and math.isclose(actual, expected, rel_tol=0, abs_tol=0.25)


def validate_nozzle_target(status, target):
    """Validate a new nozzle target using the live Klipper heater limits."""
    target = number(target)
    if target is None or target <= 0:
        raise JobError("Supply a positive, finite nozzle temperature with --temp.")
    settings = field(status, "configfile", "settings")
    if not isinstance(settings, dict):
        raise JobError("Could not verify Klipper's extruder temperature limits.")
    maximum = number(field(settings, "extruder", "max_temp"))
    minimum = number(field(settings, "extruder", "min_extrude_temp"))
    if minimum is None or maximum is None or not 0 <= minimum < maximum:
        raise JobError("Could not verify Klipper's extruder temperature limits.")
    if not minimum <= target < maximum:
        raise JobError(f"Nozzle target {target:g} °C is outside the verified extrusion range {minimum:g} to below {maximum:g} °C.")
    return target


def saved_nozzle_target(status):
    target = number(field(status, "extruder", "target"))
    if target is None or target <= 0:
        target = number(field(status, RESUME_MACRO, "saved_extruder_temp"))
    if target is None or target <= 0:
        raise JobError("No verified active or saved nozzle target. Pass --temp with the current job's print temperature.")
    return target


def console_messages(printer):
    try:
        entries = printer.call("moonraker_gcode_store", {"count": 20}, timeout=5).get("gcode_store")
    except (JobError, OSError):
        return None
    if not isinstance(entries, list):
        return None
    return [entry for entry in entries if isinstance(entry, dict) and isinstance(entry.get("message"), str)]


def new_console_fault(entries, baseline):
    if entries is None or baseline is None:
        return None
    for entry in entries:
        if entry not in baseline and entry.get("type") != "command":
            message = entry["message"].strip()
            if CONSOLE_FAULT.match(message):
                return printable_console(message)
    return None


def printable_console(message):
    return "".join(char if char.isprintable() else " " for char in message)[:300]


def console_tail(entries):
    if not entries:
        return "Recent Klipper console messages are unavailable."
    lines = ["Recent Klipper console messages"]
    for entry in entries[-8:]:
        lines.append(f"  {printable_console(entry['message'])}")
    return "\n".join(lines)


def print_problem(status, filename):
    job = status["print_stats"]
    reported = job.get("filename")
    if reported != filename:
        return f"Active print changed from {filename!r} to {reported!r}."
    state = field(status, "webhooks", "state")
    if state in {"error", "shutdown"}:
        return f"Klipper reports {state}: {field(status, 'webhooks', 'state_message') or 'no details'}"
    if job.get("state") in {"cancelled", "complete", "error", "standby"}:
        return f"Print state changed to {job['state']!r}: {job.get('message') or 'no details'}."
    for name in ("multi_color_controller", "box_extras"):
        operation = field(status, name, "operation")
        if isinstance(operation, dict):
            error = operation.get("error")
            if error not in (None, 0, "", {}, []):
                return f"{name}.operation.error = {error!r}."
            if operation.get("is_waiting_user") in (True, 1):
                return f"{name} is waiting for operator input."
    return None


def require_paused(status, filename):
    problem = print_problem(status, filename)
    if problem:
        raise JobError(problem)
    if (field(status, "webhooks", "state") != "ready"
            or field(status, "print_stats", "state") != "paused"
            or field(status, "pause_resume", "is_paused") in (False, 0)
            or field(status, "virtual_sdcard", "is_active") in (True, 1)):
        raise JobError(f"Pause is not confirmed for {filename!r}. Check qidi status.")


def request_once(printer, tool, arguments, *, timeout):
    try:
        if printer.call(tool, arguments, timeout=timeout).get("ok") is True:
            return None
        return f"Moonraker did not acknowledge {tool}."
    except (JobError, OSError) as error:
        return str(error)


def poll_until(printer, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            yield read_resume_status(printer)
        except (JobError, OSError):
            pass
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(POLL_INTERVAL, remaining))


def at_temperature(status, target, *, cooling=False):
    actual = number(field(status, "extruder", "temperature"))
    return (same_target(field(status, "extruder", "target"), target)
            and actual is not None and actual >= target - NOZZLE_TOLERANCE
            and (not cooling or actual <= target + NOZZLE_TOLERANCE)
            and field(status, "extruder", "can_extrude") in (True, 1))


def lowering_nozzle_target(status, target):
    current = number(field(status, "extruder", "target"))
    return current is not None and current > target and not same_target(current, target)


def prepare_resume(printer, status, filename, target, *, cooling):
    if not at_temperature(status, target, cooling=cooling):
        print(f"Waiting for nozzle to reach {target:g} °C for {filename}.", flush=True)
        request_error = request_once(printer, "moonraker_gcode_script", {"script": f"M109 S{target:g}"}, timeout=10)
        for latest in poll_until(printer, HEAT_TIMEOUT):
            require_paused(latest, filename)
            if at_temperature(latest, target, cooling=cooling):
                status = latest
                break
        else:
            detail = f" {request_error}" if request_error else ""
            raise JobError(f"Could not verify nozzle heating to {target:g} °C.{detail}\n{console_tail(console_messages(printer))}")

    # Stock RESUME_PRINT uses this value for its own M109 before purging.
    saved = field(status, RESUME_MACRO, "saved_extruder_temp")
    if saved is not None and not same_target(saved, target):
        script = f"SET_GCODE_VARIABLE MACRO=RESUME_PRINT VARIABLE=saved_extruder_temp VALUE={target:g}"
        request_error = request_once(printer, "moonraker_gcode_script", {"script": script}, timeout=10)
        status = read_resume_status(printer)
        require_paused(status, filename)
        if not same_target(field(status, RESUME_MACRO, "saved_extruder_temp"), target):
            detail = f" {request_error}" if request_error else ""
            raise JobError(f"Could not confirm the saved resume temperature {target:g} °C.{detail}")


def resume_print(printer, temperature=None):
    status = read_resume_status(printer, include_limits=True)
    filename = field(status, "print_stats", "filename")
    if not isinstance(filename, str) or not filename:
        raise JobError("No active filename is available for resume.")
    require_paused(status, filename)
    target = validate_nozzle_target(status, saved_nozzle_target(status) if temperature is None else temperature)
    cooling = lowering_nozzle_target(status, target)
    prepare_resume(printer, status, filename, target, cooling=cooling)
    baseline = console_messages(printer)
    status = read_resume_status(printer)
    require_paused(status, filename)
    if not at_temperature(status, target, cooling=cooling):
        raise JobError("The nozzle target or temperature changed before resume. Check qidi status.")
    saved = field(status, RESUME_MACRO, "saved_extruder_temp")
    if saved is not None and not same_target(saved, target):
        raise JobError(f"The saved resume temperature changed to {saved!r} before resume. Check qidi status.")
    initial_warning = box_warning(status)
    print(f"Requesting resume for {filename}.", flush=True)
    request_error = request_once(printer, "moonraker_print_resume", {}, timeout=10)

    saw_printing = False
    saw_macro_progress = False
    confirmed_previous = False
    for status in poll_until(printer, RESUME_TIMEOUT):
        problem = print_problem(status, filename)
        state = field(status, "print_stats", "state")
        main_status = field(status, "print_stats_manager", "main_status")
        warning = box_warning(status)
        if problem or (state == "paused" and (saw_printing or saw_macro_progress and main_status == "pausing")):
            reason = problem or "The print paused again during resume."
            raise JobError(f"{reason}\n{console_tail(console_messages(printer))}")
        if state == "paused" or (warning and warning != initial_warning):
            entries = console_messages(printer)
            fault = new_console_fault(entries, baseline)
            if fault:
                raise JobError(f"Klipper blocked resume: {fault}\n{console_tail(entries)}")
            if warning and warning != initial_warning:
                raise JobError(f"QIDI Box reported a warning during resume: {warning!r}.\n{console_tail(entries)}")
        saw_printing |= state == "printing"
        saw_macro_progress |= main_status in ("extruder_heating", "purging", "clear_nozzle", "resuming")
        confirmed = (state == "printing" and main_status in (None, "printing")
                     and field(status, "webhooks", "state") == "ready"
                     and field(status, "extruder", "can_extrude") is not False
                     and field(status, "pause_resume", "is_paused") not in (True, 1)
                     and field(status, "virtual_sdcard", "is_active") not in (False, 0))
        if confirmed_previous and confirmed:
            actual = number(field(status, "extruder", "temperature"))
            temp_note = f" (nozzle {actual:g} °C)" if actual is not None else ""
            print(f"Confirmed printing for {filename}{temp_note}.")
            return
        confirmed_previous = confirmed

    nozzle = status.get("extruder")
    state = field(status, "print_stats", "state")
    phase = field(status, "print_stats_manager", "main_status")
    detail = f" {request_error}" if request_error else ""
    raise JobError(f"Could not confirm resume for {filename!r}. Last print state {state!r}, QIDI phase {phase!r}, "
                   f"nozzle {nozzle!r}.{detail} Check status before sending another resume.\n"
                   f"{console_tail(console_messages(printer))}")
