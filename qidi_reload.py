"""Reload a QIDI Box slot while preserving a paused Max4 print."""

import math
from time import monotonic, sleep

from qidi_box import (
    JobError, SLOTS_PER_BOX, TOOLHEAD_SENSOR, read_box_snapshot, slot_label, slot_name, task_step_name,
)
from qidi_resume import RESUME_MACRO, at_temperature, lowering_nozzle_target, saved_nozzle_target, validate_nozzle_target


PARK_MACRO = "gcode_macro _km_globals"
OPERATE_STATE = "multi_color_controller.operation.operate_state"
LOAD_COMMANDS = ("LOAD_FILAMENT_CONTROL", "E_LOAD")
SETTLE_TIMEOUT = 90
POLL_INTERVAL = 2
REWIND_FAULT_CODES = ("QDE_004_004", "QDE_004_008", "QDE_004_009", "QDE_004_025")
RELOAD_OBJECTS = {
    "pause_resume": ["is_paused"],
    "extruder": ["temperature", "target", "can_extrude"],
    "configfile": ["settings"],
    RESUME_MACRO: ["saved_extruder_temp"],
}
PURGE_OBJECTS = {
    PARK_MACRO: ["park_x", "park_y"],
    "toolhead": ["homed_axes", "position"],
}
PURGE_SCRIPT = (
    "SAVE_GCODE_STATE NAME=QIDI_TOOLS_RELOAD_PURGE\n"
    "M83\n"
    "G1 E5 F150\n"
    "M400\n"
    "RESTORE_GCODE_STATE NAME=QIDI_TOOLS_RELOAD_PURGE MOVE=0"
)


def _same_pause(snapshot, filename):
    job = snapshot.value("print_stats.filename")
    state = snapshot.value("print_stats.state")
    paused = snapshot.value("pause_resume.is_paused")
    sd_active = snapshot.value("virtual_sdcard.is_active")
    if state != "paused" or not isinstance(job, str) or not job or paused is not True or sd_active is not False:
        raise JobError(f"Reload requires a confirmed paused print. Observed print_stats.state={state!r}, "
                       f"print_stats.filename={job!r}, pause_resume.is_paused={paused!r}, "
                       f"virtual_sdcard.is_active={sd_active!r}.")
    if filename is not None and job != filename:
        raise JobError(f"Paused print changed from {filename!r} to {job!r}. Check printer status.")
    if snapshot.value("webhooks.state") != "ready":
        raise JobError(f"Klipper is not ready. Observed webhooks.state={snapshot.value('webhooks.state')!r}.")
    return job


def _idle_box(snapshot):
    state = snapshot.value(OPERATE_STATE)
    blockers = snapshot.blockers(idle=False)
    if type(state) is not int or state != 0 or snapshot.box is None or blockers:
        raise JobError(f"Reload requires an idle QIDI Box. Expected {OPERATE_STATE}=0, observed {state!r}.\n"
                       f"{snapshot.details(blockers)}\nRun qidi box --json to inspect the current state.")
    return snapshot.box


def _slot_intake(snapshot, number):
    box = _idle_box(snapshot)
    slot = box.slots.get(number)
    if slot is None or slot.online is False:
        raise JobError(f"Reload slot {number} is outside the detected online QIDI Boxes.")
    # Earlier stock Fluidd exposes the same Load action only with an occupied runout button.
    # Require concurrent live controller presence in this fallback, never saved slot data alone.
    name = slot_name(number)
    occupied = snapshot.value(f"multi_color_controller.slots.states.{name}")
    key = f"box_inserted_{number - 1}"
    boxes = snapshot.value("box_extras.boxes")
    box_index, local_index = divmod(number - 1, SLOTS_PER_BOX)
    nested = boxes[box_index] if isinstance(boxes, list) and box_index < len(boxes) else None
    nested_intake = nested.get(f"box_inserted_{local_index}") if isinstance(nested, dict) else None
    intake_unreported = nested_intake is None and all(snapshot.value(field) is None for field in (
        f"box_extras.{key}", f"box_stepper {name}.{key}", f"filament_switch_sensor {key}.filament_detected",
    ))
    legacy_intake = intake_unreported and slot.runout_button is False and type(occupied) is int and occupied in (1, 2)
    if slot.intake_inserted is not True and not (slot.intake_inserted is None and legacy_intake):
        raise JobError(f"Could not confirm new filament at the intake of {slot_label(number)}. "
                       f"Observed intake={slot.intake_inserted!r}, runout_button={slot.runout_button!r}, "
                       f"controller slot state={occupied!r}. Insert the spool and check qidi box --json.")


def _load_command(printer):
    commands = printer.call("moonraker_gcode_help", {}, timeout=8)
    command = next((name for name in LOAD_COMMANDS if name in commands), None) if isinstance(commands, dict) else None
    if command is None:
        raise JobError("Firmware help does not advertise a supported QIDI Box load command. "
                       "Use the printer's manual Box load control while paused.")
    return command


def _command_error(printer, script, timeout):
    try:
        result = printer.call("moonraker_gcode_script", {"script": script}, timeout=timeout)
    except (JobError, OSError) as error:
        return str(error)
    if not isinstance(result, dict) or result.get("ok") is not True:
        return "Moonraker did not acknowledge the command."
    return None


def _require_park(snapshot):
    axes = snapshot.value("toolhead.homed_axes")
    position = snapshot.value("toolhead.position")
    park = [snapshot.value(f"{PARK_MACRO}.park_{axis}") for axis in ("x", "y")]
    homed = isinstance(axes, str) and set("xyz") <= set(axes)
    if not homed or not isinstance(position, (list, tuple)) or len(position) < 2 or not all(
        type(value) in (int, float) and math.isfinite(value) for value in (*position[:2], *park)
    ) or not all(math.isclose(current, target, rel_tol=0, abs_tol=0.5) for current, target in zip(position[:2], park)):
        raise JobError("Purge requires a homed toolhead at the firmware purge position. "
                       f"Observed homed axes={axes!r}, toolhead position={position!r}, park XY={park!r}.")


def _load_signals(snapshot, number):
    box = snapshot.box
    slot = box.slots.get(number) if box else None
    toolhead = snapshot.value(f"{TOOLHEAD_SENSOR}.filament_detected")
    return (
        box.loaded_slot if box and box.loaded_confirmed else None,
        bool(toolhead) if type(toolhead) in (int, bool) and toolhead in (0, 1) else None,
        slot.filament_inserted if slot else None,
        snapshot.value("multi_color_controller.task.flow_id"),
    )


def _wait_loaded(read, filename, number, request_error, *, before=None):
    deadline = monotonic() + SETTLE_TIMEOUT
    last_details = "No Box status was available."
    fresh = before is None or before[:2] != (number, True)
    outgoing = before[0] if before else None
    previous_head_detected = before is not None and before[1] is True
    head_cleared = False
    saw_unload = saw_following_load = False
    remnant_sensors = []
    while True:
        try:
            snapshot = read()
        except (JobError, OSError) as error:
            last_details = str(error)
        else:
            _same_pause(snapshot, filename)
            blockers = snapshot.blockers(idle=False)
            box = snapshot.box
            slot = box.slots.get(number) if box else None
            native, nozzle, path, flow = _load_signals(snapshot, number)
            state = snapshot.value(OPERATE_STATE)
            if not fresh:
                # A previously latched slot and sensor can still describe a remnant.
                fresh = (native is not None and native != before[0]
                         or nozzle is False
                         or isinstance(path, bool) and isinstance(before[2], bool) and path != before[2]
                         or flow not in (None, "", 0) and flow != before[3])
            task = snapshot.task_fields()
            step = task_step_name(task.get("current_step", (None, None))[1])
            if step is None:
                step = task_step_name(snapshot.value("print_stats_manager.current_step"))
            step = step.strip().upper() if step else None
            saw_unload |= step == "BOX_UNLOAD"
            saw_following_load |= saw_unload and step == "BOX_LOAD"
            head_cleared |= nozzle is False
            # A new flow alone cannot verify a same-slot reload observed rewinding the old filament.
            confirmed_feed = (native == number and nozzle is True and fresh
                              and (outgoing != number or not saw_unload or head_cleared or saw_following_load))
            idle = not blockers and type(state) is int and state == 0 and step not in ("BOX_UNLOAD", "BOX_LOAD")
            old_slot = box.slots.get(outgoing) if box and outgoing is not None else None
            rewind_fault = any(code in str(value).upper() for value in (
                snapshot.value("multi_color_controller.box_warning_info"),
                snapshot.value("box_extras.box_warning_info"),
                snapshot.value("multi_color_controller.operation.error"),
                snapshot.value("box_extras.operation.error"),
            ) for code in REWIND_FAULT_CODES)
            remnant_sensors = []
            if old_slot and (saw_unload or rewind_fault or old_slot.intake_inserted is False):
                if old_slot.filament_inserted is True and (
                    not confirmed_feed or outgoing != number and old_slot.intake_inserted is False
                ):
                    remnant_sensors.append(f"slot {outgoing} filament path sensor")
                if (nozzle is True and not confirmed_feed
                        and (rewind_fault or not head_cleared and (saw_unload or previous_head_detected))):
                    remnant_sensors.append("toolhead sensor")
            if slot and slot.online is not False and idle and confirmed_feed and not remnant_sensors:
                return snapshot
            last_details = (
                f"Observed physical loaded slot={native!r}, toolhead filament_detected={nozzle!r}, "
                f"slot filament-path sensor={path!r}, task flow_id={flow!r}, {OPERATE_STATE}={state!r}.\n"
                f"{snapshot.details(blockers)}"
            )
            if box is None or any(issue["field"].endswith((".error", ".is_waiting_user")) for issue in blockers):
                break
            if remnant_sensors and (rewind_fault or saw_unload and (
                idle or any(issue["field"].endswith(".is_paused") for issue in blockers)
            )):
                break
        if monotonic() >= deadline:
            break
        sleep(POLL_INTERVAL)
    request = f"{request_error}\n" if request_error else ""
    stale = "The load sensors and task flow did not change from the pre-load state.\n" if not fresh else ""
    detail = "Check the physical feed and run qidi box --json before retrying."
    if remnant_sensors:
        detail = (f"Possible detached filament tail or failed BOX_UNLOAD from {slot_label(outgoing)}: "
                  f"filament still detected by the {' and '.join(remnant_sensors)}. "
                  "Keep the job paused. Wait for the Box to stop, then clear the loose tail from the PTFE tube or hub. "
                  "Use the printer's unload procedure if the extruder still holds it. "
                  "Run qidi box --json to verify the sensor clears before retrying.")
    raise JobError(f"Reload from {slot_label(number)} could not be confirmed.\n{request}{stale}{last_details}\n{detail}")


def reload_paused(printer, slot=None, temperature=None, purge=False):
    """Load a confirmed intake into the paused print without requesting resume."""
    objects = {**RELOAD_OBJECTS, **(PURGE_OBJECTS if purge else {})}

    def read():
        return read_box_snapshot(printer, extra_objects=objects)

    snapshot = read()
    filename = _same_pause(snapshot, None)
    box = _idle_box(snapshot)
    if slot is not None:
        number = slot
    elif box.external_feed:
        number = None
    else:
        number = box.loaded_slot if box.loaded_confirmed and box.loaded_slot is not None else box.active_slot
    if type(number) is not int:
        raise JobError("Could not confirm an active QIDI Box slot. Specify --slot N.")
    _slot_intake(snapshot, number)
    if purge:
        _require_park(snapshot)
    command = _load_command(printer)
    snapshot = read()
    _same_pause(snapshot, filename)
    _slot_intake(snapshot, number)
    requested = temperature if temperature is not None else saved_nozzle_target(snapshot.status)
    target = validate_nozzle_target(snapshot.status, requested)
    cooling = lowering_nozzle_target(snapshot.status, target)
    if not at_temperature(snapshot.status, target, cooling=cooling):
        if error := _command_error(printer, f"M109 S{target:g}", 180):
            raise JobError(f"Could not confirm nozzle heating to {target:g}°C. {error} Check the printer before retrying.")
        snapshot = read()
        _same_pause(snapshot, filename)
        _slot_intake(snapshot, number)
        if not at_temperature(snapshot.status, target, cooling=cooling):
            observed = snapshot.value("extruder")
            raise JobError(f"Could not verify nozzle heating to {target:g}°C. Observed {observed!r}.")

    # The installed native command performs the feed sequence. Neither command requests RESUME.
    script = f"{command} SLOT={number - 1}"
    if command == "E_LOAD":
        script += f" S={target:g}"
    before = _load_signals(snapshot, number)
    request_error = _command_error(printer, script, 220)
    snapshot = _wait_loaded(read, filename, number, request_error, before=before)
    if purge:
        _require_park(snapshot)
        if not at_temperature(snapshot.status, target, cooling=cooling):
            if error := _command_error(printer, f"M109 S{target:g}", 180):
                raise JobError(f"Reload was verified. Could not heat for purge at {target:g}°C. {error}")
            snapshot = _wait_loaded(read, filename, number, None)
            _require_park(snapshot)
            if not at_temperature(snapshot.status, target, cooling=cooling):
                raise JobError(f"Reload was verified. Could not confirm extrusion temperature for purge at {target:g}°C.")
        if error := _command_error(printer, PURGE_SCRIPT, 30):
            raise JobError(f"Reload was verified. Purge could not be confirmed. {error} Check printer state.")
        _wait_loaded(read, filename, number, None)
    return number
