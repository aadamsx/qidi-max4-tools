"""QIDI Box inventory, routing, and optional print preflight checks."""

import argparse
from dataclasses import dataclass
import json
import re


class JobError(Exception):
    """A job or printer operation could not be safely completed."""


SLOTS_PER_BOX = 4
FIRMWARE_SLOTS = 16
BACKUP_VARIABLE = "qidi_tools_backup_slots"
MATERIAL_FIELDS = ("filament", "color", "vendor")
SLOT_SENSOR_KEYS = tuple(f"{kind}_inserted_{index}" for index in range(FIRMWARE_SLOTS)
                         for kind in ("box", "filament"))
TOOLHEAD_SENSOR = "filament_switch_sensor filament_switch_sensor"
TASK_ALIASES = {
    "current_step": ("current_step", "step"),
    "current_queue": ("current_queue", "queue"),
    "flow_id": ("flow_id",),
    "is_paused": ("is_paused",),
}
BOX_OBJECTS = {
    "save_variables": ["variables"],
    "multi_color_controller": ["hardware", "operation", "slots", "system", "box_count", "enable_box",
                               "auto_reload_detect", "box_warning_info", "extruder_limit_state"],
    "box_extras": ["boxes", "loaded_slot", "last_load_slot", *SLOT_SENSOR_KEYS],
    TOOLHEAD_SENSOR: ["filament_detected"],
    **{f"box_stepper slot{i}": ["runout_button", f"box_inserted_{i}", f"filament_inserted_{i}"]
       for i in range(FIRMWARE_SLOTS)},
    **{f"filament_switch_sensor {key}": ["filament_detected"] for key in SLOT_SENSOR_KEYS},
}
DIAGNOSTIC_OBJECTS = {
    **BOX_OBJECTS,
    "multi_color_controller": [*BOX_OBJECTS["multi_color_controller"], "task"],
    "box_extras": [*BOX_OBJECTS["box_extras"], "is_tool_change", "box_button_state", "operation",
                   "box_warning_info", "filament_info", "b_endstop_state", "e_endstop_state"],
    "webhooks": ["state", "state_message"],
    "print_stats": ["state", "filename", "message"],
    "print_stats_manager": ["main_status", "sub_status", "current_step", "main_status_stack", "sub_status_stack"],
    "virtual_sdcard": ["is_active"],
}
CONTEXT_FIELDS = (
    "webhooks.state", "webhooks.state_message", "print_stats.state", "virtual_sdcard.is_active",
    "print_stats_manager.main_status", "print_stats_manager.sub_status", "print_stats_manager.current_step",
    "multi_color_controller.hardware.connected", "multi_color_controller.hardware.box_count",
    "multi_color_controller.system.ready", "multi_color_controller.operation.operate_state",
    "multi_color_controller.operation.is_waiting_user", "multi_color_controller.operation.error",
    "box_extras.is_tool_change", "box_extras.box_button_state", "box_extras.operation.operate_state",
    "box_extras.box_warning_info", "multi_color_controller.box_warning_info",
)


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _switch(value):
    return bool(value) if type(value) in (int, bool) and value in (0, 1) else None


def _slot_sensor(status, stepper, box_entry, key, local_key):
    extras = _mapping(status.get("box_extras"))
    dedicated = _mapping(status.get(f"filament_switch_sensor {key}"))
    raw = (box_entry.get(local_key), dedicated.get("filament_detected"), extras.get(key), stepper.get(key))
    readings = {_switch(value) for value in raw if value is not None}
    # Multiple valid readings must agree. Saved values may refer to older observations.
    return (next(iter(readings)) if len(readings) == 1 else None, bool(readings))


def slot_number(value, limit=FIRMWARE_SLOTS):
    match = re.fullmatch(r"slot(0|[1-9][0-9]?)", value) if isinstance(value, str) else None
    number = int(match[1]) + 1 if match else 0
    return number if 1 <= number <= limit else None


def slot_name(number):
    return f"slot{number - 1}"


def slot_label(number):
    return f"Slot {number} ({slot_name(number)})"


def physical_slot(value):
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Enter a physical slot number.") from error
    if not 1 <= number <= FIRMWARE_SLOTS:
        raise argparse.ArgumentTypeError(f"Enter a physical slot number from 1 to {FIRMWARE_SLOTS}.")
    return number


def _identity_field(value, *, allow_zero=False):
    if type(value) is int:
        return value if value > 0 or (allow_zero and value == 0) else None
    if isinstance(value, str) and value.strip().casefold() not in {"", "none", "unknown", "null"}:
        return value.strip()
    return None


def _material(filament, color, vendor):
    color_value = _identity_field(color)
    if isinstance(color, list) and color:
        parts = tuple(_identity_field(part) for part in color)
        if None not in parts:
            color_value = parts
    return (_identity_field(filament), color_value, _identity_field(vendor, allow_zero=True))


def _extra_boxes(status):
    boxes = _mapping(status.get("box_extras")).get("boxes")
    return boxes[:FIRMWARE_SLOTS // SLOTS_PER_BOX] if isinstance(boxes, list) else []


def _prune_observed(value):
    if not isinstance(value, dict):
        return value
    values = {key: _prune_observed(item) for key, item in value.items()}
    return {key: item for key, item in values.items() if item not in (None, "", {}, [])}


def _slot_entries(values, visible):
    return {key: value for key, value in _mapping(values).items()
            if not re.fullmatch(r"slot[0-9]+", key) or key in visible}


def task_step_name(value):
    if isinstance(value, dict):
        value = next((value[key] for key in ("name", "step_name", "step", "kind", "command", "action")
                      if isinstance(value.get(key), str)), None)
    return value if isinstance(value, str) else None


@dataclass(frozen=True)
class BoxSlot:
    inserted: bool | None
    saved_material: tuple
    live_material: tuple
    online: bool | None
    intake_inserted: bool | None = None
    filament_inserted: bool | None = None
    runout_button: bool | None = None

    def sensor_report(self):
        return {
            "intake_inserted": self.intake_inserted,
            "filament_inserted": self.filament_inserted,
            "runout_button": self.runout_button,
        }


@dataclass(frozen=True)
class BoxState:
    slots: dict[int, BoxSlot]
    tool_slots: dict[int, int]
    active_slot: int | None
    selected_external: bool
    loaded_slot: int | None
    loaded_confirmed: bool
    external_feed: bool
    auto_refill: bool | None
    configured_backups: tuple[int, ...] | None

    @property
    def selected_slot(self):
        return self.tool_slots.get(0)

    @property
    def matching_backups(self):
        return tuple(number for number in self.slots if self.backup_problem(number) is None)

    def backup_problem(self, number):
        active, candidate = self.slots.get(self.active_slot), self.slots.get(number)
        if candidate is None:
            return "outside the detected QIDI Box slot range"
        if number == self.active_slot:
            return "is the active slot"
        if candidate.online is False:
            return "Box is offline"
        if candidate.inserted is not True:
            return "inserted filament is unconfirmed" if candidate.inserted is None else "slot is empty"
        if active is None or active.inserted is not True:
            return "the active spool could not be confirmed"
        pairs = [tuple((left, right) for left, right in zip(getattr(active, kind), getattr(candidate, kind))
                       if left is not None and right is not None) for kind in ("live_material", "saved_material")]
        if any(left != right for group in pairs for left, right in group):
            return "filament, color, or vendor differs"
        if not any(len(group) == len(MATERIAL_FIELDS) for group in pairs):
            return "filament, color, and vendor could not all be confirmed"
        return None

    def backup_comparison(self, number):
        problem = self.backup_problem(number)
        active, candidate = self.slots.get(self.active_slot), self.slots.get(number)
        reference = f"active {slot_label(self.active_slot)}" if active is not None else "unconfirmed active slot"
        lines = [f"{slot_label(number)} vs {reference} ({problem or 'matches'})"]
        if active is not None and candidate is not None and number != self.active_slot:
            for source in ("live", "saved"):
                left, right = (getattr(slot, f"{source}_material") for slot in (active, candidate))
                if any(value is not None for value in left + right):
                    fields = ", ".join(f"{key}={_json_value(a)} vs {key}={_json_value(b)}"
                                       for key, a, b in zip(MATERIAL_FIELDS, left, right))
                    lines.append(f"  {source} (active vs candidate) {fields}")
        return "\n".join(lines)


def parse_box_state(status):
    variables = _mapping(_mapping(status.get("save_variables")).get("variables"))
    controller = _mapping(status.get("multi_color_controller"))
    hardware = _mapping(controller.get("hardware"))
    connected = _switch(hardware.get("connected"))
    enabled = _switch(variables.get("enable_box", controller.get("enable_box")))
    if enabled is False or connected is False or (enabled is not True and connected is not True):
        return None

    count = hardware.get("box_count", controller.get("box_count"))
    if count is None:
        count = variables.get("box_count", 1)
    if type(count) is not int or not 1 <= count <= FIRMWARE_SLOTS // SLOTS_PER_BOX:
        return None
    extra_boxes = _extra_boxes(status)
    online_indices = [index + 1 for index, entry in enumerate(extra_boxes)
                      if _switch(_mapping(entry).get("is_online")) is True]
    limit = max([count, *online_indices]) * SLOTS_PER_BOX
    reported_slots = _mapping(controller.get("slots"))
    states = _mapping(reported_slots.get("states"))
    materials = _mapping(reported_slots.get("materials"))
    slots = {}
    for number in range(1, limit + 1):
        key = slot_name(number)
        box_index = (number - 1) // SLOTS_PER_BOX
        box_entry = _mapping(extra_boxes[box_index]) if box_index < len(extra_boxes) else {}
        online = _switch(box_entry.get("is_online"))
        if online is False:
            slots[number] = BoxSlot(None, (None,) * 3, (None,) * 3, online)
            continue
        state = states.get(key)
        stepper = _mapping(status.get(f"box_stepper {key}"))
        local_index = (number - 1) % SLOTS_PER_BOX
        intake, intake_observed = _slot_sensor(
            status, stepper, box_entry, f"box_inserted_{number - 1}", f"box_inserted_{local_index}")
        path, _ = _slot_sensor(
            status, stepper, box_entry, f"filament_inserted_{number - 1}", f"filament_inserted_{local_index}")
        sensor = _switch(stepper.get("runout_button"))
        inserted = state in (1, 2) if type(state) is int and state in (0, 1, 2) else None
        if intake_observed:
            inserted = intake
        elif inserted is not None and sensor is not None and inserted == sensor:
            inserted = None
        elif inserted is None:
            saved = variables.get(key)
            if sensor is not None:
                inserted = not sensor
            elif type(saved) is int and saved in (0, 1, 2):
                inserted = saved in (1, 2)
        raw = _mapping(materials.get(key))
        filament = raw.get("filament")
        if isinstance(filament, dict):
            filament = filament.get("filament") or filament.get("type")
        live = _material(filament, raw.get("color"), raw.get("vendor"))
        info = box_entry.get("filament_info")
        if not raw and isinstance(info, list) and local_index < len(info):
            info = _mapping(info[local_index])
            live = _material(info.get("filament_str"), info.get("color_rgb_str"), info.get("vendor_str"))
        slots[number] = BoxSlot(
            inserted,
            _material(variables.get(f"filament_{key}"), variables.get(f"color_{key}"),
                      variables.get(f"vendor_{key}")),
            live,
            online, intake, path, sensor,
        )

    tool_slots = {}
    for index in range(FIRMWARE_SLOTS):
        number = slot_number(variables.get(f"value_t{index}"), limit)
        if number is not None:
            tool_slots[index] = number

    extras = _mapping(status.get("box_extras"))
    native_loaded = extras.get("loaded_slot")
    if native_loaded is None:
        native_loaded = reported_slots.get("last_loaded")
    loaded = native_loaded if native_loaded is not None else variables.get("last_load_slot")
    loaded_slot = slot_number(loaded, limit)
    active_slot = tool_slots.get(0) if "value_t0" in variables else loaded_slot
    configured = variables.get(BACKUP_VARIABLE, [])
    backups = None
    if isinstance(configured, (list, tuple)):
        parsed = tuple(slot_number(value) for value in configured)
        if None not in parsed and len(set(parsed)) == len(parsed):
            backups = parsed
    return BoxState(
        slots, tool_slots, active_slot, variables.get("value_t0") == "slot16",
        loaded_slot, native_loaded is not None, loaded == "slot16",
        _switch(variables.get("auto_reload_detect", controller.get("auto_reload_detect"))), backups,
    )


def _json_value(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True)


@dataclass(frozen=True)
class BoxSnapshot:
    status: dict
    box: BoxState | None
    eventtime: float | None

    def value(self, field):
        value = self.status
        for name in field.split("."):
            if isinstance(value, list) and name.isdecimal() and int(name) < len(value):
                value = value[int(name)]
            else:
                value = _mapping(value).get(name)
        return value

    def task_fields(self):
        raw = _mapping(self.value("multi_color_controller.task"))
        fields = {}
        for key, aliases in TASK_ALIASES.items():
            for name in aliases:
                if raw.get(name) is not None:
                    fields[key] = (f"multi_color_controller.task.{name}", raw[name])
                    break
        return fields

    def blockers(self, *, idle=True):
        issues = []

        def block(field, reason):
            issues.append({"field": field, "value": self.value(field), "reason": reason})

        if self.box is None:
            enable_field = "save_variables.variables.enable_box"
            if self.value(enable_field) is None and self.value("multi_color_controller.enable_box") is not None:
                enable_field = "multi_color_controller.enable_box"
            connected_field = "multi_color_controller.hardware.connected"
            enabled, connected = _switch(self.value(enable_field)), _switch(self.value(connected_field))
            if enabled is False or (enabled is None and connected is not True):
                block(enable_field, "Box enablement could not be confirmed")
            if connected is False or (connected is None and enabled is not True):
                block(connected_field, "Box connection could not be confirmed")
            if not issues:
                count_field = "multi_color_controller.hardware.box_count"
                if "box_count" not in _mapping(self.value("multi_color_controller.hardware")):
                    count_field = ("multi_color_controller.box_count" if self.value("multi_color_controller.box_count") is not None
                                   else "save_variables.variables.box_count")
                block(count_field, "connected Box count is invalid")
        else:
            boxes = _extra_boxes(self.status)
            if boxes and all(_switch(_mapping(entry).get("is_online")) is False for entry in boxes):
                for index in range(len(boxes)):
                    block(f"box_extras.boxes.{index}.is_online", "all detected Box units report offline")

        if idle:
            if self.value("webhooks.state") != "ready":
                block("webhooks.state", "expected Klipper to be ready")
            if self.value("print_stats.state") not in ("standby", "complete", "cancelled"):
                block("print_stats.state", "expected standby, complete, or cancelled")
            if self.value("virtual_sdcard.is_active") is not False:
                block("virtual_sdcard.is_active", "expected an inactive virtual SD card")
            main_status = self.value("print_stats_manager.main_status")
            if main_status is not None and main_status != "ready":
                block("print_stats_manager.main_status", "printer is still in a firmware operation")

        if _switch(self.value("multi_color_controller.system.ready")) is False:
            block("multi_color_controller.system.ready", "Box controller reports it is not ready")
        for controller in ("multi_color_controller", "box_extras"):
            operation = f"{controller}.operation"
            if self.value(f"{operation}.operate_state") not in (None, 0):
                block(f"{operation}.operate_state", "Box operation is still active")
            if self.value(f"{operation}.is_waiting_user"):
                block(f"{operation}.is_waiting_user", "Box is waiting for operator input")
            if self.value(f"{operation}.error") not in (None, 0, "", {}, []):
                block(f"{operation}.error", "Box operation reports a fault")
        if self.value("box_extras.is_tool_change"):
            block("box_extras.is_tool_change", "Box tool change is still active")
        if self.value("box_extras.box_button_state"):
            block("box_extras.box_button_state", "Box reports an active operation")
        task = self.task_fields()
        if queue := task.get("current_queue"):
            if queue[1]:
                block(queue[0], "Box task queue is still running")
        if paused := task.get("is_paused"):
            if _switch(paused[1]) is True:
                block(paused[0], "Box task is paused")
        if step := task.get("current_step"):
            name = task_step_name(step[1])
            # A named Box operation is evidence of activity. Step indices can outlive the queue.
            if name and name.strip().upper().startswith("BOX_") and name.strip().upper() not in {
                "BOX_IDLE", "BOX_NONE", "BOX_READY", "BOX_DONE", "BOX_END", "BOX_COMPLETE", "BOX_FINISHED",
            }:
                block(step[0], "Box task is executing a step")
        return issues

    def context(self):
        return {**{field: self.value(field) for field in CONTEXT_FIELDS}, **dict(self.task_fields().values())}

    def details(self, blockers):
        lines = [f"  {issue['field']} = {_json_value(issue['value'])} ({issue['reason']})" for issue in blockers]
        observed = self.context()
        for issue in blockers:
            observed.pop(issue["field"], None)
        lines.extend(f"  {field} = {_json_value(value)}" for field, value in observed.items() if value is not None)
        return "\n".join(lines)

    def require_ready(self, *, idle, action) -> BoxState:
        blockers = self.blockers(idle=idle)
        if self.box is None or blockers:
            raise JobError(f"QIDI Box {action} blocked.\n{self.details(blockers)}\n"
                           "Run qidi box --json to inspect the current state.")
        return self.box

    def for_inspection(self) -> BoxState:
        # Existing read-only commands can still show a connected Box during movement.
        return self.box if self.box is not None else self.require_ready(idle=False, action="inspection")

    def observed(self):
        box = self.box
        visible = {slot_name(index) for index, slot in box.slots.items()
                   if slot.online is not False and slot.inserted is not False} if box else set()
        sensor_slots = {slot_name(index) for index, slot in box.slots.items()
                        if slot.online is not False and (slot_name(index) in visible
                                                       or slot.filament_inserted is True)} if box else set()
        if box and (box.external_feed or box.selected_external):
            visible.add("slot16")
        observed = {name: _mapping(self.status[name]).copy() for name in DIAGNOSTIC_OBJECTS if name in self.status}
        for name in tuple(observed):
            if name.startswith("box_stepper "):
                if name.removeprefix("box_stepper ") not in sensor_slots:
                    del observed[name]
            elif (key := name.removeprefix("filament_switch_sensor ")) in SLOT_SENSOR_KEYS:
                if f"slot{key.rsplit('_', 1)[1]}" not in sensor_slots:
                    del observed[name]
        controller = observed.get("multi_color_controller", {})
        controller.pop("task", None)
        if raw_slots := _mapping(controller.get("slots")):
            controller["slots"] = _slot_entries(raw_slots, visible)
            for group in ("states", "materials"):
                if group in raw_slots:
                    controller["slots"][group] = _slot_entries(raw_slots[group], visible)
        extras = observed.get("box_extras", {})
        for key in SLOT_SENSOR_KEYS:
            if f"slot{key.rsplit('_', 1)[1]}" not in sensor_slots:
                extras.pop(key, None)
        if "filament_info" in extras and isinstance(extras["filament_info"], dict):
            extras["filament_info"] = _slot_entries(extras["filament_info"], visible)
        if isinstance(extras.get("boxes"), list):
            extras["boxes"] = []
            for index, entry in enumerate(_extra_boxes(self.status)):
                entry = _mapping(entry)
                if not entry or not box or _switch(entry.get("is_online")) is False:
                    continue
                entry = entry.copy()
                for field in ("filament_info", "slots"):
                    if isinstance(entry.get(field), list):
                        entry[field] = {name: info for offset, info in enumerate(entry[field][:SLOTS_PER_BOX])
                                        if (name := slot_name(index * SLOTS_PER_BOX + offset + 1)) in visible}
                for offset in range(SLOTS_PER_BOX):
                    if slot_name(index * SLOTS_PER_BOX + offset + 1) not in sensor_slots:
                        entry.pop(f"box_inserted_{offset}", None)
                        entry.pop(f"filament_inserted_{offset}", None)
                entry = _prune_observed(entry)
                if entry:
                    if "box_id" not in entry:
                        entry["box_index"] = index
                    extras["boxes"].append(entry)
        variables = _mapping(self.value("save_variables.variables"))
        retained = {"enable_box", "box_count", "auto_reload_detect", "last_load_slot", "slot_sync", BACKUP_VARIABLE}
        retained.update(f"value_t{index}" for index in range(FIRMWARE_SLOTS))
        for name in visible:
            retained.update((name, f"filament_{name}", f"color_{name}", f"vendor_{name}"))
        if "save_variables" in observed:
            observed["save_variables"] = {"variables": {key: value for key, value in variables.items() if key in retained}}
        return _prune_observed(observed)

    def report(self):
        box = self.box
        slots = []
        if box:
            for number, slot in box.slots.items():
                entry = {"physical_slot": number, "name": slot_name(number), "inserted": slot.inserted,
                         "live_material": dict(zip(MATERIAL_FIELDS, slot.live_material)),
                         "saved_material": dict(zip(MATERIAL_FIELDS, slot.saved_material)), **slot.sensor_report()}
                if slot.online is not None:
                    entry["online"] = slot.online
                slots.append(entry)
        blockers = self.blockers()
        return {
            "eventtime": self.eventtime,
            "available": box is not None, "ready": not blockers, "blockers": blockers, "slots": slots,
            "active_slot": box.active_slot if box else None, "selected_slot": box.selected_slot if box else None,
            "selected_external": box.selected_external if box else None,
            "tool_slots": {f"T{index}": number for index, number in box.tool_slots.items()} if box else {},
            "loaded_slot": box.loaded_slot if box else None, "loaded_confirmed": box.loaded_confirmed if box else None,
            "toolhead_filament_detected": _switch(self.value(f"{TOOLHEAD_SENSOR}.filament_detected")),
            "external_feed": box.external_feed if box else None,
            "auto_refill": box.auto_refill if box else _switch(self.value("save_variables.variables.auto_reload_detect")),
            "matching_backups": box.matching_backups if box else (),
            "configured_backups": box.configured_backups if box else None,
            "task": {key: value for key, (_, value) in self.task_fields().items()},
            "observed": self.observed(),
        }


def read_box_snapshot(printer, *, extra_objects=None):
    objects = DIAGNOSTIC_OBJECTS.copy()
    for name, fields in (extra_objects or {}).items():
        objects[name] = list(dict.fromkeys((*objects.get(name, ()), *fields)))
    result = printer.call("moonraker_objects_query", {"objects": objects}, timeout=8)
    status = _mapping(result).get("status")
    if not isinstance(status, dict):
        raise JobError("Moonraker did not return QIDI Box status.")
    return BoxSnapshot(status, parse_box_state(status), result.get("eventtime"))


def write_box_and_verify(printer, script, purpose, expected, *, timeout=15) -> BoxState:
    response_error = None
    try:
        result = printer.call("moonraker_gcode_script", {"script": script}, timeout=timeout)
        if _mapping(result).get("ok") is not True:
            response_error = f"Moonraker did not acknowledge the write (ok = {_json_value(_mapping(result).get('ok'))})."
    except (JobError, OSError) as error:
        response_error = str(error)
    try:
        snapshot = read_box_snapshot(printer)
    except (JobError, OSError) as error:
        wanted = ", ".join(f"{field} = {_json_value(value)}" for field, value in expected.items())
        response = f"{response_error} " if response_error else ""
        raise JobError(f"Could not confirm {purpose}. Expected {wanted}. {response}Readback unavailable: {error}\n"
                       "Run qidi box --json and check printer status before retrying.") from error

    comparisons = []
    verified = True
    for field, target in expected.items():
        value = snapshot.value(field)
        if field == "save_variables.variables.auto_reload_detect":
            matches = _switch(value) is bool(target)
        else:
            matches = value == target
        verified = verified and matches
        comparisons.append(f"  {field}: expected {_json_value(target)}, observed {_json_value(value)}")
    blockers = snapshot.blockers()
    if snapshot.box is None or response_error or not verified or blockers:
        lines = [f"Could not confirm {purpose}."]
        if response_error:
            lines.append(response_error)
        lines.extend(comparisons)
        lines.append(snapshot.details(blockers))
        lines.append("Run qidi box --json and check printer status before retrying.")
        raise JobError("\n".join(lines))
    return snapshot.box


def save_variable(name, value):
    return f'SAVE_VARIABLE VARIABLE={name} VALUE="{value!r}"'


def match_slot_metadata(printer, snapshot, target, source):
    if snapshot.value("print_stats.state") != "standby":
        raise JobError(f"Slot metadata alignment requires print_stats.state = standby. "
                       f"Observed {_json_value(snapshot.value('print_stats.state'))}.")
    if target == source:
        raise JobError("Choose different source and target slots for metadata alignment.")
    box = snapshot.require_ready(idle=True, action="slot metadata alignment")
    require_inserted(box, target)
    require_inserted(box, source)
    original, replacement = box.slots[target], box.slots[source]
    if any(a is not None and b is not None and a != b for a, b in zip(original.live_material, replacement.live_material)):
        raise JobError(f"{slot_label(target)} and {slot_label(source)} report different live spool metadata. "
                       "Check the physical spools and the Box material settings before copying saved values.")
    if any(type(value) is not int for value in replacement.saved_material):
        raise JobError(f"{slot_label(source)} needs verified saved filament, color, and vendor catalog IDs.")
    variables = {f"{field}_{slot_name(target)}": value for field, value in zip(MATERIAL_FIELDS, replacement.saved_material)}
    updates = [save_variable(key, value) for key, value in variables.items()
               if snapshot.value(f"save_variables.variables.{key}") != value]
    if not updates:
        return box
    expected = {f"save_variables.variables.{key}": value for key, value in variables.items()}
    expected["print_stats.state"] = "standby"
    return write_box_and_verify(printer, "\n".join(updates), f"saved metadata for {slot_label(target)}", expected)


def require_inserted(box, number):
    if number not in box.slots:
        raise JobError(f"Physical slot {number} is outside the connected QIDI Box range 1–{len(box.slots)}.")
    if box.slots[number].online is False:
        raise JobError(f"{slot_label(number)} is on an offline QIDI Box.")
    if box.slots[number].inserted is not True:
        raise JobError(f"Could not confirm inserted filament in {slot_label(number)}.")


def require_backups(box, numbers):
    failures = [box.backup_comparison(number) for number in numbers if box.backup_problem(number) is not None]
    if failures:
        raise JobError("Backup compatibility check failed.\n" + "\n".join(failures))


@dataclass(frozen=True)
class BoxRequirements:
    slot: int | None = None
    backups: tuple[int, ...] = ()
    refill: bool = False

    def __bool__(self):
        return self.slot is not None or bool(self.backups) or self.refill


def add_preflight_options(parser):
    parser.add_argument("--require-slot", type=physical_slot, metavar="SLOT",
                        help="Require the selected T0 route to the inserted physical Box slot.")
    parser.add_argument("--require-backup", type=physical_slot, action="append", metavar="SLOT",
                        help="Require this inserted slot to match the active spool. Repeatable.")
    parser.add_argument("--require-refill", action="store_true",
                        help="Require Auto-Refill ON and at least one matching inserted backup slot.")


def box_requirements(args):
    return BoxRequirements(
        getattr(args, "require_slot", None),
        tuple(getattr(args, "require_backup", None) or ()),
        getattr(args, "require_refill", False),
    )


def require_box_preflight(printer, requirements, *, starting=False):
    if not requirements:
        return None
    try:
        snapshot = read_box_snapshot(printer)
        box = snapshot.require_ready(idle=starting, action="preflight")
        if requirements.slot is not None:
            require_inserted(box, requirements.slot)
            if box.selected_slot != requirements.slot:
                actual = slot_label(box.selected_slot) if box.selected_slot else "unconfirmed"
                raise JobError(f"T0 route is {actual}. Expected {slot_label(requirements.slot)}.")
        if requirements.backups or requirements.refill:
            if box.active_slot is None:
                raise JobError("Could not confirm an active Box slot for backup matching.")
            require_inserted(box, box.active_slot)
        require_backups(box, requirements.backups)
        if requirements.refill:
            if box.auto_refill is not True:
                raise JobError("Box Auto-Refill must be confirmed ON.")
            if box.configured_backups is None:
                raise JobError("Saved backup preferences are invalid. Use qidi backup --clear to reset them.")
            matches = box.matching_backups
            if box.configured_backups:
                matches = tuple(number for number in matches if number in box.configured_backups)
            if not matches:
                candidates = box.configured_backups or [number for number, slot in box.slots.items()
                                                        if number != box.active_slot and slot.inserted is True]
                details = [box.backup_comparison(number) for number in candidates]
                raise JobError("\n".join([
                    "No eligible inserted backup matches the active spool's filament, color, and vendor.", *details,
                ]))
    except (JobError, OSError) as error:
        raise JobError(f"QIDI Box preflight failed. {error}") from error
    return box
