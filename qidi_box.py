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
BOX_OBJECTS = {
    "save_variables": ["variables"],
    "multi_color_controller": ["hardware", "operation", "slots", "system"],
    **{f"box_stepper slot{i}": ["runout_button"] for i in range(FIRMWARE_SLOTS)},
}
DIAGNOSTIC_OBJECTS = {
    **BOX_OBJECTS,
    "multi_color_controller": [*BOX_OBJECTS["multi_color_controller"], "task"],
    "box_extras": ["is_tool_change", "box_button_state", "operation", "box_warning_info", "boxes", "filament_info"],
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
    "multi_color_controller.task.queue", "multi_color_controller.task.step", "multi_color_controller.task.flow_id",
    "box_extras.is_tool_change", "box_extras.box_button_state", "box_extras.operation.operate_state",
    "box_extras.box_warning_info",
)


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _switch(value):
    return bool(value) if type(value) in (int, bool) and value in (0, 1) else None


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


@dataclass(frozen=True)
class BoxSlot:
    inserted: bool | None
    saved_material: tuple
    live_material: tuple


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
        active = self.slots.get(self.active_slot)
        if active is None or active.inserted is not True:
            return ()
        matches = []
        for number, candidate in self.slots.items():
            if number == self.active_slot or candidate.inserted is not True:
                continue
            saved = tuple((left, right) for left, right in zip(active.saved_material, candidate.saved_material)
                          if left is not None and right is not None)
            live = tuple((left, right) for left, right in zip(active.live_material, candidate.live_material)
                         if left is not None and right is not None)
            if (len(saved) == 3 or len(live) == 3) and all(left == right for left, right in saved + live):
                matches.append(number)
        return tuple(matches)


def parse_box_state(status):
    variables = _mapping(_mapping(status.get("save_variables")).get("variables"))
    controller = _mapping(status.get("multi_color_controller"))
    hardware = _mapping(controller.get("hardware"))
    connected = _switch(hardware.get("connected"))
    enabled = _switch(variables.get("enable_box"))
    if enabled is False or connected is False or (enabled is not True and connected is not True):
        return None

    count = hardware.get("box_count", variables.get("box_count", 1))
    if type(count) is not int or not 1 <= count <= FIRMWARE_SLOTS // SLOTS_PER_BOX:
        return None
    limit = count * SLOTS_PER_BOX
    reported_slots = _mapping(controller.get("slots"))
    states = _mapping(reported_slots.get("states"))
    materials = _mapping(reported_slots.get("materials"))
    slots = {}
    for number in range(1, limit + 1):
        key = slot_name(number)
        state = states.get(key)
        sensor = _switch(_mapping(status.get(f"box_stepper {key}")).get("runout_button"))
        inserted = state in (1, 2) if type(state) is int and state in (0, 1, 2) else None
        if inserted is not None and sensor is not None and inserted == sensor:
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
        slots[number] = BoxSlot(
            inserted,
            _material(variables.get(f"filament_{key}"), variables.get(f"color_{key}"),
                      variables.get(f"vendor_{key}")),
            _material(filament, raw.get("color"), raw.get("vendor")),
        )

    tool_slots = {}
    for index in range(FIRMWARE_SLOTS):
        number = slot_number(variables.get(f"value_t{index}"), limit)
        if number is not None:
            tool_slots[index] = number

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
        _switch(variables.get("auto_reload_detect")), backups,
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
            value = _mapping(value).get(name)
        return value

    def blockers(self, *, idle=True):
        issues = []

        def block(field, reason):
            issues.append({"field": field, "value": self.value(field), "reason": reason})

        if self.box is None:
            enable_field = "save_variables.variables.enable_box"
            connected_field = "multi_color_controller.hardware.connected"
            enabled, connected = _switch(self.value(enable_field)), _switch(self.value(connected_field))
            if enabled is False or (enabled is None and connected is not True):
                block(enable_field, "Box enablement could not be confirmed")
            if connected is False or (connected is None and enabled is not True):
                block(connected_field, "Box connection could not be confirmed")
            if not issues:
                count_field = "multi_color_controller.hardware.box_count"
                if "box_count" not in _mapping(self.value("multi_color_controller.hardware")):
                    count_field = "save_variables.variables.box_count"
                block(count_field, "connected Box count is invalid")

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
        if self.value("multi_color_controller.task.queue"):
            block("multi_color_controller.task.queue", "Box task queue is still running")
        return issues

    def context(self):
        return {field: self.value(field) for field in CONTEXT_FIELDS}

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

    def report(self):
        box = self.box
        observed = {name: self.status[name] for name in DIAGNOSTIC_OBJECTS if name in self.status}
        variables = _mapping(self.value("save_variables.variables"))
        retained = {"enable_box", "box_count", "auto_reload_detect", "last_load_slot", "slot_sync", BACKUP_VARIABLE}
        for index in range(FIRMWARE_SLOTS):
            name = slot_name(index + 1)
            retained.update((name, f"filament_{name}", f"color_{name}", f"vendor_{name}", f"value_t{index}"))
        if "save_variables" in observed:
            observed["save_variables"] = {"variables": {key: value for key, value in variables.items() if key in retained}}
        slots = []
        if box:
            for number, slot in box.slots.items():
                keys = ("filament", "color", "vendor")
                slots.append({"physical_slot": number, "name": slot_name(number), "inserted": slot.inserted,
                              "live_material": dict(zip(keys, slot.live_material)),
                              "saved_material": dict(zip(keys, slot.saved_material))})
        blockers = self.blockers()
        return {
            "eventtime": self.eventtime,
            "available": box is not None, "ready": not blockers, "blockers": blockers, "slots": slots,
            "active_slot": box.active_slot if box else None, "selected_slot": box.selected_slot if box else None,
            "selected_external": box.selected_external if box else None,
            "tool_slots": {f"T{index}": number for index, number in box.tool_slots.items()} if box else {},
            "loaded_slot": box.loaded_slot if box else None, "loaded_confirmed": box.loaded_confirmed if box else None,
            "external_feed": box.external_feed if box else None,
            "auto_refill": _switch(variables.get("auto_reload_detect")),
            "matching_backups": box.matching_backups if box else (),
            "configured_backups": box.configured_backups if box else None,
            "observed": observed,
        }


def read_box_snapshot(printer):
    result = printer.call("moonraker_objects_query", {"objects": DIAGNOSTIC_OBJECTS}, timeout=8)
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


def require_inserted(box, number):
    if number not in box.slots:
        raise JobError(f"Physical slot {number} is outside the connected QIDI Box range 1–{len(box.slots)}.")
    if box.slots[number].inserted is not True:
        raise JobError(f"Could not confirm inserted filament in {slot_label(number)}.")


def require_backups(box, numbers):
    for number in numbers:
        require_inserted(box, number)
        if number not in box.matching_backups:
            raise JobError(
                f"{slot_label(number)} does not match the selected spool's filament, color, and vendor "
                "or is the active slot."
            )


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
                raise JobError("No eligible inserted backup matches the active spool's filament, color, and vendor.")
    except (JobError, OSError) as error:
        raise JobError(f"QIDI Box preflight failed. {error}") from error
    return box
