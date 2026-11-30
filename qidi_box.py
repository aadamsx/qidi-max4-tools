"""QIDI Box inventory, routing, and optional print preflight checks."""

import argparse
from dataclasses import dataclass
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
MUTATION_OBJECTS = {
    **BOX_OBJECTS,
    "webhooks": ["state"],
    "print_stats": ["state"],
    "virtual_sdcard": ["is_active"],
}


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
    ready: bool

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
        _switch(_mapping(controller.get("system")).get("ready")) is not False,
    )


def read_box(printer, *, mutation=False):
    objects = MUTATION_OBJECTS if mutation else BOX_OBJECTS
    result = printer.call("moonraker_objects_query", {"objects": objects}, timeout=8)
    status = _mapping(result).get("status")
    if not isinstance(status, dict):
        raise JobError("Moonraker did not return QIDI Box status.")
    box = parse_box_state(status)
    if box is None:
        raise JobError("Could not confirm an enabled, connected QIDI Box and its slot count.")
    if not box.ready:
        raise JobError("The QIDI Box reports it is not ready.")
    operation = _mapping(_mapping(status.get("multi_color_controller")).get("operation"))
    if operation.get("error") not in (None, 0, ""):
        raise JobError("The QIDI Box reports an operation error. Check printer status.")
    if mutation:
        require_idle(status, operation)
    return box


def require_idle(status, operation):
    job = _mapping(status.get("print_stats")).get("state")
    if (_mapping(status.get("webhooks")).get("state") != "ready"
            or job not in ("standby", "complete", "cancelled")
            or _mapping(status.get("virtual_sdcard")).get("is_active") is not False
            or operation.get("operate_state", 0) != 0 or operation.get("is_waiting_user")):
        raise JobError("The printer and QIDI Box must be idle and ready before changing Box settings.")


def send_box_script(printer, script, purpose, *, timeout=15):
    try:
        result = printer.call("moonraker_gcode_script", {"script": script}, timeout=timeout)
    except (JobError, OSError) as error:
        raise JobError(f"Could not confirm {purpose}. Check printer status before retrying. {error}") from error
    if _mapping(result).get("ok") is not True:
        raise JobError(f"Moonraker did not acknowledge {purpose}. Check printer status before retrying.")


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


def require_box_preflight(printer, requirements):
    if not requirements:
        return None
    try:
        box = read_box(printer)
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
