"""Inspect and exclude registered objects in the current Klipper print."""

from dataclasses import dataclass
import math
import shlex
import time

from qidi_box import JobError


ACTIVE_STATES = ("printing", "paused")
OBJECT_FIELDS = {
    "print_stats": ["filename", "state", "total_duration"],
    "webhooks": ["state"],
    "exclude_object": ["objects", "excluded_objects", "current_object"],
}
READBACK_ATTEMPTS = 9
READBACK_INTERVAL = 0.5


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _point(value):
    return isinstance(value, (list, tuple)) and len(value) == 2 and all(map(_finite, value))


def _geometry(obj):
    polygon = obj.get("polygon")
    if isinstance(polygon, list) and polygon and all(map(_point, polygon)):
        minima = [min(axis) for axis in zip(*polygon)]
        maxima = [max(axis) for axis in zip(*polygon)]
        size = [hi - lo for lo, hi in zip(minima, maxima)]
        if all(map(_finite, size)):
            return [lo + span / 2 for lo, span in zip(minima, size)], size
    center = obj.get("center")
    return (center if _point(center) else None), None


@dataclass(frozen=True)
class ObjectSnapshot:
    filename: str
    state: str
    klipper_state: str | None
    started_at: float | None
    names: tuple[str, ...]
    objects: list[dict]
    excluded_objects: list[str]
    current_object: str | None

    def report(self):
        rows = []
        for index, obj in enumerate(self.objects, 1):
            name = obj["name"]
            if name in self.excluded_objects:
                status = "excluded"
            elif name == self.current_object:
                status = "current"
            else:
                status = "active"
            center, size = _geometry(obj)
            rows.append({"index": index, "name": name, "status": status, "center_mm": center, "size_mm": size})
        return {
            "job": {"filename": self.filename, "state": self.state},
            "objects": rows,
            "excluded_objects": self.excluded_objects,
            "current_object": self.current_object,
        }


def read_objects(printer):
    reply = printer.call("moonraker_objects_query", {"objects": OBJECT_FIELDS}, timeout=8)
    status = reply.get("status")
    if not isinstance(status, dict):
        raise JobError("Moonraker did not return printer status.")
    job = status.get("print_stats")
    if not isinstance(job, dict):
        raise JobError("Moonraker did not return print_stats for the active job.")
    state = job.get("state")
    if state not in ACTIVE_STATES:
        raise JobError(f"Object inspection and exclusion require an active or paused print. Observed state={state!r}.")
    filename = job.get("filename")
    if not isinstance(filename, str) or not filename:
        raise JobError("Moonraker did not report an active print filename.")
    registry = status.get("exclude_object")
    if registry is None:
        raise JobError("Klipper did not report exclude_object. Check that [exclude_object] is enabled.")
    if not isinstance(registry, dict) or not isinstance(objects := registry.get("objects"), list):
        raise JobError("Klipper returned an invalid exclude_object registry.")
    if not objects:
        raise JobError("No objects are registered in the current G-code. Check slicer object labeling.")
    if not all(isinstance(obj, dict) and isinstance(obj.get("name"), str) and obj["name"] for obj in objects):
        raise JobError("Klipper returned an object without a valid name.")
    names = tuple(obj["name"] for obj in objects)
    if len(set(names)) != len(names):
        raise JobError("Klipper reported duplicate object names. Object selection requires unique labels.")
    excluded = registry.get("excluded_objects")
    current = registry.get("current_object")
    if not isinstance(excluded, list) or not all(isinstance(name, str) for name in excluded):
        raise JobError("Klipper did not report a valid exclude_object.excluded_objects list.")
    if current is not None and not isinstance(current, str):
        raise JobError("Klipper returned an invalid exclude_object.current_object value.")
    webhooks = status.get("webhooks")
    klipper_state = webhooks.get("state") if isinstance(webhooks, dict) else None
    eventtime, duration = reply.get("eventtime"), job.get("total_duration")
    started_at = eventtime - duration if _finite(eventtime) and _finite(duration) and duration >= 0 else None
    return ObjectSnapshot(filename, state, klipper_state, started_at, names, objects, excluded, current)


def show_objects(snapshot):
    report = snapshot.report()
    print(f"Job {snapshot.filename!r} ({snapshot.state})")
    rows = report["objects"]
    labels = [row["name"] if row["name"].isprintable() else ascii(row["name"]) for row in rows]
    name_width = max(len("Object"), max(map(len, labels)))
    print(f"{'#':>3}  {'Object':<{name_width}}  {'Status':<8}  {'Center XY (mm)':<22}  Size XY (mm)")
    for row, label in zip(rows, labels):
        center = " / ".join(f"{point:.2f}" for point in row["center_mm"]) if row["center_mm"] is not None else "—"
        size = " × ".join(f"{span:.2f}" for span in row["size_mm"]) if row["size_mm"] is not None else "—"
        print(f"{row['index']:>3}  {label:<{name_width}}  {row['status']:<8}  {center:<22}  {size}")


def _select(snapshot, target, mode):
    by_name = target if mode != "index" and target in snapshot.names else None
    by_index = None
    digits = target.lstrip("0")
    if mode != "name" and target.isascii() and target.isdecimal() and len(digits) <= len(str(len(snapshot.names))):
        index = int(digits or "0")
        if 1 <= index <= len(snapshot.names):
            by_index = snapshot.names[index - 1]
    if by_name is not None and by_index is not None and by_name != by_index:
        raise JobError(f"Ambiguous object selector {target!r}. Use --name for the exact label or --index for the numbered entry.")
    if selected := by_name or by_index:
        return selected
    raise JobError(f"No object matches {target!r}. Use an exact name or 1-based index from qidi objects.")


def _same_print(before, after):
    # For an active Klipper job, total_duration includes paused time.
    return before.filename == after.filename and (
        before.started_at is None or after.started_at is None
        or abs(after.started_at - before.started_at) <= 1.0
    )


def _require_excludable(snapshot, name):
    if name in snapshot.excluded_objects:
        raise JobError(f"Object {name!r} is already excluded from {snapshot.filename!r}.")
    if snapshot.klipper_state != "ready":
        raise JobError(f"Klipper must be ready to exclude an object. Observed webhooks.state={snapshot.klipper_state!r}.")


def exclude_object(printer, before, target, *, mode=None):
    name = _select(before, target, mode)
    _require_excludable(before, name)
    if not name.isprintable() or any(char in name for char in "#;"):
        raise JobError(f"Object {name!r} contains a control character or G-code comment delimiter, so it cannot be sent safely.")

    latest = read_objects(printer)
    if not _same_print(before, latest) or _select(latest, target, mode) != name:
        raise JobError("The active print or selected object changed. Run qidi objects before choosing again.")
    _require_excludable(latest, name)

    # Klipper's extended G-code parser accepts shell-style quoting for one value.
    request_error = None
    try:
        result = printer.call("moonraker_gcode_script", {"script": f"EXCLUDE_OBJECT NAME={shlex.quote(name)}"}, timeout=10)
        if result.get("ok") is not True:
            request_error = "Moonraker did not acknowledge the command."
    except (JobError, OSError) as error:
        request_error = str(error)

    detail = "Klipper has not listed it as excluded."
    for attempt in range(READBACK_ATTEMPTS):
        if attempt:
            time.sleep(READBACK_INTERVAL)
        try:
            after = read_objects(printer)
        except (JobError, OSError) as error:
            detail = f"Readback unavailable: {error}"
            continue
        if not _same_print(latest, after):
            detail = f"The active print changed during readback (now {after.filename!r})."
            break
        if after.klipper_state != "ready" or name not in after.names:
            detail = f"Klipper readiness or object registration changed for {before.filename!r}."
            break
        if name in after.excluded_objects:
            return name, after
        detail = "Klipper has not listed it as excluded."

    request_note = f" {request_error}" if request_error else ""
    raise JobError(f"Could not confirm exclusion of {name!r} from {before.filename!r}. {detail}{request_note}\n"
                   "Run qidi objects before trying again.")
