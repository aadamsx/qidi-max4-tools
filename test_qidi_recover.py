"""Offline recovery checks with small, synthetic 3MF plates."""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from auto_slice import model_count
import qidi
from qidi_box import JobError
from qidi_recover import (
    CORE, MODEL, MODEL_SETTINGS, PRODUCTION, SLICE_INFO, Exclusions, read_exclusions, recover_plate,
)


JOB = "brackets-demo.gcode"
LABEL = "RIGHT_BRACKET_ID_1_COPY_0"
TRANSLATE = "1 0 0 0 1 0 0 0 1"
FACES = ((0, 2, 1), (0, 3, 2), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
         (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7), (4, 5, 6), (4, 6, 7))


def _box(resources, object_id, name):
    obj = ET.SubElement(resources, "object", id=object_id, name=name, type="model")
    mesh = ET.SubElement(obj, "mesh")
    vertices = ET.SubElement(mesh, "vertices")
    for z in (0, 5):
        for x, y in ((0, 0), (20, 0), (20, 12), (0, 12)):
            ET.SubElement(vertices, "vertex", x=str(x), y=str(y), z=str(z))
    triangles = ET.SubElement(mesh, "triangles")
    for a, b, c in FACES:
        ET.SubElement(triangles, "triangle", v1=str(a), v2=str(b), v3=str(c))
    return obj


def write_demo_plate(path, *, duplicate=False, include_slice_labels=False, modifier=False):
    model = ET.Element("model", xmlns=CORE, unit="millimeter")
    resources = ET.SubElement(model, "resources")
    build = ET.SubElement(model, "build")
    _box(resources, "1", "Left bracket")
    ET.SubElement(build, "item", objectid="1", transform=f"{TRANSLATE} 33 39 0")

    component_model = ET.Element("model", xmlns=CORE, unit="millimeter")
    _box(ET.SubElement(component_model, "resources"), "10", "component geometry")
    obj = ET.SubElement(resources, "object", id="2", type="model")
    components = ET.SubElement(obj, "components")
    ET.SubElement(components, "component", {
        "objectid": "10", f"{{{PRODUCTION}}}path": "/3D/Objects/part.model", "transform": f"{TRANSLATE} 1 2 3",
    })
    ET.SubElement(build, "item", objectid="2", transform=f"{TRANSLATE} 300 100 -3")
    if duplicate:
        ET.SubElement(build, "item", objectid="2", transform=f"{TRANSLATE} 200 100 -3")

    config = ET.Element("config")
    obj = ET.SubElement(config, "object", id="2")
    ET.SubElement(obj, "metadata", key="name", value="Right bracket")
    ET.SubElement(obj, "part", id="10", subtype="modifier_part" if modifier else "normal_part")
    plate = ET.SubElement(config, "plate")
    instances = [("1", "0", "91"), ("2", "0", "92")]
    if duplicate:
        instances.append(("2", "1", "93"))
    for object_id, instance_id, identify_id in instances:
        instance = ET.SubElement(plate, "model_instance")
        for key, value in (("object_id", object_id), ("instance_id", instance_id), ("identify_id", identify_id)):
            ET.SubElement(instance, "metadata", key=key, value=value)
    info = ET.Element("config")
    if include_slice_labels:
        ET.SubElement(ET.SubElement(info, "plate"), "object", identify_id="92", name=LABEL.lower(), skipped="true")
    with ZipFile(path, "w") as archive:
        for name, tree in ((MODEL, model), ("3D/Objects/part.model", component_model),
                           (MODEL_SETTINGS, config), (SLICE_INFO, info)):
            archive.writestr(name, ET.tostring(tree))


def _live_status(state="paused", *, filename=JOB, excluded=(LABEL,), keep_center=True):
    return {
        "print_stats": {"filename": filename, "state": state, "total_duration": 112},
        "exclude_object": {
            "objects": [
                {"name": "LEFT_BRACKET_ID_0_COPY_0", "center": [43, 45]},
                {"name": LABEL, **({"center": [311, 108]} if keep_center else {})},
            ],
            "excluded_objects": list(excluded),
        },
    }


def _capture(path, *, output=None, status=None, history=None):
    args = ["recover-excluded", "--3mf", str(path)]
    if output is not None:
        args += ["--out", str(output)]
    stdout, stderr = io.StringIO(), io.StringIO()
    printer = Mock(url="http://offline.invalid", **{"call.return_value": {"status": status or _live_status()}})
    with patch.object(qidi, "Printer", return_value=printer), patch.object(
        qidi, "moonraker_get", return_value=history,
    ) as get, redirect_stdout(stdout), redirect_stderr(stderr):
        code = qidi.main(args)
    return code, stdout.getvalue(), stderr.getvalue(), get, printer


def capture_recovery(folder):
    """Run the real CLI with a synthetic plate and mocked Moonraker for the guide."""
    path = folder / "brackets.3mf"
    output = folder / "brackets-recovery.3mf"
    write_demo_plate(path)
    code, stdout, stderr, _, _ = _capture(path, output=output)
    return code, stdout, stderr


def _output_geometry(path):
    with ZipFile(path) as archive:
        root = ET.fromstring(archive.read(MODEL))
    objects = root.findall("{*}resources/{*}object")
    vertices = [[tuple(float(vertex.attrib[axis]) for axis in "xyz")
                 for vertex in obj.findall("{*}mesh/{*}vertices/{*}vertex")] for obj in objects]
    return [obj.get("name") for obj in objects], vertices


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.folder / "brackets.3mf"
        self.output = self.folder / "recovery.3mf"
        self.path = self.source.with_name("brackets-excluded.3mf")

    def test_active_recovers_only_excluded_and_centers_geometry(self):
        write_demo_plate(self.source)
        original = self.source.read_bytes()
        code, stdout, stderr, get, printer = _capture(self.source)
        self.assertEqual((code, stderr), (0, ""))
        get.assert_not_called()
        self.assertEqual(printer.call.call_count, 1)
        self.assertIn("20.00 × 12.00 × 5.00 mm", stdout)
        self.assertIn("active print", stdout)
        self.assertEqual(model_count(self.path), 1)
        self.assertEqual(self.source.read_bytes(), original)
        names, points = _output_geometry(self.path)
        self.assertEqual(names, [LABEL])
        self.assertEqual(tuple(min(axis) for axis in zip(*points[0])), (185, 189, 0))
        self.assertEqual(tuple(max(axis) for axis in zip(*points[0])), (205, 201, 5))

    def test_active_no_exclusions_never_uses_previous_job(self):
        write_demo_plate(self.source)
        code, _, stderr, get, _ = _capture(self.source, status=_live_status(excluded=()))
        self.assertEqual(code, 1)
        self.assertIn("has no excluded objects", stderr)
        get.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_latest_recorded_exclusions_ignore_unrelated_live_registry(self):
        write_demo_plate(self.source)
        history = {"jobs": [{"filename": JOB, "status": "completed", "excluded_objects": [LABEL]}]}
        code, stdout, stderr, get, _ = _capture(
            self.source, output=self.output, status=_live_status("complete", filename="previous.gcode"),
            history=history,
        )
        self.assertEqual((code, stderr), (0, ""))
        self.assertIn("Moonraker history", stdout)
        self.assertEqual(model_count(self.output), 1)
        self.assertIn("/server/history/list?limit=1&order=desc", get.call_args.args[0])

    def test_retained_klipper_state_requires_same_terminal_job(self):
        status = _live_status("complete")
        latest = {"filename": JOB, "status": "completed", "total_duration": 111.1}
        result = read_exclusions(status, lambda: {"jobs": [latest]})
        self.assertEqual(result.names, (LABEL,))
        self.assertEqual(result.origin, "latest job's retained Klipper state")
        for changes in ({"filename": "other.gcode"}, {"total_duration": 123}, {"total_duration": None},
                        {"status": "cancelled"}):
            with self.subTest(changes=changes), self.assertRaisesRegex(JobError, "could not be verified"):
                read_exclusions(status, lambda: {"jobs": [{**latest, **changes}]})

    def test_duplicate_orca_labels_need_identify_id_or_matching_position(self):
        write_demo_plate(self.source, duplicate=True)
        code, _, stderr, _, _ = _capture(self.source, status=_live_status(keep_center=False))
        self.assertEqual(code, 1)
        self.assertIn("matches more than one source instance", stderr)
        code, _, stderr, _, _ = _capture(self.source)
        self.assertEqual((code, stderr), (0, ""))
        write_demo_plate(self.source, duplicate=True, include_slice_labels=True)
        code, _, stderr, _, _ = _capture(self.source, output=self.output, status=_live_status(keep_center=False))
        self.assertEqual((code, stderr), (0, ""))

    def test_unmatched_or_modifier_does_not_emit(self):
        write_demo_plate(self.source, modifier=True)
        cases = ((LABEL, "unsupported Orca part type"), ("OTHER_PRINT_ID_1_COPY_0", "does not match"))
        for name, message in cases:
            with self.subTest(name=name), self.assertRaisesRegex(JobError, message):
                recover_plate(self.source, self.output, Exclusions(JOB, "test", (name,), {}))
            self.assertFalse(self.output.exists())

    def test_never_overwrites_source_or_existing_output(self):
        write_demo_plate(self.source)
        original = self.source.read_bytes()
        code, _, stderr, _, printer = _capture(self.source, output=self.source)
        self.assertEqual(code, 1)
        self.assertIn("already exists", stderr)
        self.assertEqual(self.source.read_bytes(), original)
        printer.call.assert_not_called()

        self.output.write_bytes(b"prior data")
        code, _, stderr, _, _ = _capture(self.source, output=self.output)
        self.assertEqual(code, 1)
        self.assertIn("already exists", stderr)
        self.assertEqual(self.output.read_bytes(), b"prior data")


if __name__ == "__main__":
    unittest.main()
