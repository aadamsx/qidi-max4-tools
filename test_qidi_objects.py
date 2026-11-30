"""Offline CLI tests and guide captures for Klipper object controls."""

from copy import deepcopy
import json
import shlex
import unittest
from unittest.mock import patch

import qidi
from qidi_box import JobError
from qidi_objects import READBACK_ATTEMPTS
from test_qidi import invoke


class ObjectPrinter:
    def __init__(self):
        self.status = {
            "webhooks": {"state": "ready"},
            "print_stats": {"filename": "multi-part-demo.gcode", "state": "printing", "total_duration": 90.0},
            "exclude_object": {
                "objects": [
                    {"name": "BRACKET_LEFT", "polygon": [[20, 30], [40, 30], [40, 50], [20, 50]]},
                    {"name": "BRACKET_RIGHT", "polygon": [[60, 30], [80, 30], [80, 45], [60, 45]]},
                    {"name": "SPACER", "center": [100, 65]},
                ],
                "excluded_objects": [],
                "current_object": "BRACKET_RIGHT",
            },
        }
        self.eventtime = 100.0
        self.scripts = []
        self.reads = 0
        self.pending = None
        self.delay = 1
        self.apply_exclusion = True
        self.request_error = None
        self.before_read = lambda: None

    def call(self, tool, params, *, timeout):
        if tool == "moonraker_objects_query":
            assert params["objects"]["exclude_object"] == ["objects", "excluded_objects", "current_object"]
            self.reads += 1
            self.eventtime += 0.5
            self.status["print_stats"]["total_duration"] += 0.5
            self.before_read()
            if self.pending and self.delay:
                self.delay -= 1
            elif self.pending:
                self.status["exclude_object"]["excluded_objects"].append(self.pending)
                self.pending = None
            return {"status": deepcopy(self.status), "eventtime": self.eventtime}
        if tool == "moonraker_gcode_script":
            script = params["script"]
            self.scripts.append(script)
            command, target = shlex.split(script)
            assert command == "EXCLUDE_OBJECT" and target.startswith("NAME=")
            if self.apply_exclusion:
                self.pending = target.removeprefix("NAME=").upper()
            if self.request_error:
                raise self.request_error
            return {"ok": True}
        raise AssertionError(f"Unexpected tool {tool!r}")


def capture_object_workflow():
    """Return the exact CLI output for the demo plate in the guide."""
    printer = ObjectPrinter()
    commands = (("objects",), ("exclude", "2"), ("exclude", "--list"), ("objects", "--json"))
    with patch.object(qidi, "Printer", return_value=printer), patch("qidi_objects.time.sleep"):
        return {command: invoke(*command) for command in commands}


class ObjectCliTests(unittest.TestCase):
    def setUp(self):
        self.printer = ObjectPrinter()
        printer_patch = patch.object(qidi, "Printer", return_value=self.printer)
        poll_patch = patch("qidi_objects.time.sleep")
        printer_patch.start()
        self.addCleanup(printer_patch.stop)
        poll_patch.start()
        self.addCleanup(poll_patch.stop)

    @property
    def registry(self):
        return self.printer.status["exclude_object"]

    def test_objects_uses_polygon_bounds_and_falls_back_to_center(self):
        status, output, error = invoke("objects", "--json")
        self.assertEqual((status, error), (0, ""))
        result = json.loads(output)
        self.assertEqual(result["job"], {"filename": "multi-part-demo.gcode", "state": "printing"})
        self.assertEqual(result["current_object"], "BRACKET_RIGHT")
        self.assertEqual(result["objects"], [
            {"index": 1, "name": "BRACKET_LEFT", "status": "active", "center_mm": [30, 40], "size_mm": [20, 20]},
            {"index": 2, "name": "BRACKET_RIGHT", "status": "current", "center_mm": [70, 37.5], "size_mm": [20, 15]},
            {"index": 3, "name": "SPACER", "status": "active", "center_mm": [100, 65], "size_mm": None},
        ])
        self.assertEqual(self.printer.scripts, [])

    def test_list_ignores_malformed_geometry_and_show_excluded_precedence(self):
        self.registry["objects"][1]["polygon"] = [[0, 0], [float("nan"), 10]]
        self.registry["excluded_objects"] = ["BRACKET_RIGHT"]
        status, output, error = invoke("exclude", "--list")
        self.assertEqual((status, error), (0, ""))
        right = next(line for line in output.splitlines() if "BRACKET_RIGHT" in line)
        self.assertEqual(right.split(), ["2", "BRACKET_RIGHT", "excluded", "—", "—"])
        self.assertEqual(self.printer.scripts, [])

    def test_exclude_by_index_waits_for_readback_even_if_current(self):
        status, output, error = invoke("exclude", "2", "--json")
        self.assertEqual((status, error), (0, ""))
        report = json.loads(output)
        self.assertEqual(report["excluded"], "BRACKET_RIGHT")
        self.assertEqual(report["excluded_objects"], ["BRACKET_RIGHT"])
        self.assertEqual(report["current_object"], "BRACKET_RIGHT")
        self.assertEqual(report["objects"][1]["status"], "excluded")
        self.assertEqual(self.printer.scripts, ["EXCLUDE_OBJECT NAME=BRACKET_RIGHT"])
        self.assertEqual(self.printer.reads, 4)

    def test_paused_exact_name_and_lost_ack_continue_to_readback(self):
        self.printer.status["print_stats"]["state"] = "paused"
        self.printer.request_error = JobError("Mock request timed out.")
        code, output, error = invoke("exclude", "SPACER")
        self.assertEqual((code, error), (0, ""))
        self.assertIn("Verified exclusion of 'SPACER'", output)
        self.assertEqual(self.printer.scripts, ["EXCLUDE_OBJECT NAME=SPACER"])

    def test_readback_allows_the_same_job_to_pause(self):
        def pause():
            if self.printer.scripts:
                self.printer.status["print_stats"]["state"] = "paused"

        self.printer.before_read = pause
        self.assertEqual(invoke("exclude", "BRACKET_LEFT")[0], 0)

    def test_rejects_nonnumeric_and_out_of_range_targets(self):
        for target in ("bracket_left", "UNREGISTERED", "0", "4", "9" * 5000):
            with self.subTest(target=target[:20]):
                code, _, error = invoke("exclude", target)
                self.assertEqual(code, 1)
                self.assertIn("No object matches", error)
        self.assertEqual(self.printer.scripts, [])

    def test_rejects_ambiguous_number_and_accepts_explicit_name_or_index(self):
        self.registry["objects"][0]["name"] = "2"
        self.assertIn("Ambiguous object selector", invoke("exclude", "2")[2])
        self.assertEqual(self.printer.scripts, [])
        self.assertEqual(invoke("exclude", "--name=2")[0], 0)
        self.assertEqual(invoke("exclude", "--index", "2")[0], 0)
        self.assertEqual(self.printer.scripts, ["EXCLUDE_OBJECT NAME=2", "EXCLUDE_OBJECT NAME=BRACKET_RIGHT"])

    def test_refuses_already_excluded_and_not_ready(self):
        self.registry["excluded_objects"] = ["BRACKET_LEFT"]
        self.assertIn("already excluded", invoke("exclude", "BRACKET_LEFT")[2])
        self.printer.status["webhooks"]["state"] = "shutdown"
        self.assertIn("Klipper must be ready", invoke("exclude", "BRACKET_RIGHT")[2])
        self.assertEqual(self.printer.scripts, [])

    def test_refuses_inactive_unconfigured_or_unlabeled_jobs(self):
        self.printer.status["print_stats"]["state"] = "complete"
        self.assertIn("require an active or paused print", invoke("exclude", "1")[2])
        self.printer.status["print_stats"]["state"] = "paused"
        registry = self.printer.status.pop("exclude_object")
        self.assertIn("Check that [exclude_object] is enabled", invoke("objects")[2])
        self.printer.status["exclude_object"] = {**registry, "objects": []}
        self.assertIn("No objects are registered", invoke("exclude", "1")[2])
        self.assertEqual(self.printer.scripts, [])

    def test_no_command_injection_through_registered_names(self):
        for name in ("BRACKET\nM112", "BRACKET\rM112", "NAME;M112", "NAME#RESET=1"):
            self.registry["objects"][0]["name"] = name
            self.assertIn("cannot be sent safely", invoke("exclude", "1")[2])
        self.assertEqual(self.printer.scripts, [])

        self.registry["objects"][0]["name"] = "BRACKET RESET=1"
        self.assertEqual(invoke("exclude", "1")[0], 0)
        self.assertEqual(self.printer.scripts, ["EXCLUDE_OBJECT NAME='BRACKET RESET=1'"])

    def test_prewrite_recheck_refuses_index_drift(self):
        def reorder():
            if self.printer.reads == 2:
                self.registry["objects"].reverse()

        self.printer.before_read = reorder
        self.assertIn("selected object changed", invoke("exclude", "1")[2])
        self.assertEqual(self.printer.scripts, [])

    def test_same_filename_reprinted_during_verification_is_unconfirmed(self):
        def restart():
            if self.printer.scripts:
                self.printer.status["print_stats"]["total_duration"] = 1

        self.printer.before_read = restart
        self.assertIn("active print changed", invoke("exclude", "1")[2])
        self.assertEqual(self.printer.scripts, ["EXCLUDE_OBJECT NAME=BRACKET_LEFT"])

    def test_missing_confirmation_does_not_resend(self):
        self.printer.apply_exclusion = False
        code, _, error = invoke("exclude", "BRACKET_RIGHT")
        self.assertEqual(code, 1)
        self.assertIn("Could not confirm exclusion", error)
        self.assertIn("Run qidi objects before trying again", error)
        self.assertEqual(self.printer.scripts, ["EXCLUDE_OBJECT NAME=BRACKET_RIGHT"])
        self.assertEqual(self.printer.reads, 2 + READBACK_ATTEMPTS)


if __name__ == "__main__":
    unittest.main()
