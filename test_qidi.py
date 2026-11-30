"""Offline CLI tests for qidi.py. All printer and macOS commands are mocked."""

from ast import literal_eval
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from datetime import datetime
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch
from zipfile import ZipFile

import qidi
from qidi_box import BoxRequirements, require_box_preflight
from print_max4 import show_status


PROJECT = Path("/workspace/projects/sample-project")
ATTEMPT = PROJECT / "print-runs/auto-example/tier-0-base_organic"
PREVIEW = ATTEMPT / "sliced/preview.3mf"
BASE_URL = "http://printer.invalid:7125"
LIVE = {
    "extruder": {"temperature": 212.5, "target": 220},
    "heater_bed": {"temperature": 58.25, "target": 60},
    "gcode_move": {"speed_factor": 0.95, "extrude_factor": 1.02},
}
READY = {"status": {"webhooks": {"state": "ready"}}}
CURRENT = {
    **LIVE,
    "webhooks": {"state": "ready"},
    "print_stats": {
        "state": "printing",
        "filename": "sample/current.gcode",
        "total_duration": 3712.5,
        "filament_used": 2000.0,
        "info": {"current_layer": 24, "total_layer": 120},
    },
    "virtual_sdcard": {"progress": 0.25},
}


def completed(code=0, *, stdout="", stderr=""):
    return subprocess.CompletedProcess([], code, stdout, stderr)


def invoke(*argv):
    output, errors = io.StringIO(), io.StringIO()
    with redirect_stdout(output), redirect_stderr(errors):
        code = qidi.main(argv)
    return code, output.getvalue(), errors.getvalue()


class FakeBox:
    """Offline model of the saved variables and live slot fields reported by Max4."""

    def __init__(self, box_count=1):
        self.scripts = []
        self.ignore_writes = set()
        self.confirm_load = True
        self.variables = {
            "enable_box": 1,
            "box_count": box_count,
            "auto_reload_detect": 0,
            "last_load_slot": "slot0",
            "slot_sync": "slot-1",
            "value_t0": "slot0",
            "value_t1": "slot2",
        }
        states = {f"slot{index}": 1 for index in range(4 * box_count)}
        states.update(slot0=2, slot3=0)
        for slot, state in states.items():
            self.variables[slot] = state
            self.variables[f"filament_{slot}"] = 7
            self.variables[f"color_{slot}"] = 3
            self.variables[f"vendor_{slot}"] = int(slot == "slot2")
        materials = {
            slot: {
                "color": "#060606",
                "filament": {"filament": "PLA Basic", "type": "PLA"},
                "vendor": "QIDI" if slot == "slot2" else "Generic",
            }
            for slot in states
        }
        self.status = {
            "webhooks": {"state": "ready"},
            "print_stats": {"state": "standby", "filename": ""},
            "virtual_sdcard": {"is_active": False},
            "save_variables": {"variables": self.variables},
            "box_extras": {},
            "multi_color_controller": {
                "hardware": {"box_count": box_count, "connected": True},
                "operation": {"current": -1, "operate_state": 0, "error": None, "is_waiting_user": False},
                "slots": {"last_loaded": "slot0", "states": states, "materials": materials},
                "system": {"ready": True},
            },
        }

    @property
    def slots(self):
        return self.status["multi_color_controller"]["slots"]

    def call(self, tool, params, **_):
        if tool == "moonraker_objects_list":
            return {"objects": list(self.status)}
        if tool == "moonraker_objects_query":
            return {"status": deepcopy({key: self.status[key] for key in params["objects"] if key in self.status})}
        if tool != "moonraker_gcode_script":
            raise AssertionError(f"Unexpected printer call: {tool}")

        for line in params["script"].splitlines():
            self.scripts.append(line)
            command, *args = shlex.split(line)
            if command == "SAVE_VARIABLE":
                fields = dict(value.split("=", 1) for value in args)
                name = fields["VARIABLE"]
                if name not in self.ignore_writes:
                    self.variables[name] = literal_eval(fields["VALUE"])
            elif command.startswith("T") and command[1:].isdigit() and not args:
                if self.confirm_load:
                    slot = self.variables[f"value_t{int(command[1:])}"]
                    old = self.slots["last_loaded"]
                    self.slots["states"].update({old: 1, slot: 2})
                    self.slots["last_loaded"] = slot
                    self.variables["last_load_slot"] = slot
            else:
                raise AssertionError(f"Unexpected G-code: {line}")
        return {"ok": True}


def set_box_busy(box):
    """Set the controller snapshot used by the busy report test and guide."""
    box.status["print_stats"] = {"state": "printing"}
    box.status["print_stats_manager"] = {"main_status": "filament_load_6"}
    box.status["virtual_sdcard"] = {"is_active": True}
    box.status["multi_color_controller"]["task"] = {
        "current_step": "BOX_CUT",
        "current_queue": ["BOX_CUT", "BOX_UNLOAD", "BOX_LOAD"],
        "flow_id": "load-17",
        "is_paused": True,
    }
    box.status["box_extras"] = {
        "is_tool_change": True,
        "operation": {"operate_state": 2},
        "box_warning_info": {"message": "Feed path blocked"},
        "box_inserted_0": False,
        "filament_inserted_0": True,
    }
    box.status["box_stepper slot0"] = {"runout_button": 0}


class ParserTests(unittest.TestCase):
    def test_project_option_on_either_side_of_subcommand(self):
        parser = qidi.build_parser()
        for argv in (["--project", "sample-project", "upload"],
                     ["upload", "--project", "sample-project"]):
            with self.subTest(argv=argv):
                args = parser.parse_args(argv)
                self.assertEqual(args.project, "sample-project")
                self.assertIsNone(args.run_dir)
                self.assertFalse(args.start_print)

    def test_default_slice_is_local(self):
        args = qidi.build_parser().parse_args(["slice", "--config", "job.toml"])
        self.assertEqual(args.config, Path("job.toml"))
        self.assertFalse(args.start_print)

    def test_cancel_requires_yes_and_filename(self):
        for flags in (["--yes"], ["--filename", "sample.gcode"]):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                qidi.main(["cancel", *flags])
            self.assertEqual(error.exception.code, 2)

    def test_tune_rejects_nonfinite_and_negative_values(self):
        for option, raw in (("--temp", "nan"), ("--flow", "inf"), ("--flow", "-1")):
            with self.subTest(option=option, raw=raw), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                qidi.main(["tune", option, raw])
            self.assertEqual(error.exception.code, 2)

    def test_history_limit_defaults_and_validation(self):
        parser = qidi.build_parser()
        default = parser.parse_args(["history"])
        self.assertEqual(default.limit, 10)
        self.assertFalse(default.files)
        args = parser.parse_args(["history", "--limit", "4", "--files", "--project", "sample-project"])
        self.assertEqual((args.limit, args.files, args.project), (4, True, "sample-project"))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            parser.parse_args(["history", "--limit", "0"])
        self.assertEqual(error.exception.code, 2)


class DelegationTests(unittest.TestCase):
    @patch.object(qidi.subprocess, "run", return_value=completed())
    def test_slice_with_config_and_explicit_print(self, run):
        config = PROJECT / "custom recipe.toml"
        for flags in ([], ["--print"]):
            with self.subTest(flags=flags):
                self.assertEqual(invoke("slice", "--config", str(config), *flags)[0], 0)
                run.assert_called_with([sys.executable, "-B", str(qidi.TOOLS / "auto_slice.py"),
                                        "--config", str(config), *flags], check=False)

    @patch.object(qidi.subprocess, "run", return_value=completed())
    def test_project_uses_its_default_recipe(self, run):
        with patch.object(qidi, "project_directory", return_value=PROJECT), \
             patch.object(Path, "is_file", return_value=True):
            self.assertEqual(invoke("slice", "--project", "sample-project")[0], 0)
        self.assertEqual(run.call_args.args[0][-2:], ["--config", str(PROJECT / "max4-auto-slice.toml")])

    @patch.object(qidi.subprocess, "run")
    def test_job_selection_required_without_explicit_path(self, run):
        for command in ("slice", "upload", "audit", "preview"):
            with self.subTest(command=command):
                code, _, error = invoke(command)
                self.assertEqual(code, 1)
                self.assertIn("--project", error)
        run.assert_not_called()

    @patch.object(qidi.subprocess, "run", return_value=completed())
    def test_upload_latest_rechecks_through_auto_slice(self, run):
        with patch.object(qidi, "project_directory", return_value=PROJECT), \
             patch.object(qidi, "latest_accepted", return_value=ATTEMPT) as latest:
            code, output, _ = invoke("upload", "--project", "sample-project")
        self.assertEqual(code, 0)
        self.assertIn(str(ATTEMPT), output)
        latest.assert_called_once_with(PROJECT)
        run.assert_called_once_with([sys.executable, "-B", str(qidi.TOOLS / "auto_slice.py"),
                                     "--upload-only", str(ATTEMPT)], check=False)

    @patch.object(qidi.subprocess, "run", return_value=completed(7))
    def test_explicit_upload_print_propagates_helper_failure(self, run):
        self.assertEqual(invoke("upload", str(ATTEMPT), "--print")[0], 7)
        self.assertEqual(run.call_args.args[0][-3:], ["--upload-only", str(ATTEMPT), "--print"])

    @patch.object(qidi, "Printer")
    @patch.object(qidi.subprocess, "run", return_value=completed(7))
    def test_upload_and_printing_slice_forward_box_preflight_flags(self, run, printer):
        config = PROJECT / "custom recipe.toml"
        flags = ("--require-slot", "2", "--require-backup", "1", "--require-backup", "4", "--require-refill")
        for arguments, original_arguments in (
            (("upload", str(ATTEMPT)), ["--upload-only", str(ATTEMPT)]),
            (("slice", "--config", str(config), "--print"), ["--config", str(config), "--print"]),
        ):
            with self.subTest(command=arguments[0]):
                self.assertEqual(invoke(*arguments, *flags)[0], 7)
                delegated = run.call_args.args[0]
                self.assertEqual(delegated[:3], [sys.executable, "-B", str(qidi.TOOLS / "auto_slice.py")])
                self.assertEqual(delegated[3:3 + len(original_arguments)], original_arguments)
                self.assertEqual(delegated[delegated.index("--require-slot") + 1], "2")
                self.assertEqual([delegated[index + 1] for index, value in enumerate(delegated)
                                  if value == "--require-backup"], ["1", "4"])
                self.assertIn("--require-refill", delegated)
        printer.assert_not_called()

    @patch.object(qidi, "Printer")
    @patch.object(qidi.subprocess, "run")
    def test_local_slice_with_box_requirements_fails_without_delegation(self, run, printer):
        arguments = ("slice", "--config", str(PROJECT / "job.toml"), "--require-refill")
        errors = io.StringIO()
        with redirect_stderr(errors), redirect_stdout(io.StringIO()):
            try:
                code = qidi.main(arguments)
            except SystemExit as error:
                code = error.code
        self.assertNotEqual(code, 0)
        self.assertIn("--print", errors.getvalue())
        run.assert_not_called()
        printer.assert_not_called()

    @patch.object(qidi.subprocess, "run", return_value=completed(2))
    def test_audit_uses_read_only_helper_and_its_exit_status(self, run):
        self.assertEqual(invoke("audit", str(ATTEMPT))[0], 2)
        self.assertEqual(run.call_args.args[0][-2:], [str(qidi.TOOLS / "audit_gcode.py"), str(ATTEMPT)])

    @patch.object(qidi.subprocess, "run", return_value=completed())
    def test_cancel_passes_the_confirmed_filename(self, run):
        filename = "folder/print with spaces.gcode"
        self.assertEqual(invoke("cancel", "--yes", "--filename", filename)[0], 0)
        run.assert_called_once_with([sys.executable, "-B", str(qidi.TOOLS / "print_max4.py"),
                                     "cancel", "--filename", filename], check=False)

    @patch.object(qidi.subprocess, "run", return_value=completed())
    def test_pause_delegates_to_controls(self, run):
        self.assertEqual(invoke("pause")[0], 0)
        self.assertEqual(run.call_args.args[0][-2:], [str(qidi.TOOLS / "print_max4.py"), "pause"])

    @patch("qidi_resume.resume_print")
    @patch.object(qidi, "Printer")
    def test_resume_uses_thermal_workflow(self, printer, resume):
        self.assertEqual(invoke("resume", "--temp", "218.5")[0], 0)
        resume.assert_called_once_with(printer.return_value, 218.5)

    @patch("qidi_reload.reload_paused", return_value=3)
    @patch.object(qidi, "Printer")
    def test_reload_passes_options_to_paused_workflow(self, printer, reload):
        self.assertEqual(invoke("reload", "--slot", "3", "--temp", "215", "--purge")[0], 0)
        reload.assert_called_once_with(printer.return_value, slot=3, temperature=215.0, purge=True)


class RunSelectionTests(unittest.TestCase):
    def test_latest_uses_result_time_and_skips_unaccepted_runs(self):
        runs = PROJECT / "print-runs"
        records = [runs / name / "result.json" for name in ("auto-z", "auto-a", "auto-unaccepted")]
        times = dict(zip(records, (10, 20, 30)))

        def saved(parent):
            if parent.name == "auto-unaccepted":
                raise qidi.JobError("No passing tier")
            return parent / "tier-0-base_organic"

        with patch.object(Path, "glob", return_value=records), \
             patch.object(Path, "stat", autospec=True,
                          side_effect=lambda path, **_: SimpleNamespace(st_mtime_ns=times[path])), \
             patch.object(qidi, "saved_attempt", side_effect=saved):
            self.assertEqual(qidi.latest_accepted(PROJECT), records[1].parent / "tier-0-base_organic")

    def test_saved_attempt_checks_the_gate_and_recorded_name(self):
        report = {"status": "accepted", "max_unsupported_gap_mm": 7.5, "lost_branch_warnings": 2}
        records = [json.dumps({"accepted_attempt": ATTEMPT.name}), json.dumps(report)]
        with patch.object(Path, "read_text", side_effect=records), patch.object(Path, "is_dir", return_value=True):
            self.assertEqual(qidi.saved_attempt(ATTEMPT.parent), ATTEMPT)

        report["lost_branch_warnings"] = 4
        records[-1] = json.dumps(report)
        with patch.object(Path, "read_text", side_effect=records), patch.object(Path, "is_dir", return_value=True):
            with self.assertRaisesRegex(qidi.JobError, "does not mark"):
                qidi.saved_attempt(ATTEMPT.parent)


class LiveCommandTests(unittest.TestCase):
    @patch.object(qidi, "Printer")
    @patch.object(qidi.subprocess, "run", return_value=completed())
    def test_status_appends_temps_and_klipper_factors(self, run, printer):
        def delegated_status(*args, **kwargs):
            show_status(CURRENT)
            return completed()

        run.side_effect = delegated_status
        printer.return_value.call.return_value = {"status": LIVE}
        code, output, _ = invoke("status")
        self.assertEqual(code, 0)
        self.assertEqual(run.call_args.args[0][-2:], [str(qidi.TOOLS / "print_max4.py"), "status"])
        printer.return_value.call.assert_called_once_with(
            "moonraker_objects_query", {"objects": qidi.LIVE_OBJECTS}, timeout=8)
        for text in ("ready", "printing", "sample/current.gcode", "25.0%", "3712.5 s", "2.0 m",
                     "220.0 °C", "60.0 °C", "212.5 °C", "58.2 °C", "95.0%", "102.0%"):
            self.assertIn(text, output)

    def test_status_displays_selected_loaded_refill_and_backup_slots(self):
        box = FakeBox()
        box.status.update(LIVE)
        box.variables.update(value_t0="slot1", auto_reload_detect=1, qidi_tools_backup_slots=["slot0"])
        with patch.object(qidi, "Printer", return_value=box), patch.object(qidi, "run_tool", return_value=0):
            code, output, error = invoke("status")
        self.assertEqual((code, error, box.scripts), (0, "", []))
        self.assertRegex(output, r"Auto-refill +ON")
        self.assertRegex(output, r"Box active +Slot 2 \(slot1\) via T0")
        self.assertRegex(output, r"Box loaded +Slot 1 \(slot0\)")
        self.assertRegex(output, r"Backup slots +Slot 1 \(slot0\)")
        self.assertRegex(output, r"Backup prefs +Slot 1 \(slot0\)")

    def test_status_preserves_separate_intake_and_path_sensors(self):
        box = FakeBox()
        box.status["box_extras"].update(box_inserted_0=0, filament_inserted_0=1)
        box.status["box_stepper slot0"] = {"runout_button": 0}
        with patch.object(qidi, "Printer", return_value=box), patch.object(qidi, "run_tool", return_value=0) as helper:
            code, output, error = invoke("status", "--json")
            helper.assert_not_called()
            self.assertEqual((code, error), (0, ""))
            slot = json.loads(output)["box"]["slots"][0]
            self.assertEqual((slot["intake_inserted"], slot["filament_inserted"], slot["runout_button"]),
                             (False, True, False))
            self.assertIs(slot["inserted"], False)
            code, output, error = invoke("status")
        self.assertEqual((code, error), (0, ""))
        self.assertIn("intake clear | filament path detected | runout button clear", output)

    def test_box_reads_nested_sensor_and_loaded_slot_layout(self):
        box = FakeBox()
        del box.status["multi_color_controller"]["slots"]
        del box.status["multi_color_controller"]["hardware"]
        box.status["multi_color_controller"].update(box_count=2, enable_box=1)
        info = {"filament_str": "PLA Basic", "color_rgb_str": ["#D0D0D0"], "vendor_str": "Generic"}
        box.status["box_extras"].update(loaded_slot="slot4", boxes=[
            {"is_online": 1, "box_inserted_0": 1, "filament_inserted_0": 0},
            {"is_online": 1, "box_inserted_0": 0, "filament_inserted_0": 1, "filament_info": [info]},
        ])
        with patch.object(qidi, "Printer", return_value=box):
            code, output, error = invoke("box", "--json")
        self.assertEqual((code, error), (0, ""))
        report = json.loads(output)
        self.assertEqual(report["loaded_slot"], 5)
        self.assertTrue(report["loaded_confirmed"])
        self.assertEqual((report["slots"][0]["intake_inserted"], report["slots"][4]["intake_inserted"],
                          report["slots"][4]["filament_inserted"]), (True, False, True))
        self.assertEqual(report["slots"][4]["live_material"]["color"], ["#D0D0D0"])
        second_box = report["observed"]["box_extras"]["boxes"][1]
        self.assertEqual(second_box["filament_inserted_0"], 1)
        self.assertNotIn("filament_info", second_box)

    @patch.object(qidi, "Printer")
    def test_tune_sends_requested_overrides_and_reads_back(self, printer):
        request = printer.return_value.call
        request.side_effect = [READY, {"ok": True}, {"status": LIVE}]
        code, output, _ = invoke("tune", "--temp", "220", "--speed", "95", "--bed", "60", "--flow", "102")
        self.assertEqual(code, 0)
        self.assertIn("Verified", output)
        self.assertIn("Extrude factor  102.0%", output)
        self.assertEqual(request.call_args_list, [
            call("moonraker_objects_query", {"objects": {"webhooks": ["state"]}}, timeout=8),
            call("moonraker_gcode_script", {"script": "M104 S220\nM220 S95\nM140 S60\nM221 S102"}, timeout=30),
            call("moonraker_objects_query", {"objects": qidi.LIVE_OBJECTS}, timeout=8),
        ])

    @patch.object(qidi, "Printer")
    def test_flow_without_other_flags_confirms_the_extrude_factor(self, printer):
        request = printer.return_value.call
        request.side_effect = [READY, {"ok": True}, {"status": LIVE}]
        code, output, error = invoke("tune", "--flow", "99.5")
        self.assertEqual(code, 1)
        self.assertIn("102.0%", output)
        self.assertIn("Could not confirm requested values for Extrude factor", error)
        self.assertEqual(request.call_args_list[1],
                         call("moonraker_gcode_script", {"script": "M221 S99.5"}, timeout=30))

    @patch.object(qidi, "Printer")
    def test_tune_reports_mismatch(self, printer):
        printer.return_value.call.side_effect = [READY, {"ok": True}, {"status": LIVE}]
        code, output, error = invoke("tune", "--speed", "110")
        self.assertEqual(code, 1)
        self.assertIn("95.0%", output)
        self.assertIn("Could not confirm requested values for Speed factor", error)

    @patch.object(qidi, "Printer")
    def test_tune_reads_back_without_retry_when_bridge_does_not_acknowledge(self, printer):
        request = printer.return_value.call
        request.side_effect = [READY, {"ok": False}, {"status": LIVE}]
        code, output, error = invoke("tune", "--speed", "95")
        self.assertEqual(code, 1)
        self.assertIn("95.0%", output)
        self.assertIn("did not acknowledge", error)
        self.assertEqual(request.call_count, 3)
        request.assert_called_with("moonraker_objects_query", {"objects": qidi.LIVE_OBJECTS}, timeout=8)

    @patch.object(qidi, "Printer")
    def test_invalid_or_unready_tune_sends_no_gcode(self, printer):
        self.assertEqual(invoke("tune")[0], 1)
        self.assertEqual(invoke("tune", "--speed", "0")[0], 1)
        self.assertEqual(invoke("tune", "--flow", "0")[0], 1)
        printer.assert_not_called()
        printer.return_value.call.return_value = {"status": {"webhooks": {"state": "shutdown"}}}
        self.assertEqual(invoke("tune", "--temp", "0")[0], 1)
        printer.return_value.call.assert_called_once_with(
            "moonraker_objects_query", {"objects": {"webhooks": ["state"]}}, timeout=8)

    @patch.object(qidi, "Printer")
    @patch.object(qidi.subprocess, "run")
    def test_ping_bounds_http_and_checks_moonraker_body(self, run, printer):
        printer.return_value.url = BASE_URL
        run.side_effect = [
            completed(stdout='{"result":{"klippy_state":"ready"}}\n200'),
            completed(7, stderr="Could not connect"),
            completed(stdout="<html></html>\n200"),
        ]
        code, output, _ = invoke("ping")
        self.assertEqual(code, 0)
        self.assertIn(f"PASS {BASE_URL}/server/info (HTTP 200)", output)
        argv = run.call_args.args[0]
        self.assertEqual(argv[-1], f"{BASE_URL}/server/info")
        self.assertEqual(argv[argv.index("--max-time") + 1], "8")
        for detail in ("Could not connect", "expected Moonraker server info"):
            code, _, error = invoke("ping")
            self.assertEqual(code, 1)
            self.assertIn(detail, error)


class BoxCommandTests(unittest.TestCase):
    def setUp(self):
        self.box = FakeBox()
        self.printer = self.enterContext(patch.object(qidi, "Printer", return_value=self.box))

    def test_slot_reads_selected_and_loaded_without_writing(self):
        self.box.variables["value_t0"] = "slot1"
        code, output, error = invoke("slot")
        self.assertEqual((code, error), (0, ""))
        self.assertIn("slot1", output)
        self.assertIn("slot0", output)
        self.assertFalse(self.box.scripts)

    def test_slot_metadata_routes_t0_without_changing_loaded_spool(self):
        code, _, error = invoke("slot", "2")
        self.assertEqual((code, error), (0, ""))
        self.assertEqual(self.box.scripts, ['SAVE_VARIABLE VARIABLE=value_t0 VALUE="\'slot1\'"'])
        self.assertEqual(self.box.variables["value_t0"], "slot1")
        self.assertEqual(self.box.variables["last_load_slot"], "slot0")
        self.assertEqual(self.box.variables["slot_sync"], "slot-1")
        self.assertEqual(self.box.slots["last_loaded"], "slot0")

    def test_slot_accepts_physical_numbers_beyond_first_box(self):
        self.box = FakeBox(box_count=2)
        self.printer.return_value = self.box
        code, _, error = invoke("slot", "6")
        self.assertEqual((code, error), (0, ""))
        self.assertEqual(self.box.scripts, ['SAVE_VARIABLE VARIABLE=value_t0 VALUE="\'slot5\'"'])

    def test_slot_load_routes_numbered_tool_before_explicit_load(self):
        code, _, error = invoke("slot", "2", "--load")
        self.assertEqual((code, error), (0, ""))
        self.assertEqual([script for script in self.box.scripts if not script.startswith("SAVE_VARIABLE")], ["T1"])
        expected_route = 'SAVE_VARIABLE VARIABLE=value_t1 VALUE="\'slot1\'"'
        self.assertLess(self.box.scripts.index(expected_route), self.box.scripts.index("T1"))
        self.assertEqual(self.box.variables["value_t0"], "slot1")
        self.assertEqual(self.box.slots["last_loaded"], "slot1")
        self.assertFalse(any("VARIABLE=last_load_slot" in script or "VARIABLE=slot_sync" in script
                             for script in self.box.scripts))

    def test_load_never_runs_when_tool_mapping_readback_does_not_match(self):
        self.box.ignore_writes.add("value_t1")
        code, _, error = invoke("slot", "2", "--load")
        self.assertNotEqual(code, 0)
        self.assertIn("confirm", error.lower())
        for detail in ("value_t1", "expected", "observed", "slot1", "slot2", "qidi box --json"):
            self.assertIn(detail, error.lower())
        self.assertNotIn("T1", self.box.scripts)

    def test_load_stops_if_a_task_is_queued_during_the_routing_update(self):
        call_box = self.box.call

        def queue_after_write(tool, params, **kwargs):
            result = call_box(tool, params, **kwargs)
            if tool == "moonraker_gcode_script":
                self.box.status["multi_color_controller"]["task"] = {
                    "queue": [{"flow_id": "refill-17", "step": "feed"}],
                }
            return result

        with patch.object(self.box, "call", side_effect=queue_after_write):
            code, _, error = invoke("slot", "2", "--load")

        self.assertEqual(code, 1)
        for detail in ("multi_color_controller.task.queue", "refill-17", "feed"):
            self.assertIn(detail, error)
        self.assertEqual(len(self.box.scripts), 2)
        self.assertNotIn("T1", self.box.scripts)

    def test_load_fails_when_live_loaded_slot_does_not_match(self):
        self.box.confirm_load = False
        self.box.variables["last_load_slot"] = "slot1"
        code, _, error = invoke("slot", "2", "--load")
        self.assertNotEqual(code, 0)
        self.assertIn("confirm", error.lower())
        for detail in ("multi_color_controller.slots.last_loaded", "expected", "observed", "slot0", "slot1"):
            self.assertIn(detail, error.lower())
        self.assertEqual(self.box.scripts.count("T1"), 1)
        self.assertEqual(self.box.slots["last_loaded"], "slot0")

    def test_slot_changes_fail_while_printing_without_writing(self):
        self.box.status["print_stats"]["state"] = "printing"
        self.box.status["virtual_sdcard"]["is_active"] = True
        for flags in ((), ("--load",)):
            with self.subTest(flags=flags):
                code, _, error = invoke("slot", "2", *flags)
                self.assertNotEqual(code, 0)
                self.assertTrue(error)
        self.assertFalse(self.box.scripts)

    def test_box_operation_error_blocks_changes_without_writing(self):
        self.box.status["multi_color_controller"]["operation"]["error"] = 7
        for arguments in (("slot", "2"), ("slot", "2", "--load"), ("backup", "2"), ("refill", "on")):
            with self.subTest(arguments=arguments):
                code, _, error = invoke(*arguments)
                self.assertNotEqual(code, 0)
                self.assertIn("Box", error)
        self.assertFalse(self.box.scripts)

    def test_slot_rejects_out_of_range_physical_slot_without_gcode(self):
        code, _, error = invoke("slot", "5")
        self.assertNotEqual(code, 0)
        self.assertIn("slot", error.lower())
        self.assertFalse(self.box.scripts)

    def test_slot_rejects_a_disconnected_box_without_gcode(self):
        self.box.status["multi_color_controller"]["hardware"]["connected"] = False
        for arguments in (("slot",), ("slot", "2", "--load")):
            with self.subTest(arguments=arguments):
                code, _, error = invoke(*arguments)
                self.assertNotEqual(code, 0)
                self.assertIn("Box", error)
        self.assertFalse(self.box.scripts)

    def test_backup_discovery_uses_only_inserted_matching_spools(self):
        code, output, error = invoke("backup")
        self.assertEqual((code, error), (0, ""))
        matching = "\n".join(line for line in output.splitlines()
                             if line.startswith("Backup slots"))
        self.assertIn("slot1", matching)
        self.assertNotIn("slot2", matching)  # Different vendor despite the same filament/color.
        self.assertNotIn("slot3", matching)  # Same identity but the spool is absent.
        self.assertFalse(self.box.scripts)

    def test_backup_discovery_excludes_material_fingerprints_that_disagree(self):
        changes = (("live", "vendor", "Other"), ("saved", "vendor_slot1", 9))
        for source, field, value in changes:
            with self.subTest(source=source):
                box = FakeBox()
                self.printer.return_value = box
                metadata = box.slots["materials"]["slot1"] if source == "live" else box.variables
                metadata[field] = value
                code, output, error = invoke("backup")
                self.assertEqual((code, error), (0, ""))
                self.assertNotRegex(output, r"(?m)^Backup slots.*slot1")
                self.assertNotEqual(invoke("backup", "2")[0], 0)
                self.assertFalse(box.scripts)

    def test_backup_discovery_falls_back_to_saved_identity_when_live_metadata_is_incomplete(self):
        del self.box.slots["materials"]["slot1"]["vendor"]

        code, output, error = invoke("backup")

        self.assertEqual((code, error), (0, ""))
        self.assertRegex(output, r"Backup slots +Slot 2 \(slot1\)")
        self.assertFalse(self.box.scripts)

    def test_backup_discovery_uses_known_conflicts_in_partial_live_metadata(self):
        metadata = self.box.slots["materials"]["slot1"]
        del metadata["vendor"]
        metadata["color"] = "#FFFFFF"

        code, output, error = invoke("backup")

        self.assertEqual((code, error), (0, ""))
        self.assertNotRegex(output, r"(?m)^Backup slots.*slot1")
        self.assertNotEqual(invoke("backup", "2")[0], 0)
        self.assertFalse(self.box.scripts)

    def test_inserted_slot_is_unconfirmed_when_box_and_runout_sensor_disagree(self):
        self.box.status["box_stepper slot1"] = {"runout_button": True}
        self.assertEqual(self.box.slots["states"]["slot1"], 1)
        for arguments in (("slot", "2"), ("slot", "2", "--load"), ("backup", "2")):
            with self.subTest(arguments=arguments):
                code, _, error = invoke(*arguments)
                self.assertNotEqual(code, 0)
                self.assertIn("Slot 2", error)
        self.assertFalse(self.box.scripts)

    def test_runout_sensor_verifies_insertion_when_controller_state_is_missing(self):
        del self.box.slots["states"]["slot1"]
        sensor = self.box.status["box_stepper slot1"] = {"runout_button": True}
        self.assertNotEqual(invoke("slot", "2")[0], 0)
        self.assertFalse(self.box.scripts)

        sensor["runout_button"] = False
        self.assertEqual(invoke("slot", "2")[0], 0)
        self.assertEqual(self.box.variables["value_t0"], "slot1")

    def test_backup_saves_and_clears_workflow_slots_without_loading(self):
        self.assertEqual(invoke("backup", "2")[0], 0)
        self.assertEqual(self.box.variables["qidi_tools_backup_slots"], ["slot1"])
        self.assertEqual(invoke("backup", "--clear")[0], 0)
        self.assertFalse(self.box.variables["qidi_tools_backup_slots"])
        self.assertEqual(len(self.box.scripts), 2)
        for command in self.box.scripts:
            self.assertTrue(command.startswith("SAVE_VARIABLE VARIABLE=qidi_tools_backup_slots "))

    def test_backup_reports_the_expected_and_observed_preferences_on_readback(self):
        self.box.variables["qidi_tools_backup_slots"] = ["slot2"]
        self.box.ignore_writes.add("qidi_tools_backup_slots")

        code, _, error = invoke("backup", "2")

        self.assertEqual(code, 1)
        for detail in ("qidi_tools_backup_slots", "expected", "observed", "slot1", "slot2", "qidi box --json"):
            self.assertIn(detail, error.lower())
        self.assertEqual(len(self.box.scripts), 1)

    def test_backup_refuses_active_mismatched_and_empty_slots_without_gcode(self):
        for slot in ("1", "3", "4"):
            with self.subTest(slot=slot):
                code, _, error = invoke("backup", slot)
                self.assertNotEqual(code, 0)
                self.assertIn("slot", error.lower())
        self.assertFalse(self.box.scripts)

    def test_backup_discovery_and_rejection_show_saved_material_values(self):
        self.box.variables.update(color_slot0=2, color_slot1=20)

        code, output, error = invoke("backup")

        self.assertEqual((code, error), (0, ""))
        self.assertNotRegex(output, r"(?m)^Backup slots.*slot1")
        for detail in ("slot0", "slot1", "filament=7", "color=2", "color=20", "vendor=0"):
            self.assertIn(detail, output)

        code, _, error = invoke("backup", "2")

        self.assertEqual(code, 1)
        for detail in ("slot0", "slot1", "filament=7", "color=2", "color=20", "vendor=0"):
            self.assertIn(detail, error)
        self.assertFalse(self.box.scripts)

    def test_refill_status_and_toggle_verify_saved_state(self):
        code, output, error = invoke("refill")
        self.assertEqual((code, error), (0, ""))
        self.assertIn("OFF", output)
        self.assertFalse(self.box.scripts)

        for target, expected in (("on", 1), ("off", 0)):
            with self.subTest(target=target):
                code, output, error = invoke("refill", target)
                self.assertEqual((code, error), (0, ""))
                self.assertIn(target.upper(), output)
                self.assertEqual(self.box.variables["auto_reload_detect"], expected)
        self.assertEqual(len(self.box.scripts), 2)
        self.assertTrue(all(script.startswith("SAVE_VARIABLE VARIABLE=auto_reload_detect ")
                            for script in self.box.scripts))

    def test_refill_fails_if_saved_state_cannot_be_confirmed(self):
        self.box.ignore_writes.add("auto_reload_detect")
        code, _, error = invoke("refill", "on")
        self.assertNotEqual(code, 0)
        self.assertIn("confirm", error.lower())
        for detail in ("auto_reload_detect", "expected", "observed", "qidi box --json"):
            self.assertIn(detail, error.lower())
        self.assertEqual(self.box.variables["auto_reload_detect"], 0)


class BoxDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.box = FakeBox()
        self.enterContext(patch.object(qidi, "Printer", return_value=self.box))

    def set_busy(self):
        set_box_busy(self.box)

    def test_json_reports_slot_inventory_matches_and_selected_firmware_values(self):
        self.box.variables.update(qidi_tools_backup_slots=["slot1"], auto_reload_detect=1,
                                  unrelated_setting="omit from export")
        self.box.status["box_stepper slot1"] = {"runout_button": 0}
        self.box.status["box_extras"].update(is_tool_change=False, operation={"operate_state": 0},
                                           box_inserted_0=True, filament_inserted_0=True,
                                           box_inserted_1=True, filament_inserted_1=False)
        self.box.status["print_stats_manager"] = {"main_status": "ready"}
        self.box.status["multi_color_controller"]["task"] = {
            "current_step": "BOX_IDLE", "current_queue": [], "is_paused": False,
        }
        self.box.status["filament_switch_sensor filament_switch_sensor"] = {"filament_detected": True}
        code, output, error = invoke("box", "--json")

        self.assertEqual((code, error), (0, ""))
        self.assertEqual(self.box.scripts, [])
        report = json.loads(output)
        self.assertEqual((report["available"], report["ready"], report["auto_refill"]), (True, True, True))
        self.assertEqual((report["selected_slot"], report["loaded_slot"]), (1, 1))
        self.assertEqual(report["matching_backups"], [2])
        self.assertEqual(report["configured_backups"], [2])
        self.assertEqual(report["blockers"], [])
        self.assertEqual(report["task"], {"current_step": "BOX_IDLE", "current_queue": [], "is_paused": False})
        self.assertIs(report["toolhead_filament_detected"], True)
        self.assertEqual((report["slots"][1]["intake_inserted"], report["slots"][1]["filament_inserted"]),
                         (True, False))
        self.assertEqual([(slot["physical_slot"], slot["name"], slot["inserted"]) for slot in report["slots"]],
                         [(1, "slot0", True), (2, "slot1", True), (3, "slot2", True), (4, "slot3", False)])
        self.assertIn("PLA Basic", json.dumps(report["slots"][0]["live_material"]))
        self.assertIn("Generic", json.dumps(report["slots"][0]["live_material"]))
        self.assertIsNotNone(report["slots"][0]["saved_material"])
        self.assertIn("auto_reload_detect", json.dumps(report["observed"]["save_variables"]))
        self.assertNotIn("unrelated_setting", json.dumps(report["observed"]["save_variables"]))
        self.assertEqual(report["observed"]["multi_color_controller"]["slots"]["last_loaded"], "slot0")

    def test_json_prunes_offline_boxes_empty_slots_and_unpopulated_objects(self):
        self.box.status["box_extras"] = {
            "boxes": [{"is_online": 1, "box_id": 0}, {"is_online": 0, "box_id": 1}],
            "operation": {},
            "filament_info": None,
        }
        self.box.status["print_stats_manager"] = {"main_status": None}
        self.box.status["box_stepper slot0"] = {"runout_button": 0}
        self.box.status["box_stepper slot1"] = {"runout_button": None}
        self.box.status["box_stepper slot2"] = {}
        self.box.status["box_stepper slot3"] = {"runout_button": 1}
        self.box.slots["states"]["slot4"] = 0
        self.box.slots["materials"]["slot4"] = deepcopy(self.box.slots["materials"]["slot0"])
        self.box.variables.update(slot4=0, filament_slot4=7, color_slot4=3, vendor_slot4=0)

        code, output, error = invoke("box", "--json")

        self.assertEqual((code, error), (0, ""))
        report = json.loads(output)
        self.assertTrue(report["ready"])
        observed = report["observed"]
        self.assertEqual(observed["box_stepper slot0"], {"runout_button": 0})
        self.assertTrue(all(f"box_stepper slot{index}" not in observed for index in (1, 2, 3, 4)))
        self.assertNotIn("print_stats_manager", observed)
        self.assertEqual(observed["box_extras"]["boxes"], [{"is_online": 1, "box_id": 0}])
        self.assertNotIn("operation", observed["box_extras"])
        self.assertNotIn("filament_info", observed["box_extras"])
        for index in (3, 4):
            slot = f"slot{index}"
            for group in ("states", "materials"):
                self.assertNotIn(slot, observed["multi_color_controller"]["slots"][group])
            self.assertTrue(all(f"{prefix}_{slot}" not in observed["save_variables"]["variables"]
                                for prefix in ("filament", "color", "vendor")))
        self.assertEqual(len(report["slots"]), 4)
        self.assertIs(report["slots"][3]["inserted"], False)
        self.assertIs(observed["virtual_sdcard"]["is_active"], False)
        self.assertFalse(self.box.scripts)

    def test_json_preserves_slot_ids_after_pruning_an_offline_middle_box(self):
        box = FakeBox(box_count=3)
        box.status["box_extras"] = {"boxes": [{"is_online": 1}, {"is_online": 0}, {"is_online": 1}]}
        box.status["box_stepper slot4"] = {"runout_button": 0}
        box.status["box_stepper slot8"] = {"runout_button": 0}

        with patch.object(qidi, "Printer", return_value=box):
            code, output, error = invoke("box", "--json")

        self.assertEqual((code, error), (0, ""))
        report = json.loads(output)
        observed = report["observed"]
        self.assertNotIn("box_stepper slot4", observed)
        self.assertIn("box_stepper slot8", observed)
        self.assertNotIn("slot4", observed["multi_color_controller"]["slots"]["states"])
        self.assertIn("slot8", observed["multi_color_controller"]["slots"]["states"])
        self.assertNotIn(5, report["matching_backups"])
        self.assertIn(9, report["matching_backups"])
        self.assertFalse(box.scripts)

    def test_json_reports_all_busy_sources_in_one_read_only_snapshot(self):
        self.set_busy()
        code, output, error = invoke("box", "--json")

        self.assertEqual((code, error), (0, ""))
        self.assertFalse(self.box.scripts)
        report = json.loads(output)
        self.assertTrue(report["available"])
        self.assertFalse(report["ready"])
        blockers = {item["field"]: item["value"] for item in report["blockers"]}
        for field, value in (
            ("print_stats.state", "printing"),
            ("print_stats_manager.main_status", "filament_load_6"),
            ("virtual_sdcard.is_active", True),
            ("multi_color_controller.task.current_queue", ["BOX_CUT", "BOX_UNLOAD", "BOX_LOAD"]),
            ("multi_color_controller.task.is_paused", True),
            ("box_extras.is_tool_change", True),
            ("box_extras.operation.operate_state", 2),
        ):
            with self.subTest(field=field):
                self.assertEqual(blockers[field], value)
        self.assertTrue(all(item["reason"] for item in report["blockers"]))
        self.assertEqual(report["task"], {
            "current_step": "BOX_CUT",
            "current_queue": ["BOX_CUT", "BOX_UNLOAD", "BOX_LOAD"],
            "flow_id": "load-17",
            "is_paused": True,
        })
        self.assertNotIn("task", report["observed"]["multi_color_controller"])
        self.assertEqual(report["observed"]["box_extras"]["box_warning_info"], {"message": "Feed path blocked"})

    def test_human_diagnostics_show_inventory_and_active_task_context(self):
        self.set_busy()
        code, output, error = invoke("box")

        self.assertEqual((code, error), (0, ""))
        self.assertFalse(self.box.scripts)
        for detail in ("slot0", "PLA Basic", "print_stats_manager.main_status", "filament_load_6", "load-17",
                       "BOX_CUT -> BOX_UNLOAD -> BOX_LOAD"):
            self.assertIn(detail, output)

    def test_step_only_or_paused_controller_tasks_block_metadata_changes(self):
        for field, value in (("current_step", "BOX_LOAD"), ("is_paused", True)):
            with self.subTest(field=field):
                self.box.status["multi_color_controller"]["task"] = {field: value}
                code, output, error = invoke("box", "--json")
                self.assertEqual((code, error), (0, ""))
                report = json.loads(output)
                self.assertFalse(report["ready"])
                self.assertEqual(report["task"][field], value)
                blockers = {item["field"]: item["value"] for item in report["blockers"]}
                self.assertEqual(blockers[f"multi_color_controller.task.{field}"], value)
                self.assertEqual(invoke("backup", "--clear")[0], 1)
        self.assertFalse(self.box.scripts)

    def test_compact_inspection_commands_still_work_during_a_box_task(self):
        self.set_busy()
        for command in ("slot", "backup", "refill"):
            with self.subTest(command=command):
                code, output, error = invoke(command)
                self.assertEqual((code, error), (0, ""))
                self.assertIn("Box loaded", output)
        self.assertFalse(self.box.scripts)

    def test_legacy_box_button_blocks_without_using_controller_button_as_a_blocker(self):
        self.box.status["multi_color_controller"]["operation"]["box_button_state"] = 1
        self.assertTrue(json.loads(invoke("box", "--json")[1])["ready"])

        self.box.status["box_extras"]["box_button_state"] = 1
        code, _, error = invoke("refill", "on")

        self.assertEqual(code, 1)
        self.assertIn("box_extras.box_button_state = 1", error)
        self.assertFalse(self.box.scripts)

    def test_write_timeout_reads_observed_value_without_resending_gcode(self):
        real_call = self.box.call

        def call_then_timeout(tool, params, **kwargs):
            result = real_call(tool, params, **kwargs)
            if tool == "moonraker_gcode_script":
                raise qidi.JobError("G-code request timed out")
            return result

        with patch.object(self.box, "call", side_effect=call_then_timeout) as calls:
            code, _, error = invoke("refill", "on")

        self.assertEqual(code, 1)
        self.assertIn("G-code request timed out", error)
        self.assertIn("auto_reload_detect: expected 1, observed 1", error)
        self.assertIn("check printer status before retrying", error)
        self.assertEqual([request.args[0] for request in calls.call_args_list], [
            "moonraker_objects_query", "moonraker_gcode_script", "moonraker_objects_query",
        ])
        self.assertEqual(len(self.box.scripts), 1)

    def test_load_requires_idle_readback_even_when_last_loaded_matches(self):
        real_call = self.box.call

        def call_then_start_task(tool, params, **kwargs):
            result = real_call(tool, params, **kwargs)
            if tool == "moonraker_gcode_script" and params["script"] == "T1":
                self.box.status["multi_color_controller"]["task"] = {"queue": ["purge"], "flow_id": "load-2"}
            return result

        with patch.object(self.box, "call", side_effect=call_then_start_task):
            code, _, error = invoke("slot", "2", "--load")

        self.assertEqual(code, 1)
        self.assertIn('multi_color_controller.slots.last_loaded: expected "slot1", observed "slot1"', error)
        self.assertIn('multi_color_controller.task.queue = ["purge"]', error)
        self.assertEqual(self.box.scripts.count("T1"), 1)

    def test_box_can_be_diagnosed_when_disconnected(self):
        self.box.status["multi_color_controller"]["hardware"]["connected"] = False
        code, output, error = invoke("box", "--json")

        self.assertEqual((code, error), (0, ""))
        self.assertFalse(self.box.scripts)
        report = json.loads(output)
        self.assertFalse(report["available"])
        self.assertFalse(report["ready"])
        self.assertIn("multi_color_controller.hardware.connected", [item["field"] for item in report["blockers"]])

    def test_missing_required_readiness_fields_are_reported_as_unknown(self):
        del self.box.status["print_stats"]["state"]
        code, output, error = invoke("box", "--json")

        self.assertEqual((code, error), (0, ""))
        report = json.loads(output)
        self.assertFalse(report["ready"])
        blockers = {item["field"]: item["value"] for item in report["blockers"]}
        self.assertIn("print_stats.state", blockers)
        self.assertIsNone(blockers["print_stats.state"])
        code, _, error = invoke("refill", "on")
        self.assertEqual(code, 1)
        self.assertIn("print_stats.state", error)
        self.assertFalse(self.box.scripts)

    def test_retained_task_identifiers_do_not_block_an_empty_queue(self):
        self.box.status["multi_color_controller"]["task"] = {
            "queue": [], "step": "finished", "flow_id": "previous-load",
        }
        code, output, error = invoke("box", "--json")

        self.assertEqual((code, error), (0, ""))
        report = json.loads(output)
        self.assertTrue(report["ready"])
        self.assertEqual(report["blockers"], [])
        self.assertEqual(report["task"]["flow_id"], "previous-load")
        self.assertEqual(report["task"]["current_step"], "finished")
        self.assertNotIn("task", report["observed"]["multi_color_controller"])
        self.assertEqual(invoke("slot", "2")[0], 0)

    def test_legacy_active_task_aliases_are_normalized_in_the_report(self):
        self.box.status["multi_color_controller"]["task"] = {
            "step": "BOX_UNLOAD", "queue": ["BOX_LOAD"], "flow_id": "unload-3",
        }

        code, output, error = invoke("box", "--json")

        self.assertEqual((code, error), (0, ""))
        report = json.loads(output)
        self.assertFalse(report["ready"])
        self.assertEqual(report["task"]["current_step"], "BOX_UNLOAD")
        self.assertEqual(report["task"]["current_queue"], ["BOX_LOAD"])
        self.assertEqual(report["task"]["flow_id"], "unload-3")
        self.assertNotIn("task", report["observed"]["multi_color_controller"])
        self.assertFalse(self.box.scripts)

    def test_mutations_report_all_observed_blockers_without_sending_gcode(self):
        self.set_busy()
        for arguments in (("slot", "2"), ("slot", "2", "--load"), ("backup", "2"),
                          ("backup", "--clear"), ("refill", "on")):
            with self.subTest(arguments=arguments):
                code, _, error = invoke(*arguments)
                self.assertEqual(code, 1)
                for detail in ("print_stats.state", "printing", "print_stats_manager.main_status", "filament_load_6",
                               "virtual_sdcard.is_active", "multi_color_controller.task.current_queue", "BOX_CUT",
                               "load-17", "box_extras.is_tool_change", "box_extras.operation.operate_state",
                               "box_extras.box_warning_info", "Feed path blocked", "qidi box --json"):
                    self.assertIn(detail, error)
        self.assertFalse(self.box.scripts)


class BoxMaintenanceTests(unittest.TestCase):
    def setUp(self):
        self.box = FakeBox()
        self.enterContext(patch.object(qidi, "Printer", return_value=self.box))

    def test_match_slot_copies_and_verifies_saved_ids_without_routing(self):
        self.box.variables.update(filament_slot1=9, color_slot1=20, vendor_slot1=2)
        code, output, error = invoke("slot", "2", "--match-slot", "1")
        self.assertEqual((code, error), (0, ""))
        self.assertIn("Verified saved metadata", output)
        self.assertEqual([self.box.variables[f"{field}_slot1"] for field in ("filament", "color", "vendor")], [7, 3, 0])
        self.assertEqual(self.box.variables["value_t0"], "slot0")
        self.assertEqual(self.box.scripts, [
            'SAVE_VARIABLE VARIABLE=filament_slot1 VALUE="7"',
            'SAVE_VARIABLE VARIABLE=color_slot1 VALUE="3"',
            'SAVE_VARIABLE VARIABLE=vendor_slot1 VALUE="0"',
        ])

    def test_match_slot_rejects_non_standby_and_conflicting_live_material(self):
        self.box.status["print_stats"]["state"] = "complete"
        self.assertIn("standby", invoke("slot", "2", "--match-slot", "1")[2])
        self.box.status["print_stats"]["state"] = "standby"
        self.assertIn("different live spool metadata", invoke("slot", "3", "--match-slot", "1")[2])
        self.assertFalse(self.box.scripts)

    def test_match_slot_reports_failed_readback(self):
        self.box.variables["color_slot1"] = 20
        self.box.ignore_writes.add("color_slot1")
        code, _, error = invoke("slot", "2", "--match-slot", "1")
        self.assertEqual(code, 1)
        self.assertIn("color_slot1: expected 3, observed 20", error)

    def test_conflicting_live_intake_cannot_fall_back_to_saved_insertion(self):
        self.box.status["box_extras"]["boxes"] = [{"is_online": 1, "box_inserted_1": 1}]
        self.box.status["filament_switch_sensor box_inserted_1"] = {"filament_detected": False}
        self.box.status["box_stepper slot1"] = {"runout_button": 0}
        self.box.variables["color_slot1"] = 20
        report = json.loads(invoke("box", "--json")[1])
        self.assertIsNone(report["slots"][1]["intake_inserted"])
        self.assertIsNone(report["slots"][1]["inserted"])
        self.assertIn("inserted filament", invoke("slot", "2", "--match-slot", "1")[2])
        self.assertFalse(self.box.scripts)

    def test_restart_requires_exact_standby_and_inactive_sd(self):
        for state, active in (("paused", False), ("complete", False), ("standby", True), ("standby", None)):
            with self.subTest(state=state, active=active):
                self.box.status["print_stats"]["state"] = state
                self.box.status["virtual_sdcard"]["is_active"] = active
                code, _, error = invoke("restart", "--firmware")
                self.assertEqual(code, 1)
                self.assertIn("Firmware restart requires standby", error)
        self.assertFalse(self.box.scripts)

    @patch.object(qidi.time, "sleep")
    def test_restart_sends_once_and_waits_for_stable_box_readiness(self, sleep):
        template = self.box.status
        template["box_extras"]["boxes"] = [{"is_online": 1}]
        startup = deepcopy(template)
        startup["webhooks"]["state"] = "startup"
        busy = deepcopy(template)
        busy["box_extras"]["boxes"][0]["is_online"] = 0
        reads = iter((template, startup, busy, template, template))

        def respond(tool, params, **kwargs):
            if tool == "moonraker_gcode_script":
                self.box.scripts.append(params["script"])
                raise qidi.JobError("Transport ended during firmware restart.")
            self.assertEqual(tool, "moonraker_objects_query")
            return {"status": next(reads)}

        with patch.object(self.box, "call", side_effect=respond):
            code, output, error = invoke("restart", "--firmware")
        self.assertEqual((code, error), (0, ""))
        self.assertIn("Box readiness   ready", output)
        self.assertEqual(self.box.scripts, ["FIRMWARE_RESTART"])
        self.assertEqual(sleep.call_count, 4)


class BoxPreflightTests(unittest.TestCase):
    def test_all_requirements_confirm_the_route_and_match_without_gcode(self):
        box = FakeBox()
        box.variables.update(value_t0="slot1", auto_reload_detect=1, qidi_tools_backup_slots=["slot0"])

        require_box_preflight(box, BoxRequirements(slot=2, backups=(1,), refill=True))

        self.assertFalse(box.scripts)
        self.assertEqual(box.slots["last_loaded"], "slot0")

    def test_preflight_blocks_when_the_otherwise_ready_box_has_an_active_queue(self):
        box = FakeBox()
        box.variables["auto_reload_detect"] = 1
        box.status["multi_color_controller"]["task"] = {"queue": ["feed"], "step": 2, "flow_id": "refill-3"}

        with self.assertRaises(qidi.JobError) as failure:
            require_box_preflight(box, BoxRequirements(slot=1, backups=(2,), refill=True))

        for detail in ("QIDI Box preflight failed", "multi_color_controller.task.queue", "feed", "refill-3"):
            self.assertIn(detail, str(failure.exception))
        self.assertFalse(box.scripts)

    def test_start_preflight_requires_native_idle_without_disallowing_upload_during_a_print(self):
        box = FakeBox()
        box.status["print_stats_manager"] = {"main_status": "print_end"}
        checks = BoxRequirements(slot=1)

        require_box_preflight(box, checks)
        with self.assertRaisesRegex(qidi.JobError, 'print_stats_manager.main_status = "print_end"'):
            require_box_preflight(box, checks, starting=True)
        self.assertFalse(box.scripts)

    def test_fails_when_required_route_is_unconfirmed_or_wrong(self):
        for route in ("", "slot0"):
            with self.subTest(route=route):
                box = FakeBox()
                box.variables["value_t0"] = route
                with self.assertRaisesRegex(qidi.JobError, "QIDI Box preflight failed.*T0 route"):
                    require_box_preflight(box, BoxRequirements(slot=2))
                self.assertFalse(box.scripts)

    def test_refill_does_not_use_loaded_box_spool_for_external_or_invalid_t0(self):
        box = FakeBox()
        box.variables["auto_reload_detect"] = 1
        for route in ("slot16", "slot9", "invalid"):
            with self.subTest(route=route):
                box.variables["value_t0"] = route
                self.assertEqual(box.slots["last_loaded"], "slot0")
                with self.assertRaisesRegex(qidi.JobError, "QIDI Box preflight failed.*active Box slot"):
                    require_box_preflight(box, BoxRequirements(refill=True))
        self.assertFalse(box.scripts)

    def test_fails_when_required_backup_is_wrong_or_uninserted(self):
        box = FakeBox()
        for required in (3, 4):
            with self.subTest(required=required):
                with self.assertRaises(qidi.JobError) as failure:
                    require_box_preflight(box, BoxRequirements(backups=(required,)))
                self.assertIn("QIDI Box preflight failed", str(failure.exception))
                self.assertIn(f"Slot {required}", str(failure.exception))
        self.assertFalse(box.scripts)

    def test_backup_preflight_explains_color_difference_from_selected_target(self):
        box = FakeBox()
        box.variables.update(value_t0="slot1", color_slot1=2, color_slot2=20, vendor_slot2=0)
        box.slots["materials"]["slot2"]["vendor"] = "Generic"

        with self.assertRaises(qidi.JobError) as failure:
            require_box_preflight(box, BoxRequirements(slot=2, backups=(3,)))

        for detail in ("QIDI Box preflight failed", "slot1", "slot2", "color=2", "color=20", "vendor=0"):
            self.assertIn(detail, str(failure.exception))
        self.assertFalse(box.scripts)

    def test_refill_requires_explicit_on_and_an_eligible_configured_slot(self):
        box = FakeBox()
        for setting in (0, None, "on"):
            with self.subTest(setting=setting):
                box.variables["auto_reload_detect"] = setting
                with self.assertRaisesRegex(qidi.JobError, "Auto-Refill.*ON"):
                    require_box_preflight(box, BoxRequirements(refill=True))

        box.variables.update(auto_reload_detect=1, qidi_tools_backup_slots=["slot2"])
        with self.assertRaisesRegex(qidi.JobError, "No eligible inserted backup") as failure:
            require_box_preflight(box, BoxRequirements(refill=True))
        for value in ('vendor="Generic"', 'vendor="QIDI"'):
            self.assertIn(value, str(failure.exception))
        self.assertFalse(box.scripts)


class HistoryTests(unittest.TestCase):
    @patch.object(qidi, "Printer")
    @patch.object(qidi.subprocess, "run")
    def test_history_displays_current_and_recorded_jobs_and_recent_uploaded_files(self, run, printer):
        printer.return_value.url = BASE_URL
        printer.return_value.call.side_effect = [
            {"status": CURRENT},
            {"files": [
                {"path": "old.gcode", "modified": 10},
                {"path": "sample/recent.gcode.3mf", "modified": 20},
                {"path": "preview.png", "modified": 30},
            ]},
        ]
        started, ended = 1700000000, 1700003730
        job = {
            "start_time": started,
            "end_time": ended,
            "status": "completed",
            "total_duration": 3730,
            "print_duration": 3610,
            "filament_used": 570.25,
            "metadata": {"layer_count": 128},
            "filename": "sample/finished.gcode",
        }
        history = {"result": {"jobs": [job, {"filename": "older-history.gcode"}]}}
        run.return_value = completed(stdout=json.dumps(history) + "\n200")
        with patch.object(qidi, "project_directory", return_value=PROJECT), \
             patch.object(qidi, "show_local_runs") as local:
            code, output, errors = invoke("history", "--limit", "1", "--files", "--project", "sample-project")
        self.assertEqual((code, errors), (0, ""))
        self.assertEqual(run.call_args.args[0][-1], f"{BASE_URL}/server/history/list?limit=1&order=desc")
        self.assertEqual(printer.return_value.call.call_args_list, [
            call("moonraker_objects_query", {"objects": qidi.HISTORY_OBJECTS}, timeout=8),
            call("moonraker_files_list", {"root": "gcodes"}, timeout=8),
        ])
        local.assert_called_once_with(PROJECT, 1, True)
        for timestamp in (started, ended):
            self.assertIn(datetime.fromtimestamp(timestamp).isoformat(sep=" ", timespec="seconds"), output)
        for text in ("sample/current.gcode", "25.0%", "24/120", "completed", "1:02:10",
                     "570.2 mm", "128", "sample/finished.gcode", "gcodes/sample/recent.gcode.3mf"):
            self.assertIn(text, output)
        for text in ("older-history.gcode", "old.gcode", "preview.png"):
            self.assertNotIn(text, output)

    @patch.object(qidi, "Printer")
    @patch.object(qidi.subprocess, "run", return_value=completed(22, stderr="HTTP 404"))
    def test_unavailable_history_still_shows_current_and_local_runs(self, run, printer):
        printer.return_value.url = BASE_URL
        printer.return_value.call.return_value = {"status": CURRENT}
        with patch.object(qidi, "show_local_runs", side_effect=lambda *_: print(ATTEMPT.parent)) as local:
            code, output, errors = invoke("history")
        self.assertEqual((code, errors), (1, ""))
        for text in ("Unavailable.", "HTTP 404", "sample/current.gcode", str(ATTEMPT.parent)):
            self.assertIn(text, output)
        printer.return_value.call.assert_called_once_with(
            "moonraker_objects_query", {"objects": qidi.HISTORY_OBJECTS}, timeout=8)
        local.assert_called_once_with(None, 10, False)
        self.assertEqual(run.call_args.args[0][-1], f"{BASE_URL}/server/history/list?limit=10&order=desc")

    def test_local_runs_show_latest_validated_tier_and_list_gcode_paths(self):
        newer = ATTEMPT.parent
        older = newer.with_name("run-older")
        files = [ATTEMPT / "sliced/plate_1.gcode", ATTEMPT / "sliced/preview.3mf"]
        matches = {(PROJECT / "print-runs", "*"): [older, newer], (newer, "tier-*/sliced/*"): files}
        times = {older: 10, newer: 20}
        output = io.StringIO()
        with patch.object(Path, "glob", autospec=True, side_effect=lambda path, pattern: matches.get((path, pattern), [])), \
             patch.object(Path, "is_dir", return_value=True), \
             patch.object(Path, "is_file", return_value=True), \
             patch.object(Path, "stat", autospec=True,
                          side_effect=lambda path, **_: SimpleNamespace(st_mtime=times[path])), \
             patch.object(qidi, "saved_attempt", return_value=ATTEMPT) as accepted, redirect_stdout(output):
            qidi.show_local_runs(PROJECT, 1, True)
        accepted.assert_called_once_with(newer)
        self.assertIn(f"Accepted {ATTEMPT.name}", output.getvalue())
        self.assertIn(str(files[0]), output.getvalue())
        self.assertNotIn(str(files[1]), output.getvalue())
        self.assertNotIn(str(older), output.getvalue())


class PreviewTests(unittest.TestCase):
    @patch.object(qidi.subprocess, "run", return_value=completed())
    def test_orca_opens_the_original_3mf(self, run):
        with patch.object(qidi, "require_file", return_value=PREVIEW), patch.object(qidi, "ZipFile") as archive:
            self.assertEqual(invoke("preview", str(ATTEMPT), "--orca")[0], 0)
        archive.assert_not_called()
        run.assert_called_once_with(["/usr/bin/open", "-a", str(qidi.ORCA.parents[2]), str(PREVIEW)], check=False)

    @patch.object(qidi.subprocess, "run", return_value=completed())
    def test_preview_reads_exact_members_from_3mf(self, run):
        memory = io.BytesIO()
        with ZipFile(memory, mode="w") as archive:
            archive.writestr("Metadata/plate_1.png", b"plate")
            archive.writestr("Metadata/top_1.png", b"top")
            archive.writestr("Metadata/other.png", b"other")
        with patch.object(qidi, "require_file", return_value=PREVIEW), \
             patch.object(qidi, "ZipFile", return_value=ZipFile(memory)), \
             patch.object(qidi.tempfile, "mkdtemp", return_value="/tmp/qidi-preview-test") as make_dir, \
             patch.object(Path, "write_bytes", autospec=True) as write:
            self.assertEqual(invoke("preview", str(ATTEMPT))[0], 0)
        make_dir.assert_called_once_with(prefix="qidi-preview-", dir="/tmp")
        plate = Path("/tmp/qidi-preview-test/plate_1.png")
        top = Path("/tmp/qidi-preview-test/top_1.png")
        self.assertEqual(write.call_args_list, [call(plate, b"plate"), call(top, b"top")])
        run.assert_called_once_with(["/usr/bin/open", "-a", "Preview", str(plate), str(top)], check=False)


if __name__ == "__main__":
    unittest.main()
