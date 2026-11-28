"""Offline CLI tests for qidi.py. All printer and macOS commands are mocked."""

from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import io
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch
from zipfile import ZipFile

import qidi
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
    def test_pause_and_resume_delegate_to_controls(self, run):
        for command in ("pause", "resume"):
            with self.subTest(command=command):
                self.assertEqual(invoke(command)[0], 0)
                self.assertEqual(run.call_args.args[0][-2:], [str(qidi.TOOLS / "print_max4.py"), command])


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
