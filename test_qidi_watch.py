"""Exercise the live progress watch against a scripted offline printer."""

from contextlib import redirect_stderr
from datetime import UTC, datetime, timedelta
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

import qidi
from qidi_box import TOOLHEAD_SENSOR
from test_qidi import invoke


def snapshot(state, *, progress=0.42, filename="plate-demo.gcode", elapsed=630, filament=True, detail=None):
    return {
        "print_stats": {"state": state, "filename": filename, "total_duration": elapsed,
                        "filament_used": 1420, "message": detail},
        "virtual_sdcard": {"progress": progress},
        "webhooks": {"state": "ready"},
        "extruder": {"temperature": 219.7, "target": 220.0},
        "heater_bed": {"temperature": 59.9, "target": 60.0},
        "heater_generic chamber": {"temperature": 42.1, "target": 45.0},
        TOOLHEAD_SENSOR: {"filament_detected": filament},
    }


class WatchPrinter:
    def __init__(self, statuses, console=()):
        self.statuses = iter(statuses)
        self.console = list(console)
        self.calls = []

    def call(self, tool, params, *, timeout):
        self.calls.append(tool)
        if tool == "moonraker_objects_query":
            objects = params["objects"]
            requested = next(self.statuses)
            return {"status": {key: {field: obj[field] for field in objects[key] if field in obj}
                               for key, obj in requested.items() if key in objects}}
        if tool == "moonraker_gcode_store":
            assert params == {"count": 20}
            return {"gcode_store": self.console}
        raise AssertionError(f"Unexpected printer call {tool!r}")


def run_offline_watch(printer, *arguments, env=None, config_text=None):
    now = datetime(2026, 11, 30, 20, 0, tzinfo=UTC)

    def advance(seconds):
        nonlocal now
        now += timedelta(seconds=seconds)

    with (
        TemporaryDirectory() as directory,
        patch.dict(os.environ),
        patch.object(Path, "home", return_value=Path(directory)),
        patch.object(qidi, "Printer", return_value=printer),
        patch("qidi.time.sleep", side_effect=advance) as wait,
        patch("qidi.datetime") as clock,
    ):
        if env is None:
            os.environ.pop("QIDI_WATCH_INTERVAL", None)
        else:
            os.environ["QIDI_WATCH_INTERVAL"] = env
        if config_text is not None:
            (Path(directory) / ".qidi-max4.json").write_text(config_text, encoding="utf-8")
        clock.now.return_value.astimezone.side_effect = lambda: now
        result = invoke("watch", *arguments)
    return result, wait.call_args_list


def paused_watch_printer():
    return WatchPrinter([
        snapshot("printing"),
        snapshot("paused", progress=0.43, elapsed=690, filament=False, detail="Filament runout"),
    ], console=({"message": "// Filament runout detected", "type": "response"},))


def capture_watch_workflow():
    """Return the actual watch output for the guide's offline runout example."""
    result, _ = run_offline_watch(paused_watch_printer())
    return result


class WatchCliTests(unittest.TestCase):
    def test_paused_job_exits_after_default_interval_with_console(self):
        printer = paused_watch_printer()
        (code, output, error), waits = run_offline_watch(printer)
        self.assertEqual((code, error), (0, ""))
        self.assertEqual(waits, [call(60)])
        self.assertEqual(printer.calls, ["moonraker_objects_query", "moonraker_objects_query", "moonraker_gcode_store"])
        self.assertEqual(output.splitlines(), [
            "2026-11-30T20:00:00+00:00 | Progress 42.0% | Print state printing | Nozzle 219.7/220.0 °C | "
            "Bed 59.9/60.0 °C | Chamber 42.1/45.0 °C | Toolhead sensor detected",
            "2026-11-30T20:01:00+00:00 | Progress 43.0% | Print state paused | Nozzle 219.7/220.0 °C | "
            "Bed 59.9/60.0 °C | Chamber 42.1/45.0 °C | Toolhead sensor clear",
            "Final observed job plate-demo.gcode | paused | Progress 43.0% | Elapsed 0:11:30 | Filament 1420.0 mm",
            "Printer message: Filament runout",
            "Recent Klipper console messages",
            "  // Filament runout detected",
        ])

    def test_max_polls_bounds_the_watch_and_only_sleeps_between_polls(self):
        printer = WatchPrinter([snapshot("printing"), snapshot("printing", elapsed=631)])
        (code, output, error), waits = run_offline_watch(printer, "--interval", "0.5", "--max-polls", "2")
        self.assertEqual((code, error), (0, ""))
        self.assertEqual(waits, [call(0.5)])
        self.assertEqual(printer.calls, ["moonraker_objects_query"] * 2)
        self.assertEqual(output.count(" | Print state printing | "), 2)
        self.assertIn("Watch reached the 2-poll limit.", output)
        self.assertIn("Final observed job plate-demo.gcode | printing", output)

    def test_duration_suffixes_and_numeric_seconds(self):
        for duration, seconds in (("30s", 30), ("2m", 120), ("5m", 300), ("120", 120), ("0.5m", 30)):
            with self.subTest(duration=duration):
                printer = WatchPrinter([snapshot("printing"), snapshot("complete")])
                (code, _, error), waits = run_offline_watch(printer, "--interval", duration)
                self.assertEqual((code, error, waits), (0, "", [call(seconds)]))

    def test_cli_then_env_then_config_precedence(self):
        for args, env, config_text, seconds in (
            (("--interval", "10s"), "2m", "{invalid", 10),
            ((), "2m", "{invalid", 120),
            ((), None, '{"watch_interval": "5m"}', 300),
            ((), None, '{"watch_interval": 45}', 45),
            ((), None, '{}', 60),
        ):
            with self.subTest(args=args, env=env, config_text=config_text):
                printer = WatchPrinter([snapshot("printing"), snapshot("complete")])
                (code, _, error), waits = run_offline_watch(printer, *args, env=env, config_text=config_text)
                self.assertEqual((code, error, waits), (0, "", [call(seconds)]))

    def test_invalid_persistent_settings_fail_with_source_context(self):
        for env, config_text, setting in (
            ("0m", None, "QIDI_WATCH_INTERVAL"),
            (None, '{"watch_interval": -1}', ".qidi-max4.json"),
            (None, '{"watch_interval": true}', ".qidi-max4.json"),
            (None, '{invalid', ".qidi-max4.json"),
        ):
            with self.subTest(env=env, config_text=config_text):
                printer = WatchPrinter([])
                (code, output, error), waits = run_offline_watch(printer, env=env, config_text=config_text)
                self.assertEqual(code, 1)
                self.assertIn(setting, error)
                self.assertEqual((output, waits, printer.calls), ("", [], []))

    def test_on_change_filters_temperature_and_sub_tenth_progress_but_shows_sensor_and_state(self):
        temperature_only = snapshot("printing", progress=0.4204)
        temperature_only["extruder"]["temperature"] = 221
        printer = WatchPrinter([
            snapshot("printing"),
            temperature_only,
            snapshot("printing", progress=0.4206),
            snapshot("printing", progress=0.4206, filament=False),
            snapshot("complete", progress=0.4206, filament=False),
        ])
        (code, output, error), waits = run_offline_watch(printer, "--interval", "2m", "--on-change")
        self.assertEqual((code, error, waits), (0, "", [call(120)] * 4))
        lines = [line for line in output.splitlines() if " | Print state " in line]
        self.assertEqual([line.split(" | ", 1)[0] for line in lines], [
            "2026-11-30T20:00:00+00:00", "2026-11-30T20:04:00+00:00",
            "2026-11-30T20:06:00+00:00", "2026-11-30T20:08:00+00:00",
        ])
        self.assertIn("Progress 42.0%", lines[0])
        self.assertIn("Progress 42.1%", lines[1])
        self.assertIn("Toolhead sensor clear", lines[2])
        self.assertIn("Print state complete", lines[3])
        self.assertIn("Final observed job plate-demo.gcode | complete", output)

    def test_on_change_notices_print_and_klipper_warnings_and_clearance(self):
        warning = snapshot("printing", detail="Filament feed warning")
        firmware_warning = snapshot("printing", detail="Filament feed warning")
        firmware_warning["webhooks"]["state_message"] = "Stepper warning"
        printer = WatchPrinter([
            snapshot("printing"), warning, warning, firmware_warning, firmware_warning,
            snapshot("printing"), snapshot("printing"),
        ])
        (code, output, error), _ = run_offline_watch(printer, "--on-change", "--max-polls", "7")
        self.assertEqual((code, error), (0, ""))
        lines = [line for line in output.splitlines() if " | Print state " in line]
        self.assertEqual([line.split(" | ", 1)[0] for line in lines], [
            "2026-11-30T20:00:00+00:00", "2026-11-30T20:01:00+00:00",
            "2026-11-30T20:03:00+00:00", "2026-11-30T20:05:00+00:00",
        ])
        self.assertIn("Filament feed warning", output)
        self.assertIn("Stepper warning", output)
        self.assertIn("Watch reached the 7-poll limit.", output)
        self.assertIn("Final observed job plate-demo.gcode | printing", output)

    def test_on_change_reports_box_warning_and_ignores_dict_key_order(self):
        warning = snapshot("printing")
        warning["multi_color_controller"] = {"box_warning_info": {"code": 17, "detail": "Check feed path"}}
        same_warning = snapshot("printing")
        same_warning["multi_color_controller"] = {"box_warning_info": {"detail": "Check feed path", "code": 17}}
        changed = snapshot("printing")
        changed["box_extras"] = {"box_warning_info": {"code": 18, "detail": "Check spool"}}
        printer = WatchPrinter([snapshot("printing"), warning, same_warning, changed, snapshot("printing")])
        (code, output, error), _ = run_offline_watch(printer, "--on-change", "--max-polls", "5")
        self.assertEqual((code, error), (0, ""))
        lines = [line for line in output.splitlines() if " | Print state " in line]
        self.assertEqual([line.split(" | ", 1)[0] for line in lines], [
            "2026-11-30T20:00:00+00:00", "2026-11-30T20:01:00+00:00",
            "2026-11-30T20:03:00+00:00", "2026-11-30T20:04:00+00:00",
        ])
        self.assertIn("Check feed path", lines[1])
        self.assertIn("Check spool", lines[2])
        self.assertNotIn("Check spool", lines[3])

    def test_watch_stops_on_completion_or_cancellation_without_console(self):
        for state in ("complete", "cancelled"):
            with self.subTest(state=state):
                printer = WatchPrinter([snapshot("printing"), snapshot(state, elapsed=645)])
                (code, output, error), waits = run_offline_watch(printer)
                self.assertEqual((code, error), (0, ""))
                self.assertEqual(waits, [call(60)])
                self.assertEqual(printer.calls, ["moonraker_objects_query"] * 2)
                self.assertIn(f"Final observed job plate-demo.gcode | {state}", output)

    def test_watch_reports_recent_console_when_the_job_or_firmware_errors(self):
        for state, firmware in (("error", "ready"), ("printing", "shutdown")):
            with self.subTest(state=state, firmware=firmware):
                terminal = snapshot(state, elapsed=645)
                terminal["webhooks"].update(state=firmware, state_message="Heater fault")
                printer = WatchPrinter([snapshot("printing"), terminal], console=({"message": "!! Heater fault"},))
                (code, output, error), waits = run_offline_watch(printer, "--on-change")
                self.assertEqual((code, error), (1, ""))
                self.assertEqual(waits, [call(60)])
                self.assertIn(f"Final observed job plate-demo.gcode | {state}", output)
                self.assertIn("!! Heater fault", output)
                if firmware == "shutdown":
                    self.assertIn("Klipper state: shutdown.", output)

    def test_initial_pause_and_optional_telemetry_do_not_require_another_poll(self):
        initial = snapshot("paused")
        del initial["heater_generic chamber"], initial[TOOLHEAD_SENSOR]
        initial["temperature_sensor chamber"] = {"temperature": 34.5}
        (code, output, error), waits = run_offline_watch(WatchPrinter([initial]))
        self.assertEqual((code, error, waits), (0, "", []))
        self.assertIn("Chamber 34.5 °C | Toolhead sensor unavailable", output)
        self.assertIn("Recent Klipper console messages are unavailable.", output)

    def test_watch_does_not_follow_a_new_job(self):
        for replacement in (snapshot("printing", filename="next-plate.gcode"), snapshot("printing", elapsed=5)):
            with self.subTest(replacement=replacement["print_stats"]):
                printer = WatchPrinter([snapshot("printing"), replacement])
                (code, output, error), waits = run_offline_watch(printer)
                self.assertEqual((code, error), (0, ""))
                self.assertEqual(waits, [call(60)])
                self.assertIn("Watch stopped because the active print changed. Last observed job plate-demo.gcode", output)
                self.assertEqual(output.count("Print state printing"), 1)

    def test_invalid_interval_and_poll_limit_are_refused_before_printer_use(self):
        for option, value in (("--interval", "0"), ("--interval", "-1"), ("--interval", "inf"),
                              ("--interval", "nan"), ("--interval", "-1m"), ("--interval", "0s"),
                              ("--interval", "1e308m"), ("--interval", "2d"),
                              ("--max-polls", "0"), ("--max-polls", "1.5")):
            with self.subTest(option=option, value=value), patch.object(qidi, "Printer") as printer, redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    qidi.main(["watch", option, value])
                self.assertEqual(error.exception.code, 2)
                printer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
