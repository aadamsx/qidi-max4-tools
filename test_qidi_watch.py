"""Exercise the live progress watch against a scripted offline printer."""

from contextlib import redirect_stderr
from datetime import UTC, datetime, timedelta
import io
from itertools import count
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


def run_offline_watch(printer, *arguments):
    start = datetime(2026, 11, 30, 20, 0, tzinfo=UTC)
    with patch.object(qidi, "Printer", return_value=printer), patch("qidi.time.sleep") as wait, patch("qidi.datetime") as clock:
        clock.now.return_value.astimezone.side_effect = (start + timedelta(seconds=15 * step) for step in count())
        result = invoke("watch", *arguments)
    return result, wait.call_args_list


def paused_watch_printer():
    return WatchPrinter([
        snapshot("printing"),
        snapshot("paused", progress=0.43, elapsed=645, filament=False, detail="Filament runout"),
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
        self.assertEqual(waits, [call(15)])
        self.assertEqual(printer.calls, ["moonraker_objects_query", "moonraker_objects_query", "moonraker_gcode_store"])
        self.assertEqual(output.splitlines(), [
            "2026-11-30T20:00:00+00:00 | Progress 42.0% | Print state printing | Nozzle 219.7/220.0 °C | "
            "Bed 59.9/60.0 °C | Chamber 42.1/45.0 °C | Toolhead sensor detected",
            "2026-11-30T20:00:15+00:00 | Progress 43.0% | Print state paused | Nozzle 219.7/220.0 °C | "
            "Bed 59.9/60.0 °C | Chamber 42.1/45.0 °C | Toolhead sensor clear",
            "Final observed job plate-demo.gcode | paused | Progress 43.0% | Elapsed 0:10:45 | Filament 1420.0 mm",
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
        self.assertIn("Watch reached the 2-poll limit.", output)
        self.assertIn("Final observed job plate-demo.gcode | printing", output)

    def test_watch_stops_on_completion_or_cancellation_without_console(self):
        for state in ("complete", "cancelled"):
            with self.subTest(state=state):
                printer = WatchPrinter([snapshot("printing"), snapshot(state, elapsed=645)])
                (code, output, error), waits = run_offline_watch(printer)
                self.assertEqual((code, error), (0, ""))
                self.assertEqual(waits, [call(15)])
                self.assertEqual(printer.calls, ["moonraker_objects_query"] * 2)
                self.assertIn(f"Final observed job plate-demo.gcode | {state}", output)

    def test_watch_reports_recent_console_when_the_job_or_firmware_errors(self):
        for state, firmware in (("error", "ready"), ("printing", "shutdown")):
            with self.subTest(state=state, firmware=firmware):
                terminal = snapshot(state, elapsed=645)
                terminal["webhooks"].update(state=firmware, state_message="Heater fault")
                printer = WatchPrinter([snapshot("printing"), terminal], console=({"message": "!! Heater fault"},))
                (code, output, error), waits = run_offline_watch(printer)
                self.assertEqual((code, error), (1, ""))
                self.assertEqual(waits, [call(15)])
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
                self.assertEqual(waits, [call(15)])
                self.assertIn("Watch stopped because the active print changed. Last observed job plate-demo.gcode", output)
                self.assertEqual(output.count("Print state printing"), 1)

    def test_invalid_interval_and_poll_limit_are_refused_before_printer_use(self):
        for option, value in (("--interval", "0"), ("--interval", "-1"), ("--interval", "inf"),
                              ("--interval", "nan"), ("--max-polls", "0"), ("--max-polls", "1.5")):
            with self.subTest(option=option, value=value), patch.object(qidi, "Printer") as printer, redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    qidi.main(["watch", option, value])
                self.assertEqual(error.exception.code, 2)
                printer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
