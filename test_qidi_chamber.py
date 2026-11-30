"""Offline QIDI Max4 chamber controls and telemetry tests."""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import qidi
from print_max4 import show_status
from test_qidi import CURRENT, invoke


class ChamberPrinter:
    def __init__(self):
        self.status = {
            **deepcopy(CURRENT),
            qidi.CHAMBER_HEATER: {"temperature": 42.3, "target": 50},
            qidi.CHAMBER_SENSOR: {"temperature": 41},
            "fan_generic chamber_circulation_fan": {"speed": 0, "rpm": None},
            "controller_fan chamber_fan": {"speed": 1, "rpm": 2640},
            "fan_generic auxiliary_cooling_fan": {"speed": 0.5, "rpm": 3100},
            "fan_generic auxiliary_cooling_fan2": {"speed": 0.5, "rpm": 3020},
            "configfile": {"settings": {qidi.CHAMBER_HEATER: {"min_temp": -100, "max_temp": 68}}},
            qidi.CHAMBER_LIMIT_MACRO: {"chamber_min": 0, "chamber_max": 65},
            qidi.CHAMBER_SCALING_MACRO: {
                "scaled_heaters": {"chamber": {"scale": 1, "bump": 0, "minimum": 0, "maximum": 65}},
            },
        }
        self.scripts = []
        self.apply_chamber_target = True

    def call(self, tool, params, *, timeout):
        if tool == "moonraker_objects_query":
            status = {name: {key: self.status[name][key] for key in fields if key in self.status[name]}
                      for name, fields in params["objects"].items() if name in self.status}
            return {"status": deepcopy(status)}
        if tool == "moonraker_gcode_script":
            self.scripts.append(params["script"])
            for command in params["script"].splitlines():
                if command.startswith("M141 S") and self.apply_chamber_target:
                    self.status[qidi.CHAMBER_HEATER]["target"] = float(command.removeprefix("M141 S"))
            return {"ok": True}
        raise AssertionError(f"Unexpected printer call {tool!r}")

    def status_summary(self, script, action):
        if (script, action) != ("print_max4.py", "status"):
            raise AssertionError(f"Unexpected tool invocation {(script, action)!r}")
        show_status(self.status)
        return 0


def capture_chamber_workflow():
    """Return actual CLI output from the offline chamber example."""
    printer = ChamberPrinter()
    commands = (("status",), ("status", "--json"), ("tune", "--chamber", "55"))
    with patch.object(qidi, "Printer", return_value=printer), patch.object(qidi, "run_tool", printer.status_summary):
        return {command: invoke(*command) for command in commands}


class ChamberCliTests(unittest.TestCase):
    def setUp(self):
        self.printer = ChamberPrinter()
        for patcher in (patch.object(qidi, "Printer", return_value=self.printer),
                        patch.object(qidi, "run_tool", self.printer.status_summary)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_status_reports_loaded_heater_and_fans_in_both_formats(self):
        code, text, errors = invoke("status")
        self.assertEqual((code, errors), (0, ""))
        for expected in (
            "Chamber actual  42.3 °C",
            "Chamber target  50.0 °C",
            "Chamber circulation fan 0.0%",
            "Chamber heater fan      100.0% / 2640 RPM",
            "Auxiliary fan           50.0% / 3100 RPM",
            "Auxiliary fan 2         50.0% / 3020 RPM",
        ):
            self.assertIn(expected, text)
        code, output, errors = invoke("status", "--json")
        self.assertEqual((code, errors), (0, ""))
        report = json.loads(output)
        for key in qidi.CHAMBER_AND_FANS:
            self.assertEqual(report[key], self.printer.status[key])
        self.assertEqual(self.printer.scripts, [])

    def test_sensor_only_status_reports_actual_without_inventing_target(self):
        self.printer.status[qidi.CHAMBER_HEATER] = {"target": None, "temperature": None}
        self.printer.status["controller_fan chamber_fan"] = {"speed": None, "rpm": None}
        code, output, errors = invoke("status")
        self.assertEqual((code, errors), (0, ""))
        self.assertIn("Chamber actual  41.0 °C", output)
        self.assertNotIn("Chamber target", output)
        code, output, errors = invoke("status", "--json")
        self.assertEqual((code, errors), (0, ""))
        report = json.loads(output)
        self.assertEqual(report[qidi.CHAMBER_SENSOR], {"temperature": 41})
        self.assertNotIn(qidi.CHAMBER_HEATER, report)
        self.assertNotIn("controller_fan chamber_fan", report)

    def test_chamber_target_readback_and_off_request(self):
        code, output, errors = invoke("tune", "--chamber", "55")
        self.assertEqual((code, errors), (0, ""))
        self.assertIn("Chamber target  55.0 °C", output)
        self.assertIn("Verified the requested settings from Klipper.", output)
        self.assertEqual(invoke("tune", "--chamber", "0")[0], 0)
        self.assertEqual(self.printer.scripts, ["M141 S55", "M141 S0"])

    def test_live_and_stock_limits_block_entire_tune_batch(self):
        for settings, macro, request in (
            ({"min_temp": -100, "max_temp": 68}, None, "66"),
            ({"min_temp": -100, "max_temp": 59}, None, "60"),
            ({"min_temp": 25, "max_temp": 68}, None, "20"),
            ({"min_temp": -100, "max_temp": 68}, {"chamber_min": 10, "chamber_max": 52}, "53"),
        ):
            with self.subTest(settings=settings, macro=macro, request=request):
                self.printer.status["configfile"]["settings"][qidi.CHAMBER_HEATER] = settings
                if macro is None:
                    self.printer.status.pop(qidi.CHAMBER_LIMIT_MACRO, None)
                else:
                    self.printer.status[qidi.CHAMBER_LIMIT_MACRO] = macro
                code, _, errors = invoke("tune", "--temp", "220", "--chamber", request)
                self.assertEqual(code, 1)
                self.assertIn("Chamber target must be", errors)
                self.assertEqual(self.printer.scripts, [])

    def test_sensor_only_or_missing_limits_refuse_heater_command(self):
        configfile = self.printer.status.pop("configfile")
        code, _, errors = invoke("tune", "--chamber", "52")
        self.assertEqual(code, 1)
        self.assertIn("configured chamber temperature limits", errors)
        self.printer.status["configfile"] = configfile
        del self.printer.status[qidi.CHAMBER_HEATER]
        code, _, errors = invoke("tune", "--chamber", "52")
        self.assertEqual(code, 1)
        self.assertIn("controllable chamber heater", errors)
        self.assertEqual(self.printer.scripts, [])

    def test_runtime_chamber_scaling_cannot_change_requested_target(self):
        scaling = self.printer.status[qidi.CHAMBER_SCALING_MACRO]["scaled_heaters"]["chamber"]
        scaling["maximum"] = 60
        code, _, errors = invoke("tune", "--chamber", "65")
        self.assertEqual(code, 1)
        self.assertIn("within 0–60 °C", errors)
        scaling["bump"] = 3
        code, _, errors = invoke("tune", "--chamber", "55")
        self.assertEqual(code, 1)
        self.assertIn("scaling would change 55 °C to 58 °C", errors)
        self.assertEqual(self.printer.scripts, [])
        self.assertEqual(invoke("tune", "--chamber", "0")[0], 0)
        self.assertEqual(self.printer.scripts, ["M141 S0"])

    def test_mismatched_readback_fails_without_reissuing_command(self):
        self.printer.apply_chamber_target = False
        code, output, errors = invoke("tune", "--chamber", "55")
        self.assertEqual(code, 1)
        self.assertIn("Chamber target  50.0 °C", output)
        self.assertIn("Could not confirm requested values for Chamber target.", errors)
        self.assertEqual(self.printer.scripts, ["M141 S55"])


if __name__ == "__main__":
    unittest.main()
