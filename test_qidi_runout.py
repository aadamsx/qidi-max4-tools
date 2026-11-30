"""Exercise the guide's runout recovery commands against one offline paused job."""

import json
import unittest
from unittest.mock import patch

import qidi
from qidi_box import JobError, TOOLHEAD_SENSOR
from qidi_resume import RESUME_MACRO
from test_qidi import invoke
from test_qidi_reload import PausedPrinter


class RunoutPrinter(PausedPrinter):
    def __init__(self):
        super().__init__()
        self.status["print_stats"]["filename"] = "runout-demo.gcode"
        self.status["print_stats_manager"] = {"main_status": "pausing"}
        self.status["multi_color_controller"]["task"] = {
            "current_step": "BOX_IDLE", "current_queue": [], "is_paused": False,
        }
        self.status["box_extras"].update(box_inserted_0=0, filament_inserted_0=1)
        self.status["box_stepper slot0"] = {"runout_button": 1}
        self.status["box_stepper slot1"] = {"runout_button": 0}
        self.status["save_variables"]["variables"]["auto_reload_detect"] = 0
        self.after_load = lambda status: status["box_extras"].update(filament_inserted_0=0)
        self.resume_phases = []

    def call(self, tool, params, *, timeout):
        if tool == "moonraker_print_resume":
            self.call_log.append(tool)
            raise JobError("Mock resume request timed out while the macro was running.")
        if tool == "moonraker_gcode_store":
            self.call_log.append(tool)
            return {"gcode_store": []}
        if tool == "moonraker_objects_query" and "moonraker_print_resume" in self.call_log:
            phase = "purging" if not self.resume_phases else "printing"
            self.status["print_stats_manager"]["main_status"] = phase
            if phase == "printing":
                self.status["print_stats"]["state"] = "printing"
                self.status["pause_resume"]["is_paused"] = False
                self.status["virtual_sdcard"]["is_active"] = True
                self.status[RESUME_MACRO]["saved_extruder_temp"] = 0
            self.resume_phases.append(phase)
        return super().call(tool, params, timeout=timeout)


def capture_runout():
    """Return the CLI results and mock printer for the guide's recovery sequence."""
    printer = RunoutPrinter()
    commands = (("box",), ("reload", "--slot", "2"), ("box", "--json"), ("resume",))
    with patch.object(qidi, "Printer", return_value=printer), patch("qidi_resume.time.sleep"):
        steps = {command: invoke(*command) for command in commands}
    return steps, printer


class RunoutRecoveryTests(unittest.TestCase):
    def test_cli_checks_sensors_reloads_and_resumes_same_job(self):
        steps, printer = capture_runout()
        for command, (code, _, errors) in steps.items():
            with self.subTest(command=command):
                self.assertEqual((code, errors), (0, ""))

        initial = steps[("box",)][1]
        self.assertIn("Slot 1 (slot0)  empty | intake clear | filament path detected | runout button triggered", initial)
        self.assertIn("Slot 2 (slot1)  inserted | intake detected | filament path clear | runout button clear", initial)
        self.assertIn('print_stats.state = "paused"', initial)
        self.assertIn("multi_color_controller.operation.operate_state = 0", initial)
        self.assertEqual(steps[("reload", "--slot", "2")][1],
                         "Verified reload from Slot 2 (slot1). The print is still paused.\n")

        reloaded = json.loads(steps[("box", "--json")][1])
        self.assertEqual(reloaded["observed"]["print_stats"], {"filename": "runout-demo.gcode", "state": "paused"})
        self.assertEqual(reloaded["loaded_slot"], 2)
        self.assertIs(reloaded["loaded_confirmed"], True)
        self.assertIs(reloaded["toolhead_filament_detected"], True)
        self.assertEqual(reloaded["task"], {"current_step": "BOX_IDLE", "current_queue": [], "is_paused": False})
        self.assertIs(reloaded["ready"], False)

        self.assertEqual(steps[("resume",)][1], "Requesting resume for runout-demo.gcode.\n"
                         "Confirmed printing for runout-demo.gcode (nozzle 215 °C).\n")
        self.assertEqual(printer.scripts, ["M109 S215", "LOAD_FILAMENT_CONTROL SLOT=1"])
        self.assertEqual(printer.call_log.count("moonraker_print_resume"), 1)
        self.assertEqual(printer.resume_phases, ["purging", "printing", "printing"])
        self.assertIs(printer.status[TOOLHEAD_SENSOR]["filament_detected"], True)
        self.assertEqual(printer.status["print_stats"], {"state": "printing", "filename": "runout-demo.gcode"})


if __name__ == "__main__":
    unittest.main()
