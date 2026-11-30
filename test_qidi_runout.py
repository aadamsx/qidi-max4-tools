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
    def __init__(self, resume_phases=("purging", "printing", "printing")):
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
        self.pending_resume_phases = iter(resume_phases)
        self.console = []

    def call(self, tool, params, *, timeout):
        if tool == "moonraker_print_resume":
            self.call_log.append(tool)
            raise JobError("Mock resume request timed out while the macro was running.")
        if tool == "moonraker_gcode_store":
            if params != {"count": 20}:
                raise AssertionError(f"Unexpected console arguments {params!r}.")
            self.call_log.append(tool)
            return {"gcode_store": self.console.copy()}
        if tool == "moonraker_objects_query" and "moonraker_print_resume" in self.call_log:
            phase = next(self.pending_resume_phases, None)
            if phase is not None:
                self.advance_resume(phase)
        return super().call(tool, params, timeout=timeout)

    def advance_resume(self, phase):
        self.resume_phases.append(phase)
        self.status["print_stats_manager"]["main_status"] = phase
        if phase == "printing":
            self.status["print_stats"]["state"] = "printing"
            self.status["pause_resume"]["is_paused"] = False
            self.status["virtual_sdcard"]["is_active"] = True
            self.status[RESUME_MACRO]["saved_extruder_temp"] = 0
        elif phase == "pausing":
            self.status["print_stats"]["state"] = "paused"
            self.status["pause_resume"]["is_paused"] = True
            self.status["virtual_sdcard"]["is_active"] = False
            self.status[TOOLHEAD_SENSOR]["filament_detected"] = False
            self.console = [
                {"type": "response", "message": "// Filament runout detected", "time": 1},
                {"type": "response", "message": "// Please load filament", "time": 2},
            ]


def capture_runout():
    """Return the CLI results and mock printer for the guide's recovery sequence."""
    printer = RunoutPrinter()
    commands = (("box",), ("reload", "--slot", "2"), ("box", "--json"), ("resume",))
    with patch.object(qidi, "Printer", return_value=printer), patch("qidi_resume.time.sleep"):
        steps = {command: invoke(*command) for command in commands}
    return steps, printer


def capture_runout_failures():
    """Capture the actual CLI output for two independent offline failure cases."""
    reload_command = ("reload", "--slot", "2")
    readbacks = (("box", "--json"), ("status", "--json"))
    failed_load = RunoutPrinter()
    failed_load.confirm_load = False
    failed_load.after_load = lambda status: status["box_extras"].update(filament_inserted_0=0, filament_inserted_1=1)
    with patch.object(qidi, "Printer", return_value=failed_load), patch(
        "qidi_reload.monotonic", side_effect=[0, 100]
    ):
        reload_steps = {command: invoke(*command) for command in (reload_command, *readbacks)}

    repaused = RunoutPrinter(resume_phases=("printing", "pausing"))
    with patch.object(qidi, "Printer", return_value=repaused), patch("qidi_resume.time.sleep"):
        resume_steps = {command: invoke(*command) for command in (reload_command, ("resume",), *readbacks)}
    return {"reload": (reload_steps, failed_load), "resume": (resume_steps, repaused)}


def capture_runout_console(printer):
    """Read the mock Moonraker console with the guide's tool and arguments."""
    return printer.call("moonraker_gcode_store", {"count": 20}, timeout=5)


def capture_detached_tail():
    """Capture a stalled reload and two sensor snapshots around mock tail removal."""
    printer = RunoutPrinter()
    printer.confirm_load = False
    printer.status[TOOLHEAD_SENSOR]["filament_detected"] = True
    controller = printer.status["multi_color_controller"]

    def stall_unload(_):
        controller["task"].update(current_step="BOX_UNLOAD", current_queue=["BOX_LOAD"])
        controller["operation"]["operate_state"] = 2

    printer.after_load = stall_unload
    with patch.object(qidi, "Printer", return_value=printer):
        with patch("qidi_reload.monotonic", side_effect=[0, 100]):
            reload_result = invoke("reload", "--slot", "2")
        blocked_result = invoke("box", "--json")

        # Model a stopped Box and a manually cleared outgoing path while the job stays paused.
        controller["task"].update(current_step="BOX_IDLE", current_queue=[])
        controller["operation"]["operate_state"] = 0
        printer.status["box_extras"]["filament_inserted_0"] = 0
        printer.status[TOOLHEAD_SENSOR]["filament_detected"] = False
        cleared_result = invoke("box", "--json")
    return reload_result, blocked_result, cleared_result, printer


def capture_detached_tail_retry():
    """Retry the cleared Box, verify the load, and resume the same offline print."""
    _, _, _, printer = capture_detached_tail()
    printer.confirm_load = True
    printer.after_load = lambda _: None
    with patch.object(qidi, "Printer", return_value=printer), patch("qidi_resume.time.sleep"):
        retry_result = invoke("reload", "--slot", "2")
        reloaded_result = invoke("box", "--json")
        resume_result = invoke("resume")
        printing_result = invoke("status", "--json")
    return retry_result, reloaded_result, resume_result, printing_result, printer


class RunoutRecoveryTests(unittest.TestCase):
    def test_detached_tail_error_and_sensor_readback_before_retry(self):
        reload_result, blocked_result, cleared_result, printer = capture_detached_tail()
        code, output, errors = reload_result
        self.assertEqual((code, output), (1, ""))
        self.assertIn("failed BOX_UNLOAD from Slot 1", errors)
        self.assertIn("slot 1 filament path sensor and toolhead sensor", errors)
        self.assertIn("verify the sensor clears before retrying", errors)
        self.assertEqual(printer.scripts, ["M109 S215", "LOAD_FILAMENT_CONTROL SLOT=1"])
        self.assertNotIn("moonraker_print_resume", printer.call_log)

        for reading, result, step, queue, state, tail_detected in (
            ("blocked", blocked_result, "BOX_UNLOAD", ["BOX_LOAD"], 2, True),
            ("cleared", cleared_result, "BOX_IDLE", [], 0, False),
        ):
            with self.subTest(reading=reading):
                code, output, errors = result
                self.assertEqual((code, errors), (0, ""))
                box = json.loads(output)
                observed = box["observed"]
                self.assertEqual(observed["print_stats"], {"filename": "runout-demo.gcode", "state": "paused"})
                self.assertIs(observed["virtual_sdcard"]["is_active"], False)
                self.assertEqual(observed["multi_color_controller"]["operation"]["operate_state"], state)
                self.assertEqual(box["task"], {"current_step": step, "current_queue": queue, "is_paused": False})
                self.assertIs(box["ready"], False)
                self.assertEqual(box["loaded_slot"], 1)
                self.assertIs(box["toolhead_filament_detected"], tail_detected)
                slots = {slot["physical_slot"]: slot for slot in box["slots"]}
                self.assertIs(slots[1]["intake_inserted"], False)
                self.assertIs(slots[1]["filament_inserted"], tail_detected)
                self.assertIs(slots[2]["intake_inserted"], True)
                self.assertIs(slots[2]["filament_inserted"], False)

    def test_detached_tail_retry_loads_replacement_and_resumes_the_same_print(self):
        retry, reloaded, resume, printing, printer = capture_detached_tail_retry()
        self.assertEqual(retry, (0, "Verified reload from Slot 2 (slot1). The print is still paused.\n", ""))
        self.assertEqual((reloaded[0], reloaded[2]), (0, ""))
        box = json.loads(reloaded[1])
        self.assertEqual(box["observed"]["print_stats"], {"filename": "runout-demo.gcode", "state": "paused"})
        self.assertIs(box["observed"]["virtual_sdcard"]["is_active"], False)
        self.assertEqual(box["loaded_slot"], 2)
        self.assertIs(box["loaded_confirmed"], True)
        self.assertIs(box["toolhead_filament_detected"], True)
        self.assertEqual(box["task"], {"current_step": "BOX_IDLE", "current_queue": [], "is_paused": False})
        self.assertEqual(box["observed"]["multi_color_controller"]["operation"]["operate_state"], 0)
        slots = {slot["physical_slot"]: slot for slot in box["slots"]}
        self.assertIs(slots[1]["filament_inserted"], False)
        self.assertIs(slots[2]["filament_inserted"], True)

        self.assertEqual(resume, (
            0, "Requesting resume for runout-demo.gcode.\n"
            "Confirmed printing for runout-demo.gcode (nozzle 215 °C).\n", "",
        ))
        self.assertEqual((printing[0], printing[2]), (0, ""))
        status = json.loads(printing[1])
        self.assertEqual(status["print_stats"], {"filename": "runout-demo.gcode", "state": "printing"})
        self.assertIs(status["virtual_sdcard"]["is_active"], True)
        self.assertEqual(status["box"]["loaded_slot"], 2)
        self.assertIs(status["box"]["toolhead_filament_detected"], True)
        self.assertEqual(printer.scripts, ["M109 S215", "LOAD_FILAMENT_CONTROL SLOT=1", "LOAD_FILAMENT_CONTROL SLOT=1"])
        self.assertEqual(printer.call_log.count("moonraker_print_resume"), 1)
        self.assertEqual(printer.resume_phases, ["purging", "printing", "printing"])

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
        self.assertEqual(reloaded["observed"]["multi_color_controller"]["operation"]["operate_state"], 0)
        slot = next(slot for slot in reloaded["slots"] if slot["physical_slot"] == 2)
        self.assertIs(slot["intake_inserted"], True)
        self.assertIs(slot["filament_inserted"], True)
        self.assertIs(slot["runout_button"], False)
        self.assertIs(reloaded["ready"], False)

        self.assertEqual(steps[("resume",)][1], "Requesting resume for runout-demo.gcode.\n"
                         "Confirmed printing for runout-demo.gcode (nozzle 215 °C).\n")
        self.assertEqual(printer.scripts, ["M109 S215", "LOAD_FILAMENT_CONTROL SLOT=1"])
        self.assertEqual(printer.call_log.count("moonraker_print_resume"), 1)
        self.assertEqual(printer.resume_phases, ["purging", "printing", "printing"])
        self.assertIs(printer.status[TOOLHEAD_SENSOR]["filament_detected"], True)
        self.assertEqual(printer.status["print_stats"], {"state": "printing", "filename": "runout-demo.gcode"})

    def test_cli_failure_readbacks_preserve_pause_and_report_sensors_and_console(self):
        cases = capture_runout_failures()
        steps, failed_load = cases["reload"]
        code, output, errors = steps[("reload", "--slot", "2")]
        self.assertEqual((code, output), (1, ""))
        self.assertIn("Reload from Slot 2 (slot1) could not be confirmed.", errors)
        self.assertIn("toolhead filament_detected=False, slot filament-path sensor=True", errors)
        self.assertEqual(failed_load.scripts, ["M109 S215", "LOAD_FILAMENT_CONTROL SLOT=1"])
        self.assertNotIn("moonraker_print_resume", failed_load.call_log)
        self.assertEqual(capture_runout_console(failed_load), {"gcode_store": []})

        steps, repaused = cases["resume"]
        self.assertEqual(steps[("reload", "--slot", "2")][0], 0)
        self.assertEqual(steps[("resume",)], (
            1, "Requesting resume for runout-demo.gcode.\n",
            "The print paused again during resume.\nRecent Klipper console messages\n"
            "  // Filament runout detected\n  // Please load filament\n",
        ))
        self.assertEqual(repaused.resume_phases, ["printing", "pausing"])
        self.assertEqual(repaused.scripts, ["M109 S215", "LOAD_FILAMENT_CONTROL SLOT=1"])
        self.assertEqual(repaused.call_log.count("moonraker_print_resume"), 1)
        self.assertEqual(repaused.call_log.count("moonraker_gcode_store"), 2)
        self.assertEqual(capture_runout_console(repaused), {"gcode_store": [
            {"type": "response", "message": "// Filament runout detected", "time": 1},
            {"type": "response", "message": "// Please load filament", "time": 2},
        ]})

        for case, loaded_slot in (("reload", 1), ("resume", 2)):
            with self.subTest(case=case):
                steps, _ = cases[case]
                box_code, box_output, box_errors = steps[("box", "--json")]
                status_code, status_output, status_errors = steps[("status", "--json")]
                self.assertEqual((box_code, box_errors, status_code, status_errors), (0, "", 0, ""))
                status, box = json.loads(status_output), json.loads(box_output)
                self.assertEqual(status["box"], box)
                self.assertEqual(status["print_stats"], {"state": "paused", "filename": "runout-demo.gcode"})
                self.assertIs(status["virtual_sdcard"]["is_active"], False)
                self.assertEqual(box["loaded_slot"], loaded_slot)
                self.assertIs(box["loaded_confirmed"], True)
                self.assertIs(box["toolhead_filament_detected"], False)
                self.assertEqual(box["task"], {"current_step": "BOX_IDLE", "current_queue": [], "is_paused": False})
                self.assertEqual(box["observed"]["multi_color_controller"]["operation"]["operate_state"], 0)
                slot = next(slot for slot in box["slots"] if slot["physical_slot"] == 2)
                self.assertIs(slot["intake_inserted"], True)
                self.assertIs(slot["filament_inserted"], True)
                self.assertIs(slot["runout_button"], False)


if __name__ == "__main__":
    unittest.main()
