"""Offline verification of the paused QIDI Box reload sequence."""

from copy import deepcopy
import unittest
from unittest.mock import patch

from qidi_box import JobError, TOOLHEAD_SENSOR
from qidi_reload import PARK_MACRO, PURGE_SCRIPT, reload_paused
from qidi_resume import RESUME_MACRO


class PausedPrinter:
    def __init__(self):
        self.commands = {"LOAD_FILAMENT_CONTROL": "QIDI load", "E_LOAD": "Legacy QIDI load"}
        self.scripts = []
        self.call_log = []
        self.load_timeout = False
        self.confirm_load = True
        self.after_load = lambda _: None
        self.status = {
            "webhooks": {"state": "ready"},
            "print_stats": {"state": "paused", "filename": "demo.gcode"},
            "pause_resume": {"is_paused": True},
            "virtual_sdcard": {"is_active": False},
            "extruder": {"temperature": 25, "target": 0, "can_extrude": False},
            "configfile": {"settings": {"extruder": {"min_extrude_temp": 170, "max_temp": 375}}},
            RESUME_MACRO: {"saved_extruder_temp": 215},
            TOOLHEAD_SENSOR: {"filament_detected": False},
            PARK_MACRO: {"park_x": 10, "park_y": 387},
            "toolhead": {"homed_axes": "xyz", "position": [10, 387, 20, 0]},
            "save_variables": {"variables": {"enable_box": 1, "value_t0": "slot0"}},
            "box_extras": {
                "box_inserted_0": 1, "box_inserted_1": 1,
                "filament_inserted_0": 0, "filament_inserted_1": 0,
            },
            "multi_color_controller": {
                "hardware": {"connected": True, "box_count": 1},
                "operation": {"operate_state": 0},
                "slots": {"last_loaded": "slot0", "states": {"slot0": 1, "slot1": 1}},
                "system": {"ready": True},
            },
        }

    def call(self, tool, params, *, timeout):
        self.call_log.append(tool)
        if tool == "moonraker_objects_query":
            return {"status": deepcopy({name: self.status[name] for name in params["objects"] if name in self.status})}
        if tool == "moonraker_gcode_help":
            return self.commands.copy()
        if tool != "moonraker_gcode_script":
            raise AssertionError(f"Unexpected tool {tool}.")
        script = params["script"]
        self.scripts.append(script)
        if script.startswith("M109 S"):
            target = float(script.removeprefix("M109 S"))
            self.status["extruder"].update(temperature=target, target=target, can_extrude=True)
        elif script.startswith(("LOAD_FILAMENT_CONTROL SLOT=", "E_LOAD SLOT=")):
            index = int(script.split()[1].split("=")[1])
            if self.confirm_load:
                slots = self.status["multi_color_controller"].get("slots")
                if slots is not None:
                    slots["last_loaded"] = f"slot{index}"
                    self.status["box_extras"][f"filament_inserted_{index}"] = 1
                else:
                    self.status["box_extras"].update(loaded_slot=f"slot{index}", last_load_slot=f"slot{index}")
                self.status[TOOLHEAD_SENSOR]["filament_detected"] = True
            self.after_load(self.status)
            if self.load_timeout:
                raise JobError("Mock load command timed out.")
        elif script != PURGE_SCRIPT:
            raise AssertionError(f"Unexpected script {script}.")
        return {"ok": True}


class PausedReloadTests(unittest.TestCase):
    def setUp(self):
        self.printer = PausedPrinter()

    def test_cold_pause_reheats_saved_target_and_loads_requested_slot_without_resuming(self):
        self.assertEqual(reload_paused(self.printer, slot=2), 2)
        self.assertEqual(self.printer.scripts, ["M109 S215", "LOAD_FILAMENT_CONTROL SLOT=1"])
        self.assertEqual(self.printer.status["print_stats"]["state"], "paused")
        self.assertNotIn("moonraker_print_resume", self.printer.call_log)

    def test_reload_accepts_pid_overshoot_after_reheating(self):
        call = self.printer.call

        def overshoot(tool, params, *, timeout):
            reply = call(tool, params, timeout=timeout)
            if params.get("script") == "M109 S200":
                self.printer.status["extruder"]["temperature"] = 203.5
            return reply

        with patch.object(self.printer, "call", side_effect=overshoot):
            self.assertEqual(reload_paused(self.printer, slot=2, temperature=200), 2)
        self.assertEqual(self.printer.scripts, ["M109 S200", "LOAD_FILAMENT_CONTROL SLOT=1"])
        self.assertEqual(self.printer.status["extruder"], {
            "temperature": 203.5, "target": 200, "can_extrude": True,
        })

    def test_legacy_native_load_uses_confirmed_slot_and_explicit_temperature(self):
        del self.printer.commands["LOAD_FILAMENT_CONTROL"]
        self.printer.status["multi_color_controller"]["slots"]["last_loaded"] = "slot1"
        self.assertEqual(reload_paused(self.printer, temperature=220), 2)
        self.assertEqual(self.printer.scripts, ["M109 S220", "E_LOAD SLOT=1 S=220"])

    def test_current_firmware_verifies_native_loaded_slot_with_unlatched_path_sensor(self):
        del self.printer.status["multi_color_controller"]["slots"]
        self.printer.status["box_extras"] = {
            "loaded_slot": "slot0", "last_load_slot": "slot0",
            "boxes": [{"is_online": 1, "box_inserted_1": 1, "filament_inserted_1": 0}],
        }
        self.assertEqual(reload_paused(self.printer, slot=2), 2)
        self.assertEqual(self.printer.scripts, ["M109 S215", "LOAD_FILAMENT_CONTROL SLOT=1"])
        self.assertEqual(self.printer.status["box_extras"]["boxes"][0]["filament_inserted_1"], 0)

    def test_current_firmware_accepts_same_slot_with_fresh_task_flow(self):
        del self.printer.status["multi_color_controller"]["slots"]
        self.printer.status["box_extras"] = {
            "loaded_slot": "slot0", "last_load_slot": "slot0",
            "boxes": [{"is_online": 1, "box_inserted_0": 1, "filament_inserted_0": 0}],
        }
        self.printer.status[TOOLHEAD_SENSOR]["filament_detected"] = True
        self.printer.status["multi_color_controller"]["task"] = {"flow_id": "before-load"}
        self.printer.after_load = lambda status: status["multi_color_controller"]["task"].update(flow_id="new-load")
        self.assertEqual(reload_paused(self.printer), 1)
        self.assertEqual(self.printer.scripts, ["M109 S215", "LOAD_FILAMENT_CONTROL SLOT=0"])

    def test_refuses_writes_during_printing_or_unconfirmed_pause(self):
        for print_state, is_paused in (("printing", False), ("paused", False), ("paused", None)):
            with self.subTest(print_state=print_state, is_paused=is_paused):
                self.printer.status["print_stats"]["state"] = print_state
                self.printer.status["pause_resume"]["is_paused"] = is_paused
                with self.assertRaisesRegex(JobError, "requires a confirmed paused print"):
                    reload_paused(self.printer)
        self.assertEqual(self.printer.scripts, [])

    def test_refuses_writes_with_busy_or_unconfirmed_box_operation(self):
        for operate_state in (None, 1, False):
            with self.subTest(operate_state=operate_state):
                self.printer.status["multi_color_controller"]["operation"]["operate_state"] = operate_state
                with self.assertRaisesRegex(JobError, "requires an idle QIDI Box"):
                    reload_paused(self.printer)
        self.assertEqual(self.printer.scripts, [])

    def test_refuses_writes_while_virtual_sd_card_is_still_active(self):
        self.printer.status["virtual_sdcard"]["is_active"] = True
        with self.assertRaisesRegex(JobError, "virtual_sdcard.is_active=True"):
            reload_paused(self.printer)
        self.assertEqual(self.printer.scripts, [])

    def test_refuses_path_tail_without_intake(self):
        self.printer.status["box_extras"].update(box_inserted_0=0, filament_inserted_0=1)
        self.printer.status["box_stepper slot0"] = {"runout_button": 0}
        with self.assertRaisesRegex(JobError, "new filament at the intake"):
            reload_paused(self.printer)
        self.assertEqual(self.printer.scripts, [])

    def test_legacy_intake_uses_live_controller_and_switch_signals(self):
        self.printer.status["box_extras"] = {}
        self.printer.status["box_stepper slot1"] = {"runout_button": 0}
        self.assertEqual(reload_paused(self.printer, slot=2), 2)
        self.assertEqual(self.printer.scripts, ["M109 S215", "LOAD_FILAMENT_CONTROL SLOT=1"])

    def test_conflicting_nested_intake_is_not_replaced_by_reported_runout_state(self):
        self.printer.status["box_extras"]["boxes"] = [{"is_online": 1, "box_inserted_0": 0}]
        self.printer.status["filament_switch_sensor box_inserted_0"] = {"filament_detected": True}
        self.printer.status["box_stepper slot0"] = {"runout_button": 0}
        self.printer.status["box_extras"].pop("box_inserted_0")
        with self.assertRaisesRegex(JobError, "new filament at the intake"):
            reload_paused(self.printer)
        self.assertEqual(self.printer.scripts, [])

    def test_missing_command_contract_refuses_to_guess_native_dialect(self):
        self.printer.commands = {"HELP": "List commands"}
        with self.assertRaisesRegex(JobError, "does not advertise"):
            reload_paused(self.printer)
        self.assertEqual(self.printer.scripts, [])

    def test_requires_known_nozzle_target_before_load(self):
        self.printer.status[RESUME_MACRO]["saved_extruder_temp"] = 0
        with self.assertRaisesRegex(JobError, "Pass --temp"):
            reload_paused(self.printer)
        self.assertEqual(self.printer.scripts, [])
        with self.assertRaisesRegex(JobError, "outside the verified extrusion range"):
            reload_paused(self.printer, temperature=400)
        self.assertEqual(self.printer.scripts, [])

    def test_verified_load_can_complete_after_lost_ack_without_resubmitting(self):
        self.printer.load_timeout = True
        self.assertEqual(reload_paused(self.printer), 1)
        self.assertEqual(self.printer.scripts.count("LOAD_FILAMENT_CONTROL SLOT=0"), 1)

    def test_unchanged_preloaded_state_is_not_a_reload_confirmation(self):
        self.printer.status["box_extras"]["filament_inserted_0"] = 1
        self.printer.status[TOOLHEAD_SENSOR]["filament_detected"] = True
        for timeout in (False, True):
            with self.subTest(timeout=timeout):
                self.printer.scripts.clear()
                self.printer.load_timeout = timeout
                with patch("qidi_reload.monotonic", side_effect=[0, 100]), self.assertRaisesRegex(
                    JobError, "load sensors and task flow did not change"
                ):
                    reload_paused(self.printer)
                self.assertEqual(self.printer.scripts.count("LOAD_FILAMENT_CONTROL SLOT=0"), 1)

    def test_rejects_success_ack_without_confirmed_loaded_slot_and_extruder_sensor(self):
        self.printer.confirm_load = False
        with patch("qidi_reload.monotonic", side_effect=[0, 100]), self.assertRaisesRegex(
            JobError, "toolhead filament_detected=False"
        ):
            reload_paused(self.printer, slot=2)
        self.assertEqual(self.printer.scripts.count("LOAD_FILAMENT_CONTROL SLOT=1"), 1)

    def test_reports_which_outgoing_sensor_remains_occupied_after_unload(self):
        for toolhead, path in ((True, False), (False, True), (True, True)):
            with self.subTest(toolhead=toolhead, path=path):
                printer = PausedPrinter()
                printer.confirm_load = False
                printer.status[TOOLHEAD_SENSOR]["filament_detected"] = True
                printer.status["box_extras"]["filament_inserted_0"] = 1
                controller = printer.status["multi_color_controller"]

                def start_unload(_):
                    controller["task"] = {"step": {"name": "BOX_UNLOAD"}, "queue": ["BOX_LOAD"]}
                    controller["operation"]["operate_state"] = 2

                def finish_unload(_):
                    controller["task"] = {"step": "BOX_IDLE", "queue": []}
                    controller["operation"]["operate_state"] = 0
                    printer.status["box_extras"]["filament_inserted_0"] = int(path)
                    printer.status[TOOLHEAD_SENSOR]["filament_detected"] = int(toolhead)

                printer.after_load = start_unload
                with patch("qidi_reload.monotonic", side_effect=[0, 1]), patch(
                    "qidi_reload.sleep", side_effect=finish_unload
                ) as wait, self.assertRaisesRegex(JobError, "failed BOX_UNLOAD from Slot 1") as caught:
                    reload_paused(printer, slot=2)
                wait.assert_called_once()
                diagnosis = str(caught.exception).split("Possible detached filament tail", 1)[1]
                self.assertEqual("toolhead sensor" in diagnosis, toolhead)
                self.assertEqual("slot 1 filament path sensor" in diagnosis, path)
                self.assertIn("PTFE tube or hub", diagnosis)
                self.assertEqual(printer.scripts, ["M109 S215", "LOAD_FILAMENT_CONTROL SLOT=1"])
                self.assertEqual(printer.status["print_stats"]["state"], "paused")

    def test_stalled_unload_reports_retained_tail_without_purge(self):
        printer = self.printer
        printer.confirm_load = False
        printer.status["box_extras"].update(box_inserted_0=0, filament_inserted_0=1)
        printer.status[TOOLHEAD_SENSOR]["filament_detected"] = True

        def stall_unload(status):
            controller = status["multi_color_controller"]
            controller["task"] = {"current_step": "BOX_UNLOAD", "current_queue": ["BOX_LOAD"]}
            controller["operation"]["operate_state"] = 2

        printer.after_load = stall_unload
        with patch("qidi_reload.monotonic", side_effect=[0, 100]), self.assertRaisesRegex(
            JobError, "slot 1 filament path sensor and toolhead sensor"
        ):
            reload_paused(printer, slot=2, purge=True)
        self.assertEqual(printer.scripts, ["M109 S215", "LOAD_FILAMENT_CONTROL SLOT=1"])

    def test_reports_rewind_fault_when_native_command_returns_after_unload(self):
        printer = self.printer
        printer.confirm_load = False
        printer.status[TOOLHEAD_SENSOR]["filament_detected"] = True
        printer.status["box_extras"]["filament_inserted_0"] = 1
        printer.after_load = lambda status: status["box_extras"].update(box_warning_info="QDE_004_025")
        with patch("qidi_reload.sleep") as wait, self.assertRaisesRegex(
            JobError, "slot 1 filament path sensor and toolhead sensor"
        ) as caught:
            reload_paused(printer, slot=2)
        wait.assert_not_called()
        self.assertIn("QDE_004_025", str(caught.exception))
        self.assertEqual(printer.scripts, ["M109 S215", "LOAD_FILAMENT_CONTROL SLOT=1"])

    def test_load_after_normal_unload_accepts_filament_from_the_new_slot(self):
        printer = self.printer
        printer.confirm_load = False
        printer.status["box_extras"].update(box_inserted_0=0, filament_inserted_0=1)
        printer.status[TOOLHEAD_SENSOR]["filament_detected"] = True
        controller = printer.status["multi_color_controller"]

        def start_unload(_):
            controller["task"] = {"current_step": "BOX_UNLOAD", "current_queue": ["BOX_LOAD"]}
            controller["operation"]["operate_state"] = 2

        def finish_load(_):
            controller["task"] = {"current_step": "BOX_IDLE", "current_queue": []}
            controller["operation"]["operate_state"] = 0
            controller["slots"]["last_loaded"] = "slot1"
            printer.status["box_extras"].update(filament_inserted_0=0, filament_inserted_1=1)

        printer.after_load = start_unload
        with patch("qidi_reload.monotonic", side_effect=[0, 1]), patch(
            "qidi_reload.sleep", side_effect=finish_load
        ):
            self.assertEqual(reload_paused(printer, slot=2), 2)
        self.assertEqual(printer.scripts, ["M109 S215", "LOAD_FILAMENT_CONTROL SLOT=1"])

    def test_purge_extrudes_once_with_modal_state_preserved(self):
        self.assertEqual(reload_paused(self.printer, purge=True), 1)
        self.assertEqual(self.printer.scripts, ["M109 S215", "LOAD_FILAMENT_CONTROL SLOT=0", PURGE_SCRIPT])
        self.assertEqual(self.printer.status["print_stats"]["state"], "paused")

    def test_purge_checks_actual_park_before_and_after_loading(self):
        self.printer.status["toolhead"]["position"][0] = 50
        with self.assertRaisesRegex(JobError, "firmware purge position"):
            reload_paused(self.printer, purge=True)
        self.assertEqual(self.printer.scripts, [])
        self.printer.status["toolhead"]["position"][0] = 10
        self.printer.after_load = lambda status: status["toolhead"]["position"].__setitem__(0, 50)
        with self.assertRaisesRegex(JobError, "firmware purge position"):
            reload_paused(self.printer, purge=True)
        self.assertNotIn(PURGE_SCRIPT, self.printer.scripts)


if __name__ == "__main__":
    unittest.main()
