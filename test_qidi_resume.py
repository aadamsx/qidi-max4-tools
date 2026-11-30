"""Offline coverage for Max4 paused-job thermal and resume verification."""

from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch

from qidi_box import JobError
from qidi_resume import RESUME_MACRO, at_temperature, resume_print


FILENAME = "offline-example.gcode"


def snapshot(*, state="paused", phase="pausing", target=220, actual=220, saved=220,
             filename=FILENAME, ready="ready", **objects):
    return {
        "webhooks": {"state": ready},
        "print_stats": {"state": state, "filename": filename},
        "print_stats_manager": {"main_status": phase},
        "pause_resume": {"is_paused": state == "paused"},
        "virtual_sdcard": {"is_active": state == "printing"},
        "extruder": {"temperature": actual, "target": target, "can_extrude": actual >= 150},
        RESUME_MACRO: {"saved_extruder_temp": saved},
        "configfile": {"settings": {"extruder": {"min_extrude_temp": 150, "max_temp": 350}}},
        **objects,
    }


def console(message, time=1):
    return {"type": "response", "message": message, "time": time}


class ResumePrinter:
    def __init__(self, states, *, console_reads=(), resume_error=None, heat_error=None):
        self.states = iter(states)
        self.console_reads = iter(console_reads)
        self.resume_error = resume_error
        self.heat_error = heat_error
        self.actions = []

    def call(self, tool, arguments, *, timeout):
        if tool == "moonraker_objects_query":
            return {"status": next(self.states)}
        if tool == "moonraker_gcode_store":
            return {"gcode_store": next(self.console_reads, [])}
        self.actions.append((tool, arguments))
        if tool == "moonraker_print_resume" and self.resume_error:
            raise self.resume_error
        if tool == "moonraker_gcode_script" and arguments["script"].startswith("M109 ") and self.heat_error:
            raise self.heat_error
        return {"ok": True}


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("qidi_resume.time.sleep"))
        self.output = self.enterContext(redirect_stdout(StringIO()))

    def test_cold_nozzle_recovers_stock_pause_macro_target_before_resume(self):
        cold = snapshot(target=0, actual=40, saved=215)
        heating = snapshot(target=215, actual=183, saved=215)
        hot = snapshot(target=215, actual=215, saved=215)
        printing = snapshot(state="printing", phase="printing", target=215, actual=215, saved=0)
        printer = ResumePrinter([cold, heating, hot, hot, printing, printing],
                                heat_error=JobError("G-code session timed out"))

        resume_print(printer)

        self.assertEqual(printer.actions, [
            ("moonraker_gcode_script", {"script": "M109 S215"}),
            ("moonraker_print_resume", {}),
        ])
        self.assertIn("Confirmed printing", self.output.getvalue())

    def test_explicit_temperature_is_used_by_both_cli_and_stock_resume_macro(self):
        initial = snapshot(target=0, actual=50, saved=215)
        hot = snapshot(target=230, actual=230, saved=215)
        synced = snapshot(target=230, actual=230, saved=230)
        printing = snapshot(state="printing", phase="printing", target=230, actual=230, saved=0)
        printer = ResumePrinter([initial, hot, synced, synced, printing, printing])

        resume_print(printer, 230)

        self.assertEqual(printer.actions, [
            ("moonraker_gcode_script", {"script": "M109 S230"}),
            ("moonraker_gcode_script", {
                "script": "SET_GCODE_VARIABLE MACRO=RESUME_PRINT VARIABLE=saved_extruder_temp VALUE=230",
            }),
            ("moonraker_print_resume", {}),
        ])

    def test_overshoot_passes_after_heating_and_at_final_readback(self):
        initial = snapshot(target=0, actual=50, saved=200)
        hot = snapshot(target=200, actual=203.5, saved=200)
        printing = snapshot(state="printing", phase="printing", target=200, actual=203.5, saved=0)
        printer = ResumePrinter([initial, hot, hot, printing, printing])

        resume_print(printer, 200)

        self.assertEqual(printer.actions, [
            ("moonraker_gcode_script", {"script": "M109 S200"}),
            ("moonraker_print_resume", {}),
        ])
        self.assertIn("Confirmed printing", self.output.getvalue())

    def test_matching_overshoot_needs_extrusion_permission(self):
        status = snapshot(target=200, actual=203.5, saved=200)
        self.assertTrue(at_temperature(status, 200))
        status["extruder"]["can_extrude"] = False
        self.assertFalse(at_temperature(status, 200))
        del status["extruder"]["can_extrude"]
        self.assertFalse(at_temperature(status, 200))

    def test_lower_target_waits_until_the_nozzle_has_cooled(self):
        initial = snapshot(target=245, actual=245, saved=210)
        hot = snapshot(target=210, actual=245, saved=210)
        cool = snapshot(target=210, actual=211, saved=210)
        printing = snapshot(state="printing", phase="printing", target=210, actual=210, saved=0)
        printer = ResumePrinter([initial, hot, cool, cool, printing, printing],
                                heat_error=JobError("Temperature wait session timed out"))

        resume_print(printer, 210)

        self.assertEqual(printer.actions, [
            ("moonraker_gcode_script", {"script": "M109 S210"}),
            ("moonraker_print_resume", {}),
        ])

    def test_rejects_unknown_or_out_of_range_temperature_without_mutation(self):
        for requested, pattern in ((None, "No verified active or saved"), (900, "outside the verified")):
            with self.subTest(requested=requested):
                printer = ResumePrinter([snapshot(target=0, actual=33, saved=0)])
                with self.assertRaisesRegex(JobError, pattern):
                    resume_print(printer, requested)
                self.assertEqual(printer.actions, [])

    def test_already_printing_is_not_resumed_or_reheated(self):
        printer = ResumePrinter([snapshot(state="printing", phase="printing")])
        with self.assertRaisesRegex(JobError, "Pause is not confirmed"):
            resume_print(printer, 230)
        self.assertEqual(printer.actions, [])

    def test_changed_job_after_preheat_is_never_resumed(self):
        printer = ResumePrinter([
            snapshot(target=0, actual=33),
            snapshot(target=220, actual=210, filename="other.gcode"),
        ])
        with self.assertRaisesRegex(JobError, "Active print changed"):
            resume_print(printer)
        self.assertEqual(printer.actions, [("moonraker_gcode_script", {"script": "M109 S220"})])

    def test_resume_polls_past_an_endpoint_timeout_and_waits_for_stock_phase(self):
        initial = snapshot()
        printing = snapshot(state="printing", phase="printing", saved=0)
        printer = ResumePrinter([
            initial,
            initial,
            snapshot(phase="extruder_heating"),
            snapshot(state="printing", phase="purging"),
            printing,
            printing,
        ], resume_error=JobError("MCP session timed out"))

        resume_print(printer)

        self.assertEqual(printer.actions, [("moonraker_print_resume", {})])
        self.assertIn("Confirmed printing", self.output.getvalue())

    def test_rejection_reports_new_console_fault_and_tail(self):
        initial = snapshot()
        old = console("!! Previous error")
        fault = console("// Please load filament", 2)
        printer = ResumePrinter([initial, initial, initial], console_reads=([old], [old, fault]))

        with self.assertRaises(JobError) as raised:
            resume_print(printer)

        message = str(raised.exception)
        self.assertIn("Klipper blocked resume: // Please load filament", message)
        self.assertIn("Recent Klipper console messages", message)
        self.assertIn("Previous error", message)
        self.assertEqual(printer.actions, [("moonraker_print_resume", {})])

    def test_repaused_job_reports_console_without_resubmitting_resume(self):
        initial = snapshot()
        printing = snapshot(state="printing", phase="printing", saved=0)
        printer = ResumePrinter([initial, initial, printing, initial],
                                console_reads=([], [console("Runout warning")]))

        with self.assertRaisesRegex(JobError, "paused again.*\nRecent Klipper console messages\n  Runout warning"):
            resume_print(printer)

        self.assertEqual(printer.actions, [("moonraker_print_resume", {})])

    def test_phase_can_report_repause_before_virtual_sdcard_starts(self):
        initial = snapshot()
        printer = ResumePrinter([initial, initial, snapshot(phase="purging"), initial],
                                console_reads=([], [], [console("Pausing after purge")]))

        with self.assertRaisesRegex(JobError, "paused again"):
            resume_print(printer)

        self.assertEqual(printer.actions, [("moonraker_print_resume", {})])

    def test_saved_override_readback_change_prevents_resume(self):
        initial = snapshot(target=230, actual=230, saved=215)
        synced = snapshot(target=230, actual=230, saved=230)
        printer = ResumePrinter([initial, synced, initial])

        with self.assertRaisesRegex(JobError, "saved resume temperature changed"):
            resume_print(printer, 230)

        self.assertEqual(printer.actions, [
            ("moonraker_gcode_script", {
                "script": "SET_GCODE_VARIABLE MACRO=RESUME_PRINT VARIABLE=saved_extruder_temp VALUE=230",
            }),
        ])

    def test_new_box_warning_blocks_resume_and_includes_console(self):
        initial = snapshot()
        warning = snapshot(box_extras={"box_warning_info": {"message": "Check feed path"}})
        printer = ResumePrinter([initial, initial, warning],
                                console_reads=([], [console("Feed path was interrupted")]))

        with self.assertRaises(JobError) as raised:
            resume_print(printer)

        self.assertIn("Check feed path", str(raised.exception))
        self.assertIn("Feed path was interrupted", str(raised.exception))
        self.assertEqual(printer.actions, [("moonraker_print_resume", {})])

    def test_current_controller_warning_also_blocks_resume(self):
        initial, warning = snapshot(), snapshot()
        warning["multi_color_controller"] = {"box_warning_info": [{"message": "Check the filament buffer"}]}
        printer = ResumePrinter([initial, initial, warning])

        with self.assertRaisesRegex(JobError, "Check the filament buffer"):
            resume_print(printer)

        self.assertEqual(printer.actions, [("moonraker_print_resume", {})])


if __name__ == "__main__":
    unittest.main()
