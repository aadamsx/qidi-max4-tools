"""Offline coverage for guarded printer shortcuts and MCP dispatch."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


CLI = Path(__file__).with_name("printer_mcp.py")


def invoke(*arguments):
    output, errors = io.StringIO(), io.StringIO()
    with patch.object(sys, "argv", [str(CLI), *arguments]), redirect_stdout(output), redirect_stderr(errors):
        try:
            runpy.run_path(str(CLI), run_name="__main__")
        except SystemExit as result:
            return result.code, output.getvalue(), errors.getvalue()
    return 0, output.getvalue(), errors.getvalue()


class PrinterMcpCliTests(unittest.TestCase):
    @patch("subprocess.Popen")
    @patch("qidi.main", return_value=0)
    def test_reload_passes_validated_json_to_the_same_guarded_cli(self, qidi_main, popen):
        code, output, error = invoke("reload", '{"slot":2,"temp":218.5,"purge":true}')
        self.assertEqual((code, output, error), (0, "", ""))
        qidi_main.assert_called_once_with(["reload", "--slot", "2", "--temp", "218.5", "--purge"])
        popen.assert_not_called()

    @patch("subprocess.Popen")
    @patch("qidi.main")
    def test_reload_rejects_non_boolean_purge_before_dispatch(self, qidi_main, popen):
        code, _, error = invoke("reload", '{"purge":"false"}')
        self.assertEqual(code, 2)
        self.assertIn("purge boolean", error)
        qidi_main.assert_not_called()
        popen.assert_not_called()

    @patch("subprocess.Popen")
    @patch("qidi.main")
    def test_box_uses_qidi_json_output_and_exit_code(self, qidi_main, popen):
        def report(_args):
            print('{"slots": []}')
            return 1

        qidi_main.side_effect = report

        code, output, errors = invoke("box")

        self.assertEqual((code, output, errors), (1, '{"slots": []}\n', ""))
        qidi_main.assert_called_once_with(["box", "--json"])
        popen.assert_not_called()

    @patch("subprocess.Popen")
    def test_box_exposes_the_same_compact_busy_report_as_the_cli(self, popen):
        from test_qidi import FakeBox, invoke as invoke_qidi, set_box_busy

        box = FakeBox()
        set_box_busy(box)
        box.status["box_stepper slot1"] = {"runout_button": None}

        with patch("qidi.Printer", return_value=box):
            expected = invoke_qidi("box", "--json")
            bridge = invoke("box")

        self.assertEqual(bridge, expected)
        self.assertEqual((bridge[0], bridge[2]), (0, ""))
        report = json.loads(bridge[1])
        self.assertFalse(report["ready"])
        self.assertEqual(report["task"]["current_queue"], ["BOX_CUT", "BOX_UNLOAD", "BOX_LOAD"])
        self.assertNotIn("box_stepper slot1", report["observed"])
        self.assertFalse(box.scripts)
        popen.assert_not_called()

    @patch("subprocess.Popen")
    @patch("qidi.main")
    def test_box_help_and_argument_errors_do_not_make_requests(self, qidi_main, popen):
        code, output, errors = invoke("box", "--help")
        self.assertEqual((code, errors), (0, ""))
        self.assertIn("printer_mcp.py box", output)

        for arguments in (("{}",), ("--arguments-file", "unused.json")):
            with self.subTest(arguments=arguments):
                code, output, errors = invoke("box", *arguments)
                self.assertEqual((code, output), (2, ""))
                self.assertIn("box does not accept MCP arguments", errors)

        qidi_main.assert_not_called()
        popen.assert_not_called()

    @patch("subprocess.Popen")
    @patch("qidi.main")
    def test_object_shortcuts_use_guarded_cli_json_and_exit_status(self, qidi_main, popen):
        def report(_args):
            print('{"objects": []}')
            return 1

        qidi_main.side_effect = report
        cases = (
            (("objects",), ["objects", "--json"]),
            (("objects", "{}"), ["objects", "--json"]),
            (("exclude", '{"list":true}'), ["exclude", "--json", "--list"]),
            (("exclude", '{"target":2}'), ["exclude", "--json", "--index", "2"]),
            (("exclude", '{"target":"2"}'), ["exclude", "--json", "--name=2"]),
            (("exclude", '{"target":"Part_01"}'), ["exclude", "--json", "--name=Part_01"]),
            (("exclude", '{"target":"--list"}'), ["exclude", "--json", "--name=--list"]),
        )
        for arguments, expected in cases:
            with self.subTest(arguments=arguments):
                qidi_main.reset_mock()
                self.assertEqual(invoke(*arguments), (1, '{"objects": []}\n', ""))
                qidi_main.assert_called_once_with(expected)
        popen.assert_not_called()

    @patch("subprocess.Popen")
    @patch("qidi.main")
    def test_object_shortcuts_reject_bad_arguments_before_dispatch(self, qidi_main, popen):
        cases = (
            (("objects", '{"unexpected":true}'), "empty JSON object"),
            (("objects", '[]'), "empty JSON object"),
            (("exclude",), "target name or a positive 1-based index"),
            (("exclude", '{"target":true}'), "target name or a positive 1-based index"),
            (("exclude", '{"target":0}'), "target name or a positive 1-based index"),
            (("exclude", '{"target":" "}'), "target name or a positive 1-based index"),
            (("exclude", '{"list":"true"}'), "boolean list"),
            (("exclude", '{"list":true,"target":2}'), "cannot be combined"),
            (("exclude", '{"name":"part"}'), "with target or list"),
        )
        for arguments, message in cases:
            with self.subTest(arguments=arguments):
                code, output, errors = invoke(*arguments)
                self.assertEqual((code, output), (2, ""))
                self.assertIn(message, errors)
        qidi_main.assert_not_called()
        popen.assert_not_called()

    @patch("selectors.DefaultSelector")
    @patch("subprocess.Popen")
    def test_mcp_dispatch_keeps_default_inline_and_file_arguments(self, popen, selector):
        selector.return_value.__enter__.return_value.select.return_value = [True]
        result = {"structuredContent": {"status": {}}}
        replies = '\n'.join(json.dumps(reply) for reply in (
            {"id": 1, "result": {}}, {"id": 2, "result": result},
        ))
        tool = "moonraker_objects_query"
        with TemporaryDirectory() as directory:
            home = Path(directory)
            config = home / ".codex" / "config.toml"
            config.parent.mkdir()
            config.write_text(
                '[mcp_servers.qidi_max4]\n'
                'command = "mock-bridge"\n'
                'enabled_tools = ["moonraker_objects_query"]\n', encoding="utf-8",
            )
            arguments = home / "args.json"
            arguments.write_text('{"objects": {"print_stats": ["state"]}}', encoding="utf-8")
            cases = (
                ((), {}),
                (('{"objects": {}}',), {"objects": {}}),
                (("--arguments-file", str(arguments)), {"objects": {"print_stats": ["state"]}}),
            )
            with patch.object(Path, "home", return_value=home):
                for cli_args, expected in cases:
                    with self.subTest(cli_args=cli_args):
                        process = popen.return_value
                        process.stdin.write.reset_mock()
                        process.stdout = io.StringIO(replies)
                        code, output, errors = invoke(tool, *cli_args)
                        self.assertEqual((code, errors), (0, ""))
                        self.assertEqual(json.loads(output), result)
                        outgoing = json.loads(process.stdin.write.call_args.args[0])
                        self.assertEqual(outgoing["method"], "tools/call")
                        self.assertEqual(outgoing["params"], {"name": tool, "arguments": expected})


if __name__ == "__main__":
    unittest.main()
