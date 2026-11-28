"""Offline tests with temporary inputs and an isolated projects directory."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import init_grip_project as initializer


class InitGripProjectTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.projects = self.root / "projects"
        self.projects.mkdir()
        self.source = self.root / "download"
        self.source.mkdir()

    def run_initializer(self, *args, source=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = initializer.main(
                ["--source-dir", str(self.source if source is None else source), *map(str, args)],
                projects_dir=self.projects,
            )
        return code, stdout.getvalue(), stderr.getvalue()

    def write_input(self, relative, content):
        path = self.source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def preset(self, relative, kind, **settings):
        return self.write_input(relative, (json.dumps({"type": kind, **settings}) + "\n").encode())

    def valid_presets(self):
        return {
            "printer.json": self.preset("nested/Max4.json", "machine", printer_model="Qidi X-Max 4"),
            "process.json": self.preset("quality.json", "process"),
            "filament.json": self.preset("polymer.json", "filament"),
        }

    def recipe(self, project=initializer.DEFAULT_PROJECT):
        path = self.projects / project / "max4-auto-slice.toml"
        return tomllib.loads(path.read_text(encoding="utf-8"))

    def test_discovers_mesh_and_flattened_presets_and_writes_recipe(self):
        mesh = self.write_input("mesh/sample.STL", b"solid sample\nendsolid sample\n")
        self.write_input("already-sliced.gcode.3mf", b"not an input model")
        presets = self.valid_presets()

        code, stdout, stderr = self.run_initializer()

        self.assertEqual((code, stderr), (0, ""))
        self.assertEqual(stdout.count("Copied "), 4)
        project = self.projects / initializer.DEFAULT_PROJECT
        self.assertEqual((project / mesh.name).read_bytes(), mesh.read_bytes())
        files = {"max4-auto-slice.toml", mesh.name}
        for name, source in presets.items():
            relative = f"sliced/profiles/{name}"
            self.assertEqual((project / relative).read_bytes(), source.read_bytes())
            files.add(relative)
        self.assertEqual({p.relative_to(project).as_posix() for p in project.rglob("*") if p.is_file()}, files)
        self.assertEqual(self.recipe(), {
            "source_files": ["sample.STL"],
            "machine_preset": "sliced/profiles/printer.json",
            "process_preset": "sliced/profiles/process.json",
            "filament_preset": "sliced/profiles/filament.json",
            "bed_type": "Textured PEI Plate",
        })

    def test_all_overrides_work_without_a_source_directory(self):
        presets = self.valid_presets()
        mesh = self.write_input('sample "é".3mf', b"test 3mf payload")
        project = "023 My exact project"

        code, stdout, stderr = self.run_initializer(
            "--project", project, "--bed-type", "Engineering Plate",
            "--mesh", mesh, "--printer-json", presets["printer.json"],
            "--process-json", presets["process.json"], "--filament-json", presets["filament.json"],
            source=self.root / "no-directory",
        )

        self.assertEqual((code, stderr), (0, ""))
        self.assertEqual(stdout.count("Copied "), 4)
        self.assertEqual(self.recipe(project)["source_files"], [mesh.name])
        self.assertEqual(self.recipe(project)["bed_type"], "Engineering Plate")
        self.assertEqual((self.projects / project / mesh.name).read_bytes(), mesh.read_bytes())

    def test_a_single_override_resolves_ambiguity_while_other_inputs_are_discovered(self):
        self.valid_presets()
        self.write_input("first.stl", b"first mesh")
        chosen = self.write_input("second.3mf", b"chosen mesh")

        code, _, stderr = self.run_initializer("--mesh", chosen)

        self.assertEqual((code, stderr), (0, ""))
        self.assertEqual(self.recipe()["source_files"], [chosen.name])

    def test_step_only_source_creates_an_incomplete_recipe(self):
        self.write_input("sample.step", b"STEP fixture")

        code, stdout, stderr = self.run_initializer()

        self.assertEqual(code, 1)
        self.assertIn("Created", stdout)
        self.assertEqual(self.recipe()["source_files"], [])
        for flag, _ in initializer.INPUTS.values():
            self.assertIn(flag, stderr)
        project = self.projects / initializer.DEFAULT_PROJECT
        self.assertEqual({p.name for p in project.iterdir()}, {"sliced", "max4-auto-slice.toml"})
        self.assertEqual(list((project / "sliced" / "profiles").iterdir()), [])

    def test_ambiguous_inputs_are_reported_without_choosing_an_arbitrary_file(self):
        self.valid_presets()
        self.preset("draft.json", "process")
        self.write_input("first.stl", b"first mesh")
        self.write_input("second.3mf", b"second mesh")

        code, stdout, stderr = self.run_initializer()

        self.assertEqual(code, 1)
        self.assertEqual(stdout.count("Copied "), 2)
        for label in ("--mesh", "--process-json", "first.stl", "second.3mf", "draft.json", "quality.json"):
            self.assertIn(label, stderr)
        self.assertEqual(self.recipe()["source_files"], [])

    def test_invalid_presets_are_reported_in_discovery_and_overrides(self):
        self.write_input("sample.stl", b"test mesh")
        self.preset("wrong-machine.json", "machine", printer_model="Different model")
        self.preset("inherited-process.json", "process", inherits="Base process")
        self.preset("valid-filament.json", "filament")
        invalid = self.write_input("invalid-filament.json", b"broken JSON")

        code, stdout, stderr = self.run_initializer("--filament-json", invalid)

        self.assertEqual(code, 1)
        self.assertEqual(stdout.count("Copied "), 1)
        for label in ("Qidi X-Max 4", "flattened process preset", "--filament-json", "invalid-filament.json"):
            self.assertIn(label, stderr)
        self.assertEqual(self.recipe()["source_files"], ["sample.stl"])

    def test_denied_source_is_reported_and_the_recipe_is_created(self):
        def denied(source, *, on_error):
            on_error(PermissionError(1, "Operation not permitted", source))
            return ()

        with patch.object(Path, "walk", denied):
            code, _, stderr = self.run_initializer()

        self.assertEqual(code, 1)
        self.assertIn("Operation not permitted", stderr)
        self.assertIn(str(self.source), stderr)
        self.assertEqual(self.recipe()["source_files"], [])

    def test_failed_copy_leaves_no_partial_mesh(self):
        self.write_input("sample.stl", b"test mesh")

        def failed_copy(_source, destination):
            destination.write(b"incomplete")
            raise OSError("interrupted copy")

        with patch.object(initializer.shutil, "copyfileobj", failed_copy):
            code, _, stderr = self.run_initializer()

        self.assertEqual(code, 1)
        self.assertIn("interrupted copy", stderr)
        self.assertEqual(self.recipe()["source_files"], [])
        self.assertFalse((self.projects / initializer.DEFAULT_PROJECT / "sample.stl").exists())

    def test_preserves_existing_projects_and_rejects_paths_as_names(self):
        existing = self.projects / "existing"
        existing.mkdir()
        recipe = existing / "max4-auto-slice.toml"
        recipe.write_text("# existing recipe\n", encoding="utf-8")
        alias = self.projects / "redirected"
        alias.symlink_to(existing, target_is_directory=True)
        for name in ("existing", "redirected", "../outside", "/absolute", initializer.PROTECTED_PROJECT):
            with self.subTest(name=name):
                code, _, _ = self.run_initializer("--project", name)
                self.assertEqual(code, 1)
        self.assertEqual(set(self.projects.iterdir()), {existing, alias})
        self.assertEqual(list(existing.iterdir()), [recipe])
        self.assertEqual(recipe.read_text(encoding="utf-8"), "# existing recipe\n")

    def test_discovery_and_overrides_skip_the_protected_project(self):
        protected = self.projects / initializer.PROTECTED_PROJECT
        protected.mkdir()
        protected_mesh = protected / "protected.stl"
        protected_mesh.write_bytes(b"separate project fixture")
        alias = self.root / "redirected"
        alias.symlink_to(protected, target_is_directory=True)

        code, stdout, stderr = self.run_initializer(source=self.projects)
        self.assertEqual(code, 1)
        self.assertNotIn("Copied", stdout)
        self.assertNotIn(protected_mesh.name, stderr)

        code, stdout, stderr = self.run_initializer(
            "--project", "next", "--mesh", alias / protected_mesh.name,
            source=alias,
        )
        self.assertEqual(code, 1)
        self.assertNotIn("Copied", stdout)
        self.assertIn("outside the protected project", stderr)


if __name__ == "__main__":
    unittest.main()
