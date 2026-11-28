"""Offline hole-band tests using disposable STL frames and boxes."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import patch

try:
    from manifold3d import Manifold
    import trimesh
except ModuleNotFoundError as error:
    if error.name not in {"manifold3d", "numpy", "trimesh"}:
        raise
    Manifold = None


def setUpModule():
    if Manifold is None:
        raise unittest.SkipTest("Run the hole-band tests with the modeling virtual environment.")


class MeshHoleFillTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="qidi-mesh-hole-fill-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source = self.export_shape('frame "fixture".stl', self.make_frame())
        self.source_bytes = self.source.read_bytes()

    @staticmethod
    def make_frame(holes=((6, 4, 10, 8),), *, height=4):
        frame = Manifold.cube((20, 12, height))
        for x_min, y_min, x_max, y_max in holes:
            opening = Manifold.cube((x_max - x_min, y_max - y_min, height + 2))
            frame -= opening.translate((x_min, y_min, -1))
        return frame

    def export_shape(self, name, shape):
        path = self.root / name
        converted = shape.to_mesh()
        mesh = trimesh.Trimesh(vertices=converted.vert_properties[:, :3], faces=converted.tri_verts)
        self.assertTrue(mesh.is_volume)
        mesh.export(path)
        return path

    @staticmethod
    def run_scan(*args):
        import mesh_hole_fill

        stdout, stderr = io.StringIO(), io.StringIO()
        argv = ["mesh_hole_fill.py", *map(str, args)]
        with patch.object(sys, "argv", argv), redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                mesh_hole_fill.main()
            except SystemExit as error:
                return error.code, stdout.getvalue(), stderr.getvalue()
        return 0, stdout.getvalue(), stderr.getvalue()

    def run_script(self, script_name, *args):
        script = Path(__file__).with_name(script_name).resolve()
        return subprocess.run(
            [sys.executable, "-B", str(script), *map(str, args)],
            cwd=self.root, capture_output=True, text=True, timeout=30,
        )

    def assert_rejected(self, result, message):
        code, _, stderr = result
        self.assertEqual(code, 2, stderr)
        self.assertIn(message, stderr)
        self.assertNotIn("Traceback", stderr)

    def test_scan_lists_observed_heights_without_writing_files(self):
        code, stdout, stderr = self.run_scan(
            self.source, "--z-min", 1, "--z-max", 3, "--z-step", 0.5,
        )

        self.assertEqual((code, stderr), (0, ""))
        self.assertIn(f"Found 1 hole band(s) in {self.source.name}", stdout)
        self.assertIn("[1] X[6.00, 10.00] Y[4.00, 8.00]", stdout)
        self.assertIn("observed Z[1, 3]", stdout)
        self.assertIn("estimated Z[1, 3]", stdout)
        self.assertIn("hits=5", stdout)
        self.assertIn("slices: 1, 1.5, 2, 2.5, 3", stdout)
        self.assertEqual(set(self.root.iterdir()), {self.source})
        self.assertEqual(self.source.read_bytes(), self.source_bytes)

    def test_missing_cut_splits_bands_and_midpoints_estimate_expansion(self):
        frame = self.make_frame()
        stacked = self.export_shape("stacked frames.stl", frame + frame.translate((0, 0, 8)))

        code, stdout, stderr = self.run_scan(stacked, "--z-list", "10,1,9,5,2,2")

        self.assertEqual((code, stderr), (0, ""))
        self.assertIn("Found 2 hole band(s)", stdout)
        self.assertRegex(stdout, r"\[1\].*observed Z\[1, 2\].*estimated Z\[1, 3\.5\].*hits=2")
        self.assertRegex(stdout, r"\[2\].*observed Z\[9, 10\].*estimated Z\[7, 10\].*hits=2")
        self.assertIn("slices: 1, 2", stdout)
        self.assertIn("slices: 9, 10", stdout)

    def test_unclassifiable_cut_breaks_continuity(self):
        open_face = trimesh.Trimesh(
            vertices=[[30, 0, 1.5], [32, 0, 2.5], [30, 2, 2.5]], faces=[[0, 1, 2]],
        )
        source = self.root / "frame with an open section.stl"
        trimesh.util.concatenate([trimesh.load_mesh(self.source), open_face]).export(source)

        code, stdout, stderr = self.run_scan(source, "--z-list", "1,2,3", "--min-hits", 1)

        self.assertEqual((code, stderr), (0, ""))
        self.assertIn("Found 2 hole band(s)", stdout)
        self.assertRegex(stdout, r"\[1\].*observed Z\[1, 1\].*hits=1")
        self.assertRegex(stdout, r"\[2\].*observed Z\[3, 3\].*hits=1")

    def test_center_tolerance_uses_distance_between_adjacent_cuts(self):
        lower = self.make_frame(((4, 3, 6, 5),), height=2)
        upper = self.make_frame(((6.5, 5.5, 8.5, 7.5),), height=2).translate((0, 0, 4))
        shifted = self.export_shape("shifted openings.stl", lower + upper)

        for tolerance, count in ((3.5, 0), (3.6, 1)):
            with self.subTest(tolerance=tolerance):
                code, stdout, stderr = self.run_scan(shifted, "--z-list", "1,5", "--xy-tol", tolerance)
                self.assertEqual((code, stderr), (0, ""))
                self.assertIn(f"Found {count} hole band(s)", stdout)
                if count:
                    self.assertIn("X[4.00, 8.50] Y[3.00, 7.50]", stdout)
                    self.assertIn("hits=2", stdout)

    def test_wide_match_tolerance_preserves_separate_holes_and_selection(self):
        frame = self.make_frame(((3, 4, 5, 8), (9, 4, 11, 8)))
        source = self.export_shape("two openings.stl", frame)
        destination = self.root / "selected band"

        code, stdout, stderr = self.run_scan(
            source, "--z-list", "1,2,3", "--xy-tol", 10,
            "--hole", 2, "--emit-dir", destination,
        )

        self.assertEqual((code, stderr), (0, ""))
        self.assertIn("Found 2 hole band(s)", stdout)
        self.assertNotIn("[1] X[", stdout)
        self.assertIn("[2] X[9.00, 11.00] Y[4.00, 8.00]", stdout)
        self.assertIn("hits=3", stdout)
        recipe_path = destination / "candidate-reinforcement.toml"
        recipe = tomllib.loads(recipe_path.read_text(encoding="utf-8"))
        (region,) = recipe["regions"]
        self.assertEqual(region["addition"], "plug-2.stl")
        self.assertEqual(set(destination.iterdir()), {recipe_path, destination / "plug-2.stl"})

    def test_generated_plug_is_watertight_and_recipe_runs(self):
        destination = self.root / "candidate files"
        scan = self.run_script(
            "mesh_hole_fill.py", self.source, "--z-min", 1, "--z-max", 3, "--z-step", 0.5,
            "--pad-xy", 1, "--pad-z", 0.5, "--float32-margin", 0.01, "--emit-dir", destination,
        )

        self.assertEqual(scan.returncode, 0, scan.stderr)
        recipe_path = destination / "candidate-reinforcement.toml"
        recipe = tomllib.loads(recipe_path.read_text(encoding="utf-8"))
        self.assertEqual(Path(recipe["source"]), self.source)
        self.assertEqual((destination / recipe["output"]).resolve(), destination / "reinforced-out.stl")
        self.assertEqual((destination / recipe["report"]).resolve(), destination / "reinforced-report.json")
        (region,) = recipe["regions"]
        self.assertEqual(region["min_xyz"], [5, 3, 0.5])
        self.assertEqual(region["max_xyz"], [11, 9, 3.5])
        self.assertEqual(region["addition"], "plug-1.stl")
        plug_path = destination / region["addition"]
        plug_bytes = plug_path.read_bytes()
        plug = trimesh.load_mesh(plug_path)
        self.assertTrue(plug.is_volume)
        for actual, expected in zip(plug.bounds, ((5.01, 3.01, 0.51), (10.99, 8.99, 3.49)), strict=True):
            for actual_coordinate, expected_coordinate in zip(actual, expected, strict=True):
                self.assertAlmostEqual(actual_coordinate, expected_coordinate, places=5)

        reinforced = self.run_script("mesh_reinforce.py", recipe_path)

        self.assertEqual(reinforced.returncode, 0, reinforced.stderr)
        output = trimesh.load_mesh(destination / "reinforced-out.stl")
        self.assertTrue(output.is_volume)
        report = json.loads((destination / "reinforced-report.json").read_bytes())
        self.assertAlmostEqual(report["regions"][0]["added_volume_mm3"], 47.68, places=3)
        self.assertEqual(self.source.read_bytes(), self.source_bytes)
        self.assertEqual(plug_path.read_bytes(), plug_bytes)

    def test_existing_destination_and_dangling_link_are_preserved(self):
        directory = self.root / "existing"
        directory.mkdir()
        protected = directory / "plug-1.stl"
        protected.write_bytes(b"preserve these bytes")
        unused = self.root / "unused destination"
        link = self.root / "linked destination"
        link.symlink_to(unused, target_is_directory=True)

        for destination in (directory, link):
            with self.subTest(destination=destination.name):
                result = self.run_scan(self.source, "--z-list", "1,2", "--emit-dir", destination)
                self.assert_rejected(result, "exist")

        self.assertEqual(protected.read_bytes(), b"preserve these bytes")
        self.assertTrue(link.is_symlink())
        self.assertFalse(unused.exists())

    def test_other_mesh_format_can_scan_and_use_an_explicit_stl_source(self):
        scan_source = self.root / "scan.obj"
        trimesh.load_mesh(self.source).export(scan_source)
        destination = self.root / "candidate files"

        code, stdout, stderr = self.run_scan(scan_source, "--z-list", "1,2")
        self.assertEqual((code, stderr), (0, ""))
        self.assertIn("Found 1 hole band(s)", stdout)
        self.assert_rejected(
            self.run_scan(scan_source, "--z-list", "1,2", "--emit-dir", destination), "STL source",
        )
        self.assertFalse(destination.exists())

        code, _, stderr = self.run_scan(
            scan_source, "--z-list", "1,2", "--emit-dir", destination,
            "--source-for-toml", self.source, "--margin", 0,
        )
        self.assertEqual((code, stderr), (0, ""))
        recipe = tomllib.loads((destination / "candidate-reinforcement.toml").read_text(encoding="utf-8"))
        self.assertEqual(Path(recipe["source"]), self.source)

    def test_invalid_margin_or_selection_creates_no_output(self):
        for flag, value, message in (
            ("--float32-margin", 20, "margin"), ("--hole", 2, "hole"), ("--xy-tol", "nan", "--xy-tol"),
        ):
            with self.subTest(flag=flag):
                destination = self.root / "invalid output"
                result = self.run_scan(self.source, "--z-list", "1,2", flag, value, "--emit-dir", destination)
                self.assert_rejected(result, message)
                self.assertFalse(destination.exists())

    def test_no_bands_does_not_create_empty_recipe(self):
        destination = self.root / "empty"
        code, stdout, stderr = self.run_scan(self.source, "--z-list", "8,9", "--emit-dir", destination)

        self.assertEqual((code, stderr), (0, ""))
        self.assertIn("Found 0 hole band(s)", stdout)
        self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
