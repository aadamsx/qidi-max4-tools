"""Offline wall-thickening tests using a disposable synthetic enclosure."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
    import trimesh
except ModuleNotFoundError as error:
    if error.name not in {"numpy", "trimesh"}:
        raise
    trimesh = None


def setUpModule():
    if trimesh is None or "manifold" not in trimesh.boolean.engines_available:
        raise unittest.SkipTest("Run wall-thickening tests with the modeling virtual environment.")


class MeshWallThickenTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="qidi-wall-thicken-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source = self.root / "source enclosure.stl"
        self.output = self.root / "thickened enclosure.stl"
        self.report = self.root / "wall report.json"
        outer = trimesh.creation.box(bounds=[[0, 0, 0], [14, 12, 10]])
        cavity = trimesh.creation.box(bounds=[[2, 2, 2], [12, 10, 11]])
        opening = trimesh.creation.box(bounds=[[11, 5, 4], [15, 7, 6]])
        enclosure = trimesh.boolean.difference([outer, cavity, opening], engine="manifold")
        enclosure.export(self.source)
        self.source_bytes = self.source.read_bytes()
        self.source_mesh = trimesh.load_mesh(self.source)

    def run_thicken(self, offset, *options):
        script = Path(__file__).resolve().parents[1] / "mesh_wall_thicken.py"
        return subprocess.run(
            [sys.executable, "-B", str(script), "--source", str(self.source),
             "--output", str(self.output), "--axis", "x", "--offset", str(offset),
             "--min-xyz", "14", "0", "0", "--max-xyz", str(14 + offset), "12", "10", *options],
            cwd=self.root, capture_output=True, text=True, timeout=30,
        )

    def assert_zero_volume(self, mesh):
        if not mesh.is_empty:
            # A coincident boundary can contribute faces without enclosing volume.
            with np.errstate(divide="ignore", invalid="ignore"):
                self.assertAlmostEqual(float(mesh.volume), 0.0, places=6)

    def assert_thickened_result(self, result, offset):
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("watertight=True | bodies=1", result.stdout)
        mesh = trimesh.load_mesh(self.output)
        self.assertTrue(mesh.is_watertight)
        self.assertTrue(mesh.is_volume)
        self.assertEqual(len(mesh.split(only_watertight=False)), 1)
        self.assertEqual(mesh.bounds.tolist(), [[0, 0, 0], [14 + offset, 12, 10]])
        self.assertAlmostEqual(mesh.volume - self.source_mesh.volume, (12 * 10 - 2 * 2) * offset)
        self.assertEqual(self.source.read_bytes(), self.source_bytes)

        opening = trimesh.creation.box(bounds=[[12, 5, 4], [14 + offset, 7, 6]])
        cavity = trimesh.creation.box(bounds=[[2, 2, 2], [12, 10, 10]])
        for void in (opening, cavity):
            self.assert_zero_volume(trimesh.boolean.intersection([mesh, void], engine="manifold"))
        return mesh

    def test_single_step_expands_wall_and_preserves_opening(self):
        self.assert_thickened_result(self.run_thicken(1.0), 1.0)

    def test_three_steps_fill_wall_beyond_original_thickness(self):
        offset = 4.5
        result = self.run_thicken(offset, "--steps", "3", "--report", str(self.report))
        mesh = self.assert_thickened_result(result, offset)

        added_slab = trimesh.creation.box(bounds=[[14, 0, 0], [18.5, 12, 10]])
        bore = trimesh.creation.box(bounds=[[13, 5, 4], [19, 7, 6]])
        expected = trimesh.boolean.difference([added_slab, bore], engine="manifold")
        self.assert_zero_volume(trimesh.boolean.difference([expected, mesh], engine="manifold"))

        report = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertEqual((report["steps"], report["offset_mm"]), (3, offset))
        self.assertTrue(report["watertight"])
        self.assertEqual(report["body_count"], 1)
        self.assertAlmostEqual(report["volume_delta_mm3"], 522.0)
        self.assertEqual(report["bounds_mm"], mesh.bounds.tolist())

    def test_existing_output_requires_overwrite(self):
        original = b"existing output"
        self.output.write_bytes(original)

        result = self.run_thicken(1.0, "--report", str(self.report))

        self.assertEqual(result.returncode, 2)
        self.assertIn("Output exists", result.stderr)
        self.assertEqual(self.output.read_bytes(), original)
        self.assertFalse(self.report.exists())
        self.assert_thickened_result(self.run_thicken(1.0, "--overwrite"), 1.0)

    def test_rejects_zero_offset_and_nonpositive_steps(self):
        for offset, options, message in (
            (0.0, (), "--offset must be non-zero"),
            (1.0, ("--steps", "0"), "--steps must be >= 1"),
        ):
            with self.subTest(message=message):
                result = self.run_thicken(offset, *options)
                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)
                self.assertFalse(self.output.exists())
                self.assertEqual(self.source.read_bytes(), self.source_bytes)


if __name__ == "__main__":
    unittest.main()
