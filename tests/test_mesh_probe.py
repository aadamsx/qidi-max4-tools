"""Offline STL inspection tests using disposable synthetic boxes."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import trimesh


SCRIPT = Path(__file__).resolve().parents[1] / "mesh_probe.py"


class MeshProbeTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="mesh-probe-")
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.mesh_path = self.folder / "synthetic mesh.stl"
        self.box = trimesh.creation.box(bounds=[[0, 0, 0], [10, 8, 6]])
        self.box.export(self.mesh_path)

    def run_probe(self, *options, source=None):
        return subprocess.run(
            [sys.executable, "-B", str(SCRIPT), str(source or self.mesh_path), *options],
            cwd=self.folder, capture_output=True, text=True, timeout=30,
        )

    def probe_output(self, *options):
        result = self.run_probe(*options)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_bounds_and_profile_clip_triangle_edges_inside_each_bin(self):
        self.box.vertices[:, 1] += self.box.vertices[:, 0] / 2
        self.box.export(self.mesh_path)
        original = self.mesh_path.read_bytes()

        output = self.probe_output("--bounds", "--profile-axis", "x", "--range", "2", "11", "--step", "2")

        self.assertIn("min=[0, 0, 0] | max=[10, 13, 6] | extents=[10, 13, 6]", output)
        self.assertIn("X=[2, 4] | min=[2, 1, 0] | max=[4, 10, 6]", output)
        self.assertIn("X=[10, 11] | min=[10, 5, 0] | max=[10, 13, 6]", output)
        self.assertEqual(self.mesh_path.read_bytes(), original)

    def test_bounds_default_and_empty_profile_bin(self):
        self.assertIn("extents=[10, 8, 6]", self.probe_output())
        output = self.probe_output("--profile-axis", "z", "--range", "7", "8.5", "--step", "1")
        self.assertIn("Z=[7, 8] | empty", output)
        self.assertIn("Z=[8, 8.5] | empty", output)

    def test_protrusion_toward_either_side_of_a_reference_plane(self):
        for side, reference, peak in (("max", "7", "10"), ("min", "3", "0")):
            with self.subTest(side=side):
                output = self.probe_output(
                    "--protrusion", "--face-axis", "x", "--face-side", side, "--face-reference", reference,
                )
                self.assertIn(f"Surface protrusion toward {side} X", output)
                self.assertIn(f"Reference={reference} (given) | peak={peak} | protrusion=3", output)

    def test_default_protrusion_reference_finds_synthetic_bump(self):
        bump = trimesh.creation.box(bounds=[[3, 3, 5], [5, 5, 8]])
        joined = trimesh.boolean.union([self.box, bump], engine="manifold")
        joined.export(self.mesh_path)

        output = self.probe_output("--protrusion")

        self.assertIn("Surface protrusion toward max Z", output)
        self.assertIn("Reference=6 (estimated) | peak=8 | protrusion=2", output)
        self.assertIn("Protruding surface bounds XYZ: min=[3, 3, 8] | max=[5, 5, 8]", output)

    def test_cavity_reports_real_walls_and_open_or_out_of_window_sides(self):
        cavity = trimesh.creation.box(bounds=[[2, 2, 1], [8, 6, 7]])
        enclosure = trimesh.boolean.difference([self.box, cavity], engine="manifold")
        enclosure.export(self.mesh_path)

        output = self.probe_output("--cavity", "--x", "0", "10", "--y", "0", "8", "--z", "0", "6")

        self.assertIn("Cavity wall probes through window midpoint XYZ=[5, 4, 3]", output)
        self.assertIn("X: min=2 | max=8", output)
        self.assertIn("Y: min=2 | max=6", output)
        self.assertIn("Z: min=1 | max=open", output)

        narrow = self.probe_output("--cavity", "--x", "3", "7", "--y", "0", "8", "--z", "0", "6")
        self.assertIn("X: min=outside window | max=outside window", narrow)

    def test_help_and_validation(self):
        help_text = self.probe_output("--help")
        self.assertIn("Examples:", help_text)
        self.assertIn("--face-reference", help_text)

        for options, error in (
            (("--profile-axis", "z", "--range", "4", "3", "--step", "1"), "MIN smaller than MAX"),
            (("--profile-axis", "x", "--range", "0", "5", "--step", "nan"), "finite bin width"),
            (("--profile-axis", "z", "--range", "0", "10001", "--step", "1"), "10,000 bins"),
            (("--face-side", "min"), "require --protrusion"),
            (("--cavity", "--x", "0", "10"), "--y MIN MAX is required"),
            (("--cavity", "--x", "0", "10", "--y", "0", "8", "--z", "0", "6"), "on or inside material"),
        ):
            with self.subTest(options=options):
                result = self.run_probe(*options)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(error, result.stderr)
                self.assertNotIn("Traceback", result.stderr)

        missing = self.run_probe("--bounds", source=self.folder / "missing.stl")
        self.assertEqual(missing.returncode, 2, missing.stderr)
        self.assertIn("Mesh file not found", missing.stderr)


if __name__ == "__main__":
    unittest.main()
