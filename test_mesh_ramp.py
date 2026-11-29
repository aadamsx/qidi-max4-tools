"""Offline CLI tests for synthetic ramped-prism STL geometry."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

try:
    import trimesh
except ModuleNotFoundError as error:
    if error.name not in {"numpy", "trimesh"}:
        raise
    trimesh = None


def setUpModule():
    if trimesh is None:
        raise unittest.SkipTest("Run the ramp tests with the modeling virtual environment.")


class MeshRampTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="mesh-ramp-test-")
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name).resolve()
        self.output = self.folder / "synthetic ramp.stl"

    def run_ramp(
        self, *, lower=(-2, 2, -3), upper=(6, 5, 7),
        start=2, end=6, axis=None, height_axis=None, output=None,
    ):
        output = self.output if output is None else output
        script = Path(__file__).with_name("mesh_ramp.py").resolve()
        args = [
            "--min-xyz", *map(str, lower), "--max-xyz", *map(str, upper),
            "--start-height", str(start), "--end-height", str(end),
            "--output", str(output.relative_to(self.folder)),
        ]
        if axis is not None:
            args += ["--axis", axis]
        if height_axis is not None:
            args += ["--height-axis", height_axis]
        return subprocess.run(
            [sys.executable, "-B", str(script), *args],
            cwd=self.folder, capture_output=True, text=True, timeout=30,
        )

    def load_valid_ramp(self, result, output=None):
        self.assertEqual(result.returncode, 0, result.stderr)
        mesh = trimesh.load_mesh(self.output if output is None else output)
        self.assertTrue(mesh.is_watertight)
        self.assertTrue(mesh.is_volume)
        self.assertEqual(mesh.body_count, 1)
        return mesh

    def assert_section_heights(self, mesh, run, height, base, stations):
        plane_normal = [0, 0, 0]
        plane_normal[run] = 1
        for coordinate, top in stations:
            with self.subTest(section=coordinate):
                plane_origin = [0, 0, 0]
                plane_origin[run] = coordinate
                section = mesh.section(plane_origin=plane_origin, plane_normal=plane_normal)
                self.assertIsNotNone(section)
                heights = section.vertices[:, height]
                self.assertAlmostEqual(heights.min(), base, places=5)
                self.assertAlmostEqual(heights.max(), top, places=5)

    def assert_usage_error(self, result):
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("error:", result.stderr.lower())
        self.assertNotIn("Traceback", result.stderr)

    def test_default_axes_produce_linear_height_over_a_flat_base(self):
        mesh = self.load_valid_ramp(self.run_ramp())

        self.assertEqual(mesh.bounds.tolist(), [[-2, 2, -3], [6, 5, 3]])
        self.assertAlmostEqual(mesh.volume, 96)
        self.assert_section_heights(mesh, 0, 2, -3, [(0, 0), (2, 1), (4, 2)])

    def test_ramp_can_descend_along_y(self):
        mesh = self.load_valid_ramp(self.run_ramp(axis="y", start=6, end=2))

        self.assertEqual(mesh.bounds.tolist(), [[-2, 2, -3], [6, 5, 3]])
        self.assertAlmostEqual(mesh.volume, 96)
        self.assert_section_heights(mesh, 1, 2, -3, [(2.75, 2), (3.5, 1), (4.25, 0)])

    def test_height_axis_can_be_selected_independently(self):
        mesh = self.load_valid_ramp(self.run_ramp(
            lower=(10, 21, 3), upper=(19, 25, 9), start=3, end=7, axis="z", height_axis="x",
        ))

        self.assertEqual(mesh.bounds.tolist(), [[10, 21, 3], [17, 25, 9]])
        self.assertAlmostEqual(mesh.volume, 120)
        self.assert_section_heights(mesh, 2, 0, 10, [(4.5, 14), (6, 15), (7.5, 16)])

    def test_a_zero_endpoint_gives_a_wedge_in_either_direction(self):
        for start, end, top_at_zero in ((0, 4, -2), (4, 0, 0)):
            with self.subTest(start=start, end=end):
                output = self.folder / f"wedge-{start}-{end}.stl"
                mesh = self.load_valid_ramp(self.run_ramp(start=start, end=end, output=output), output)
                self.assertEqual(mesh.bounds.tolist(), [[-2, 2, -3], [6, 5, 1]])
                self.assertAlmostEqual(mesh.volume, 48)
                self.assert_section_heights(mesh, 0, 2, -3, [(0, top_at_zero), (2, -1)])

    def test_decimal_height_can_reach_the_envelope(self):
        mesh = self.load_valid_ramp(self.run_ramp(lower=(-2, 2, 0.1), upper=(6, 5, 0.3), start=0.1, end=0.2))

        self.assertAlmostEqual(mesh.bounds[1, 2], 0.3, places=6)
        self.assertAlmostEqual(mesh.volume, 3.6, places=5)

    def test_invalid_bounds_fail_without_writing_an_stl(self):
        for lower, upper in (
            ((6, 2, -3), (-2, 5, 7)),
            ((-2, 2, -3), (6, 2, 7)),
            ((float("nan"), 2, -3), (6, 5, 7)),
            ((-2, 2, -3), (float("inf"), 5, 7)),
            ((-2, 2, -3), (1e39, 5, 7)),
            ((16777216, 2, -3), (16777217, 5, 7)),
        ):
            with self.subTest(lower=lower, upper=upper):
                self.assert_usage_error(self.run_ramp(lower=lower, upper=upper))
                self.assertFalse(self.output.exists())

    def test_invalid_endpoint_heights_fail_without_writing_an_stl(self):
        for start, end in ((0, 0), (-1, 6), (2, 11), (float("nan"), 6), (2, float("inf"))):
            with self.subTest(start=start, end=end):
                self.assert_usage_error(self.run_ramp(start=start, end=end))
                self.assertFalse(self.output.exists())

    def test_run_and_height_axes_must_be_distinct(self):
        self.assert_usage_error(self.run_ramp(axis="z", height_axis="z"))
        self.assertFalse(self.output.exists())

    def test_output_requires_an_stl_extension(self):
        path = self.folder / "ramp.obj"
        self.assert_usage_error(self.run_ramp(output=path))
        self.assertFalse(path.exists())

    def test_existing_output_and_dangling_symlink_are_preserved(self):
        marker = b"existing output contents"
        self.output.write_bytes(marker)

        self.assert_usage_error(self.run_ramp())
        self.assertEqual(self.output.read_bytes(), marker)

        link = self.folder / "redirected.stl"
        missing = self.folder / "missing.stl"
        link.symlink_to(missing)
        self.assert_usage_error(self.run_ramp(output=link))
        self.assertTrue(link.is_symlink())
        self.assertFalse(missing.exists())


if __name__ == "__main__":
    unittest.main()
