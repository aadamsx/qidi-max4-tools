"""Offline tests for mesh operations on synthetic solids."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import trimesh

from mesh_audit import probe_mesh
from mesh_ops import (
    angled_plane_cut,
    export_and_validate,
    fill_box,
    make_box,
    radial_thicken,
    relocate_feature,
    shift_thicken,
)


class MeshOpsTests(unittest.TestCase):
    def setUp(self):
        self.block = make_box([0, 0, 0], [10, 6, 4])

    def assert_solid(self, mesh, volume):
        self.assertTrue(mesh.is_watertight)
        self.assertTrue(mesh.is_volume)
        self.assertEqual(mesh.body_count, 1)
        self.assertAlmostEqual(mesh.volume, volume, places=5)

    def test_make_box_uses_ordered_stl_bounds(self):
        np.testing.assert_array_equal(self.block.bounds, [[0, 0, 0], [10, 6, 4]])
        self.assert_solid(self.block, 240)
        for low, high, message in (
            ([1, 0, 0], [0, 1, 1], "strictly below"),
            ([0, float("nan"), 0], [2, 2, 2], "finite coordinates"),
            ([1e8, 0, 0], [1e8 + 1, 1, 1], "collapse"),
        ):
            with self.subTest(low=low, high=high):
                with self.assertRaisesRegex(ValueError, message):
                    make_box(low, high)

    def test_shift_thicken_fills_increments_and_preserves_source(self):
        wall = make_box([0, 0, 0], [2, 6, 4])
        result = shift_thicken(wall, [4.5, 0, 0], make_box([2, 0, 0], [6.5, 6, 4]), steps=3)
        self.assert_solid(result, 156)
        np.testing.assert_array_equal(result.bounds, [[0, 0, 0], [6.5, 6, 4]])
        np.testing.assert_array_equal(wall.bounds, [[0, 0, 0], [2, 6, 4]])
        with self.assertRaisesRegex(ValueError, "positive integer"):
            shift_thicken(wall, [1, 0, 0], self.block, steps=0)

    def test_fill_and_relocate_tab_snapshots_before_cut(self):
        tabbed = fill_box(self.block, [9, 1, 1], [12, 3, 3])
        self.assert_solid(tabbed, 248)
        old_tab = make_box([9, 1, 1], [12, 3, 3])
        cut = make_box([10, 0, 0], [13, 6, 4])
        relocated = relocate_feature(tabbed, cut, old_tab, [0, 2, 0])
        self.assert_solid(relocated, 248)

        expected = fill_box(self.block, [9, 3, 1], [12, 5, 3])
        for left, right in ((relocated, expected), (expected, relocated)):
            difference = trimesh.boolean.difference([left, right], engine="manifold")
            self.assertTrue(difference.is_empty)

    def test_angled_cut_removes_only_above_plane_inside_xy_window(self):
        result = angled_plane_cut(self.block, 0, 1, 6, 3, [2, 8], [0, 6])
        self.assert_solid(result, 168)
        for x, y, top in ((5, 1.5, 1.5), (5, 4.5, 2.5), (1, 1.5, 4), (9, 4.5, 4)):
            with self.subTest(x=x, y=y):
                spans = probe_mesh(result, 2, [x, y])["spans"]
                self.assertEqual(len(spans), 1)
                self.assertAlmostEqual(spans[0]["max_mm"], top)

        with self.assertRaisesRegex(ValueError, "Y coordinates must differ"):
            angled_plane_cut(self.block, 0, 1, 0, 3, [2, 8], [0, 6])

    def test_angled_cut_removes_only_below_plane_inside_xy_window(self):
        result = angled_plane_cut(self.block, 0, 1, 6, 3, [2, 8], [0, 6], side="below")
        self.assert_solid(result, 168)
        np.testing.assert_array_equal(result.bounds, self.block.bounds)
        for x, y, bottom in ((5, 1.5, 1.5), (5, 4.5, 2.5), (1, 1.5, 0), (9, 4.5, 0)):
            with self.subTest(x=x, y=y):
                spans = probe_mesh(result, 2, [x, y])["spans"]
                self.assertEqual(len(spans), 1)
                self.assertAlmostEqual(spans[0]["min_mm"], bottom)
                self.assertAlmostEqual(spans[0]["max_mm"], 4)

    def test_angled_cut_below_matches_line_crossing_source_floor(self):
        result = angled_plane_cut(self.block, 6, 1, 0, -1, [2, 8], [0, 6], side="below")
        self.assert_solid(result, 231)
        for y, bottom in ((1.5, 0), (4.5, 0.5)):
            with self.subTest(y=y):
                spans = probe_mesh(result, 2, [5, y])["spans"]
                self.assertEqual(len(spans), 1)
                self.assertAlmostEqual(spans[0]["min_mm"], bottom)

    def test_angled_cut_rejects_unknown_side(self):
        with self.assertRaisesRegex(ValueError, "must be 'above' or 'below'"):
            angled_plane_cut(self.block, 0, 1, 6, 3, [2, 8], [0, 6], side="left")

    def test_angled_cut_ignores_window_outside_the_mesh(self):
        result = angled_plane_cut(self.block, 0, 1, 6, 3, [1e8, 1e8 + 1], [0, 6])
        self.assert_solid(result, 240)
        np.testing.assert_array_equal(result.vertices, self.block.vertices)

    def test_radial_thicken_clips_curved_solid_and_applies_mask(self):
        turn = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
        source = trimesh.creation.cylinder(radius=2, height=4, sections=64, transform=turn)
        mask = trimesh.creation.cylinder(radius=2.4, height=4, sections=64, transform=turn)
        clip = make_box([-2.3, -1, -3], [2.5, 1, -0.25])
        original_vertices = source.vertices.copy()

        thickened = radial_thicken(source, 0.75, clip)
        masked = radial_thicken(source, 0.75, clip, mask=mask)
        for mesh in (thickened, masked):
            self.assertTrue(mesh.is_watertight)
            self.assertTrue(mesh.is_volume)
            self.assertEqual(mesh.body_count, 1)
        self.assertGreater(thickened.volume, masked.volume)
        self.assertGreater(masked.volume, source.volume)
        np.testing.assert_allclose(thickened.bounds, [[-2.3, -2, -2.75], [2.5, 2, 2]], atol=1e-6)

        # The extra material stops at the cylindrical mask inside the clip box.
        np.testing.assert_allclose(masked.bounds[:, 2], [-2.4, 2], atol=1e-6)
        np.testing.assert_array_equal(source.vertices, original_vertices)

    def test_radial_thicken_steps_fill_between_source_and_full_shift(self):
        source = make_box([0, 0, 0], [1, 3, 4])
        clip = make_box([0, 0, 0], [3.25, 3, 4])
        result = radial_thicken(source, 2.25, clip, angles_deg=(0,), steps=3)
        self.assert_solid(result, 39)
        np.testing.assert_array_equal(result.bounds, [[0, 0, 0], [3.25, 3, 4]])

    def test_dense_masked_radial_thickening_survives_stl_round_trip(self):
        roller = trimesh.creation.cylinder(radius=3, sections=96, segment=((0, -4, 0), (0, 4, 0)))
        mask = trimesh.creation.cylinder(radius=4.25, sections=128, segment=((0, -5, 0), (0, 5, 0)))
        clip = make_box((-5, -4.5, -5), (5, 4.5, 0))
        thickened = radial_thicken(roller, 1.5, clip, angles_deg=range(-180, 1, 15), steps=2, mask=mask)

        with TemporaryDirectory() as folder:
            report = export_and_validate(thickened, Path(folder) / "roller.stl")

        self.assertTrue(report["watertight"])
        self.assertEqual(report["body_count"], 1)
        self.assertAlmostEqual(report["bounds_mm"][0][2], -4.25)
        self.assertAlmostEqual(report["bounds_mm"][1][2], 3)
        self.assertGreater(report["volume_mm3"], roller.volume)

    def test_radial_thicken_rejects_invalid_sampling(self):
        for radius, kwargs in (
            (0, {}),
            (float("nan"), {}),
            (1, {"angles_deg": ()}),
            (1, {"angles_deg": (float("inf"),)}),
            (1, {"steps": 0}),
        ):
            with self.subTest(radius=radius, kwargs=kwargs):
                with self.assertRaises(ValueError):
                    radial_thicken(self.block, radius, self.block, **kwargs)

    def test_export_validates_stl_and_reports_section_deltas(self):
        with TemporaryDirectory() as folder:
            baseline = Path(folder) / "baseline.stl"
            output = Path(folder) / "result.stl"
            self.block.export(baseline)
            larger = fill_box(self.block, [9, 0, 0], [11, 6, 4])
            report = export_and_validate(larger, output, baseline_stl=baseline, z_list=[1, 2])
            self.assert_solid(trimesh.load_mesh(output), 264)
            self.assertTrue(report["watertight"])
            self.assertEqual(report["body_count"], 1)
            self.assertEqual(report["volume_delta_mm3"], 24)
            self.assertEqual(report["audit"]["compare"]["bounds_delta_mm"]["max"], [1, 0, 0])
            self.assertEqual([item["z_mm"] for item in report["audit"]["z_slices"]], [1, 2])
            data = output.read_bytes()
            with self.assertRaises(FileExistsError):
                export_and_validate(self.block, output)
            self.assertEqual(output.read_bytes(), data)

    def test_invalid_export_leaves_no_file(self):
        with TemporaryDirectory() as folder:
            output = Path(folder) / "result.stl"
            disconnected = trimesh.util.concatenate(
                [self.block, make_box([14, 0, 0], [15, 1, 1])]
            )
            with self.assertRaisesRegex(ValueError, "single connected body"):
                export_and_validate(disconnected, output)
            with self.assertRaisesRegex(ValueError, "heights must be finite"):
                export_and_validate(self.block, output, z_list="nan")
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
