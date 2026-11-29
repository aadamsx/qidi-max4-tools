"""Offline tests for mesh operations on synthetic solids."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import trimesh

from mesh_audit import probe_mesh, summarize_mesh
from mesh_ops import (
    angled_plane_cut,
    chamfer_outside_edge,
    clean_slivers,
    export_and_validate,
    fill_box,
    flush_trim_axis,
    format_body_report,
    inspect_bodies,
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

    def test_outside_edge_chamfer_preserves_open_enclosure_cavity(self):
        outer = make_box([0, 0, 0], [12, 8, 6])
        cavity = make_box([2, 2, 1], [10, 6, 7])
        enclosure = trimesh.boolean.difference([outer, cavity], engine="manifold")
        self.assert_solid(enclosure, 416)
        original_vertices = enclosure.vertices.copy()
        original_faces = enclosure.faces.copy()

        chamfered = chamfer_outside_edge(enclosure, "x", ("min", "max"), 1)

        # The selected edge loses a triangular section of 0.5 mm² over 12 mm.
        self.assert_solid(chamfered, 410)
        np.testing.assert_array_equal(chamfered.bounds, enclosure.bounds)
        np.testing.assert_array_equal(enclosure.vertices, original_vertices)
        np.testing.assert_array_equal(enclosure.faces, original_faces)
        heights = [5.25, 5.75]
        before = summarize_mesh(enclosure, heights)["z_slices"]
        after = summarize_mesh(chamfered, heights)["z_slices"]
        for baseline, revised, setback in zip(before, after, (0.25, 0.75), strict=True):
            with self.subTest(z=revised["z_mm"]):
                self.assertEqual(revised["holes"], 1)
                self.assertEqual(revised["hole_bounds_mm"], baseline["hole_bounds_mm"])
                self.assertAlmostEqual(revised["y_min"], setback)
                self.assertEqual(revised["y_max"], baseline["y_max"])

        with TemporaryDirectory() as folder:
            report = export_and_validate(chamfered, Path(folder) / "chamfered-enclosure.stl")
        self.assertTrue(report["watertight"])
        self.assertEqual(report["body_count"], 1)
        self.assertAlmostEqual(report["volume_mm3"], 410)

    def test_outside_edge_chamfer_uses_sides_in_remaining_axis_order(self):
        chamfered = chamfer_outside_edge(self.block, "z", ("max", "min"), 1)

        self.assert_solid(chamfered, 238)
        for y, x_max in ((0.25, 9.25), (0.75, 9.75), (2, 10)):
            with self.subTest(y=y):
                spans = probe_mesh(chamfered, 0, [y, 1.6])["spans"]
                self.assertEqual(len(spans), 1)
                self.assertAlmostEqual(spans[0]["min_mm"], 0)
                self.assertAlmostEqual(spans[0]["max_mm"], x_max)

    def test_outside_edge_chamfer_rejects_invalid_parameters(self):
        for axis, sides, size in (
            ("t", ("min", "min"), 1),
            ("x", ("min",), 1),
            ("x", ("minimum", "max"), 1),
            ("x", ("min", "max"), 0),
            ("x", ("min", "max"), float("nan")),
            ("x", ("min", "max"), 7),
        ):
            with self.subTest(axis=axis, sides=sides, size=size):
                with self.assertRaises(ValueError):
                    chamfer_outside_edge(self.block, axis, sides, size)

    def test_flush_trim_axis_sets_exact_x_span_and_preserves_source(self):
        clip = ((0, 0, 0), (10, 6, 4))
        original_vertices = self.block.vertices.copy()
        original_faces = self.block.faces.copy()

        trimmed = flush_trim_axis(self.block, "x", (2, 8), clip)

        self.assert_solid(trimmed, 144)
        np.testing.assert_array_equal(trimmed.bounds, [[2, 0, 0], [8, 6, 4]])
        np.testing.assert_array_equal(self.block.vertices, original_vertices)
        np.testing.assert_array_equal(self.block.faces, original_faces)

    def test_flush_trim_axis_removes_only_material_inside_clip_bounds(self):
        clip = ((1, 0, 0), (9, 3, 2))
        trimmed = flush_trim_axis(self.block, "x", (2, 8), clip)

        self.assert_solid(trimmed, 228)
        np.testing.assert_array_equal(trimmed.bounds, self.block.bounds)
        for point, expected in (
            ([1.25, 1.25], [(0, 1), (2, 8), (9, 10)]),
            ([4.25, 1.25], [(0, 10)]),
            ([1.25, 3.25], [(0, 10)]),
        ):
            with self.subTest(yz=point):
                spans = probe_mesh(trimmed, 0, point)["spans"]
                self.assertEqual(
                    [(span["min_mm"], span["max_mm"]) for span in spans],
                    expected,
                )

    def test_flush_trim_axis_supports_one_sided_cuts_on_another_axis(self):
        trimmed = flush_trim_axis(self.block, "y", (2, 9), ((0, 0, 0), (10, 6, 4)))

        self.assert_solid(trimmed, 160)
        np.testing.assert_array_equal(trimmed.bounds, [[0, 2, 0], [10, 6, 4]])

    def test_flush_trim_axis_leaves_nonintersecting_cuts_unchanged(self):
        for keep, clip in (
            ((0, 4), ((0, 0, 0), (10, 6, 4))),
            ((1, 3), ((12, 0, 0), (14, 6, 4))),
        ):
            with self.subTest(keep=keep, clip=clip):
                trimmed = flush_trim_axis(self.block, "z", keep, clip)
                self.assert_solid(trimmed, 240)
                np.testing.assert_array_equal(trimmed.bounds, self.block.bounds)

    def test_flush_trim_axis_rejects_invalid_parameters(self):
        bounds = ((0, 0, 0), (10, 6, 4))
        for axis, keep, clip in (
            ("t", (2, 8), bounds),
            ("x", (8, 2), bounds),
            ("x", (2, float("inf")), bounds),
            ("x", (2, 8), ((10, 0, 0), (0, 6, 4))),
            ("x", (2, 8), ((0, 0, float("nan")), (10, 6, 4))),
        ):
            with self.subTest(axis=axis, keep=keep, clip=clip):
                with self.assertRaises(ValueError):
                    flush_trim_axis(self.block, axis, keep, clip)

    def test_flush_trim_axis_rejects_empty_and_disconnected_results(self):
        with self.assertRaises(ValueError):
            flush_trim_axis(self.block, "x", (11, 12), ((0, 0, 0), (10, 6, 4)))
        with self.assertRaisesRegex(ValueError, "Connected bodies: 2"):
            flush_trim_axis(self.block, "x", (11, 12), ((3, 0, 0), (7, 6, 4)))

    def test_inspect_bodies_reports_signed_volumes_in_absolute_volume_order(self):
        reversed_box = self.block.copy()
        reversed_box.apply_translation([18.1234, 0, 0])
        reversed_box.invert()
        smaller_box = make_box([0, 0, 0], [2, 2, 2])
        mesh = trimesh.util.concatenate([smaller_box, reversed_box])

        bodies = inspect_bodies(mesh)

        self.assertEqual([body["index"] for body in bodies], [1, 2])
        self.assertAlmostEqual(bodies[0]["volume_mm3"], -240)
        self.assertEqual(bodies[0]["bounds_mm"], [[18.123, 0, 0], [28.123, 6, 4]])
        self.assertEqual(bodies[1]["volume_mm3"], 8)
        self.assertEqual(bodies[1]["bounds_mm"], [[0, 0, 0], [2, 2, 2]])
        self.assertTrue(all(body["watertight"] for body in bodies))

    def test_inspect_bodies_keeps_open_components_unrepaired(self):
        opened = self.block.copy()
        opened.update_faces(np.arange(len(opened.faces)) != 0)

        bodies = inspect_bodies(opened)

        self.assertEqual(len(bodies), 1)
        self.assertFalse(bodies[0]["watertight"])

    def test_format_body_report_limits_entries_and_keeps_signed_volumes(self):
        reversed_box = self.block.copy()
        reversed_box.invert()
        smaller_box = make_box([15, 0, 0], [17, 2, 2])
        mesh = trimesh.util.concatenate([smaller_box, reversed_box])

        report = format_body_report(mesh)
        limited = format_body_report(mesh, limit=1)

        self.assertIn("Connected bodies: 2", report)
        self.assertIn("-240", report)
        self.assertIn("17.0", report)
        self.assertIn("Connected bodies: 2", limited)
        self.assertIn("-240", limited)
        self.assertNotIn("17.0", limited)

    def test_clean_slivers_removes_dust_and_preserves_source(self):
        box = make_box([0, 0, 0], [10, 10, 10])
        dust = make_box([20, 0, 0], [20.05, 0.05, 0.05])
        mesh = trimesh.util.concatenate([dust, box])
        original_vertices = mesh.vertices.copy()
        original_faces = mesh.faces.copy()

        cleaned = clean_slivers(mesh)

        self.assert_solid(cleaned, 1000)
        np.testing.assert_array_equal(cleaned.bounds, box.bounds)
        np.testing.assert_array_equal(mesh.vertices, original_vertices)
        np.testing.assert_array_equal(mesh.faces, original_faces)
        self.assertEqual(mesh.body_count, 2)

    def test_clean_slivers_requires_discarded_volume_to_be_strictly_below_limit(self):
        fragment = make_box([20, 0, 0], [20.125, 0.125, 0.125])
        mesh = trimesh.util.concatenate([self.block, fragment])

        with self.assertRaisesRegex(ValueError, "Connected bodies: 2"):
            clean_slivers(mesh, max_sliver_volume_mm3=0.125 ** 3)
        self.assert_solid(clean_slivers(mesh, max_sliver_volume_mm3=0.002), 240)

    def test_clean_slivers_refuses_multiple_or_no_remaining_bodies(self):
        first = make_box([0, 0, 0], [10, 10, 10])
        second = make_box([20, 0, 0], [30, 10, 10])
        mesh = trimesh.util.concatenate([first, second])
        for max_volume in (1e-3, 1001):
            with self.subTest(max_volume=max_volume):
                with self.assertRaisesRegex(ValueError, "Connected bodies: 2"):
                    clean_slivers(mesh, max_sliver_volume_mm3=max_volume)

    def test_clean_slivers_checks_remaining_solid_and_keeps_single_body(self):
        self.assert_solid(clean_slivers(self.block, max_sliver_volume_mm3=1000), 240)
        opened = self.block.copy()
        opened.update_faces(np.arange(len(opened.faces)) != 0)

        with self.assertRaisesRegex(ValueError, "watertight"):
            clean_slivers(opened)

    def test_edit_errors_include_body_reports(self):
        second = make_box([20, 0, 0], [30, 6, 4])
        disconnected = trimesh.util.concatenate([self.block, second])
        far_clip = make_box([0, 20, 0], [30, 21, 4])
        with self.assertRaisesRegex(ValueError, "Connected bodies: 2"):
            radial_thicken(disconnected, 1, far_clip)
        with self.assertRaisesRegex(ValueError, "Connected bodies: 2"):
            chamfer_outside_edge(disconnected, "x", ("min", "max"), 1)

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
            with self.assertRaisesRegex(ValueError, r"(?s)single connected body.*Connected bodies: 2"):
                export_and_validate(disconnected, output)
            with self.assertRaisesRegex(ValueError, "heights must be finite"):
                export_and_validate(self.block, output, z_list="nan")
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
