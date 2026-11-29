"""Offline mesh audit checks using a disposable STL with known geometry."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import mesh_audit
except ModuleNotFoundError as error:
    if error.name not in {"numpy", "trimesh"}:
        raise
    mesh_audit = None


def setUpModule():
    if mesh_audit is None:
        raise unittest.SkipTest("Run mesh audit tests with the modeling virtual environment.")


class MeshAuditTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="qidi-mesh-audit-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source = self.root / "demo block.stl"
        mesh = mesh_audit.trimesh.creation.box(extents=[20, 12, 70])
        mesh.apply_translation([10, 6, 35])
        mesh.export(self.source)

    def run_main(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        argv = ["mesh_audit.py", *map(str, args)]
        with patch.object(sys, "argv", argv), redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                mesh_audit.main()
            except SystemExit as error:
                return error.code, stdout.getvalue(), stderr.getvalue()
        return 0, stdout.getvalue(), stderr.getvalue()

    def compare_contours_at_zero(self, baseline, revised, report_path):
        code, stdout, stderr = self.run_main(
            baseline, "--compare", revised, "--z-list", "0", "--json-out", report_path,
        )
        self.assertEqual((code, stderr), (0, ""))
        (delta,) = json.loads(report_path.read_bytes())["compare"]["z_slice_deltas"]
        return stdout, delta["feature_matches"]

    def test_cli_reports_synthetic_stl_and_writes_json(self):
        heights = [5, 15, 25, 35, 45, 47.5, 55, 65, 75]
        source_bytes = self.source.read_bytes()
        report_path = self.root / "reports" / "audit.json"
        result = subprocess.run(
            [
                sys.executable, "-B", str(Path(mesh_audit.__file__).resolve()),
                str(self.source), "--z-list", ",".join(map(str, heights)),
                "--json-out", str(report_path),
            ],
            cwd=self.root, capture_output=True, text=True, timeout=30,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        header, bounds, *details, written = result.stdout.splitlines()
        summaries = [line for line in details if line.startswith("  Z=")]
        self.assertEqual(header, "File: demo block.stl | watertight=True | faces=12")
        self.assertEqual(
            bounds,
            "Bounds XYZ: [20.0, 12.0, 70.0] mm | min=[0.0, 0.0, 0.0] | max=[20.0, 12.0, 70.0]",
        )
        self.assertEqual(len(summaries), len(heights))
        for summary, height in zip(summaries, heights):
            self.assertTrue(summary.startswith(f"  Z={height:6.2f} mm:"), summary)
        self.assertEqual(summaries[-1], "  Z= 75.00 mm: no section")
        self.assertEqual(written, f"Wrote JSON report: {report_path}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["source_file"], str(self.source))
        self.assertEqual(
            report["bounds_mm"],
            {"min": [0, 0, 0], "max": [20, 12, 70], "extents_xyz": [20, 12, 70]},
        )
        self.assertTrue(report["watertight"])
        self.assertTrue(report["winding_consistent"])
        self.assertNotIn("compare", report)
        self.assertNotIn("bodies", report)
        self.assertNotIn("wall_thickness", report)
        self.assertNotIn("steps", report)
        self.assertEqual([row["z_mm"] for row in report["z_slices"]], heights)
        interior = report["z_slices"][3]
        self.assertTrue(interior["present"])
        self.assertEqual((interior["x_span"], interior["y_span"]), (20, 12))
        self.assertEqual(interior["closed_loops"], 1)
        self.assertEqual(interior["island_bounds_mm"], [
            {"x_min": 0, "x_max": 20, "y_min": 0, "y_max": 12},
        ])
        self.assertEqual(interior["hole_bounds_mm"], [])
        self.assertTrue(any("Island 1" in line for line in details))
        self.assertEqual(report["z_slices"][-1], {"z_mm": 75, "present": False})
        self.assertEqual(self.source.read_bytes(), source_bytes)

    def test_cli_reports_both_compared_mesh_bodies_without_changing_inputs(self):
        box = mesh_audit.trimesh.creation.box(extents=[10, 10, 10])
        dust = mesh_audit.trimesh.creation.box(extents=[0.05, 0.05, 0.05])
        dust.apply_translation([12, 0, 0])
        source = self.root / "box and dust.stl"
        comparison = self.root / "clean box.stl"
        report_path = self.root / "bodies comparison.json"
        mesh_audit.trimesh.util.concatenate([box, dust]).export(source)
        box.export(comparison)
        source_bytes = source.read_bytes()
        comparison_bytes = comparison.read_bytes()

        result = subprocess.run(
            [
                sys.executable, "-B", str(Path(mesh_audit.__file__).resolve()),
                str(source), "--compare", str(comparison), "--z-list", "0", "--bodies",
                "--json-out", str(report_path),
            ],
            cwd=self.root, capture_output=True, text=True, timeout=30,
        )

        self.assertEqual((result.returncode, result.stderr), (0, ""))
        baseline, compared_header, after_header = result.stdout.partition(
            f"Compared file: {comparison.name} |",
        )
        compared, bounds_header, _ = after_header.partition(
            "Bounds XYZ (mm) | Baseline | Compared | Delta [dx, dy, dz]",
        )
        self.assertTrue(baseline.startswith(f"File: {source.name} |"))
        self.assertTrue(compared_header and bounds_header, result.stdout)
        self.assertEqual(result.stdout.count("Connected bodies:"), 2)
        self.assertIn("Connected bodies: 2", baseline)
        self.assertIn("Connected bodies: 1", compared)
        baseline_volumes = [
            float(line.split("volume=", 1)[1].split()[0])
            for line in baseline.splitlines() if "volume=" in line
        ]
        self.assertEqual(len(baseline_volumes), 2)
        self.assertEqual(baseline_volumes[0], 1000)
        self.assertAlmostEqual(baseline_volumes[1], 0.05 ** 3)
        compared_volumes = [
            float(line.split("volume=", 1)[1].split()[0])
            for line in compared.splitlines() if "volume=" in line
        ]
        self.assertEqual(compared_volumes, [1000])

        report = json.loads(report_path.read_bytes())
        self.assertEqual(report["source_file"], str(source))
        self.assertEqual(report["compare"]["source_file"], str(comparison))
        cube_body, dust_body = report["bodies"]
        self.assertEqual(cube_body, {
            "index": 1,
            "volume_mm3": 1000,
            "watertight": True,
            "bounds_mm": [[-5, -5, -5], [5, 5, 5]],
        })
        self.assertAlmostEqual(dust_body.pop("volume_mm3"), 0.05 ** 3)
        self.assertEqual(dust_body, {
            "index": 2,
            "watertight": True,
            "bounds_mm": [[11.975, -0.025, -0.025], [12.025, 0.025, 0.025]],
        })
        self.assertEqual(report["compare"]["bodies"], [cube_body])
        self.assertEqual(source.read_bytes(), source_bytes)
        self.assertEqual(comparison.read_bytes(), comparison_bytes)

    def test_cli_reports_one_mesh_with_bodies_without_compare(self):
        report_path = self.root / "bodies.json"
        code, stdout, stderr = self.run_main(
            self.source, "--bodies", "--z-list", "5", "--json-out", report_path,
        )

        self.assertEqual((code, stderr), (0, ""))
        header, count, component, bounds, *_ = stdout.splitlines()
        self.assertTrue(header.startswith(f"File: {self.source.name} |"))
        self.assertEqual(count, "Connected bodies: 1")
        self.assertIn("volume=16800 mm³", component)
        self.assertTrue(bounds.startswith("Bounds XYZ:"))
        self.assertNotIn("Compared file:", stdout)
        report = json.loads(report_path.read_bytes())
        self.assertNotIn("compare", report)
        self.assertEqual(report["bodies"], [{
            "index": 1,
            "volume_mm3": 16800,
            "watertight": True,
            "bounds_mm": [[0, 0, 0], [20, 12, 70]],
        }])

    def test_compare_reports_bounds_and_pairs_slices_in_requested_order(self):
        left = mesh_audit.trimesh.creation.box(extents=[6, 5, 25])
        left.apply_translation([1, 3.5, 22.5])
        right = mesh_audit.trimesh.creation.box(extents=[8, 7, 70])
        right.apply_translation([22, 6.5, 45])
        comparison = self.root / "separate blocks.stl"
        mesh_audit.trimesh.util.concatenate([right, left]).export(comparison)
        report_path = self.root / "comparison.json"

        code, stdout, stderr = self.run_main(
            self.source, "--compare", comparison, "--z-list", "15,5,15,50,75,85",
            "--json-out", report_path,
        )

        self.assertEqual((code, stderr), (0, ""))
        self.assertIn(self.source.name, stdout)
        self.assertIn(comparison.name, stdout)
        self.assertIn("Delta [dx, dy, dz]", stdout)
        self.assertIn("no section", stdout)
        self.assertRegex(stdout, r"(?m)^ +Island 1 added +\| no section +\| X\[18\.00, 26\.00\]")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        compared = report["compare"]
        self.assertEqual(report["source_file"], str(self.source))
        self.assertEqual(compared["source_file"], str(comparison))
        self.assertNotIn("bodies", report)
        self.assertNotIn("bodies", compared)
        self.assertEqual(compared["bounds_mm"], {
            "min": [-2, 1, 10], "max": [26, 10, 80], "extents_xyz": [28, 9, 70],
        })
        self.assertEqual(compared["bounds_delta_mm"], {
            "min": [-2, 1, 10], "max": [6, -2, 10], "extents_xyz": [8, -3, 0],
        })
        slices = compared["z_slices"]
        first = slices[0]
        self.assertEqual(first["closed_loops"], 2)
        self.assertEqual(
            (first["x_min"], first["x_max"], first["y_min"], first["y_max"]), (-2, 26, 1, 10),
        )
        self.assertEqual(first["island_bounds_mm"], [
            {"x_min": -2, "x_max": 4, "y_min": 1, "y_max": 6},
            {"x_min": 18, "x_max": 26, "y_min": 3, "y_max": 10},
        ])
        self.assertEqual(first["hole_bounds_mm"], [])
        self.assertFalse(slices[1]["present"])
        self.assertNotIn("island_bounds_mm", slices[1])
        self.assertTrue(slices[4]["present"])
        self.assertEqual(slices[4]["island_bounds_mm"], first["island_bounds_mm"][1:])
        self.assertFalse(slices[5]["present"])
        self.assertFalse(report["z_slices"][4]["present"])
        fields = ("z_mm", "x_span_delta_mm", "y_span_delta_mm", "closed_loops_delta")
        self.assertEqual(
            [tuple(row[field] for field in fields) for row in compared["z_slice_deltas"]],
            [(15, 8, -3, 1), (5, None, None, None), (15, 8, -3, 1),
             (50, -12, -5, 0), (75, None, None, None), (85, None, None, None)],
        )
        changes_at_z = [row["feature_matches"]["islands"] for row in compared["z_slice_deltas"]]
        self.assertEqual(changes_at_z[1]["removed"], [1])
        self.assertEqual(changes_at_z[4]["added"], [1])
        self.assertEqual(changes_at_z[5], {
            "matches": [], "added": [], "removed": [], "unresolved_baseline": [], "unresolved_compared": [],
        })

    def test_comparison_json_is_byte_stable_and_separates_translation_from_size(self):
        mesh = mesh_audit.trimesh.load(self.source, force="mesh")
        mesh.apply_translation([3, -1, 2])
        comparison = self.root / "translated block.stl"
        mesh.export(comparison)
        outputs = [self.root / "first.json", self.root / "second.json"]
        for path in outputs:
            code, _, stderr = self.run_main(
                self.source, "--compare", comparison, "--z-list", "15,80", "--json-out", path,
            )
            self.assertEqual((code, stderr), (0, ""))

        def sorted_object(pairs):
            keys = [key for key, _ in pairs]
            self.assertEqual(keys, sorted(keys))
            return dict(pairs)

        self.assertEqual(outputs[0].read_bytes(), outputs[1].read_bytes())
        report = json.loads(outputs[0].read_bytes(), object_pairs_hook=sorted_object)
        self.assertEqual(report["compare"]["bounds_delta_mm"], {
            "min": [3, -1, 2], "max": [3, -1, 2], "extents_xyz": [0, 0, 0],
        })
        self.assertEqual(report["compare"]["z_slice_deltas"][0]["x_span_delta_mm"], 0)

    def test_compare_distinguishes_islands_from_holes_with_same_loop_count(self):
        trimesh = mesh_audit.trimesh
        ring = self.root / "ring.stl"
        trimesh.creation.annulus(r_min=2, r_max=4, height=6).export(ring)
        separate = self.root / "separate.stl"
        left = trimesh.creation.box(extents=[2, 2, 6])
        right = left.copy()
        left.apply_translation([-2, 0, 0])
        right.apply_translation([2, 0, 0])
        trimesh.util.concatenate([left, right]).export(separate)
        report_path = self.root / "topology-comparison.json"

        code, stdout, stderr = self.run_main(
            ring, "--compare", separate, "--z-list", "0,4", "--json-out", report_path,
        )

        self.assertEqual((code, stderr), (0, ""))
        self.assertIn("islands=1", stdout)
        self.assertIn("holes=1", stdout)
        self.assertIn("islands=2", stdout)
        self.assertIn("holes=0", stdout)
        self.assertIn("Island 1 unresolved (baseline)", stdout)
        self.assertIn("Island 1 unresolved (compared)", stdout)
        self.assertIn("Island 2 unresolved (compared)", stdout)
        self.assertIn("Hole 1 removed", stdout)
        report = json.loads(report_path.read_bytes())
        compared = report["compare"]
        fields = ("closed_loops", "islands", "holes")
        before, after = report["z_slices"][0], compared["z_slices"][0]
        self.assertEqual(tuple(before[key] for key in fields), (2, 1, 1))
        self.assertEqual(tuple(after[key] for key in fields), (2, 2, 0))
        self.assertEqual(before["island_bounds_mm"], [{"x_min": -4, "x_max": 4, "y_min": -4, "y_max": 4}])
        self.assertEqual(before["hole_bounds_mm"], [{"x_min": -2, "x_max": 2, "y_min": -2, "y_max": 2}])
        self.assertEqual(after["island_bounds_mm"], [
            {"x_min": -3, "x_max": -1, "y_min": -1, "y_max": 1},
            {"x_min": 1, "x_max": 3, "y_min": -1, "y_max": 1},
        ])
        self.assertEqual(after["hole_bounds_mm"], [])
        self.assertEqual(report["z_slices"][1], {"z_mm": 4, "present": False})
        self.assertEqual(compared["z_slices"][1], {"z_mm": 4, "present": False})
        self.assertEqual(
            [tuple(row[f"{key}_delta"] for key in fields) for row in compared["z_slice_deltas"]],
            [(0, 1, -1), (None, None, None)],
        )
        groups = compared["z_slice_deltas"][0]["feature_matches"]
        self.assertEqual(groups["islands"], {
            "matches": [], "added": [], "removed": [], "unresolved_baseline": [1], "unresolved_compared": [1, 2],
        })
        self.assertEqual(groups["holes"], {
            "matches": [], "added": [], "removed": [1], "unresolved_baseline": [], "unresolved_compared": [],
        })

    def test_compare_matches_reordered_contours_and_reports_edge_deltas(self):
        trimesh = mesh_audit.trimesh

        def ring(inner, outer, x, y):
            mesh = trimesh.creation.annulus(r_min=inner, r_max=outer, height=6)
            return mesh.apply_translation([x, y, 0])

        baseline = self.root / "baseline.stl"
        original_box = trimesh.creation.box(extents=[6, 6, 6]).apply_translation([4, 0, 0])
        trimesh.util.concatenate([ring(2, 4, 0, 10), original_box, ring(1, 2, -18, 5)]).export(baseline)
        revised = self.root / "revised.stl"
        revised_box = trimesh.creation.box(extents=[7, 5, 6]).apply_translation([-1, 0, 0])
        trimesh.util.concatenate([ring(2.5, 4, 3, 11), revised_box, ring(1.5, 2.5, 18, 5)]).export(revised)
        report_path = self.root / "matched.json"

        code, stdout, stderr = self.run_main(
            baseline, "--compare", revised, "--z-list", "0", "--json-out", report_path,
        )

        self.assertEqual((code, stderr), (0, ""))
        self.assertRegex(stdout, r"(?m)^ +Island 3 -> 1 +\|.*\| X\[-5\.50, -4\.50\] Y\[\+0\.50, -0\.50\]$")
        self.assertIn("Island 1 removed", stdout)
        self.assertIn("Island 3 added", stdout)
        self.assertIn("Hole 1 removed", stdout)
        self.assertIn("Hole 2 added", stdout)
        report = json.loads(report_path.read_bytes())
        (delta,) = report["compare"]["z_slice_deltas"]
        self.assertEqual(delta["feature_matches"], {
            "islands": {
                "matches": [
                    {"baseline_index": 2, "compared_index": 2, "method": "overlap",
                     "bounds_delta_mm": {"x_min": 3, "x_max": 3, "y_min": 1, "y_max": 1}},
                    {"baseline_index": 3, "compared_index": 1, "method": "overlap",
                     "bounds_delta_mm": {"x_min": -5.5, "x_max": -4.5, "y_min": 0.5, "y_max": -0.5}},
                ],
                "added": [3], "removed": [1], "unresolved_baseline": [], "unresolved_compared": [],
            },
            "holes": {
                "matches": [
                    {"baseline_index": 2, "compared_index": 1, "method": "overlap",
                     "bounds_delta_mm": {"x_min": 2.5, "x_max": 3.5, "y_min": 0.5, "y_max": 1.5}},
                ],
                "added": [2], "removed": [1], "unresolved_baseline": [], "unresolved_compared": [],
            },
        })

    def test_compare_treats_touching_bounds_as_added_and_removed(self):
        adjacent = self.root / "adjacent.stl"
        mesh = mesh_audit.trimesh.creation.box(extents=[4, 4, 4])
        mesh.apply_translation([22, 5, 2]).export(adjacent)
        report_path = self.root / "touching.json"

        code, _, stderr = self.run_main(
            self.source, "--compare", adjacent, "--z-list", "2", "--json-out", report_path,
        )

        self.assertEqual((code, stderr), (0, ""))
        (delta,) = json.loads(report_path.read_bytes())["compare"]["z_slice_deltas"]
        self.assertEqual(delta["feature_matches"]["islands"], {
            "matches": [], "added": [1], "removed": [1], "unresolved_baseline": [], "unresolved_compared": [],
        })

    def test_compare_rechecks_candidates_after_accepting_a_match(self):
        trimesh = mesh_audit.trimesh

        def strip(x_min, x_max):
            mesh = trimesh.creation.box(extents=[x_max - x_min, 10, 4])
            return mesh.apply_translation([(x_min + x_max) / 2, 5, 0])

        baseline = self.root / "original strips.stl"
        revised = self.root / "revised strips.stl"
        trimesh.util.concatenate([strip(0, 10), strip(12, 24)]).export(baseline)
        trimesh.util.concatenate([strip(3, 4), strip(5, 24)]).export(revised)
        report_path = self.root / "strips.json"

        code, _, stderr = self.run_main(
            baseline, "--compare", revised, "--z-list", "0", "--json-out", report_path,
        )

        self.assertEqual((code, stderr), (0, ""))
        (delta,) = json.loads(report_path.read_bytes())["compare"]["z_slice_deltas"]
        # The wider revised strip is initially the best candidate for both
        # baseline strips. Accepting 2 -> 2 leaves 1 -> 1 available.
        self.assertEqual(delta["feature_matches"]["islands"], {
            "matches": [
                {"baseline_index": 1, "compared_index": 1, "method": "overlap",
                 "bounds_delta_mm": {"x_min": 3, "x_max": -6, "y_min": 0, "y_max": 0}},
                {"baseline_index": 2, "compared_index": 2, "method": "overlap",
                 "bounds_delta_mm": {"x_min": -7, "x_max": 0, "y_min": 0, "y_max": 0}},
            ],
            "added": [], "removed": [], "unresolved_baseline": [], "unresolved_compared": [],
        })

    def test_compare_matches_relocated_island_and_hole_after_small_resize(self):
        trimesh = mesh_audit.trimesh
        baseline = self.root / "original ring.stl"
        revised = self.root / "relocated ring.stl"
        trimesh.creation.annulus(r_min=2, r_max=4, height=6, sections=32).export(baseline)
        changed = trimesh.creation.annulus(r_min=2.05, r_max=4.10, height=6, sections=64)
        changed.apply_translation([30, -6, 0]).export(revised)
        report_path = self.root / "relocated-ring.json"

        stdout, features = self.compare_contours_at_zero(baseline, revised, report_path)

        self.assertRegex(stdout, r"(?m)^ +Island 1 -> 1 \(shape\) +\|.*\| X\[\+29\.90, \+30\.10\] Y\[-6\.10, -5\.90\]$")
        self.assertIn("Hole 1 -> 1 (shape)", stdout)
        expected = {
            "islands": {"x_min": 29.90, "x_max": 30.10, "y_min": -6.10, "y_max": -5.90},
            "holes": {"x_min": 29.95, "x_max": 30.05, "y_min": -6.05, "y_max": -5.95},
        }
        for group, bounds_delta in expected.items():
            with self.subTest(group=group):
                self.assertEqual(features[group], {
                    "matches": [{"baseline_index": 1, "compared_index": 1, "method": "shape",
                                 "bounds_delta_mm": bounds_delta}],
                    "added": [], "removed": [], "unresolved_baseline": [], "unresolved_compared": [],
                })
        repeated = self.root / "relocated-ring-repeated.json"
        self.compare_contours_at_zero(baseline, revised, repeated)
        self.assertEqual(report_path.read_bytes(), repeated.read_bytes())

    def test_compare_requires_a_clear_lead_over_other_shape_candidates(self):
        trimesh = mesh_audit.trimesh
        baseline = self.root / "single ring.stl"
        trimesh.creation.annulus(r_min=2, r_max=4, height=6).export(baseline)

        for offset in (0, 0.001, 0.08):
            with self.subTest(radius_offset=offset):
                left = trimesh.creation.annulus(r_min=2, r_max=4, height=6).apply_translation([-15, 0, 0])
                right = trimesh.creation.annulus(r_min=2 + offset, r_max=4 + offset, height=6)
                right.apply_translation([15, 0, 0])
                revised = self.root / f"plausible rings {offset}.stl"
                trimesh.util.concatenate([left, right]).export(revised)
                report_path = self.root / f"plausible-rings-{offset}.json"

                stdout, features = self.compare_contours_at_zero(baseline, revised, report_path)

                if offset < 0.01:
                    self.assertIn("Island 1 unresolved (baseline)", stdout)
                    self.assertIn("Hole 2 unresolved (compared)", stdout)
                    expected = {
                        "matches": [], "added": [], "removed": [],
                        "unresolved_baseline": [1], "unresolved_compared": [1, 2],
                    }
                else:
                    self.assertIn("Island 1 -> 1 (shape)", stdout)
                    self.assertIn("Hole 2 added", stdout)
                    expected = {
                        "matches": [{"baseline_index": 1, "compared_index": 1, "method": "shape",
                                     "bounds_delta_mm": {"x_min": -15, "x_max": -15, "y_min": 0, "y_max": 0}}],
                        "added": [2], "removed": [], "unresolved_baseline": [], "unresolved_compared": [],
                    }
                for group in features.values():
                    self.assertEqual(group, expected)

    def test_compare_leaves_a_borderline_shape_match_unresolved(self):
        trimesh = mesh_audit.trimesh
        baseline = self.root / "original box.stl"
        revised = self.root / "borderline relocated box.stl"
        trimesh.creation.box(extents=[20, 12, 4]).export(baseline)
        changed = trimesh.creation.box(extents=[20.9, 12, 4])
        changed.apply_translation([50, 0, 0]).export(revised)

        stdout, features = self.compare_contours_at_zero(baseline, revised, self.root / "borderline.json")

        self.assertIn("Island 1 unresolved (baseline)", stdout)
        self.assertIn("Island 1 unresolved (compared)", stdout)
        self.assertEqual(features["islands"], {
            "matches": [], "added": [], "removed": [], "unresolved_baseline": [1], "unresolved_compared": [1],
        })

    def test_compare_checks_boundary_shape_beyond_matching_extents_and_area(self):
        trimesh = mesh_audit.trimesh
        baseline = self.root / "left trapezoid.stl"
        revised = self.root / "right trapezoid.stl"
        triangles = [[0, 1, 2], [0, 2, 3]]
        left = trimesh.creation.extrude_triangulation([(0, 0), (10, 0), (5, 8), (2, 8)], triangles, 4)
        right = trimesh.creation.extrude_triangulation([(0, 0), (10, 0), (8, 8), (5, 8)], triangles, 4)
        left.apply_translation([0, 0, -2]).export(baseline)
        right.apply_translation([30, 0, -2]).export(revised)

        _, features = self.compare_contours_at_zero(baseline, revised, self.root / "trapezoids.json")

        # The reflected trapezoid has the same extents and area, but moving it
        # back to the original center does not align its sloped edges.
        self.assertEqual(features["islands"], {
            "matches": [], "added": [1], "removed": [1], "unresolved_baseline": [], "unresolved_compared": [],
        })

    def test_compare_keeps_overlap_match_ahead_of_remote_shape_candidate(self):
        trimesh = mesh_audit.trimesh
        baseline = self.root / "original box.stl"
        revised = self.root / "near and remote boxes.stl"
        original = trimesh.creation.box(extents=[6, 4, 6])
        original.export(baseline)
        nearby = trimesh.creation.box(extents=[8, 4, 6])
        remote = original.copy().apply_translation([20, 0, 0])
        trimesh.util.concatenate([nearby, remote]).export(revised)

        _, features = self.compare_contours_at_zero(baseline, revised, self.root / "preferred-overlap.json")

        self.assertEqual(features["islands"], {
            "matches": [{"baseline_index": 1, "compared_index": 1, "method": "overlap",
                         "bounds_delta_mm": {"x_min": -1, "x_max": 1, "y_min": 0, "y_max": 0}}],
            "added": [2], "removed": [], "unresolved_baseline": [], "unresolved_compared": [],
        })

    def test_nested_solid_inside_hole_is_a_separate_island(self):
        trimesh = mesh_audit.trimesh
        nested = self.root / "nested.stl"
        ring = trimesh.creation.annulus(r_min=2, r_max=4, height=6)
        center = trimesh.creation.box(extents=[1, 1, 2])
        trimesh.util.concatenate([ring, center]).export(nested)
        report_path = self.root / "nested.json"

        code, _, stderr = self.run_main(nested, "--z-list", "0,2", "--json-out", report_path)

        self.assertEqual((code, stderr), (0, ""))
        slices = json.loads(report_path.read_bytes())["z_slices"]
        self.assertEqual(
            [(row["closed_loops"], row["islands"], row["holes"]) for row in slices],
            [(3, 2, 1), (2, 1, 1)],
        )
        self.assertEqual(slices[0]["island_bounds_mm"], [
            {"x_min": -4, "x_max": 4, "y_min": -4, "y_max": 4},
            {"x_min": -0.5, "x_max": 0.5, "y_min": -0.5, "y_max": 0.5},
        ])
        self.assertEqual(slices[1]["island_bounds_mm"], slices[0]["island_bounds_mm"][:1])
        self.assertEqual(slices[0]["hole_bounds_mm"], [{"x_min": -2, "x_max": 2, "y_min": -2, "y_max": 2}])
        self.assertEqual(slices[1]["hole_bounds_mm"], slices[0]["hole_bounds_mm"])

    def test_multiple_hole_bounds_sort_by_y_when_x_matches(self):
        trimesh = mesh_audit.trimesh
        low = trimesh.creation.annulus(r_min=1, r_max=2, height=4)
        high = low.copy()
        low.apply_translation([0.127, 0, 0])
        high.apply_translation([0.127, 8, 0])
        rings = self.root / "rings.stl"
        trimesh.util.concatenate([high, low]).export(rings)
        report_path = self.root / "rings.json"

        code, stdout, stderr = self.run_main(rings, "--z-list", "0", "--json-out", report_path)

        self.assertEqual((code, stderr), (0, ""))
        self.assertIn("Hole 2", stdout)
        (section,) = json.loads(report_path.read_bytes())["z_slices"]
        self.assertEqual(section["hole_bounds_mm"], [
            {"x_min": -0.87, "x_max": 1.13, "y_min": -1, "y_max": 1},
            {"x_min": -0.87, "x_max": 1.13, "y_min": 7, "y_max": 9},
        ])

    def test_crossing_closed_contours_leave_topology_unavailable(self):
        trimesh = mesh_audit.trimesh
        crossed = self.root / "crossed.stl"
        # Export overlapping solids without a Boolean union to create crossing contours.
        along_x = trimesh.creation.box(extents=[6, 2, 4])
        along_y = trimesh.creation.box(extents=[2, 6, 4])
        trimesh.util.concatenate([along_x, along_y]).export(crossed)
        report_path = self.root / "crossed.json"

        code, _, stderr = self.run_main(crossed, "--z-list", "0", "--json-out", report_path)

        self.assertEqual((code, stderr), (0, ""))
        (section,) = json.loads(report_path.read_bytes())["z_slices"]
        self.assertEqual((section["closed_loops"], section["islands"], section["holes"]), (2, None, None))
        self.assertIsNone(section["island_bounds_mm"])
        self.assertIsNone(section["hole_bounds_mm"])

    def test_unloadable_input_paths_are_usage_errors(self):
        missing = self.root / "missing.stl"
        empty = self.root / "empty.stl"
        empty.write_bytes(bytes(84))  # Binary STL header with zero triangles.
        report_path = self.root / "unused.json"
        for path in (missing, empty):
            for args in ((path,), (self.source, "--compare", path)):
                with self.subTest(args=args):
                    code, stdout, stderr = self.run_main(*args, "--json-out", report_path)
                    self.assertEqual((code, stdout), (2, ""))
                    self.assertIn(path.name, stderr)
                    self.assertNotIn("Traceback", stderr)
                    self.assertFalse(report_path.exists())

    def test_stepped_block_reports_solid_spans_and_signed_steps(self):
        if "manifold" not in mesh_audit.trimesh.boolean.engines_available:
            self.skipTest("The stepped-block fixture needs manifold3d.")
        from manifold3d import Manifold

        base = Manifold.cube((20, 12, 4))
        top = Manifold.cube((10, 12, 3)).translate((10, 0, 3))
        slot = Manifold.cube((2, 4, 6)).translate((7, 4, -1))
        geometry = (base + top - slot).to_mesh()
        stepped = self.root / "stepped-block.stl"
        mesh_audit.trimesh.Trimesh(
            vertices=geometry.vert_properties[:, :3], faces=geometry.tri_verts,
        ).export(stepped)
        original = stepped.read_bytes()
        report_path = self.root / "measurements.json"

        code, _, stderr = self.run_main(
            stepped, "--z-list", "2,5",
            "--wall-thickness", "x", "6", "2",
            "--wall-thickness", "y", "8", "2",
            "--wall-thickness", "z", "5", "3",
            "--wall-thickness", "z", "8", "6",
            "--step", "z", "max", "5", "3", "15", "3",
            "--step", "z", "max", "15", "3", "5", "3",
            "--step", "z", "min", "5", "3", "15", "3",
            "--json-out", report_path,
        )

        self.assertEqual((code, stderr), (0, ""))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(stepped.read_bytes(), original)
        self.assertEqual([row["closed_loops"] for row in report["z_slices"]], [2, 1])
        expected_walls = [
            ("x", {"y": 6, "z": 2}, "measured", [(0, 7, 7), (9, 20, 11)]),
            ("y", {"x": 8, "z": 2}, "measured", [(0, 4, 4), (8, 12, 4)]),
            ("z", {"x": 5, "y": 3}, "measured", [(0, 4, 4)]),
            ("z", {"x": 8, "y": 6}, "empty", []),
        ]
        self.assertEqual(len(report["wall_thickness"]), len(expected_walls))
        for wall, (axis, at, status, spans) in zip(report["wall_thickness"], expected_walls):
            with self.subTest(axis=axis, at=at):
                self.assertEqual((wall["axis"], wall["at_mm"], wall["status"]), (axis, at, status))
                self.assertEqual(
                    [(span["min_mm"], span["max_mm"], span["thickness_mm"]) for span in wall["spans"]],
                    spans,
                )
        self.assertEqual(len(report["steps"]), 3)
        up, down, bottom = report["steps"]
        self.assertEqual(up["axis"], "z")
        self.assertEqual(up["side"], "max")
        self.assertEqual(
            up["first"], {"at_mm": {"x": 5, "y": 3}, "position_mm": 4, "status": "measured"},
        )
        self.assertEqual(
            up["second"], {"at_mm": {"x": 15, "y": 3}, "position_mm": 6, "status": "measured"},
        )
        self.assertEqual([up["delta_mm"], down["delta_mm"], bottom["delta_mm"]], [2, -2, 0])
        self.assertEqual(bottom["side"], "min")
        self.assertEqual(bottom["first"]["position_mm"], 0)
        self.assertEqual(bottom["second"]["position_mm"], 0)

    def test_measurements_distinguish_misses_from_boundary_lines(self):
        report_path = self.root / "misses.json"
        code, _, stderr = self.run_main(
            self.source, "--z-list", "5",
            "--wall-thickness", "x", "20", "2",
            "--wall-thickness", "x", "0", "2",
            "--step", "z", "max", "5", "3", "25", "3",
            "--json-out", report_path,
        )

        self.assertEqual((code, stderr), (0, ""))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        miss, boundary = report["wall_thickness"]
        self.assertEqual((miss["status"], miss["spans"]), ("empty", []))
        self.assertEqual((boundary["status"], boundary["spans"]), ("ambiguous", []))
        (step,) = report["steps"]
        self.assertEqual(step["first"]["position_mm"], 70)
        self.assertEqual(
            step["second"], {"at_mm": {"x": 25, "y": 3}, "position_mm": None, "status": "empty"},
        )
        self.assertIsNone(step["delta_mm"])

    def test_invalid_measurement_arguments_are_usage_errors(self):
        report_path = self.root / "unused.json"
        for args in (
            ("--wall-thickness", "w", "1", "2"),
            ("--wall-thickness", "x", "nan", "2"),
            ("--wall-thickness", "y", "2"),
            ("--step", "z", "middle", "5", "3", "15", "3"),
            ("--step", "z", "max", "5", "3", "15", "inf"),
        ):
            with self.subTest(args=args):
                code, stdout, stderr = self.run_main(self.source, "--json-out", report_path, *args)
                self.assertEqual((code, stdout), (2, ""))
                self.assertIn(args[0], stderr.splitlines()[-1])
                self.assertFalse(report_path.exists())

    def test_open_mesh_allows_cross_sections_but_rejects_measurements(self):
        open_mesh = mesh_audit.trimesh.creation.box(extents=(20, 12, 10))
        open_mesh.update_faces(list(range(len(open_mesh.faces) - 1)))
        open_path = self.root / "open.stl"
        open_mesh.export(open_path)
        report_path = self.root / "open.json"
        code, stdout, stderr = self.run_main(open_path, "--z-list", "2", "--json-out", report_path)
        self.assertEqual((code, stderr), (0, ""))
        self.assertIn("watertight=False", stdout)
        report = json.loads(report_path.read_bytes())
        (section,) = report["z_slices"]
        self.assertTrue(section["present"])
        self.assertEqual((section["closed_loops"], section["islands"], section["holes"]), (0, None, None))

        comparison_path = self.root / "open-comparison.json"
        code, stdout, stderr = self.run_main(
            self.source, "--compare", open_path, "--z-list", "2", "--json-out", comparison_path,
        )
        self.assertEqual((code, stderr), (0, ""))
        self.assertIn("unavailable", stdout)
        comparison = json.loads(comparison_path.read_bytes())["compare"]
        (compared_section,) = comparison["z_slices"]
        self.assertIsNone(compared_section["island_bounds_mm"])
        self.assertIsNone(compared_section["hole_bounds_mm"])
        (delta,) = comparison["z_slice_deltas"]
        self.assertEqual(delta["closed_loops_delta"], -1)
        self.assertIsNotNone(delta["x_span_delta_mm"])
        self.assertEqual((delta["islands_delta"], delta["holes_delta"]), (None, None))
        self.assertEqual(delta["feature_matches"], {"islands": None, "holes": None})

        code, _, stderr = self.run_main(open_path, "--wall-thickness", "z", "2", "3")
        self.assertEqual(code, 2)
        self.assertIn("watertight", stderr)

    def test_default_range_stops_at_75_and_writes_nothing(self):
        code, stdout, stderr = self.run_main(self.source)

        self.assertEqual((code, stderr), (0, ""))
        summaries = [line for line in stdout.splitlines() if line.startswith("  Z=")]
        self.assertEqual(len(summaries), 8)
        self.assertEqual(summaries[-1], "  Z= 75.00 mm: no section")
        self.assertEqual(set(self.root.iterdir()), {self.source})

    def test_invalid_range_is_a_usage_error_before_writing(self):
        report_path = self.root / "unused" / "audit.json"
        code, stdout, stderr = self.run_main(
            self.source, "--z-step", "0", "--json-out", report_path,
        )

        self.assertEqual((code, stdout), (2, ""))
        self.assertIn("--z-step must be greater than zero", stderr)
        self.assertFalse(report_path.parent.exists())

    def test_json_output_preserves_existing_files_and_links(self):
        existing = self.root / "existing.json"
        existing.write_bytes(b'{"keep": true}\n')
        source_link = self.root / "source-link.json"
        source_link.symlink_to(self.source)
        hard_link = self.root / "hard-link.json"
        hard_link.hardlink_to(self.source)
        missing = self.root / "missing.json"
        dangling_link = self.root / "dangling.json"
        dangling_link.symlink_to(missing)
        original = self.source.read_bytes()

        for destination in (existing, self.source, source_link, hard_link, dangling_link):
            with self.subTest(destination=destination.name):
                code, _, stderr = self.run_main(
                    self.source, "--z-list", "5", "--json-out", destination,
                )
                self.assertEqual(code, 2)
                self.assertIn("Destination already exists", stderr)

        self.assertEqual(existing.read_bytes(), b'{"keep": true}\n')
        self.assertEqual(self.source.read_bytes(), original)
        self.assertTrue(source_link.is_symlink())
        self.assertTrue(hard_link.samefile(self.source))
        self.assertTrue(dangling_link.is_symlink())
        self.assertFalse(missing.exists())

    def test_json_output_allows_one_writer_to_a_new_path(self):
        path = self.root / "same-report.json"
        with ThreadPoolExecutor(max_workers=2) as executor:
            attempts = [
                executor.submit(mesh_audit.write_report, path, {"writer": writer})
                for writer in (1, 2)
            ]

        succeeded = []
        for writer, attempt in enumerate(attempts, start=1):
            error = attempt.exception()
            if error is None:
                succeeded.append(writer)
            else:
                self.assertIsInstance(error, ValueError)
                self.assertIn("Destination already exists", str(error))
        self.assertEqual(len(succeeded), 1)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"writer": succeeded[0]})

    def test_json_output_removes_a_partial_report_on_write_failure(self):
        path = self.root / "interrupted.json"
        original_open = Path.open

        class InterruptedWriter:
            def __init__(self, stream):
                self.stream = stream

            def __enter__(self):
                return self

            def __exit__(self, *exc_info):
                self.stream.close()

            def write(self, contents):
                self.stream.write(contents[:3])
                raise OSError("simulated interrupted write")

        def failing_open(target, *args, **kwargs):
            return InterruptedWriter(original_open(target, *args, **kwargs))

        with patch.object(Path, "open", failing_open):
            with self.assertRaisesRegex(OSError, "simulated interrupted write"):
                mesh_audit.write_report(path, {"sample": 1})

        self.assertFalse(path.exists())
        mesh_audit.write_report(path, {"sample": 1})
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"sample": 1})

    def test_help_explains_the_step_loader_and_stl_fallback(self):
        code, stdout, stderr = self.run_main("--help")

        self.assertEqual((code, stderr), (0, ""))
        help_text = " ".join(stdout.split())
        self.assertIn("STEP/STP needs an optional Trimesh loader", help_text)
        self.assertIn("Export to STL if that loader is unavailable", help_text)

    def test_step_without_loader_is_a_usage_error(self):
        with patch.object(mesh_audit.trimesh, "available_formats", return_value={"stl"}):
            for suffix in (".step", ".STP"):
                with self.subTest(suffix=suffix):
                    code, stdout, stderr = self.run_main(self.root / f"demo{suffix}")
                    self.assertEqual((code, stdout), (2, ""))
                    self.assertIn("STEP/STP requires an optional Trimesh loader", stderr)
                    self.assertIn("Export an STL in millimeters", stderr)


class ZHeightTests(unittest.TestCase):
    def test_aligned_and_unaligned_ranges(self):
        for minimum, maximum, step, expected in (
            (5, 80, 10, [5, 15, 25, 35, 45, 55, 65, 75]),
            (0, 0.3, 0.1, [0, 0.1, 0.2, 0.3]),
            (0, 0.00045, 0.0002, [0, 0.0002, 0.0004]),
            (-3, -3, 1, [-3]),
        ):
            with self.subTest(minimum=minimum, maximum=maximum, step=step):
                self.assertEqual(mesh_audit.parse_z_list(None, minimum, maximum, step), expected)

    def test_invalid_ranges(self):
        for minimum, maximum, step, message in (
            (0, 10, 0, "greater than zero"),
            (0, 10, -1, "greater than zero"),
            (10, 0, 1, "greater than or equal"),
            (float("nan"), 10, 1, "must be finite"),
            (0, float("inf"), 1, "must be finite"),
            (0, 10, float("inf"), "must be finite"),
            (-1e300, 1e300, 10, "too many samples"),
        ):
            with self.subTest(minimum=minimum, maximum=maximum, step=step):
                with self.assertRaisesRegex(ValueError, message):
                    mesh_audit.parse_z_list(None, minimum, maximum, step)

    def test_explicit_heights_preserve_order_and_supersede_the_range(self):
        self.assertEqual(mesh_audit.parse_z_list("5,, -2, 5", 100, 0, 0), [5, -2, 5])

    def test_invalid_explicit_heights(self):
        for values, message in (
            ("", "at least one height"),
            (",", "at least one height"),
            ("1,nan", "all heights must be finite"),
            ("inf", "all heights must be finite"),
            ("1,abc", "comma-separated numbers"),
        ):
            with self.subTest(values=values):
                with self.assertRaisesRegex(ValueError, message):
                    mesh_audit.parse_z_list(values, 0, 10, 1)


if __name__ == "__main__":
    unittest.main()
