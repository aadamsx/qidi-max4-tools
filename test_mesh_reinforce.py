"""Offline CLI tests using disposable synthetic solids with known volumes."""

from hashlib import sha256
import json
import math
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
    if trimesh is None or "manifold" not in trimesh.boolean.engines_available:
        raise unittest.SkipTest("Run mesh reinforcement tests with the modeling virtual environment.")


class MeshReinforceTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="qidi-mesh-reinforce-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.recipe = self.root / "fixture recipe" / "reinforcement.toml"
        self.recipe.parent.mkdir()
        self.source = self.export_box("parts/base block.stl", [0, 0, 0], [10, 10, 10])
        self.source_bytes = self.source.read_bytes()
        self.output = self.recipe.parent / "result" / "reinforced block.stl"
        self.report = self.recipe.parent / "result" / "reinforcement.json"
        self.first = self.region("side_pad", "parts/side pad.stl", [8, 2, 2], [12, 6, 6])
        self.second = self.region("end_pad", "parts/end pad.stl", [11, 3, 3], [14, 5, 5])

    def export_box(self, relative, lower, upper):
        path = self.recipe.parent / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        size = [b - a for a, b in zip(lower, upper)]
        center = [(a + b) / 2 for a, b in zip(lower, upper)]
        mesh = trimesh.creation.box(extents=size)
        mesh.apply_translation(center)
        mesh.export(path)
        return path

    def region(self, name, addition, lower, upper):
        self.export_box(addition, lower, upper)
        return dict(name=name, min_xyz=lower, max_xyz=upper, addition=addition)

    def run_recipe(self, *regions, keepouts=(), output=None, report=None):
        paths = {
            "source": self.source,
            "output": self.output if output is None else output,
            "report": self.report if report is None else report,
        }
        lines = [
            f"{key} = {json.dumps(str(path.relative_to(self.recipe.parent)))}"
            for key, path in paths.items()
        ]
        for table, entries in (("regions", regions), ("keepouts", keepouts)):
            for entry in entries:
                lines.extend(["", f"[[{table}]]"])
                lines.extend(f"{key} = {json.dumps(value)}" for key, value in entry.items())
        self.recipe.write_text("\n".join(lines) + "\n", encoding="utf-8")

        script = Path(__file__).with_name("mesh_reinforce.py").resolve()
        return subprocess.run(
            [sys.executable, "-B", str(script), str(self.recipe.relative_to(self.root))],
            cwd=self.root, capture_output=True, text=True, timeout=30,
        )

    def assert_rejected(self, result, diagnostic):
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertNotIn("Traceback", result.stderr)
        self.assertRegex(result.stderr.lower(), diagnostic)
        self.assertEqual(self.source.read_bytes(), self.source_bytes)

    def assert_new_outputs_absent(self):
        self.assertFalse(self.output.exists())
        self.assertFalse(self.report.exists())

    def assert_record_matches_file(self, record, path):
        self.assertEqual(Path(record["path"]), path)
        self.assertEqual(record["sha256"], sha256(path.read_bytes()).hexdigest())

    def test_ordered_regions_write_valid_stl_and_provenance(self):
        features = [self.recipe.parent / region["addition"] for region in (self.first, self.second)]
        feature_bytes = [path.read_bytes() for path in features]

        result = self.run_recipe(self.first, self.second)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"Wrote STL: {self.output}", result.stdout)
        self.assertIn(f"Wrote JSON report: {self.report}", result.stdout)
        self.assertEqual(self.source.read_bytes(), self.source_bytes)
        self.assertEqual([path.read_bytes() for path in features], feature_bytes)
        mesh = trimesh.load_mesh(self.output)
        self.assertTrue(mesh.is_watertight)
        self.assertTrue(mesh.is_winding_consistent)
        self.assertAlmostEqual(mesh.volume, 1040)
        self.assertEqual(mesh.bounds.tolist(), [[0, 0, 0], [14, 10, 10]])

        audit = json.loads(self.report.read_text(encoding="utf-8"))
        self.assert_record_matches_file(audit["recipe"], self.recipe)
        self.assert_record_matches_file(audit["source"], self.source)
        self.assert_record_matches_file(audit["output"], self.output)
        self.assertIn("manifold", json.dumps(audit["engine"]).lower())
        self.assertAlmostEqual(audit["source"]["volume_mm3"], 1000)
        self.assertAlmostEqual(audit["output"]["volume_mm3"], mesh.volume)
        self.assertEqual(audit["output"]["bounds_mm"], mesh.bounds.tolist())
        self.assertTrue(audit["output"]["watertight"])
        self.assertTrue(audit["output"]["winding_consistent"])
        self.assertEqual([region["name"] for region in audit["regions"]], ["side_pad", "end_pad"])
        self.assertNotIn("keepouts", audit)
        for record, config, feature, overlap, added in zip(
            audit["regions"], (self.first, self.second), features, (32, 4), (32, 8),
        ):
            self.assert_record_matches_file(record["addition"], feature)
            self.assertEqual(record["min_xyz"], config["min_xyz"])
            self.assertEqual(record["max_xyz"], config["max_xyz"])
            self.assertAlmostEqual(record["overlap_mm3"], overlap)
            self.assertAlmostEqual(record["added_volume_mm3"], added)
            self.assertNotIn("trimmed_volume_mm3", record)

    def test_same_inputs_and_regions_produce_the_same_stl_bytes(self):
        repeated_output = self.output.with_name("repeated.stl")
        repeated_report = self.report.with_name("repeated.json")
        first = self.run_recipe(self.first, self.second)
        second = self.run_recipe(self.first, self.second, output=repeated_output, report=repeated_report)

        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(self.output.read_bytes(), repeated_output.read_bytes())

    def test_sloped_display_stand_addition_preserves_opening(self):
        platform = trimesh.creation.box(bounds=[[0, 0, 0], [24, 14, 4]])
        opening = trimesh.creation.box(bounds=[[3, 5, -1], [7, 9, 5]])
        self.source = self.recipe.parent / "parts/display platform.stl"
        trimesh.boolean.difference([platform, opening], engine="manifold").export(self.source)
        self.source_bytes = self.source.read_bytes()

        wedge = trimesh.creation.extrude_triangulation(
            [[14, 3], [20, 3], [14, 8]], [[0, 1, 2]], height=6,
        )
        wedge.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
        wedge.apply_translation([0, 10, 0])
        feature = dict(
            name="display_stand_wedge",
            addition="parts/stand wedge.stl",
            min_xyz=[13.99, 3.99, 2.99],
            max_xyz=[20.01, 10.01, 8.01],
        )
        wedge_path = self.recipe.parent / feature["addition"]
        wedge.export(wedge_path)
        feature_bytes = wedge_path.read_bytes()

        result = self.run_recipe(feature)

        self.assertEqual(result.returncode, 0, result.stderr)
        reinforced = trimesh.load_mesh(self.output)
        self.assertTrue(reinforced.is_volume)
        self.assertEqual(reinforced.body_count, 1)
        report = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertAlmostEqual(report["regions"][0]["added_volume_mm3"], 57.6, places=4)
        self.assertEqual(self.source.read_bytes(), self.source_bytes)
        self.assertEqual(wedge_path.read_bytes(), feature_bytes)

        audit_path = self.root / "stand comparison.json"
        script = Path(__file__).with_name("mesh_audit.py").resolve()
        comparison = subprocess.run(
            [sys.executable, "-B", str(script), str(self.source), "--compare", str(self.output),
             "--z-list", "3.5,5", "--json-out", str(audit_path)],
            cwd=self.root, capture_output=True, text=True, timeout=30,
        )

        self.assertEqual(comparison.returncode, 0, comparison.stderr)
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        self.assertTrue(audit["compare"]["watertight"])
        at_opening, at_slope = audit["compare"]["z_slices"]
        opening_delta, slope_delta = audit["compare"]["z_slice_deltas"]
        opening_bounds = [{"x_min": 3, "x_max": 7, "y_min": 5, "y_max": 9}]
        self.assertEqual(audit["z_slices"][0]["hole_bounds_mm"], opening_bounds)
        self.assertEqual(at_opening["hole_bounds_mm"], opening_bounds)
        self.assertEqual((opening_delta["islands_delta"], opening_delta["holes_delta"]), (0, 0))
        self.assertFalse(audit["z_slices"][1]["present"])
        self.assertEqual(at_slope["island_bounds_mm"], [{"x_min": 14, "x_max": 17.6, "y_min": 4, "y_max": 10}])
        self.assertEqual(slope_delta["feature_matches"]["islands"]["added"], [1])

    def test_keepouts_trim_display_stand_wedge_and_preserve_clearance(self):
        platform = trimesh.creation.box(bounds=[[0, 0, 0], [24, 14, 3]])
        upright = trimesh.creation.box(bounds=[[12, 0, 2], [17, 14, 9]])
        ledge = trimesh.creation.box(bounds=[[4, 0, 7], [17, 14, 9]])
        opening = trimesh.creation.box(bounds=[[5, 5, -1], [9, 9, 10]])
        base = trimesh.boolean.union([platform, upright, ledge], engine="manifold")
        self.source = self.recipe.parent / "parts/display stand.stl"
        trimesh.boolean.difference([base, opening], engine="manifold").export(self.source)
        self.source_bytes = self.source.read_bytes()

        wedge = trimesh.creation.extrude_triangulation(
            [[0, 2], [13, 2], [13, 8]], [[0, 1, 2]], height=12,
        )
        wedge.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
        wedge.apply_translation([0, 13, 0])
        feature = dict(
            name="display_stand_wedge",
            addition="parts/stand wedge.stl",
            min_xyz=[-0.01, 0.99, 1.99],
            max_xyz=[13.01, 13.01, 8.01],
        )
        wedge_path = self.recipe.parent / feature["addition"]
        wedge.export(wedge_path)
        wedge_bytes = wedge_path.read_bytes()
        opening_path = self.recipe.parent / "parts/clearance solid.stl"
        opening.export(opening_path)
        opening_bytes = opening_path.read_bytes()
        keepouts = {
            "box": dict(name="opening", min_xyz=[5.01, 5.01, -0.99], max_xyz=[8.99, 8.99, 9.99], margin_mm=0.01),
            "stl": dict(name="opening", stl="parts/clearance solid.stl"),
        }

        for kind, keepout in keepouts.items():
            with self.subTest(kind=kind):
                output = self.output.with_name(f"stand-{kind}.stl")
                report_path = self.report.with_name(f"stand-{kind}.json")
                result = self.run_recipe(feature, keepouts=[keepout], output=output, report=report_path)
                self.assertEqual(result.returncode, 0, result.stderr)
                reinforced = trimesh.load_mesh(output)
                self.assertTrue(reinforced.is_volume)
                self.assertEqual(reinforced.body_count, 1)
                self.assertEqual(reinforced.bounds.tolist(), [[0, 0, 0], [24, 14, 9]])
                report = json.loads(report_path.read_text(encoding="utf-8"))
                record, = report["keepouts"]
                self.assertEqual((record["name"], record["type"]), ("opening", kind))
                self.assertEqual(record["bounds_mm"], [[5, 5, -1], [9, 9, 10]])
                if kind == "stl":
                    self.assert_record_matches_file(record, opening_path)
                else:
                    self.assertEqual(record["margin_mm"], 0.01)
                self.assertAlmostEqual(report["regions"][0]["trimmed_volume_mm3"], 672 / 13, places=4)
                self.assertAlmostEqual(report["regions"][0]["added_volume_mm3"], 2968 / 13, places=4)
                self.assert_stand_clearance(output, kind)

        self.assertEqual(self.source.read_bytes(), self.source_bytes)
        self.assertEqual(wedge_path.read_bytes(), wedge_bytes)
        self.assertEqual(opening_path.read_bytes(), opening_bytes)

    def assert_stand_clearance(self, output, kind):
        audit_path = self.root / f"stand comparison-{kind}.json"
        script = Path(__file__).with_name("mesh_audit.py").resolve()
        comparison = subprocess.run(
            [sys.executable, "-B", str(script), str(self.source), "--compare", str(output),
             "--z-list", "2.5,4,7.5", "--json-out", str(audit_path)],
            cwd=self.root, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(comparison.returncode, 0, comparison.stderr)
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        self.assertTrue(audit["compare"]["watertight"])
        opening = [{"x_min": 5, "x_max": 9, "y_min": 5, "y_max": 9}]
        self.assertEqual([cut["hole_bounds_mm"] for cut in audit["z_slices"]], [opening, [], opening])
        self.assertEqual([cut["hole_bounds_mm"] for cut in audit["compare"]["z_slices"]], [opening] * 3)
        deltas = audit["compare"]["z_slice_deltas"]
        self.assertEqual([cut["islands_delta"] for cut in deltas], [0, 0, 0])
        self.assertEqual([cut["holes_delta"] for cut in deltas], [0, 1, 0])
        self.assertAlmostEqual(deltas[1]["x_span_delta_mm"], 7.67)

    def test_keepout_intersecting_source_is_rejected(self):
        conflict = dict(name="source_conflict", min_xyz=[9, 2, 2], max_xyz=[11, 4, 4])
        result = self.run_recipe(self.first, keepouts=[conflict])

        self.assert_rejected(result, r"keep.?out.*source|source.*keep.?out")
        self.assert_new_outputs_absent()

    def test_keepout_splitting_addition_is_rejected(self):
        split = dict(name="split_addition", min_xyz=[10.25, 1, 1], max_xyz=[10.75, 7, 7])
        result = self.run_recipe(self.first, keepouts=[split])

        self.assert_rejected(result, r"connected|disconnected|single.*solid|multiple.*bod")
        self.assert_new_outputs_absent()

    def test_box_keepout_margin_must_survive_float32_rounding(self):
        clearance = dict(name="too_small", min_xyz=[10.5, 3, 3], max_xyz=[11.5, 4, 4], margin_mm=1e-10)
        result = self.run_recipe(self.first, keepouts=[clearance])

        self.assert_rejected(result, r"margin.*float32")
        self.assert_new_outputs_absent()

    def test_stl_keepout_must_be_a_single_connected_solid(self):
        path = self.recipe.parent / "parts/disconnected keepout.stl"
        trimesh.util.concatenate([
            trimesh.creation.box(bounds=[[10.5, 2, 2], [11, 3, 3]]),
            trimesh.creation.box(bounds=[[10.5, 4, 4], [11, 5, 5]]),
        ]).export(path)
        before = path.read_bytes()

        result = self.run_recipe(self.first, keepouts=[dict(name="disconnected", stl="parts/disconnected keepout.stl")])

        self.assert_rejected(result, r"keep.?out.*single connected solid")
        self.assert_new_outputs_absent()
        self.assertEqual(path.read_bytes(), before)

    def test_keepouts_trim_every_ordered_addition(self):
        clearance = dict(name="window", min_xyz=[10.5, 3, 3], max_xyz=[13, 4, 4])
        result = self.run_recipe(self.first, self.second, keepouts=[clearance])

        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(self.report.read_text(encoding="utf-8"))
        for record, removed in zip(report["regions"], (1.5, 2.0), strict=True):
            self.assertAlmostEqual(record["trimmed_volume_mm3"], removed)
        trimmed = trimesh.load_mesh(self.output)
        self.assertTrue(trimmed.is_volume)
        self.assertEqual(trimmed.body_count, 1)
        self.assertAlmostEqual(trimmed.volume, 1037.5)

    def test_open_and_disconnected_additions_are_rejected(self):
        addition_path = self.recipe.parent / self.first["addition"]
        box = trimesh.load_mesh(addition_path)
        open_box = box.copy()
        open_box.update_faces(list(range(len(open_box.faces) - 1)))
        disconnected = trimesh.util.concatenate([
            trimesh.creation.box(bounds=[[8, 2, 2], [12, 3, 3]]),
            trimesh.creation.box(bounds=[[8, 5, 5], [12, 6, 6]]),
        ])
        for addition, diagnostic in ((open_box, "watertight"), (disconnected, "single connected solid")):
            with self.subTest(diagnostic=diagnostic):
                addition.export(addition_path)
                before = addition_path.read_bytes()
                self.assert_rejected(self.run_recipe(self.first), diagnostic)
                self.assert_new_outputs_absent()
                self.assertEqual(addition_path.read_bytes(), before)

    def test_later_feature_outside_its_region_leaves_no_outputs(self):
        too_small = {**self.second, "max_xyz": [13, 5, 5]}

        result = self.run_recipe(self.first, too_small)

        self.assert_rejected(result, r"outside|bounds|fit|contain")
        self.assert_new_outputs_absent()

    def test_detached_and_face_only_features_do_not_overlap(self):
        for minimum_x in (10, 11):
            with self.subTest(minimum_x=minimum_x):
                feature = self.region("loose_pad", "parts/loose.stl", [minimum_x, 2, 2], [13, 4, 4])

                result = self.run_recipe(feature)

                self.assert_rejected(result, r"overlap|intersect|touch|disconnect")
                self.assert_new_outputs_absent()

    def test_contained_feature_does_not_add_volume(self):
        feature = self.region("inside_pad", "parts/inside.stl", [2, 2, 2], [3, 3, 3])

        result = self.run_recipe(feature)

        self.assert_rejected(result, r"added|increase|add.*volume|no new|contained")
        self.assert_new_outputs_absent()

    def test_duplicate_names_are_rejected(self):
        result = self.run_recipe(self.first, {**self.second, "name": self.first["name"]})

        self.assert_rejected(result, "duplicate|unique|already")
        self.assert_new_outputs_absent()

    def test_reversed_and_collapsed_region_limits_are_rejected(self):
        for minimum_x in (12, 13):
            with self.subTest(minimum_x=minimum_x):
                invalid = {**self.first, "min_xyz": [minimum_x, 2, 2]}

                result = self.run_recipe(invalid)

                self.assert_rejected(result, "min_xyz|max_xyz|bounds|minimum")
                self.assert_new_outputs_absent()

    def test_decimal_region_accepts_float32_stl_rounding(self):
        feature = self.region("fractional_pad", "parts/fractional.stl", [9, 2, 2], [10.3, 3.3, 4.3])
        mesh = trimesh.load_mesh(self.recipe.parent / feature["addition"])
        self.assertGreater(mesh.bounds[1][0], feature["max_xyz"][0])

        result = self.run_recipe(feature)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(trimesh.load_mesh(self.output).is_watertight)

    def test_existing_output_or_report_is_preserved(self):
        self.output.parent.mkdir()
        for existing, other in ((self.output, self.report), (self.report, self.output)):
            with self.subTest(existing=existing.name):
                existing.write_bytes(b"preserve these bytes")
                self.addCleanup(existing.unlink, missing_ok=True)

                result = self.run_recipe(self.first)

                self.assert_rejected(result, "already exists|refus|overwrite")
                self.assertEqual(existing.read_bytes(), b"preserve these bytes")
                self.assertFalse(other.exists())
                existing.unlink()

    def test_source_mesh_cannot_be_used_as_output(self):
        result = self.run_recipe(self.first, output=self.source)

        self.assert_rejected(result, "source|input|already exists|overwrite")
        self.assertFalse(self.report.exists())

    def test_dangling_output_symlink_is_preserved(self):
        self.output.parent.mkdir()
        missing = self.root / "unused.stl"
        self.output.symlink_to(missing)

        result = self.run_recipe(self.first)

        self.assert_rejected(result, "already exists|symlink|refus|overwrite")
        self.assertTrue(self.output.is_symlink())
        self.assertFalse(missing.exists())
        self.assertFalse(self.report.exists())

    def test_report_collision_during_write_removes_only_the_new_stl(self):
        from mesh_reinforce import write_outputs

        self.report.parent.mkdir()
        self.report.write_bytes(b"existing report")

        with self.assertRaises(FileExistsError):
            write_outputs({self.output: b"new output", self.report: b"new report"})

        self.assertFalse(self.output.exists())
        self.assertEqual(self.report.read_bytes(), b"existing report")


if __name__ == "__main__":
    unittest.main()
