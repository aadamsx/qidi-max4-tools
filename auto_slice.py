#!/usr/bin/env python3
"""Try fixed Orca support presets locally and upload a passing attempt on request."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import sys
import tempfile
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

from audit_gcode import AuditError, audit_run
from print_max4 import Printer, WORKSPACE, load_recipe, require_file, slice_plate, transfer_job, write_json
from qidi_box import BoxRequirements, JobError, add_preflight_options, box_requirements


MAX_GAP_MM = 15.0
MAX_WARNINGS = 3
AUDIT_FILES = (
    "sliced/plate_1.gcode",
    "orca.stdout.log",
    "orca.stderr.log",
    "effective-settings.json",
)
BASE_ORGANIC = {
    "enable_support": "1",
    "support_type": "tree(auto)",
    "support_style": "default",
    "support_on_build_plate_only": "1",
}
ORGANIC_STIFF = {
    **BASE_ORGANIC,
    "tree_support_wall_count": "2",
    "tree_support_branch_diameter_organic": "3",
}
TIERS = (
    ("base_organic", BASE_ORGANIC),
    ("organic_stiff", ORGANIC_STIFF),
    ("organic_on_model", {
        **ORGANIC_STIFF,
        "support_on_build_plate_only": "0",
        "tree_support_branch_angle_organic": "60",
        "tree_support_branch_diameter_organic": "4",
        "support_bottom_z_distance": "0.2",
    }),
    ("normal_snug", {
        "enable_support": "1",
        "support_type": "normal(auto)",
        "support_style": "snug",
        "support_on_build_plate_only": "0",
        "support_bottom_z_distance": "0.2",
    }),
)


def passes_gate(metrics: dict) -> bool:
    gap = metrics.get("max_unsupported_gap_mm")
    warnings = metrics.get("lost_branch_warnings")
    return (type(gap) in (float, int) and 0 <= gap <= MAX_GAP_MM
            and type(warnings) is int and 0 <= warnings <= MAX_WARNINGS)


def read_3mf_metadata(project, member):
    try:
        with ZipFile(project) as archive:
            return ElementTree.fromstring(archive.read(member))
    except (BadZipFile, ElementTree.ParseError, KeyError) as error:
        raise JobError(f"Expected Orca project metadata {member} in {project}.") from error


def model_count(source):
    if source.suffix.lower() == ".stl":
        return 1
    metadata = read_3mf_metadata(source, "Metadata/model_settings.config")
    plates = metadata.findall("plate")
    occupied = [plate for plate in plates if plate.findall("model_instance")]
    if len(occupied) == 1:
        return len(occupied[0].findall("model_instance"))
    if not occupied and len(plates) == 1:
        # Orca may omit instance entries when exporting a plate originally opened as an STL.
        model = read_3mf_metadata(source, "3D/3dmodel.model")
        count = len(model.findall("{*}build/{*}item"))
        if count:
            return count
    raise JobError("Save the arranged layout as an Orca 3MF with one populated plate.")


def verify_plate(preview):
    metadata = read_3mf_metadata(preview, "Metadata/slice_info.config")
    plates = metadata.findall("plate")
    if len(plates) != 1:
        raise JobError(f"Expected one sliced plate in {preview}.")
    plate = plates[0]
    fields = {element.get("key"): element.get("value") for element in plate.findall("metadata")}
    objects = plate.findall("object")
    if (fields.get("index") != "1" or fields.get("outside") != "false"
            or any(item.get("skipped") != "false" for item in objects)):
        raise JobError(f"Expected plate 1 with all objects sliced inside the bed in {preview}.")
    return len(objects) or None


def verify_attempt_settings(overrides, run):
    effective = json.loads(require_file(run / "effective-settings.json").read_text(encoding="utf-8"))
    if not isinstance(effective, dict):
        raise JobError("Expected a settings object from Orca.")
    for key, expected in overrides.items():
        actual = effective.get(key)
        if expected == "default" and key == "support_style" and actual == "organic":
            continue
        if key in {"support_style", "support_type"}:
            matches = actual == expected
        else:
            matches = actual is not None and float(actual) == float(expected)
        if not matches:
            raise JobError(f"Orca applied {key}={actual!r}, expected {expected!r}.")
    return effective


def audit_hashes(run):
    hashes = {}
    for relative in AUDIT_FILES:
        with (run / relative).open("rb") as source:
            hashes[relative] = hashlib.file_digest(source, "sha256").hexdigest()
    return hashes


def run_pipeline(config, start_print=False, *, requirements: BoxRequirements | None = None):
    if requirements and not start_print:
        raise JobError("QIDI Box preflight options with --config require --print.")
    config = require_file(config)
    if not config.is_relative_to(WORKSPACE / "projects"):
        raise JobError("Keep the job TOML in a QIDI Max4 project.")
    bed_type, presets, source_files = load_recipe(config)
    if len(source_files) != 1:
        raise JobError("Set source_files to one saved Orca 3MF for a multi-part plate, or one STL.")
    source = require_file(config.parent / Path(source_files[0]).expanduser())
    if source.suffix.lower() not in {".stl", ".3mf"}:
        raise JobError("The source must be a saved Orca 3MF or one STL.")
    expected_count = model_count(source)
    base = json.loads(presets["process"].read_text(encoding="utf-8"))

    runs = config.parent / "print-runs"
    runs.mkdir(exist_ok=True)
    job = Path(tempfile.mkdtemp(prefix="auto-", dir=runs))
    snapshot = job / "inputs"
    snapshot.mkdir()
    model = snapshot / ("plate" + source.suffix.lower())
    shutil.copy2(source, model)
    for kind in ("machine", "filament"):
        preserved = snapshot / f"{kind}.json"
        shutil.copy2(presets[kind], preserved)
        presets[kind] = preserved
    write_json(job / "job.json", {"config": str(config), "source": str(source), "arrange": False})
    print(f"Run folder {job}", flush=True)

    for number, (name, overrides) in enumerate(TIERS):
        attempt = job / f"tier-{number}-{name}"
        attempt.mkdir()
        preset = attempt / "candidate-process.json"
        write_json(preset, {**base, **overrides})
        report = {"tier": number, "preset": name, "status": "failed"}
        print(f"Tier {number} {name}", flush=True)
        try:
            gcode, preview = slice_plate([model], bed_type, {**presets, "process": preset}, attempt, arrange=False)
            reported_count = verify_plate(preview)
            effective = verify_attempt_settings(overrides, attempt)
            hashes = audit_hashes(attempt)
            print("  Auditing overhang paths and Orca logs.", flush=True)
            metrics = audit_run(attempt)
            printed_count = metrics["printed_object_count"]
            counts = [count for count in (reported_count, printed_count) if count is not None]
            if any(count != expected_count for count in counts) or (not counts and expected_count != 1):
                raise JobError("Could not verify that all source objects were sliced on plate 1.")
            for key in ("support_top_z_distance", "support_bottom_z_distance"):
                if float(effective[key]) != metrics[key]:
                    raise JobError(f"G-code and effective settings disagree on {key}.")
            if audit_hashes(attempt) != hashes:
                raise JobError("The slice or logs changed during the audit.")
        except (AuditError, JobError, OSError, ValueError, TypeError, KeyError) as error:
            report["error"] = str(error)
            print(f"  Could not accept this attempt. {error}", flush=True)
        else:
            accepted = passes_gate(metrics)
            report.update(metrics)
            report.update(status="accepted" if accepted else "rejected", hashes=hashes)
            gap = metrics["max_unsupported_gap_mm"]
            warnings = metrics["lost_branch_warnings"]
            print(f"  {'Accepted' if accepted else 'Rejected'} | gap {gap:.4f} mm | warnings {warnings}", flush=True)
        write_json(attempt / "audit.json", report)
        if report["status"] == "accepted":
            write_json(job / "result.json", {"accepted_attempt": attempt.name})
            print(f"Plate preview {preview}\nLocal G-code {gcode}", flush=True)
            if start_print:
                upload_accepted(attempt, start_print=True, requirements=requirements)
            else:
                command = shlex.join([sys.executable, str(Path(__file__).resolve()), "--upload-only", str(attempt)])
                print(f"Upload command\n{command}", flush=True)
            return attempt

    write_json(job / "result.json", {"accepted_attempt": None})
    raise JobError(f"All four tiers failed the audit or could not be measured. See {job}.")


def upload_accepted(attempt, start_print=False, *, requirements: BoxRequirements | None = None):
    attempt = attempt.expanduser().resolve()
    if not attempt.is_relative_to(WORKSPACE / "projects"):
        raise JobError("Choose an accepted attempt under the QIDI Max4 projects folder.")
    result = json.loads(require_file(attempt.parent / "result.json").read_text(encoding="utf-8"))
    report = json.loads(require_file(attempt / "audit.json").read_text(encoding="utf-8"))
    if (not isinstance(result, dict) or not isinstance(report, dict)
            or result.get("accepted_attempt") != attempt.name or report.get("status") != "accepted"
            or not passes_gate(report)):
        raise JobError(f"{attempt} is not the accepted attempt of a completed run.")

    # Audit and send the same private copy, so later edits to the saved run cannot affect the upload.
    with tempfile.TemporaryDirectory(prefix="upload-check-", dir=attempt) as directory:
        staged = Path(directory)
        (staged / "sliced").mkdir()
        for relative in AUDIT_FILES:
            shutil.copyfile(attempt / relative, staged / relative)
        hashes = audit_hashes(staged)
        if hashes != report.get("hashes"):
            raise JobError("The G-code, logs, or settings changed after acceptance. Run a new slice.")
        print(f"Re-auditing {attempt} before upload.", flush=True)
        if not passes_gate(audit_run(staged)) or audit_hashes(staged) != hashes:
            raise JobError("The saved slice did not pass the upload recheck.")
        receipt = json.loads(require_file(attempt.parent / "job.json").read_text(encoding="utf-8"))
        label = re.sub(r"[^A-Za-z0-9_-]+", "-", Path(receipt["config"]).parent.name).strip("-_")[:48] or "job"
        name = f"{label}-{attempt.parent.name}-{attempt.name}.gcode"
        gcode = staged / AUDIT_FILES[0]
        transfer_job(Printer(staged), gcode, name, start=start_print, requirements=requirements)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Use Box preflight options with --upload-only or with --config and --print.\n"
            "Examples (replace demo-enclosure with your project)\n"
            "  python3 auto_slice.py --config ../projects/demo-enclosure/max4-auto-slice.toml\n"
            "  python3 auto_slice.py --upload-only /path/to/passing/tier-directory --require-slot 1 --require-refill"
        ),
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=Path, metavar="TOML", help="Slice and audit a job TOML under the QIDI Max4 projects directory")
    mode.add_argument("--upload-only", type=Path, metavar="ATTEMPT_DIR", help="Recheck, upload, and verify a saved passing slice")
    parser.add_argument("--print", dest="start_print", action="store_true", help="Start the print on Moonraker after verified upload")
    add_preflight_options(parser)
    args = parser.parse_args(argv)
    try:
        requirements = box_requirements(args)
        if args.config:
            run_pipeline(args.config, start_print=args.start_print, requirements=requirements)
        else:
            upload_accepted(args.upload_only, start_print=args.start_print, requirements=requirements)
    except (AuditError, JobError, OSError, ValueError, KeyError, TypeError) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
