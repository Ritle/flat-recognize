#!/usr/bin/env python3

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
OUTPUT = ROOT / "output"


def run_command(title, command, required=True, *, allowed_exit_codes=()):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)
    print(" ".join(str(x) for x in command))
    print()

    started = time.time()

    result = subprocess.run(
        [str(x) for x in command],
        cwd=ROOT
    )

    elapsed = time.time() - started

    if result.returncode != 0:
        print()
        print(f"{'ERROR' if required else 'WARNING'}: stage failed: {title}")
        print(
            f"Exit code: {result.returncode}"
        )
        if required and result.returncode not in allowed_exit_codes:
            sys.exit(result.returncode)
        return False

    print()
    print(
        f"OK: {title} "
        f"({elapsed:.1f} sec)"
    )
    return True


def require_file(path, description):
    path = Path(path)

    if not path.exists():
        print()
        print(
            f"ERROR: {description} not found:"
        )
        print(path)
        sys.exit(1)

    return path


def check_room_geometry(command, quality_path):
    if run_command("Quality gate - Room geometry", command, allowed_exit_codes=(2,)):
        return
    checks = json.loads(quality_path.read_text(encoding="utf-8"))
    errors = {issue["code"] for issue in checks.get("issues", []) if issue["severity"] == "error"}
    # Only the diagnostic overlay can proceed with an unconfirmed room mask.
    # The export gate checks the same rooms again before adding elements.
    if errors != {"topology_mask_change_unconfirmed"}:
        sys.exit(2)


def count_results(final_json):
    with open(
        final_json,
        "r",
        encoding="utf-8"
    ) as f:
        data = json.load(f)

    levels = data.get("levels", [])

    if not levels:
        return {
            "rooms": 0,
            "segments": 0,
            "connectors": 0,
            "doors": 0,
            "windows": 0,
        }

    level = levels[0]

    elements = level.get(
        "elements",
        []
    )

    return {
        "rooms": len(
            level.get("areas", [])
        ),
        "segments": len(
            level.get("segments", [])
        ),
        "connectors": len(
            level.get("connectors", [])
        ),
        "doors": sum(
            e.get("type") == "doorItem"
            for e in elements
        ),
        "windows": sum(
            e.get("type") == "windowItem"
            for e in elements
        ),
    }


def recognize_graph_inputs(image, pipeline_v2, light_fill_cleanup, ink_review=None):
    python = sys.executable
    stem = image.stem
    OUTPUT.mkdir(parents=True, exist_ok=True)
    prediction_json = OUTPUT / f"{stem}.json"
    classified_json = OUTPUT / f"{stem}_classified.json"
    prediction_command = [python, SCRIPTS / "predict_raster.py", image]
    if pipeline_v2:
        run_command(
            "V2 - Input preprocessing",
            [python, SCRIPTS / "preprocess_v2.py", image,
             *(["--light-fill-cleanup"] if light_fill_cleanup else [])]
        )
        preprocessing_meta = require_file(
            OUTPUT / f"{stem}_preprocess.json", "Preprocessing transform metadata"
        )
        prediction_command.extend(["--preprocess-meta", preprocessing_meta, "--dual-pass"])
        if ink_review is not None:
            prediction_command.extend(["--ink-review", ink_review])

    # =================================================
    # 1. Neural network inference
    # =================================================

    run_command(
        "1/6 - Floorplan segmentation",
        prediction_command
    )

    require_file(
        prediction_json,
        "Segmentation JSON"
    )

    # =================================================
    # 2. Door / window classification
    # =================================================

    run_command(
        "2/6 - Opening classification",
        [
            python,
            SCRIPTS /
            "classify_openings.py",
            image,
            prediction_json,
        ]
    )

    require_file(
        classified_json,
        "Classified openings JSON"
    )
    return prediction_json, classified_json


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Full raster floorplan -> project JSON pipeline"
        )
    )

    parser.add_argument(
        "image",
        help="Input PNG/JPG/WEBP floorplan"
    )

    parser.add_argument(
        "--pipeline-v2", action="store_true",
        help="Experimental structural ROI, normalization and room topology repair"
    )

    parser.add_argument(
        "--template",
        default="test/template.json",
        help=(
            "Base application JSON template "
            "containing doorItem"
        )
    )

    parser.add_argument(
        "--window-template",
        default="test/template_window.json",
        help=(
            "Application JSON containing windowItem"
        )
    )

    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Project scale: centimeters per pixel"
    )

    parser.add_argument(
        "--wall-thickness",
        type=float,
        default=20.0,
        help="Wall thickness in cm"
    )

    parser.add_argument(
        "--height",
        type=float,
        default=270.0,
        help="Wall height in cm"
    )

    parser.add_argument(
        "--door-height",
        type=float,
        default=202.5,
        help="Default door height in cm"
    )

    parser.add_argument(
        "--window-height",
        type=float,
        default=None,
        help=(
            "Window height in cm. "
            "Default = value from template"
        )
    )

    parser.add_argument(
        "--window-z",
        type=float,
        default=None,
        help=(
            "Window position.z. "
            "Default = value from template"
        )
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Final JSON output path"
    )

    parser.add_argument(
        "--review-decisions", type=Path,
        help="Explicit door/window/ignore choices for this exact source image"
    )

    parser.add_argument("--light-fill-cleanup", action="store_true",
                        help="Experimental cleanup of light colored floors; requires --pipeline-v2")
    parser.add_argument("--graph-inputs-only", action="store_true",
                        help="Stop after saving the segmentation and classified inputs for graph export")
    args = parser.parse_args()
    if args.graph_inputs_only and args.review_decisions:
        parser.error("--review-decisions requires the full pipeline")
    if args.light_fill_cleanup and not args.pipeline_v2:
        parser.error("--light-fill-cleanup requires --pipeline-v2")

    has_opening_answers = False
    has_partition_answers = False
    has_exterior_answers = False
    ink_review = None
    if args.review_decisions:
        decisions_path = require_file(args.review_decisions, "Review decisions").resolve()
        args.review_decisions = decisions_path
        try:
            review = json.loads(decisions_path.read_text(encoding="utf-8"))
            answers = review.get("answers")
            if review.get("reviewed_ink_layout"):
                ink_review = decisions_path
            has_opening_answers = not isinstance(answers, list) or any(
                not isinstance(answer, dict) or "opening_id" in answer for answer in answers)
            has_partition_answers = isinstance(answers, list) and any(
                isinstance(answer, dict) and "partition_id" in answer for answer in answers)
            has_exterior_answers = isinstance(answers, list) and any(
                isinstance(answer, dict) and "exterior_id" in answer for answer in answers)
        except (ValueError, AttributeError):
            # The review stage will report the malformed payload precisely.
            has_opening_answers = True
    if has_partition_answers and not args.pipeline_v2:
        parser.error("Room partition review requires --pipeline-v2")
    if has_exterior_answers and not args.pipeline_v2:
        parser.error("Exterior contour review requires --pipeline-v2")

    python = sys.executable

    image = Path(args.image)

    if not image.is_absolute():
        image = ROOT / image

    require_file(
        image,
        "Input image"
    )

    if args.graph_inputs_only:
        recognize_graph_inputs(image, args.pipeline_v2, args.light_fill_cleanup)
        return

    template = Path(args.template)

    if not template.is_absolute():
        template = ROOT / template

    require_file(
        template,
        "Door/base template"
    )

    window_template = Path(
        args.window_template
    )

    if not window_template.is_absolute():
        window_template = (
            ROOT /
            window_template
        )

    require_file(
        window_template,
        "Window template"
    )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    stem = image.stem

    # -------------------------------------------------
    # Expected intermediate filenames
    # -------------------------------------------------

    prediction_overlay = (
        OUTPUT /
        f"{stem}_overlay.png"
    )

    classified_overlay = (
        OUTPUT /
        f"{stem}_classified_overlay.png"
    )

    rooms_json = (
        OUTPUT /
        f"{stem}_rooms.json"
    )

    rooms_overlay = (
        OUTPUT /
        f"{stem}_rooms_overlay.png"
    )

    barrier_image = (
        OUTPUT /
        f"{stem}_barrier.png"
    )

    project_json = (
        OUTPUT /
        f"{stem}_project.json"
    )

    project_doors_json = (
        OUTPUT /
        f"{stem}_project_doors.json"
    )

    window_bindings_json = (
        OUTPUT /
        f"{stem}_window_bindings.json"
    )
    opening_bindings_json = OUTPUT / f"{stem}_opening_bindings.json"
    opening_preflight_json = OUTPUT / f"{stem}_opening_preflight.json"
    geometry_report = OUTPUT / f"{stem}_geometry.json"
    opening_preflight_json.unlink(missing_ok=True)
    wall_geometry_overlay = OUTPUT / f"{stem}_wall_geometry_overlay.png"
    wall_geometry_overlay.unlink(missing_ok=True)
    exterior_enclosures_json = OUTPUT / f"{stem}_exterior_enclosures.json"
    exterior_enclosures_overlay = OUTPUT / f"{stem}_exterior_enclosures_overlay.png"
    exterior_trial_barrier = OUTPUT / f"{stem}_exterior_trial_barrier.png"
    exterior_enclosures_json.unlink(missing_ok=True)
    exterior_enclosures_overlay.unlink(missing_ok=True)
    exterior_trial_barrier.unlink(missing_ok=True)
    export_overlay = OUTPUT / f"{stem}_export_overlay.png"

    if args.output:
        final_json = Path(
            args.output
        )

        if not final_json.is_absolute():
            final_json = (
                ROOT /
                final_json
            )
    else:
        final_json = (
            OUTPUT /
            f"{stem}_final.json"
        )

    final_json.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    quality_json = final_json.with_suffix(".quality.json")

    print()
    print("Floorplan processing pipeline")
    print()
    print(f"Input:            {image}")
    print(f"Template:         {template}")
    print(
        f"Window template:  "
        f"{window_template}"
    )
    print(f"Final output:     {final_json}")

    total_started = time.time()

    prediction_json, classified_json = recognize_graph_inputs(image, args.pipeline_v2, args.light_fill_cleanup,
                                                              ink_review)

    if has_opening_answers and not args.pipeline_v2:
        reviewed = OUTPUT / f"{stem}_reviewed_classified.json"
        run_command("Apply user opening choices",
                    [python, SCRIPTS / "review_decisions.py", "--classified", classified_json,
                     "--decisions", require_file(args.review_decisions, "Review decisions"),
                     "--image", image, "--output", reviewed])
        classified_json = require_file(reviewed, "Reviewed openings")

    if args.pipeline_v2:
        run_command("V2 - Recover topology-supported windows",
                    [python, SCRIPTS / "recover_windows_topology_v2.py", image,
                     prediction_json, classified_json])
        classified_json = require_file(
            OUTPUT / f"{stem}_topology_classified.json", "Topology-supported windows")

    # =================================================
    # 3. Room extraction
    # =================================================

    run_command(
        "3/6 - Room extraction",
        [
            python,
            SCRIPTS /
            ("extract_rooms_v2.py" if args.pipeline_v2 else "extract_rooms.py"),
            image,
            classified_json,
        ]
    )

    require_file(
        rooms_json,
        "Rooms JSON"
    )

    if args.pipeline_v2:
        run_command("V2 - Recover missed openings", [python, SCRIPTS / "recover_openings_v2.py",
                                                   image, classified_json, rooms_json,
                                                   "--prediction", prediction_json])
        classified_json = require_file(OUTPUT / f"{stem}_recovered_classified.json", "Recovered openings")
        rooms_json = require_file(OUTPUT / f"{stem}_rooms_recovered.json", "Rooms with recovered openings")
        room_data = json.loads(rooms_json.read_text(encoding="utf-8"))
        for warning in room_data.get("diagnostics", {}).get("warnings", []):
            print(f"WARNING: {warning}")

        run_command("V2 - Reject and recheck interior windows",
                    [python, SCRIPTS / "filter_interior_windows_v2.py", image,
                     classified_json, rooms_json])
        classified_json = require_file(OUTPUT / f"{stem}_interior_filtered_classified.json",
                                       "Interior-filtered openings")
        rooms_json = require_file(OUTPUT / f"{stem}_rooms_filtered.json",
                                  "Rooms rechecked after window filtering")

        run_command("V2 - Reconcile uncertain window room masks",
                    [python, SCRIPTS / "reconcile_topology_windows_v2.py", image,
                     classified_json, rooms_json, template, "--scale", str(args.scale),
                     "--wall-thickness", str(args.wall_thickness)])
        classified_json = require_file(OUTPUT / f"{stem}_topology_reconciled_classified.json",
                                       "Topology-reconciled openings")
        rooms_json = require_file(OUTPUT / f"{stem}_rooms_topology_reconciled.json",
                                  "Rooms after topology-only window reconciliation")
        topology_report = json.loads((OUTPUT / f"{stem}_topology_reconciliation.json").read_text(
            encoding="utf-8"))
        if topology_report.get("removed_from_room_mask") or topology_report.get("unmarked_gap_layout"):
            rooms_overlay = OUTPUT / f"{stem}_topology_reconciled_overlay.png"
            barrier_image = OUTPUT / f"{stem}_topology_reconciled_barrier.png"

        if has_opening_answers:
            pre_review_rooms = rooms_json
            reviewed = OUTPUT / f"{stem}_reviewed_classified.json"
            reviewed_dir = OUTPUT / f"{stem}_reviewed"
            run_command("Apply user opening choices",
                        [python, SCRIPTS / "review_decisions.py", "--classified", classified_json,
                         "--decisions", require_file(args.review_decisions, "Review decisions"),
                         "--image", image, "--output", reviewed])
            classified_json = require_file(reviewed, "Reviewed openings")
            run_command("Rebuild rooms after user choices",
                        [python, SCRIPTS / "extract_rooms_v2.py", image, classified_json,
                         "--output-dir", reviewed_dir])
            rooms_json = require_file(reviewed_dir / f"{stem}_rooms.json", "Reviewed rooms")
            run_command("Recheck remaining windows after user choices",
                        [python, SCRIPTS / "recheck_reviewed_rooms.py", image,
                         classified_json, pre_review_rooms, rooms_json])
            rooms_overlay = reviewed_dir / f"{stem}_rooms_overlay.png"
            barrier_image = reviewed_dir / f"{stem}_barrier.png"

        if has_partition_answers:
            partition_dir = OUTPUT / f"{stem}_reviewed"
            run_command("Apply user room-boundary choices",
                        [python, SCRIPTS / "review_partitions.py", image, classified_json,
                         rooms_json, require_file(args.review_decisions, "Review decisions"),
                         "--output-dir", partition_dir])
            rooms_json = require_file(partition_dir / f"{stem}_rooms_partition_reviewed.json",
                                      "Reviewed room boundaries")
            classified_json = require_file(
                partition_dir / f"{stem}_partition_reviewed_classified.json",
                "Classified openings after room-boundary review")
            partition_diagnostics = json.loads(rooms_json.read_text(encoding="utf-8")).get(
                "diagnostics", {})
            if (partition_diagnostics.get("reviewed_partition_closures")
                    or partition_diagnostics.get("reviewed_door_closures")):
                rooms_overlay = partition_dir / f"{stem}_partition_reviewed_overlay.png"
                barrier_image = partition_dir / f"{stem}_partition_reviewed_barrier.png"

    if args.review_decisions:
        selected_rooms = (OUTPUT / f"{stem}_reviewed" / f"{stem}_rooms_selected.json"
                          if args.pipeline_v2 else OUTPUT / f"{stem}_rooms_selected.json")
        selected_overlay = selected_rooms.with_name(f"{stem}_rooms_selected_overlay.png")
        run_command("Apply user room choices",
                    [python, SCRIPTS / "review_rooms.py", "--rooms", rooms_json,
                     "--decisions", require_file(args.review_decisions, "Review decisions"),
                     "--image", image, "--output", selected_rooms,
                     "--overlay", selected_overlay])
        rooms_json = require_file(selected_rooms, "Reviewed rooms")
        rooms_overlay = selected_overlay

    if args.pipeline_v2:
        run_command("V2 - Propose exterior enclosures",
                    [python, SCRIPTS / "detect_exterior_enclosures_v2.py", image,
                     classified_json, rooms_json, "--output", exterior_enclosures_json,
                     "--overlay", exterior_enclosures_overlay], required=False)
        if has_exterior_answers:
            run_command("V2 - Check reviewed exterior contour",
                        [python, SCRIPTS / "review_exterior_enclosures.py", image,
                         classified_json, rooms_json, args.review_decisions,
                         "--output", exterior_enclosures_json, "--overlay", exterior_enclosures_overlay,
                         "--barrier-output", exterior_trial_barrier])

    validation_command = [python, SCRIPTS / "validate_recognition.py",
                          "--rooms", rooms_json, "--scale", str(args.scale),
                          "--output", quality_json]
    check_room_geometry(validation_command, quality_json)

    # =================================================
    # 4. Project geometry
    # =================================================

    run_command(
        "4/6 - Project geometry",
        [
            python,
            SCRIPTS /
            "build_project_json.py",
            rooms_json,
            template,
            "--output",
            project_json,
            "--scale",
            str(args.scale),
            "--wall-thickness",
            str(args.wall_thickness),
            "--height",
            str(args.height),
            "--geometry-mode", "auto" if args.pipeline_v2 else "bbox",
            *(["--internal-walls"] if args.pipeline_v2 else []),
            "--geometry-report", geometry_report,
            "--source-image", image,
            "--overlay", export_overlay,
        ]
    )

    require_file(
        project_json,
        "Project geometry JSON"
    )
    if args.pipeline_v2:
        run_command("V2 - Audit opening-to-wall fit",
                    [python, SCRIPTS / "audit_opening_bindings.py",
                     classified_json, project_json, geometry_report,
                     "--output", opening_preflight_json,
                     "--image", image, "--overlay", wall_geometry_overlay], required=False)
    validation_command.extend(["--geometry", geometry_report])
    run_command("Quality gate - Export geometry", validation_command + ["--project", project_json])

    # =================================================
    # 5. Doors + window bindings
    # =================================================

    run_command(
        "5/6 - Add doors and bind windows",
        [
            python,
            SCRIPTS /
            "add_openings.py",
            project_json,
            classified_json,
            rooms_json,
            template,
            "--output",
            project_doors_json,
            "--windows-output",
            window_bindings_json,
            "--door-height",
            str(args.door_height),
            "--bindings-output",
            opening_bindings_json,
            "--geometry-report",
            geometry_report,
        ]
    )

    require_file(
        project_doors_json,
        "Project with doors"
    )

    require_file(
        window_bindings_json,
        "Window bindings"
    )

    # =================================================
    # 6. Windows
    # =================================================

    window_cmd = [
        python,
        SCRIPTS /
        "add_windows.py",
        project_doors_json,
        window_bindings_json,
        window_template,
        "--output",
        final_json,
        "--bindings-output",
        opening_bindings_json,
    ]

    if args.window_height is not None:
        window_cmd.extend([
            "--window-height",
            str(args.window_height),
        ])

    if args.window_z is not None:
        window_cmd.extend([
            "--window-z",
            str(args.window_z),
        ])

    run_command(
        "6/6 - Add windows",
        window_cmd
    )

    require_file(
        final_json,
        "Final project JSON"
    )
    run_command("Quality gate - Final project", validation_command +
                ["--project", final_json, "--bindings", opening_bindings_json])

    # =================================================
    # Final validation
    # =================================================

    try:
        results = count_results(
            final_json
        )
    except Exception as exc:
        print()
        print(
            "WARNING: final JSON exists "
            "but diagnostics failed:"
        )
        print(exc)
        results = None

    total_time = (
        time.time() -
        total_started
    )

    print()
    print("=" * 70)
    print("PIPELINE COMPLETED")
    print("=" * 70)
    print()

    if results:
        print(
            f"Rooms:      "
            f"{results['rooms']}"
        )

        print(
            f"Walls:      "
            f"{results['segments']}"
        )

        print(
            f"Connectors: "
            f"{results['connectors']}"
        )

        print(
            f"Doors:      "
            f"{results['doors']}"
        )

        print(
            f"Windows:    "
            f"{results['windows']}"
        )

        print()

    print(
        f"Total time: {total_time:.1f} sec"
    )

    print()
    print("FINAL JSON:")
    print(final_json)
    print(f"Quality report: {quality_json}")

    print()
    print("Diagnostics:")

    for diagnostic in (
        prediction_overlay,
        classified_overlay,
        rooms_overlay,
        barrier_image,
        export_overlay,
        *([OUTPUT / f"{stem}_preprocess_preview.png", OUTPUT / f"{stem}_closures.png",
           OUTPUT / f"{stem}_opening_recovery_overlay.png",
           OUTPUT / f"{stem}_segmentation_original.png",
           OUTPUT / f"{stem}_segmentation_normalized.png",
           OUTPUT / f"{stem}_segmentation_fused.png",
           OUTPUT / f"{stem}_interior_windows_overlay.png"]
          if args.pipeline_v2 else []),
    ):
        if diagnostic.exists():
            print(
                f"  {diagnostic}"
            )


if __name__ == "__main__":
    main()
