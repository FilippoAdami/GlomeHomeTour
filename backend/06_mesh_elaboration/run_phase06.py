#!/usr/bin/env python3
"""Run all Phase 06 steps and publish the finalized structural PLY delivery."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback

BACKEND_DIR = Path(__file__).resolve().parents[1]
STAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(STAGE_DIR))

from Utilities.pipeline_paths import bootstrap
from Utilities.pipeline_step import read_pipeline_stats, update_pipeline_stats

bootstrap()

from assemble_final_regularized_mesh import assemble_final_regularized_mesh
from finalize_single_elements import finalize_single_elements
from floor_opening_constraints import CACHE_NAME
from mesh_elaboration_inputs import (
    discover_scans,
    resolve_labels,
    resolve_mesh,
    resolve_scene,
    resolve_scene_size_file,
    resolve_segmentation_output,
    resolve_structural_metadata,
)
from step_mesh_elaboration import run_pipeline_for_scene


def _check_existing_delivery(destination: Path) -> None:
    """Only replace a prior delivery with the documented complete/elements layout."""
    if not destination.exists() and not destination.is_symlink():
        return
    if destination.is_symlink() or not destination.is_dir():
        raise FileExistsError(f"Refusing to replace an unmanaged Phase 06 output: {destination}")
    entries = {path.name for path in destination.iterdir()}
    elements = destination / "elements"
    if (entries != {"complete.ply", "elements"}
            or not (destination / "complete.ply").is_file()
            or (destination / "complete.ply").stat().st_size == 0
            or elements.is_symlink() or not elements.is_dir()):
        raise FileExistsError(f"Refusing to replace an unmanaged Phase 06 output: {destination}")
    element_paths = list(elements.iterdir())
    if not element_paths or any(not path.is_file() or path.suffix.lower() != ".ply"
                                for path in element_paths):
        raise FileExistsError(f"Refusing to replace an unmanaged Phase 06 output: {destination}")


def _publish_delivery(delivery: Path, destination: Path, backup: Path) -> None:
    had_delivery = destination.exists()
    if had_delivery:
        os.replace(destination, backup)
    try:
        os.replace(delivery, destination)
    except Exception:
        if had_delivery:
            os.replace(backup, destination)
        raise


def _publish_opening_cache(source: Path, destination: Path) -> None:
    if not source.is_file():
        return
    temporary = destination.with_name(f".{destination.name}.tmp")
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _preserve_floor_projection_images(stage_output: Path, scan: Path, run_id: str) -> Path | None:
    source = stage_output / "intermediate_floor_levels"
    images = sorted(source.glob("*.png"))
    if not images:
        return None
    destination = scan / "mesh_elaboration_diagnostics" / "floor_projection" / run_id
    destination.mkdir(parents=True, exist_ok=False)
    for image in images:
        shutil.copy2(image, destination / image.name)
    return destination


def _preserve_failure(stage_output: Path, diagnostics: Path, run_id: str, step: str,
                      error: Exception) -> None:
    destination = diagnostics / "failed_builds" / run_id
    try:
        destination.mkdir(parents=True)
        (destination / "failure.json").write_text(json.dumps({
            "step": step, "error": str(error), "traceback": traceback.format_exc(),
        }, indent=2) + "\n", encoding="utf-8")
        for path in [stage_output / "step06_timings.json",
                     *stage_output.glob("*manifest.json"),
                     *(stage_output / "intermediate_floor_levels").glob("*.json")]:
            if path.is_file():
                shutil.copy2(path, destination / path.name)
        print(f"Phase 06 failure diagnostics -> {destination}", file=sys.stderr)
    except OSError as diagnostic_error:
        print(f"Could not preserve Phase 06 diagnostics: {diagnostic_error}", file=sys.stderr)


def run_phase06(workspace: Path) -> dict:
    scan = resolve_scene(workspace).resolve()
    mesh_path = resolve_mesh(scan)
    labels_path = resolve_labels(scan)
    structural_json = resolve_structural_metadata(scan)
    scene_size = resolve_scene_size_file(scan)

    destination = scan / "mesh_elaboration"
    _check_existing_delivery(destination)

    with tempfile.TemporaryDirectory(prefix=".phase06_build_", dir=scan) as temp_name:
        temporary = Path(temp_name)
        run_id = temporary.name.removeprefix(".phase06_build_")
        staged_scan = temporary / "scan"
        staged_scan.mkdir()
        opening_cache = scan / CACHE_NAME
        staged_opening_cache = staged_scan / CACHE_NAME
        if opening_cache.is_file():
            shutil.copy2(opening_cache, staged_opening_cache)
        if scene_size is None:
            scene_size = temporary / "auto_scene_size.json"
            scene_size.write_text(json.dumps({"auto_infer_floors": True}) + "\n", encoding="utf-8")
        stage_output = staged_scan / "mesh_elaboration_steps"

        diagnostics = scan / "mesh_elaboration_diagnostics"
        step = "Steps 1–3"
        try:
            print("Steps 1–3: rebuilding structural instances, walls, floors, and ceilings")
            started = time.perf_counter()
            code = run_pipeline_for_scene(
                scene_mesh=mesh_path,
                labels_path=labels_path,
                structural_json=structural_json,
                output_dir=stage_output,
                segmentation_output=resolve_segmentation_output(scan),
                scene_size_file=scene_size,
                wall_diagnostics_dir=diagnostics / "wall_enclosure",
            )
            print(f"Steps 1–3: {time.perf_counter() - started:.1f}s")
            try:
                images = _preserve_floor_projection_images(stage_output, scan, run_id)
                if images is not None:
                    print(f"Floor projection images -> {images}")
            except OSError as error:
                print(f"Could not preserve floor projection images: {error}", file=sys.stderr)
            wall_manifest = stage_output / "wall_planes_manifest.json"
            wall_info = json.loads(wall_manifest.read_text()) if wall_manifest.is_file() else {}
            refinement_fallback = None
            try:
                if code:
                    raise RuntimeError(f"Phase 06 Steps 1–3 failed with exit code {code}")

                started = time.perf_counter()
                step = "Step 4"
                finalize_single_elements(staged_scan)
                print(f"Step 4: finalize walls and ceilings: {time.perf_counter() - started:.1f}s")
                elements_dir = stage_output / "elements"
                started = time.perf_counter()
                step = "Step 5"
                assembly = assemble_final_regularized_mesh(
                    staged_scan,
                    elements_dir=elements_dir,
                    diagnostics_dir=diagnostics / "slab_closure" / run_id,
                )
                print(f"Step 5: assemble final elements: {time.perf_counter() - started:.1f}s")

                topology = assembly["topology"]
                if topology["nonmanifold_edge_count"]:
                    raise RuntimeError(f"Phase 06 assembly has non-manifold edges: {topology}")

            except (FileNotFoundError, ValueError, RuntimeError) as error:
                if not wall_info.get("floor_projected_closure"):
                    raise
                from floor_projected_closure import write_approximate_delivery
                _preserve_failure(stage_output, diagnostics, run_id, step, error)
                refinement_fallback = {"step": step, "reason": str(error)}
                print(f"Phase 06 {step} refinement failed; publishing planar floor projection: {error}",
                      file=sys.stderr)
                fallback_dir = temporary / "planar_fallback"
                assembly = write_approximate_delivery(
                    stage_output / "wall_enclosing_shell.ply", wall_info, fallback_dir)
                elements_dir = fallback_dir / "elements"

            final_ply = Path(assembly["output_ply"])
            if not final_ply.is_file() or final_ply.stat().st_size == 0:
                raise OSError(f"Phase 06 did not produce a final PLY: {final_ply}")
            entries = list(elements_dir.iterdir())
            element_files = sorted(path for path in entries if path.is_file() and path.suffix.lower() == ".ply")
            if not element_files or len(element_files) != len(entries):
                raise OSError(f"Phase 06 element output is empty or contains non-PLY files: {elements_dir}")
            step = "publication"
            delivery = temporary / "delivery"
            delivery.mkdir()
            os.replace(final_ply, delivery / "complete.ply")
            os.replace(elements_dir, delivery / "elements")
            if refinement_fallback is None:
                _publish_opening_cache(staged_opening_cache, opening_cache)
            _publish_delivery(delivery, destination, temporary / "previous_delivery")
        except Exception as error:
            _preserve_failure(stage_output, diagnostics, run_id, step, error)
            raise

    return {
        "workspace": str(scan),
        "output_dir": str(destination),
        "complete_ply": str(destination / "complete.ply"),
        "elements_dir": str(destination / "elements"),
        "element_ply_count": len(element_files),
        "topology": assembly["topology"],
        "floor_projected_closure": wall_info.get("floor_projected_closure"),
        "refinement_fallback": refinement_fallback,
        "wall_loop_recovery": wall_info.get("wall_loop_recovery"),
        "wall_shell_topology": wall_info.get("shell_topology"),
        "removed_internal_wall_partitions": wall_info.get("removed_internal_partitions", False),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True,
                        help="Phase 04/05 scan directory or a workspace containing scan_N folders")
    parser.add_argument("--force", action="store_true", default=False,
                        help="Rebuild Phase 06 delivery even if already complete")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    try:
        scans = discover_scans(args.workspace)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"Error: Could not run complete Phase 06: {error}", file=sys.stderr)
        print(f"Phase 06 total time: {time.perf_counter() - started:.1f}s")
        return 1
    if not scans:
        print(f"Error: No scan directories found under {args.workspace}", file=sys.stderr)
        return 1
    workspace_root = scans[0].parent if (len(scans) > 1 or scans[0].resolve() != args.workspace.resolve() and scans[0].parent.resolve() == args.workspace.resolve()) else scans[0]
    if len(scans) == 1 and scans[0].name.startswith("scan_") and scans[0].resolve() != args.workspace.resolve():
        workspace_root = scans[0].parent

    failures = []
    scan_summaries: list[dict] = []
    skipped = 0
    for scan in scans:
        delivery_dir = scan / "mesh_elaboration"
        complete_ply = delivery_dir / "complete.ply"
        scan_stat = read_pipeline_stats(scan).get("mesh_elaboration")
        if (not args.force and scan_stat is not None
                and scan_stat.get("status", "complete") == "complete" and complete_ply.is_file()):
            try:
                _check_existing_delivery(delivery_dir)
            except Exception:
                pass
            else:
                print(f"{scan.name}: Phase 06 already completed and verified. Skipping (use --force to re-run).")
                scan_summaries.append({
                    "scan": scan.name,
                    "status": "skipped",
                    "complete_ply": str(complete_ply),
                })
                skipped += 1
                continue

        scan_started = time.perf_counter()
        try:
            result = run_phase06(scan)
        except Exception as error:
            failures.append(scan.name)
            failure = {
                "scan": scan.name,
                "status": "failed",
                "elapsed_seconds": round(time.perf_counter() - scan_started, 4),
                "error": str(error),
            }
            scan_summaries.append(failure)
            update_pipeline_stats(
                scan, "mesh_elaboration", total_time=failure["elapsed_seconds"],
                frames_processed=0, extra_metrics=failure,
            )
            print(f"Error: Could not run Phase 06 for {scan.name}: {error}", file=sys.stderr)
            continue
        scan_elapsed = time.perf_counter() - scan_started
        update_pipeline_stats(
            scan,
            "mesh_elaboration",
            total_time=scan_elapsed,
            frames_processed=1,
            extra_metrics={
                "status": "complete",
                "complete_ply": result["complete_ply"],
                "element_ply_count": result["element_ply_count"],
                "topology": result["topology"],
                "floor_projected_closure": result.get("floor_projected_closure"),
                "refinement_fallback": result.get("refinement_fallback"),
                "wall_loop_recovery": result.get("wall_loop_recovery"),
                "wall_shell_topology": result.get("wall_shell_topology"),
                "removed_internal_wall_partitions": result.get("removed_internal_wall_partitions", False),
            },
        )
        scan_summaries.append({
            "scan": scan.name,
            "status": "complete",
            "elapsed_seconds": round(scan_elapsed, 4),
            "complete_ply": result["complete_ply"],
            "element_ply_count": result["element_ply_count"],
            "approximate_wall_closure": bool(result.get("floor_projected_closure")),
            "refinement_fallback": result.get("refinement_fallback"),
        })
        print(f"{scan.name} complete PLY -> {result['complete_ply']}")
        print(f"{scan.name} element PLYs -> {result['elements_dir']} ({result['element_ply_count']} files)")
        print(f"{scan.name} topology -> {result['topology']}")
    elapsed = time.perf_counter() - started
    print(f"Phase 06 total time: {elapsed:.1f}s")
    if workspace_root != scans[0]:
        update_pipeline_stats(
            workspace_root,
            "mesh_elaboration",
            total_time=elapsed,
            frames_processed=len(scans) - len(failures),
            extra_metrics={
                "scans": scan_summaries,
                "skipped_scans": skipped,
                "failed_scans": failures,
                "status": ("partial" if len(failures) < len(scans) else "failed")
                if failures else "complete",
            },
        )
    if failures:
        print(f"Phase 06 failed for scans: {', '.join(failures)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
