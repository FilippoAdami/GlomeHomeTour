#!/usr/bin/env python3
"""Run Phase 08's first macro step: generate floor plans and refine instance categories."""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable
from collections import Counter
from pathlib import Path
from typing import TypeVar

from assign_floor_level_metadata import DEFAULT_ALIGNMENT_DIR, build_floor_level_metadata
from check_instance_floor_distance import check_instance_floor_distances
from check_instance_room_consistency import check_instance_room_consistency
from generate_classified_object_floor_slices import generate_classified_object_slices
from generate_floor_level_meshes import generate_floor_level_meshes
from generate_floor_level_projections import generate_floor_level_projections
from generate_floorplan_measurements import generate_floorplan_measurements
from generate_floorplan_instance_overlays import generate_floorplan_instance_overlays


DEFAULT_RESOLUTION = 1024
LOGGER = logging.getLogger(__name__)
T = TypeVar("T")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(path)


def _run_timed_step(
    name: str,
    operation: Callable[[], T],
    timings: list[dict],
    macro_started: float,
    *,
    optional: bool = False,
) -> T | None:
    started = time.perf_counter()
    LOGGER.info("Starting substep: %s", name)
    try:
        result = operation()
    except Exception as error:
        elapsed = time.perf_counter() - started
        timings.append({"step": name, "status": "failed", "elapsed_seconds": round(elapsed, 3),
                        "error": str(error)})
        LOGGER.exception(
            "Substep %s failed after %.2f s; macro elapsed %.2f s",
            name, elapsed, time.perf_counter() - macro_started,
        )
        if optional:
            return None
        raise
    elapsed = time.perf_counter() - started
    timings.append({"step": name, "status": "complete", "elapsed_seconds": round(elapsed, 3)})
    LOGGER.info("Completed substep: %s in %.2f s", name, elapsed)
    return result


def generate_floor_plans(
    alignment_dir: Path = DEFAULT_ALIGNMENT_DIR,
    resolution: int = DEFAULT_RESOLUTION,
) -> dict:
    alignment_dir = Path(alignment_dir).resolve()
    if resolution < 64:
        raise ValueError("Projection resolution must be at least 64 pixels")
    macro_started = time.perf_counter()
    timings = []
    scene_dir = alignment_dir.parent
    artifacts_dir = scene_dir / "artifacts" / "Generate Floor Plans"
    mesh_dir = artifacts_dir / "floor_level_meshes"
    macro_manifest_path = artifacts_dir / "generate_floor_plans_manifest.json"
    base_manifest = {
        "schema_version": 1,
        "phase_status": "in_progress",
        "macro_step": "Generate floor plans",
        "macro_step_status": "running",
        "alignment_dir": str(alignment_dir),
        "resolution_px": resolution,
        "timings": timings,
    }
    _write_json(macro_manifest_path, base_manifest)

    metadata_path = artifacts_dir / "floor_level_metadata.json"
    try:
        metadata = _run_timed_step(
            "floor_level_metadata",
            lambda: build_floor_level_metadata(alignment_dir),
            timings,
            macro_started,
        )
        _write_json(metadata_path, metadata)
        floor_mesh_manifest = _run_timed_step(
            "floor_level_meshes",
            lambda: generate_floor_level_meshes(alignment_dir, metadata_path, mesh_dir),
            timings,
            macro_started,
        )
        base_manifest["floor_level_mesh_manifest"] = str(mesh_dir / "floor_level_meshes_manifest.json")
        projection_manifest = _run_timed_step(
            "floor_level_projections",
            lambda: generate_floor_level_projections(
                mesh_dir,
                artifacts_dir / "floor_level_projections",
                resolution,
            ),
            timings,
            macro_started,
        )
    except Exception as error:
        _write_json(macro_manifest_path, {**base_manifest, "macro_step_status": "failed",
                                         "error": str(error)})
        raise
    def optional_step(name, operation, *, requires=True):
        if not requires:
            timings.append({"step": name, "status": "skipped",
                            "reason": "A required optional input could not be generated"})
            return None
        return _run_timed_step(name, operation, timings, macro_started, optional=True)

    classified_slice_manifest = optional_step(
        "classified_object_floor_slices",
        lambda: generate_classified_object_slices(
            mesh_dir, artifacts_dir / "classified_object_slice_experiment", resolution,
        ),
    )
    floor_check_manifest = optional_step(
        "instance_floor_distance_check",
        lambda: check_instance_floor_distances(
            scene_dir, artifacts_dir / "instance_floor_distance_check", artifacts_dir=artifacts_dir,
        ),
        requires=classified_slice_manifest is not None,
    )
    room_check_manifest = optional_step(
        "room_category_consistency",
        lambda: check_instance_room_consistency(
            scene_dir, artifacts_dir / "room_category_consistency", artifacts_dir=artifacts_dir,
        ),
        requires=floor_check_manifest is not None,
    )
    instance_overlay_manifest = optional_step(
        "floorplan_instance_overlays",
        lambda: generate_floorplan_instance_overlays(artifacts_dir, artifacts_dir / "floorplan_instance_overlays"),
        requires=room_check_manifest is not None,
    )
    measurement_manifest = optional_step(
        "floorplan_measurements",
        lambda: generate_floorplan_measurements(artifacts_dir, overlay_manifest=instance_overlay_manifest),
        requires=instance_overlay_manifest is not None,
    )
    final_associations = (room_check_manifest or {}).get("associations", [])
    overlay_levels = (instance_overlay_manifest or {}).get("floor_levels", [])
    measurement_levels = (measurement_manifest or {}).get("floor_levels", [])
    geometry_warnings = metadata.get("geometry_warnings", [])
    omitted_scans = floor_mesh_manifest.get("omitted_scans", {})
    result = {
        **base_manifest,
        "macro_step_status": ("partial" if geometry_warnings or omitted_scans
                              or any(row["status"] != "complete" for row in timings) else "complete"),
        "geometry_warnings": geometry_warnings,
        "omitted_scans": omitted_scans,
        "floor_level_metadata": str(metadata_path),
        "total_duration_seconds": round(time.perf_counter() - macro_started, 3),
        "floor_level_projection_manifest": str(
            artifacts_dir / "floor_level_projections" / "floor_level_projections_manifest.json"
        ),
        "counts": {
            "floor_levels": len(floor_mesh_manifest["levels"]),
            "floor_plan_images": len(projection_manifest["projections"]),
            "classified_object_slice_assignments": sum(
                len(scan.get("objects", []))
                for level in (classified_slice_manifest or {}).get("levels", [])
                for scan in level.get("scans", [])
            ),
            "floor_checked_instances": (room_check_manifest or {}).get("floor_checked_instance_count", 0),
            "final_instance_reports": (room_check_manifest or {}).get("final_instance_reports_written", 0),
            "final_assigned_instances": sum(item.get("category_id") is not None for item in final_associations),
            "final_unassigned_instances": sum(item.get("category_id") is None for item in final_associations),
            "floorplan_instance_overlay_views": len(overlay_levels),
            "floorplan_instance_overlay_instances": sum(
                level["displayed_assigned_floor_count"]
                + level["displayed_visible_lower_floor_count"]
                for level in overlay_levels
            ),
            "floorplan_instance_overlay_panels": sum(
                level["phase07_panel_count"] for level in overlay_levels
            ),
            "floorplan_instance_overlay_passages": sum(
                level["door_passage_count"] for level in overlay_levels
            ),
            "floorplan_instance_overlay_symbols": sum(
                level["displayed_assigned_floor_count"]
                + level["displayed_visible_lower_floor_count"]
                + level["phase07_panel_count"]
                for level in overlay_levels
            ),
            "floorplan_measurement_overlays": (measurement_manifest or {}).get("measurement_overlay_count", 0),
            "floorplan_unique_wall_segments": sum(
                level["wall_segment_count"] for level in measurement_levels
            ),
            "floorplan_wall_segment_measurements": (measurement_manifest or {}).get("wall_segment_annotation_count", 0),
            "floorplan_between_scan_internal_segments": (measurement_manifest or {}).get("between_scan_segment_count", 0),
            "final_categories": dict(sorted(Counter(
                item["category"] for item in final_associations if item.get("category") is not None
            ).items())),
            "floor_distance_rejected_instances": (floor_check_manifest or {}).get("rejected_association_count", 0),
        },
    }
    for manifest, directory, outputs in (
        (classified_slice_manifest, "classified_object_slice_experiment", {
            "classified_object_floor_slices_manifest": "classified_object_floor_slices_manifest.json",
        }),
        (floor_check_manifest, "instance_floor_distance_check", {
            "instance_floor_distance_manifest": "instance_floor_distance_manifest.json",
        }),
        (room_check_manifest, "room_category_consistency", {
            "room_category_consistency_manifest": "room_category_consistency_manifest.json",
            "final_instance_associations": "associations_after_room_check.json",
            "final_instance_report_dir": "instance_reports",
        }),
        (instance_overlay_manifest, "floorplan_instance_overlays", {
            "floorplan_instance_overlays_manifest": "floorplan_instance_overlays_manifest.json",
        }),
        (measurement_manifest, "floorplan_measurements", {
            "floorplan_measurements_manifest": "floorplan_measurements_manifest.json",
        }),
    ):
        if manifest is not None:
            result.update({key: str(artifacts_dir / directory / value) for key, value in outputs.items()})
    _write_json(macro_manifest_path, result)
    LOGGER.info("Generate floor plans published %s outputs in %.2f s",
                result["macro_step_status"], time.perf_counter() - macro_started)
    return result


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment-dir", type=Path, default=DEFAULT_ALIGNMENT_DIR,
                        help="Phase 07 output directory; its parent is the scene root.")
    parser.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION,
                        help="Top-down PNG resolution (default: 1024 pixels square).")
    args = parser.parse_args(argv)
    result = generate_floor_plans(args.alignment_dir, args.resolution)
    counts = result["counts"]
    print(
        f"{result['macro_step']}: {counts['floor_levels']} floor levels, "
        f"{counts['floor_plan_images']} images, {counts['final_instance_reports']} "
        f"final instance reports, {counts['final_assigned_instances']} assigned and "
        f"{counts['final_unassigned_instances']} unassigned, "
        f"{counts['floorplan_instance_overlay_symbols']} floorplan symbols "
        f"({counts['floorplan_instance_overlay_panels']} Phase 07 panels), "
        f"{counts['floorplan_wall_segment_measurements']} wall-segment annotations across "
        f"{counts['floorplan_measurement_overlays']} measurement overlays "
        f"({counts['floorplan_unique_wall_segments']} unique wall segments, "
        f"{counts['floorplan_between_scan_internal_segments']} between-scan segments forced inside). "
        f"Total: {result['total_duration_seconds']:.2f} s. Phase 08 remains in progress."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
