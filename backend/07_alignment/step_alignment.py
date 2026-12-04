#!/usr/bin/env python3
"""Stage 07 — Unified Alignment Pipeline Orchestrator.

Sequentially executes:
  1. Multi-Room Scan Alignment: Registers all room scans into a global coordinate system using
     ARCore path tracking, trajectory-guided door pairing, coaxial portal clearance, and all-plane
     coplanar snapping (flush floor levels and collinear wall facades).
  2. Global Asset Synchronization: Applies each scan's solved SE(3) transformation matrix to its
     object instances, sealed meshes, regularized meshes, and Gaussian Splats.
  3. Object Contour Fitting: Detects filtered structural-contact contours, moves touching groups
     inside each regularized shell, then performs bounded plane and per-wall median pulls.
  4. Outlier Replacement: Applies the locked area/depth/seam/rectangle cutoffs, classifies each
     retained region, removes it from object and sealed meshes, and inserts silver panels.
  5. Window Panels: Independently exports audit panels from accepted Phase 05 window instances.

CLI Usage:
  backend/.venv/bin/python backend/07_alignment/step_alignment.py --workspace backend/current_scene
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import inspect
import json
import logging
import shutil
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

BACKEND_DIR = CURRENT_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from Utilities.pipeline_step import is_done, update_pipeline_stats

from scan_loader import REGULARIZED_FLOOR_OVERLAP_TOLERANCE_M2, ScanDataset, ScanData, natural_scan_key
from door_alignment_engine import DoorAlignmentEngine, DoorPairing
from coplanar_planes_engine import CoplanarPlanesEngine, has_blocking_floor_overlap
from inside_fit_checkpoint import CHECKPOINT_VERSION, preparation_inputs, prepared_outputs
from multi_asset_synchronizer import MultiAssetSynchronizer
from single_scan_synchronizer import apply_transformation_to_single_scan
from object_outlier_regions import create_final_red_objects
from step_replace_red_regions_with_panels import run as replace_final_red_regions

TEMPORARY_PIPELINE_DIR = CURRENT_DIR / "temporary_alternative_pipeline"
if str(TEMPORARY_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(TEMPORARY_PIPELINE_DIR))

from detect_outside_contact_contours import run as detect_object_contours
from fit_contours_inside_regularized_mesh import run as fit_contours_inside_shell
from fit_contours_near_regularized_planes import run as fit_contours_near_planes


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("phase07_alignment")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.INFO)
        formatter = logging.Formatter("[%(asctime)s][%(name)s][%(levelname)s] %(message)s", datefmt="%H:%M:%S")
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    else:
        for handler in logger.handlers:
            if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
                handler.setStream(sys.stdout)
    return logger


def _timed_call(logger: logging.Logger, timings: dict[str, float], name: str, operation):
    started = time.perf_counter()
    try:
        return operation()
    finally:
        elapsed = time.perf_counter() - started
        timings[name] = elapsed
        logger.info("Timing %-48s %.2f s", name, elapsed)


def cleanup_temporary_outputs(output_dir: Path) -> None:
    """Remove contour work products and reports after final objects are published."""
    for name in ("outside_contact_contours", "contour_inside_fit", "nearest_plane_fit"):
        shutil.rmtree(output_dir / name, ignore_errors=True)

    stats_dir = output_dir / "stats"
    (stats_dir / "aligned_objects_manifest.json").unlink(missing_ok=True)
    (stats_dir / "aligned_scene_all_planes_diagnostic.png").unlink(missing_ok=True)
    if stats_dir.is_dir():
        for report in stats_dir.glob("*_plane_snap_report.json"):
            report.unlink(missing_ok=True)


def trajectory_pairing_records(pairings: List[DoorPairing]) -> List[Dict[str, Any]]:
    """Persist the actual pairing identities without changing the alignment calculation."""
    def door_record(door):
        result = {key: None if door.get(key) is None else int(door[key]) for key in
                  ("source_class_id", "source_instance_id", "instance_idx")}
        result["description"] = str(door.get("description", ""))
        return result
    return [{
        "scan_from": p.scan_from,
        "scan_to": p.scan_to,
        "door_from": door_record(p.door_from),
        "door_to": door_record(p.door_to),
        "relative_yaw_deg": float(p.yaw_deg),
    } for p in pairings]


def trajectory_pairing_input_hash(scans: Dict[str, ScanData]) -> str:
    """Fingerprint the in-memory inputs used by the trajectory pairing calculation."""
    records = {}
    for name, scan in sorted(scans.items()):
        records[name] = {
            "doors": [{"instance_idx": int(door["instance_idx"]), "center": np.asarray(door["center"]).tolist(),
                       "normal": np.asarray(door["normal"]).tolist(), "area": float(door.get("area", 1.0)),
                       "source_class_id": int(door["source_class_id"]) if door.get("source_class_id") is not None else None,
                       "source_instance_id": int(door["source_instance_id"]) if door.get("source_instance_id") is not None else None,
                       "description": door["description"]} for door in scan.door_instances],
            **{key: None if getattr(scan, key) is None else np.asarray(getattr(scan, key)).tolist()
               for key in ("trajectory_poses", "transition_poses", "active_poses")},
        }
    return hashlib.sha256(json.dumps(records, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def reusable_trajectory_pairings(path: Path, transforms: Dict[str, np.ndarray], input_hash: str):
    if not path.is_file():
        return None
    try:
        previous = json.loads(path.read_text())
        old_transforms = previous.get("transforms", {})
        metrics = previous.get("alignment_metrics", {})
        records = metrics.get("trajectory_door_pairs")
        if (metrics.get("trajectory_door_pairs_status") in ("computed", "reused")
                and metrics.get("trajectory_door_pairs_input_sha256") == input_hash
                and isinstance(records, list) and set(old_transforms) == set(transforms)
                and all(np.shape(old_transforms[name]) == (4, 4)
                        and np.allclose(old_transforms[name], transforms[name], atol=1e-8, rtol=0)
                        for name in transforms)):
            return records
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return None


def _prepare_aligned_assets(workspace, output_dir, skip_scans, coplanar_threshold, topology_path,
                            timed, logger, substep_timings):
    # =========================================================================
    # STEP 1: Multi-Room Scan Alignment
    # =========================================================================
    step1_start = time.perf_counter()
    dataset = timed("step1.scan_dataset_discovery", lambda: ScanDataset(workspace))
    scans = dataset.scans
    if not scans:
        raise ValueError(f"No valid scan directories found under {workspace}")
    scan_keys = sorted(list(scans.keys()), key=natural_scan_key)
    anchor_scan = scan_keys[0]

    door_pairings: List[DoorPairing] = []
    door_metrics: Dict[str, Any] = {}
    coplanar_report: Dict[str, Any] = {}
    layout = None

    if skip_scans:
        logger.info("\n[Step 1/5] Skipping scan alignment (--skip-scans specified). Loading existing transforms...")
        existing_tf_path = output_dir / "stats" / "aligned_scans_transforms.json"
        if not existing_tf_path.is_file():
            existing_tf_path = output_dir / "aligned_scans_transforms.json"
        if not existing_tf_path.is_file():
            existing_tf_path = workspace / "aligned_scans_transforms.json"
        if existing_tf_path.is_file():
            def read_existing_transforms():
                with open(existing_tf_path, "r") as f:
                    tf_data = json.load(f)
                loaded = {
                    sname: np.array(sinfo["transform_matrix"], dtype=np.float64)
                    for sname, sinfo in tf_data.get("scans", {}).items()
                    if sname in scans
                }
                for sname in scan_keys:
                    if sname not in loaded:
                        logger.warning("Scan %s missing from %s; defaulting to identity transform.", sname, existing_tf_path)
                        loaded[sname] = np.eye(4, dtype=np.float64)
                return loaded
            transforms_final = timed("step1.load_existing_transforms", read_existing_transforms)
        else:
            logger.warning("Existing transform manifest not found. Using identity transforms.")
            transforms_final = {sname: np.eye(4, dtype=np.float64) for sname in scan_keys}
    elif len(scans) < 2:
        logger.info(f"\n[Step 1/5] Workspace has {len(scans)} scan(s). Using identity transformation.")
        transforms_final = {sname: np.eye(4, dtype=np.float64) for sname in scan_keys}
        coplanar_report = {"status": "single_scan_identity", "message": "Multi-room alignment trivial for 1 scan."}
    else:
        logger.info(f"\n[Step 1/5] Registering {len(scans)} rooms into global coordinate frame...")

        # 1.1 Door pairing via ARCore transit paths (supports explicit topology or branching spanning tree)
        topology = None
        topo_candidate = topology_path
        if topo_candidate.is_file():
            topology = json.loads(topo_candidate.read_text(encoding="utf-8"))
            logger.info("  [1.1] Loaded explicit scan topology from %s", topo_candidate)
        logger.info("  [1.1] Trajectory-Guided Doorway Pairing via ARCore transit paths...")
        door_engine = DoorAlignmentEngine(max_overlap_pct=2.0)
        door_pairings = timed(
            "step1.1.door_pairing", lambda: door_engine.pair_doors_via_trajectories(scans, topology=topology)
        )
        logger.info(f"  Discovered {len(door_pairings)} inter-room door correspondence(s).")
        if door_engine.root_scan is not None:
            anchor_scan = door_engine.root_scan

        # 1.2 Coaxial portal alignment & non-penetrating wall clearance
        logger.info("  [1.2] Coaxial Portal Registration & Dynamic Wall Clearance...")
        transforms_doors, door_metrics = timed(
            "step1.2.portal_alignment",
            lambda: door_engine.solve_coaxial_alignment(scans, door_pairings),
        )
        door_pairings = door_engine.active_door_pairings
        layout = door_engine.passage_layout

        # 1.3 All-plane coplanar alignment (horizontal floors & vertical walls)
        logger.info(f"  [1.3] All-Plane Coplanar Alignment (Floor levels & facade collinearity, max_dist={coplanar_threshold*100:.1f}cm, zero overlap)...")
        coplanar_engine = CoplanarPlanesEngine(
            max_distance_m=coplanar_threshold,
            max_angle_deg=5.0,
        )
        all_facets = timed(
            "step1.3.extract_scan_planes",
            lambda: coplanar_engine.extract_all_scan_planes(scans, transforms_doors),
        )
        candidates = timed(
            "step1.4.discover_coplanar_candidates",
            lambda: coplanar_engine.discover_coplanar_candidates(all_facets),
        )
        for c in candidates:
            logger.info(f"    Candidate: {c.description} | Gap: {c.distance_before_cm:.1f} cm")

        transforms_final, coplanar_report = timed(
            "step1.5.optimize_all_planes",
            lambda: coplanar_engine.optimize_all_planes(
                scans, transforms_doors, candidates,
                door_pairings=door_pairings, all_scan_planes=all_facets, anchor_scan=anchor_scan,
                layout_validator=layout.validate_adjustment if layout else None,
                local_footprints=layout.floors if layout else None,
            ),
        )
        if layout is not None:
            coplanar_report["inferred_passages"] = layout.report(transforms_final)

    if len(scans) > 1:
        overlap_metrics = timed(
            "step1.6.validate_floor_overlaps",
            lambda: CoplanarPlanesEngine._calculate_all_overlaps(
                scans, transforms_final, layout.floors if layout else None),
        )
        if has_blocking_floor_overlap(overlap_metrics):
            raise RuntimeError("Final regularized floor footprints overlap; refusing to export Phase 07 alignment.")
        coplanar_report["mesh_overlaps"] = overlap_metrics
        coplanar_report["overlap_basis"] = "regularized floor footprints with limited tolerance for floor-projected closure"
        coplanar_report["floor_projected_scans"] = [
            key for key in scan_keys if getattr(scans[key].info, "approximate_wall_closure", False)
        ]
        for pair, row in overlap_metrics.items():
            if row["overlap_area_m2"] > REGULARIZED_FLOOR_OVERLAP_TOLERANCE_M2:
                logger.warning("Retaining %s with %.4f m² of overlap involving a floor-projected scan.",
                               pair, row["overlap_area_m2"])

    step1_elapsed = time.perf_counter() - step1_start
    logger.info("Completed macro step 1/5 (scan alignment) in %.2f s", step1_elapsed)

    # =========================================================================
    # STEP 2: Global Asset Synchronization & Single-Scan Transformation
    # =========================================================================
    step2_start = time.perf_counter()
    logger.info("\n[Step 2/5] Synchronizing deliverables & transforming individual scan assets...")

    # These are generated directories. Rebuild them so removed source instances or
    # scan assets cannot survive from an earlier run.
    def clear_previous_outputs():
        for name in (
            "objects",
            "scans",
            "outside_contact_contours",
            "contour_inside_fit",
        ):
            shutil.rmtree(output_dir / name, ignore_errors=True)
        nearest_fit = output_dir / "nearest_plane_fit"
        if not (nearest_fit / "nearest_plane_fit_report.json").is_file():
            shutil.rmtree(nearest_fit, ignore_errors=True)
        (output_dir / "stats/phase07_object_fit_validation.json").unlink(missing_ok=True)
    timed("step2.clear_generated_outputs", clear_previous_outputs)

    # 2.1 Multi-asset combined models and manifests
    synchronizer = MultiAssetSynchronizer(output_dir)
    full_report_metrics = {
        "door_pairings": door_metrics,
        "coplanar_alignment": coplanar_report,
        "trajectory_door_pairs": trajectory_pairing_records(door_pairings),
        "trajectory_door_pairs_status": "not_computed" if skip_scans else "computed",
        "trajectory_door_pairs_input_sha256": trajectory_pairing_input_hash(scans),
    }
    previous_report_path = output_dir / "stats" / "multi_room_alignment_report.json"
    previous_pairs = reusable_trajectory_pairings(previous_report_path, transforms_final,
                                                 full_report_metrics["trajectory_door_pairs_input_sha256"]) if skip_scans else None
    if previous_pairs is not None:
        full_report_metrics["trajectory_door_pairs"] = previous_pairs
        full_report_metrics["trajectory_door_pairs_status"] = "reused"
    exported_assets = timed(
        "step2.multi_asset_synchronization",
        lambda: synchronizer.synchronize_and_export_all(
            scans, transforms_final, full_report_metrics, anchor_scan=anchor_scan
        ),
    )
    substep_timings.update({f"step2.{name}": value for name, value in synchronizer.timings_seconds.items()})

    # 2.2 Synchronize individual single scans (mesh.ply, gaussian_splats, complete.ply, ARCore & COLMAP poses)
    logger.info("\n  [2.2] Transforming single scan PLYs, Gaussian splats, and camera poses (ARCore + COLMAP)...")
    for sname in scan_keys:
        scan = scans[sname]
        T = transforms_final[sname]
        res = timed(
            f"step2.single_scan_sync.{sname}",
            lambda: apply_transformation_to_single_scan(
                scan_dir=scan.info.scan_dir,
                transform=T,
                export_dir=output_dir / "scans" / sname,
                gaussian_mesh_scenes=synchronizer.gaussian_overlap_scenes,
                pretransformed_gaussian_splats=synchronizer.transformed_gaussian_splat_paths.get(sname),
            ),
        )
        logger.info(
            f"    Synchronized {sname}: {res['updated_assets_count']} assets aligned "
            f"(is_identity={res['is_identity']})"
        )

    synchronizer.gaussian_overlap_scenes.clear()
    step2_elapsed = time.perf_counter() - step2_start
    logger.info("Completed macro step 2/5 (asset synchronization) in %.2f s", step2_elapsed)

    return scans, transforms_final, synchronizer, exported_assets, step1_elapsed, step2_elapsed


def run_phase07_alignment(
    workspace: Path,
    output_dir: Optional[Path] = None,
    skip_scans: bool = False,
    coplanar_threshold: float = 0.35,
    keep_temporary_outputs: bool = False,
    topology_file: Optional[Path] = None,
    resume: bool = True,
) -> Dict[str, Any]:
    """Run Phase 07, resuming a verified inside fit when its inputs are still current."""
    workspace = Path(workspace).resolve()
    output_dir = Path(output_dir or workspace / "multi_room_alignment").resolve()
    stats = output_dir / "stats"
    stats.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for path in (workspace / ".phase07.lock", stats / ".phase07.lock"):
            lock = locks.enter_context(path.open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"Another Phase 07 run holds {path}") from error
        return _run_phase07_alignment(
            workspace, output_dir, skip_scans, coplanar_threshold, keep_temporary_outputs,
            topology_file, resume,
        )


def _read_inside_fit_checkpoint(path, options, workspace, topology_path, output_dir):
    checkpoint = json.loads(path.read_text())
    if checkpoint.get("options") != options:
        raise ValueError("Phase 07 preparation options or code changed")
    if checkpoint.get("input_fingerprint") != preparation_inputs(workspace, topology_path):
        raise ValueError("Phase 07 checkpoint inputs changed")
    if checkpoint.get("output_fingerprint") != prepared_outputs(output_dir):
        raise ValueError("Phase 07 checkpoint outputs changed")
    transforms_path = output_dir / "stats/aligned_scans_transforms.json"
    transforms = {
        scan_id: np.asarray(record["transform_matrix"], dtype=np.float64)
        for scan_id, record in json.loads(transforms_path.read_text())["scans"].items()
    }
    scans = ScanDataset(workspace, load_registration=False).scans
    if scans.keys() != transforms.keys() or any(
        transform.shape != (4, 4) or not np.isfinite(transform).all()
        for transform in transforms.values()
    ):
        raise ValueError("Phase 07 checkpoint transforms do not match the scene")
    assets = {name: output_dir / relative for name, relative in checkpoint["exported_assets"].items()}
    if any(not path.resolve().is_relative_to(output_dir) for path in assets.values()):
        raise ValueError("Phase 07 checkpoint asset points outside the output directory")
    contour_report = json.loads(
        (output_dir / "outside_contact_contours/outside_contact_contours_report.json").read_text()
    )
    inside_report = json.loads(
        (output_dir / "contour_inside_fit/contour_inside_fit_report.json").read_text()
    )
    return scans, transforms, assets, contour_report, inside_report


def _run_phase07_alignment(workspace, output_dir, skip_scans, coplanar_threshold,
                           keep_temporary_outputs, topology_file, resume):
    logger = setup_logger()
    total_start = time.perf_counter()
    substep_timings: dict[str, float] = {}

    def timed(name: str, operation):
        return _timed_call(logger, substep_timings, name, operation)

    logger.info("=" * 75)
    logger.info("PHASE 07: UNIFIED MULTI-ROOM & OBJECT ALIGNMENT PIPELINE")
    logger.info("=" * 75)
    logger.info("Workspace: %s", workspace)
    logger.info("Deliverables Output Directory: %s", output_dir)

    topology_path = Path(topology_file).resolve() if topology_file is not None else workspace / "scan_topology.json"
    if topology_file is not None and not topology_path.is_file():
        raise FileNotFoundError(f"Explicit topology file does not exist: {topology_path}")
    checkpoint_path = output_dir / "stats/phase07_inside_fit_checkpoint.json"
    timing_report_path = output_dir / "stats/phase07_timing_report.json"
    options = {
        "version": CHECKPOINT_VERSION,
        "skip_scans": skip_scans,
        "coplanar_threshold": coplanar_threshold,
        "topology_path": str(topology_path),
        "prepare_code": hashlib.sha256(inspect.getsource(_prepare_aligned_assets).encode()).hexdigest(),
        "synchronizer": MultiAssetSynchronizer.__module__,
    }
    timing_report_path.unlink(missing_ok=True)
    checkpoint = None
    if resume and checkpoint_path.is_file():
        try:
            checkpoint = timed(
                "step3.verify_inside_fit_checkpoint",
                lambda: _read_inside_fit_checkpoint(checkpoint_path, options, workspace, topology_path, output_dir),
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            logger.warning("Rebuilding Phase 07 preparation because the inside-fit checkpoint is invalid: %s", error)
    if checkpoint is None:
        checkpoint_path.unlink(missing_ok=True)
        scans, transforms_final, synchronizer, exported_assets, step1_elapsed, step2_elapsed = _prepare_aligned_assets(
            workspace, output_dir, skip_scans, coplanar_threshold, topology_path, timed, logger, substep_timings,
        )
    else:
        scans, transforms_final, exported_assets, contour_report, inside_report = checkpoint
        synchronizer = MultiAssetSynchronizer(output_dir)
        step1_elapsed = step2_elapsed = 0.0
        logger.info("Resuming at nearest-plane fitting from the verified inside-fit checkpoint.")

    # Check if any objects were exported; 0-object scenes skip object contour/outlier passes cleanly.
    obj_manifest_path = output_dir / "stats" / "aligned_objects_manifest.json"
    has_objects = False
    if obj_manifest_path.is_file():
        try:
            has_objects = bool(json.loads(obj_manifest_path.read_text(encoding="utf-8")).get("objects"))
        except (OSError, ValueError):
            has_objects = False

    if not has_objects:
        logger.info("\n[Step 3-4/5] No object instances found across scans; skipping object contour and outlier passes.")
        step3_elapsed = 0.0
        step4_elapsed = 0.0
        step5_start = time.perf_counter()
        from door_plane_regularization import generate_aligned_door_panel_artifacts
        door_panel_ply, door_panel_metadata, door_panel_count = timed(
            "step5.export_aligned_door_panels",
            lambda: generate_aligned_door_panel_artifacts(workspace, output_dir, transforms_final),
        )
        from window_panel_regularization import generate_aligned_window_panel_artifacts
        window_panel_ply, window_panel_metadata, window_panel_count = timed(
            "step5.export_aligned_window_panels",
            lambda: generate_aligned_window_panel_artifacts(workspace, output_dir),
        )
        exported_assets["aligned_door_panels"] = door_panel_ply
        exported_assets["aligned_door_panels_metadata"] = door_panel_metadata
        exported_assets["door_panel_regularization_report"] = (
            output_dir / "stats" / "door_panel_regularization_report.json")
        exported_assets["aligned_window_panels"] = window_panel_ply
        exported_assets["aligned_window_panels_metadata"] = window_panel_metadata
        exported_assets["window_panel_regularization_report"] = (
            output_dir / "stats" / "window_panel_regularization_report.json")
        step5_elapsed = time.perf_counter() - step5_start
        logger.info("Completed macro step 5/5 (panel export for 0-object scene) in %.2f s", step5_elapsed)
    else:
        # =========================================================================
        # STEP 3: Contact Contours & Object Fitting
        # =========================================================================
        step3_start = time.perf_counter()
        logger.info("\n[Step 3/5] Detecting contact contours and fitting aligned objects...")
        if checkpoint is None:
            input_fingerprint = None
            try:
                input_fingerprint = timed(
                    "step3.fingerprint_inside_fit_inputs", lambda: preparation_inputs(workspace, topology_path)
                )
            except (OSError, ValueError) as error:
                logger.warning("Could not fingerprint inside-fit inputs: %s", error)
            contour_report = timed(
                "step3.detect_contact_contours", lambda: detect_object_contours(output_dir, workspace)
            )
            inside_report = timed("step3.fit_inside_shell", lambda: fit_contours_inside_shell(output_dir))

            def save_checkpoint():
                if preparation_inputs(workspace, topology_path) != input_fingerprint:
                    raise ValueError("Phase 07 inputs changed while computing the inside fit")
                data = {
                    "options": options,
                    "input_fingerprint": input_fingerprint,
                    "output_fingerprint": prepared_outputs(output_dir),
                    "exported_assets": {
                        name: str(Path(path).relative_to(output_dir)) for name, path in exported_assets.items()
                    },
                }
                temporary = checkpoint_path.with_suffix(".json.tmp")
                temporary.write_text(json.dumps(data, indent=2) + "\n")
                temporary.replace(checkpoint_path)

            if input_fingerprint is not None:
                try:
                    timed("step3.save_inside_fit_checkpoint", save_checkpoint)
                except (OSError, ValueError) as error:
                    logger.warning("Could not save an inside-fit checkpoint: %s", error)

        plane_report = timed(
            "step3.fit_near_regularized_planes",
            lambda: fit_contours_near_planes(output_dir, outside_fraction_limit=0.05),
        )
        # Publication updates the synchronized object meshes in place. The pre-fit
        # checkpoint cannot be reused after even part of that translation has been applied.
        checkpoint_path.unlink(missing_ok=True)
        published = timed(
            "step3.publish_object_placement_translations",
            lambda: synchronizer.apply_object_placement_translations(inside_report, plane_report),
        )
        exported_assets.update(published)
        fit_validation_path = output_dir / "stats/phase07_object_fit_validation.json"
        fit_validation_path.write_text(json.dumps({
            "object_count": plane_report["object_count"],
            "maximum_outside_fraction": plane_report["maximum_outside_fraction"],
            "placement_revalidation_by_group": plane_report["placement_revalidation_by_group"],
            "unresolved_objects": [{
                "scan_id": item["scan_id"],
                "contact_group_id": item["contact_group_id"],
                "source_instance_path": item["source_instance_path"],
                "contour_vertices_outside": item["constraint_outside_count_after"],
                "contour_vertices": item["constraint_sample_count"],
            } for item in plane_report["objects"] if not item["feasible_translation_found"]],
        }, indent=2) + "\n")
        exported_assets["phase07_object_fit_validation"] = fit_validation_path
        step3_elapsed = time.perf_counter() - step3_start
        logger.info("Completed macro step 3/5 (object fitting) in %.2f s", step3_elapsed)

        step4_start = time.perf_counter()
        logger.info("\n[Step 4/5] Detecting and exporting final red outlier regions...")
        red_objects_path, red_summary = timed(
            "step4.detect_and_export_red_regions",
            lambda: create_final_red_objects(scans, transforms_final, output_dir),
        )
        substep_timings.update({
            f"step4.{name}": value for name, value in red_summary.pop("timings_seconds").items()
        })
        exported_assets["aligned_objects_final_red"] = red_objects_path
        exported_assets["phase07_outlier_group_scores_manifest"] = (
            output_dir / "stats" / "phase07_outlier_group_scores.json")
        logger.info(
            "    Published %d fitted objects; %d contour triangles, %d median pulls; original colors restored.",
            plane_report["object_count"], contour_report["contact_contour_triangle_count"],
            plane_report["objects_raised_to_wall_median"],
        )
        logger.info(
            "    Final red object PLY: %d area/depth patches -> %d contiguous groups -> %d red triangles (%s).",
            red_summary["first_cutoff_regions"], red_summary["contiguous_groups"],
            red_summary["red_triangles"], red_objects_path,
        )
        step4_elapsed = time.perf_counter() - step4_start
        logger.info("Completed macro step 4/5 (outlier detection) in %.2f s", step4_elapsed)

        step5_start = time.perf_counter()
        logger.info("\n[Step 5/5] Classifying retained regions and replacing them with silver panels...")
        replacement_summary = timed(
            "step5.panel_replacement", lambda: replace_final_red_regions(workspace, output_dir)
        )
        substep_timings.update({
            f"step5.{name}": value for name, value in replacement_summary["timings_seconds"].items()
        })
        exported_assets.pop("aligned_objects_final_red", None)
        exported_assets["aligned_objects"] = output_dir / "aligned_objects.ply"
        exported_assets["aligned_sealed_meshes"] = output_dir / "aligned_sealed_meshes.ply"
        exported_assets["aligned_sealed_meshes_glb"] = output_dir / "aligned_sealed_meshes.glb"
        exported_assets["phase07_region_replacements_manifest"] = (
            output_dir / "stats" / "phase07_region_replacements.json")
        exported_assets["phase07_panel_instances_dir"] = output_dir / "objects"
        logger.info("    Replaced %d retained regions; regularized meshes were left untouched.",
                    len(replacement_summary["regions"]))

        from door_plane_regularization import generate_aligned_door_panel_artifacts

        door_panel_ply, door_panel_metadata, door_panel_count = timed(
            "step5.export_aligned_door_panels",
            lambda: generate_aligned_door_panel_artifacts(workspace, output_dir, transforms_final),
        )
        exported_assets["aligned_door_panels"] = door_panel_ply
        exported_assets["aligned_door_panels_metadata"] = door_panel_metadata
        exported_assets["door_panel_regularization_report"] = (
            output_dir / "stats" / "door_panel_regularization_report.json")
        logger.info("    Exported %d door verification panels to %s (kept out of scene PLYs).",
                    door_panel_count, door_panel_ply)

        # Keep window regularization automatic and additive, immediately after door-panel export.
        from window_panel_regularization import generate_aligned_window_panel_artifacts

        window_panel_ply, window_panel_metadata, window_panel_count = timed(
            "step5.export_aligned_window_panels",
            lambda: generate_aligned_window_panel_artifacts(workspace, output_dir),
        )
        exported_assets["aligned_window_panels"] = window_panel_ply
        exported_assets["aligned_window_panels_metadata"] = window_panel_metadata
        exported_assets["window_panel_regularization_report"] = (
            output_dir / "stats" / "window_panel_regularization_report.json")
        logger.info("    Exported %d independent window verification panels to %s.",
                    window_panel_count, window_panel_ply)

        if not keep_temporary_outputs:
            timed("step5.cleanup_temporary_outputs", lambda: cleanup_temporary_outputs(output_dir))
            exported_assets = {
                "aligned_objects": output_dir / "aligned_objects.ply",
                "objects_dir": output_dir / "objects",
                "aligned_regularized_meshes": output_dir / "aligned_regularized_meshes.ply",
                "aligned_sealed_gaussians": output_dir / "aligned_sealed_gaussians.ply",
                "aligned_sealed_meshes": output_dir / "aligned_sealed_meshes.ply",
                "aligned_sealed_meshes_glb": output_dir / "aligned_sealed_meshes.glb",
                "aligned_door_panels": output_dir / "aligned_door_panels.ply",
                "aligned_door_panels_metadata": output_dir / "stats" / "aligned_door_panels.json",
                "door_panel_regularization_report": output_dir / "stats" / "door_panel_regularization_report.json",
                "aligned_window_panels": output_dir / "aligned_window_panels.ply",
                "aligned_window_panels_metadata": output_dir / "stats" / "aligned_window_panels.json",
                "window_panel_regularization_report": output_dir / "stats" / "window_panel_regularization_report.json",
                "phase07_region_replacements_manifest": output_dir / "stats" / "phase07_region_replacements.json",
                "phase07_outlier_group_scores_manifest": output_dir / "stats" / "phase07_outlier_group_scores.json",
                "phase07_object_fit_validation": fit_validation_path,
                "phase07_panel_instances_dir": output_dir / "objects",
                "scans_dir": output_dir / "scans",
                "aligned_scans_transforms": output_dir / "stats" / "aligned_scans_transforms.json",
                "multi_room_alignment_report": output_dir / "stats" / "multi_room_alignment_report.json",
            }
        step5_elapsed = time.perf_counter() - step5_start
        logger.info("Completed macro step 5/5 (panel replacement and cleanup) in %.2f s", step5_elapsed)

    logger.info("Exported Deliverables:")
    for asset_name, path in exported_assets.items():
        logger.info(f"  {asset_name:<35}: {path}")
    total_elapsed = time.perf_counter() - total_start
    macro_timings = {
        "step1_scans_seconds": step1_elapsed,
        "step2_sync_seconds": step2_elapsed,
        "step3_objects_seconds": step3_elapsed,
        "step4_red_outliers_seconds": step4_elapsed,
        "step5_panel_replacement_seconds": step5_elapsed,
    }
    timing_report_path.parent.mkdir(parents=True, exist_ok=True)
    timing_report_path.write_text(json.dumps({
        "total_seconds": total_elapsed,
        "macro_steps_seconds": macro_timings,
        "resumed_from_inside_fit": checkpoint is not None,
        "substeps_seconds": substep_timings,
    }, indent=2) + "\n")
    exported_assets["phase07_timing_report"] = timing_report_path
    logger.info("=" * 75)
    logger.info("PHASE 07 COMPLETED IN %.2f s", total_elapsed)
    logger.info("Timing report: %s", timing_report_path)
    logger.info("=" * 75)

    return {
        "status": "success",
        "total_elapsed_seconds": total_elapsed,
        "timings": macro_timings,
        "resumed_from_inside_fit": checkpoint is not None,
        "substep_timings_seconds": substep_timings,
        "exported_assets": {k: str(v) for k, v in exported_assets.items()},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unified Phase 07 Alignment Pipeline (Objects + Multi-Room Scans).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=BACKEND_DIR / "current_scene",
        help="Workspace directory containing scan subdirectories (default: backend/current_scene)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for aligned property models (default: <workspace>/multi_room_alignment)",
    )
    parser.add_argument(
        "--skip-scans",
        action="store_true",
        help="Skip multi-room scan alignment and reuse existing transformation manifest",
    )
    parser.add_argument(
        "--coplanar-threshold",
        type=float,
        default=0.35,
        help="Maximum distance in meters to discover candidate coplanar walls/floors (default: 0.35)",
    )
    parser.add_argument(
        "--topology-file",
        type=Path,
        default=None,
        help="Optional scan_topology.json specifying root_scan and [scan_from, scan_to] edges (default: <workspace>/scan_topology.json if present)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run Phase 07 alignment even if already complete",
    )

    args = parser.parse_args(argv)
    workspace = args.workspace.resolve()
    output_dir = (args.output_dir or (workspace / "multi_room_alignment")).resolve()
    done_outputs = [
        output_dir / "stats" / "phase07_timing_report.json",
        output_dir / "stats" / "aligned_scans_transforms.json",
    ]
    if not args.force and is_done(workspace, "alignment", done_outputs):
        print(f"Phase 07 alignment already completed and verified in {output_dir}. Skipping (use --force to re-run).")
        return 0

    result = run_phase07_alignment(
        workspace=args.workspace,
        output_dir=args.output_dir,
        skip_scans=args.skip_scans,
        coplanar_threshold=args.coplanar_threshold,
        topology_file=args.topology_file,
        resume=not args.force,
    )
    if result.get("status") == "success":
        update_pipeline_stats(
            workspace,
            "alignment",
            total_time=float(result.get("total_elapsed_seconds", 0.0)),
            frames_processed=0,
            extra_metrics={
                "output_dir": str(output_dir),
                "timings": result.get("timings", {}),
                "resumed_from_inside_fit": result.get("resumed_from_inside_fit", False),
                "substep_timings_seconds": result.get("substep_timings_seconds", {}),
                "exported_assets": result.get("exported_assets", {}),
            },
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
