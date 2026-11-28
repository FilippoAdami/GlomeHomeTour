"""Conservative, model-reusing recovery of Phase-2-excluded source frames."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from da3_pose_free_recovery import run_pose_free_windows
from lightglue_frame_recovery import sha256_file
from frame_recovery_order import (
    COLMAP_UNREGISTERED,
    DEPTH_REJECTED,
    DynamicRecoveryOrder,
    natural_image_key,
)
from phase2_recovery_geometry import (
    DepthValidationPolicy,
    align_recovery_depth_to_references,
    refine_pose_against_references,
    select_recovery_anchors,
    validate_depth_against_references,
)
from frame_recovery_geometry import fit_similarity

_FLIP_YZ = np.diag([1.0, -1.0, -1.0, 1.0])


@dataclass(frozen=True)
class RecoveryConfig:
    """Bounded defaults; geometric support gates are deliberately fail-closed."""

    window_size: int = 6
    expanded_window_size: int = 8
    initial_anchor_count: int = 4
    expanded_anchor_count: int = 6
    max_attempts: int = 2
    max_validation_views: int = 8
    position_consistency_m: float = 0.05
    orientation_consistency_deg: float = 3.0
    minimum_anchor_spread_fraction: float = 0.015
    minimum_similarity_scale: float = 0.1
    maximum_similarity_scale: float = 10.0
    maximum_anchor_residual_m: float = 0.08
    maximum_anchor_orientation_residual_deg: float = 4.0
    max_pose_refinement_translation_m: float = 0.05
    max_pose_refinement_rotation_deg: float = 3.0
    pose_refinement_sample_stride: int = 16
    validation: DepthValidationPolicy = DepthValidationPolicy()


def _pose_error(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    center = float(np.linalg.norm(first[:3, 3] - second[:3, 3]))
    cosine = np.clip((np.trace(first[:3, :3] @ second[:3, :3].T) - 1.0) * 0.5, -1.0, 1.0)
    angle = float(np.degrees(np.arccos(cosine)))
    return center, angle


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _timing_metrics(attempts: list[dict[str, Any]]) -> dict[str, Any]:
    elapsed = np.asarray([float(row.get("elapsed_s", 0.0)) for row in attempts])
    stage_totals: dict[str, float] = {}
    for row in attempts:
        for stage, seconds in row.get("stage_timings_s", {}).items():
            stage_totals[stage] = stage_totals.get(stage, 0.0) + float(seconds)
    return {
        "attempt_wall_s": {
            "count": int(len(elapsed)),
            "mean": round(float(np.mean(elapsed)), 6) if len(elapsed) else 0.0,
            "median": round(float(np.median(elapsed)), 6) if len(elapsed) else 0.0,
            "p95": round(float(np.percentile(elapsed, 95)), 6) if len(elapsed) else 0.0,
        },
        "stage_total_s": {key: round(value, 6) for key, value in sorted(stage_totals.items())},
    }


def _write_recovery_summary(path: Path, report: dict[str, Any]) -> None:
    counts = report["recovery_status_counts"]
    metrics = report["metrics"]
    lines = [
        f"# Phase 02 frame recovery: {report['scan']}",
        "",
        f"- Candidates: {report['initial_counts']['depth_rejected_frames'] + report['initial_counts']['colmap_unregistered_frames']}",
        f"- Recovered with pose and depth: {counts['recovered']}",
        f"- Pose only: {counts['pose_valid_depth_rejected']}",
        f"- Permanently rejected: {counts['permanently_rejected']}",
        f"- Attempts / DA3 calls: {report['attempt_count']} / {metrics['da3_inference_calls']}",
        f"- Wall time: {metrics['runtime']['wall_elapsed_s']:.3f}s",
        f"- Attempt median / P95: {metrics['runtime']['attempt_wall_s']['median']:.3f}s / {metrics['runtime']['attempt_wall_s']['p95']:.3f}s",
        "",
        "Utilization and incremental coverage were not sampled; see `manifest.json` for per-frame decisions and geometry evidence.",
        "",
    ]
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(path)


def _publish_active_manifest(depth_dir: Path, report_path: Path, signature: str) -> None:
    _write_json_atomic(depth_dir / "frame_recovery_active.json", {
        "schema_version": 1,
        "input_signature": signature,
        "manifest": report_path.relative_to(depth_dir).as_posix(),
    })


def _lightglue_match_summary(workspace: Path, image_name: str) -> dict[str, int | str | None]:
    path = workspace / "frame_matches" / "frames" / f"{Path(image_name).stem}.json"
    if not path.is_file():
        return {"metadata": None, "raw_pair_count": 0, "raw_match_count": 0,
                "verified_pair_count": 0, "verified_match_count": 0}
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        return {
            "metadata": path.relative_to(workspace).as_posix(),
            "raw_pair_count": int(record.get("raw_pair_count", 0)),
            "raw_match_count": int(record.get("raw_match_count", 0)),
            "verified_pair_count": int(record.get("verified_pair_count", 0)),
            "verified_match_count": int(record.get("verified_match_count", 0)),
        }
    except (OSError, ValueError, TypeError):
        return {"metadata": path.relative_to(workspace).as_posix(),
                "raw_pair_count": 0, "raw_match_count": 0,
                "verified_pair_count": 0, "verified_match_count": 0}


def _recovery_signature(
    workspace: Path,
    frame_order: dict[str, Any],
    image_dir: Path,
    config: RecoveryConfig,
    model: Any,
) -> str:
    depth_dir = workspace / "depth"
    metadata = {
        "scan": workspace.name,
        "order": frame_order.get("ordered_frames", []),
        "settings": asdict(config),
        "model_revision": getattr(model, "_commit_hash", None),
        "phase2_inputs": {},
        "phase1_inputs": {},
        "reference_maps": [],
        "candidate_images": {},
    }
    for filename in ("poses_da3.npz", "depth_alignment.json", "phase2_manifest.json"):
        path = depth_dir / filename
        if path.is_file():
            metadata["phase2_inputs"][filename] = sha256_file(path)
    for filename in ("source_transforms.json", "transforms.json", "metric_scale.json",
                     "frame_matches/index.json"):
        path = workspace / filename
        if path.is_file():
            metadata["phase1_inputs"][filename] = sha256_file(path)
    with np.load(depth_dir / "poses_da3.npz", allow_pickle=True) as poses:
        registered = [str(name) for name in poses["names"]]
    rejected = {row["image_name"] for row in frame_order.get("ordered_frames", [])
                if row.get("status") == DEPTH_REJECTED}
    candidate_names = {row["image_name"] for row in frame_order.get("ordered_frames", [])}
    for name in sorted(set(registered) - rejected - candidate_names, key=natural_image_key):
        path = depth_dir / "depth_maps" / f"{Path(name).stem}.npy"
        if path.is_file():
            stat = path.stat()
            metadata["reference_maps"].append([name, stat.st_size, stat.st_mtime_ns])
    for name in sorted(candidate_names, key=natural_image_key):
        path = image_dir / name
        if path.is_file():
            metadata["candidate_images"][name] = sha256_file(path)
    return hashlib.sha256(json.dumps(metadata, sort_keys=True).encode("utf-8")).hexdigest()


def _cached_posefree_attempt(attempt_dir: Path, image_dir: Path, model: Any) -> dict[str, Any] | None:
    manifest_path = attempt_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("model_reused_from_phase2"):
        return None
    if manifest.get("model_revision") != getattr(model, "_commit_hash", None):
        return None
    for name, expected in manifest.get("source_image_sha256", {}).items():
        path = image_dir / name
        if not path.is_file() or sha256_file(path) != expected:
            return None
    return manifest


def _scan_intrinsics(workspace: Path) -> np.ndarray:
    candidates = [workspace / "transforms.json", workspace / "00_ingestion" / "transforms.json"]
    for path in candidates:
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        return np.asarray([
            [data["fl_x"], 0.0, data["cx"]],
            [0.0, data["fl_y"], data["cy"]],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
    raise FileNotFoundError(f"No camera intrinsics found for recovery in {workspace}")


def _source_arcore_poses(workspace: Path) -> dict[str, np.ndarray]:
    """Load original ARCore OpenGL poses as OpenCV camera-to-world poses."""
    candidates = [workspace / "source_transforms.json",
                  workspace / "00_ingestion" / "source_transforms.json"]
    for path in candidates:
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        result = {}
        for frame in payload.get("frames", []):
            name = Path(frame["file_path"]).name
            gl_c2w = np.asarray(frame["transform_matrix"], dtype=np.float64)
            if gl_c2w.shape != (4, 4) or not np.isfinite(gl_c2w).all():
                continue
            result[name] = gl_c2w @ _FLIP_YZ
        return result
    return {}


def _phase1_metric_scale(workspace: Path) -> dict[str, Any] | None:
    path = workspace / "metric_scale.json"
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Invalid Phase-1 metric scale report: {path}")
    if value.get("available") is True:
        applied = value.get("scale_applied_to_colmap_geometry")
        scale = value.get("meters_per_colmap_unit")
        if not isinstance(applied, bool) or not isinstance(scale, (int, float)) or not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid available metric calibration in {path}")
    return value


def _local_arcore_hypothesis(
    target_name: str,
    selected_anchor_names: list[str],
    source_arcore: dict[str, np.ndarray],
    reference_c2w: dict[str, np.ndarray],
    config: RecoveryConfig,
    metric_scale_report: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    common = [name for name in selected_anchor_names
              if name in source_arcore and name in reference_c2w]
    if len(common) < 4:
        return None
    source = [source_arcore[name] for name in common]
    target = [reference_c2w[name] for name in common]
    try:
        fit = fit_similarity(
            np.asarray([pose[:3, 3] for pose in source]),
            np.asarray([pose[:3, 3] for pose in target]),
            np.asarray([pose[:3, :3] for pose in source]),
            np.asarray([pose[:3, :3] for pose in target]),
            min_anchors=4,
        )
    except ValueError:
        return None
    if (not config.minimum_similarity_scale <= fit.scale <= config.maximum_similarity_scale
            or np.percentile(fit.center_residuals[fit.inliers], 95)
            > config.maximum_anchor_residual_m
            or np.percentile(fit.orientation_residuals_deg[fit.inliers], 95)
            > config.maximum_anchor_orientation_residual_deg):
        return None
    pose = fit.transform_c2w(source_arcore[target_name]) if target_name in source_arcore else None
    if pose is None or not np.isfinite(pose).all():
        return None
    metric_scale_check = None
    if metric_scale_report and metric_scale_report.get("available") is True:
        applied = metric_scale_report["scale_applied_to_colmap_geometry"]
        expected_scale = (1.0 if applied
                          else 1.0 / float(metric_scale_report["meters_per_colmap_unit"]))
        relative_mad = metric_scale_report.get("relative_mad", 0.05)
        relative_mad = float(relative_mad) if relative_mad is not None else 0.05
        if not np.isfinite(relative_mad) or relative_mad < 0:
            relative_mad = 0.05
        tolerance = min(0.20, max(0.10, 3.0 * relative_mad))
        relative_error = abs(fit.scale / expected_scale - 1.0)
        metric_scale_check = {
            "expected_scale": expected_scale,
            "estimated_scale": float(fit.scale),
            "relative_error": relative_error,
            "relative_tolerance": tolerance,
            "phase1_relative_mad": relative_mad,
            "status": "passed" if relative_error <= tolerance else "rejected",
        }
        if relative_error > tolerance:
            return {
                "source": "arcore",
                "status": "rejected_metric_scale",
                "anchor_names": common,
                "similarity": {"scale": float(fit.scale)},
                "metric_scale_check": metric_scale_check,
            }
    return {
        "source": "arcore",
        "status": "accepted",
        "pose": pose,
        "anchor_names": common,
        "metric_scale_check": metric_scale_check,
        "similarity": {
            "scale": fit.scale,
            "inlier_count": int(fit.inliers.sum()),
            "center_residual_median": float(np.median(fit.center_residuals[fit.inliers])),
            "center_residual_p95": float(np.percentile(fit.center_residuals[fit.inliers], 95)),
            "orientation_residual_p95_deg": float(np.percentile(
                fit.orientation_residuals_deg[fit.inliers], 95)),
        },
    }


def _validation_references(
    candidates: dict[str, dict[str, Any]],
    target_pose: np.ndarray,
    excluded_names: set[str],
    limit: int,
) -> list[dict[str, Any]]:
    target_forward = target_pose[:3, 2].copy()
    target_forward /= max(float(np.linalg.norm(target_forward)), 1e-12)
    ranked = []
    for name, record in candidates.items():
        if name in excluded_names:
            continue
        pose = record["c2w"]
        direction = pose[:3, 2]
        cosine = float(direction @ target_forward / max(np.linalg.norm(direction), 1e-12))
        distance = float(np.linalg.norm(pose[:3, 3] - target_pose[:3, 3]))
        ranked.append((distance / max(cosine, 0.1), distance, natural_image_key(name), name, record))
    selected = [row[4] for row in sorted(ranked)[:limit]]
    return [{
        "image_name": record["name"],
        "depth": np.load(record["depth_path"], mmap_mode="r").astype(np.float32),
        "intrinsics": record["K"],
        "w2c": record["w2c"],
    } for record in selected]


def _candidate_depth_and_intrinsics(
    attempt_dir: Path,
    hypothesis: dict[str, Any],
    image_name: str,
    fallback_K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    depth_file = attempt_dir / hypothesis["depth_file"]
    with np.load(depth_file) as prediction:
        names = [str(name) for name in prediction["names"]]
        if image_name not in names:
            raise ValueError(f"Pose-free depth output omitted target frame {image_name}")
        index = names.index(image_name)
        depth = np.asarray(prediction["depth_reference_units"][index], dtype=np.float32)
        intrinsics = np.asarray(prediction["intrinsics"], dtype=np.float64)
        K = intrinsics[index] if len(intrinsics) else fallback_K
        confidence_values = np.asarray(prediction["confidence"], dtype=np.float32)
        confidence = confidence_values[index] if confidence_values.size else None
    return depth, K, confidence


def _validate_hypotheses(
    attempt_dir: Path,
    posefree: dict[str, Any],
    image_name: str,
    original_status: str,
    original_c2w: np.ndarray | None,
    accepted_references: dict[str, dict[str, Any]],
    fallback_K: np.ndarray,
    config: RecoveryConfig,
    extra_pose_hypotheses: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], np.ndarray | None,
           np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    query = next((row for row in posefree["queries"] if row["image"] == image_name), None)
    if query is None:
        return None, [], None, None, None, None
    hypotheses = query.get("hypotheses", [])
    valid_results = []
    candidate_results = []
    evidence = []
    for hypothesis in hypotheses:
        da3_pose = np.asarray(hypothesis["camera_to_world_reference"], dtype=np.float64)
        sim3 = hypothesis.get("alignment_metrics", {})
        da3_scale = float(sim3.get("da3_to_anchor_scale", np.nan))
        if (not np.isfinite(da3_scale)
                or not config.minimum_similarity_scale <= da3_scale <= config.maximum_similarity_scale
                or float(sim3.get("center_residual_p95_anchor_units", np.inf))
                > config.maximum_anchor_residual_m
                or float(sim3.get("orientation_residual_p95_deg", np.inf))
                > config.maximum_anchor_orientation_residual_deg):
            evidence.append({"source": "da3_pose_free", "window_id": hypothesis["window_id"],
                             "status": "REJECTED", "reason": "Sim(3) fit is implausible or poorly conditioned",
                             "sim3": sim3})
            continue
        depth, K, confidence = _candidate_depth_and_intrinsics(
            attempt_dir, hypothesis, image_name, fallback_K)
        if K.shape != (3, 3) or not np.isfinite(K).all():
            evidence.append({"source": "da3_pose_free", "window_id": hypothesis["window_id"],
                             "status": "UNRESOLVED", "reason": "missing or invalid intrinsics"})
            continue
        if not np.allclose(K, fallback_K, rtol=0.01, atol=1.0):
            evidence.append({"source": "da3_pose_free", "window_id": hypothesis["window_id"],
                             "status": "UNRESOLVED",
                             "reason": "predicted intrinsics disagree with the scan calibration"})
            continue
        fit_anchors = set(hypothesis["anchor_names"])
        alternatives = [{"source": "da3_pose_free", "pose": da3_pose,
                         "anchor_names": sorted(fit_anchors, key=natural_image_key),
                         "sim3": hypothesis["alignment_metrics"]}]
        if original_status == DEPTH_REJECTED and original_c2w is not None:
            alternatives.append({"source": "original_colmap", "pose": original_c2w,
                                 "anchor_names": sorted(fit_anchors, key=natural_image_key)})
        alternatives.extend(extra_pose_hypotheses or [])
        for alternative in alternatives:
            pose = np.asarray(alternative["pose"], dtype=np.float64)
            validation_anchors = set(alternative.get("anchor_names", ())) | fit_anchors
            references = _validation_references(
                accepted_references, pose, validation_anchors, config.max_validation_views)
            depth_alignment = {
                "status": "SKIPPED",
                "reason": "not enough independent references to split fit and validation views",
                "selected_scale": 1.0,
                "radial_shift_m": 0.0,
            }
            validation_depth = depth
            validation_references = references
            alignment_references: list[dict[str, Any]] = []
            if len(references) >= 4:
                split = max(2, len(references) // 2)
                alignment_references, validation_references = references[:split], references[split:]
                validation_depth, depth_alignment = align_recovery_depth_to_references(
                    depth, K, pose, alignment_references,
                    confidence=confidence,
                    min_confidence=config.validation.min_confidence,
                )
            validation = validate_depth_against_references(
                validation_depth, K, pose, validation_references,
                excluded_reference_names=validation_anchors,
                policy=config.validation,
                confidence=confidence,
            )
            if validation_depth is not depth:
                raw_validation = validate_depth_against_references(
                    depth, K, pose, validation_references,
                    excluded_reference_names=validation_anchors,
                    policy=config.validation,
                    confidence=confidence,
                )
                raw_error = raw_validation.get("median_abs_error")
                corrected_error = validation.get("median_abs_error")
                correction_improves = (
                    validation.get("status") == "VALIDATED"
                    and (raw_validation.get("status") != "VALIDATED"
                         or raw_error is None
                         or (corrected_error is not None
                             and corrected_error < raw_error * 0.9))
                )
                if not correction_improves:
                    validation_depth = depth
                    validation = raw_validation
                    depth_alignment = {
                        **depth_alignment,
                        "status": "SKIPPED",
                        "reason": "correction did not improve independent held-out residuals",
                        "applied": False,
                    }
                else:
                    depth_alignment = {**depth_alignment, "applied": True}
            refinement = {"status": "SKIPPED",
                          "reason": "initial pose passed or references cannot be held out"}
            if validation.get("status") != "VALIDATED" and len(references) >= 4:
                refined_pose, refinement = refine_pose_against_references(
                    validation_depth, K, pose, alignment_references,
                    max_translation_m=config.max_pose_refinement_translation_m,
                    max_rotation_deg=config.max_pose_refinement_rotation_deg,
                    sample_stride=config.pose_refinement_sample_stride,
                    confidence=confidence,
                    min_confidence=config.validation.min_confidence,
                )
                if refinement.get("status") == "REFINED":
                    refined_validation = validate_depth_against_references(
                        validation_depth, K, refined_pose, validation_references,
                        excluded_reference_names=validation_anchors,
                        policy=config.validation,
                        confidence=confidence,
                    )
                    refinement["heldout_validation"] = refined_validation
                    if refined_validation.get("status") == "VALIDATED":
                        pose = refined_pose
                        validation = refined_validation
            row = {
                "source": alternative["source"],
                "window_id": hypothesis["window_id"],
                "anchor_names": sorted(validation_anchors, key=natural_image_key),
                "sim3": alternative.get("sim3", hypothesis["alignment_metrics"]),
                "depth_alignment": depth_alignment,
                "pose_refinement": refinement,
                "validation": validation,
                "camera_to_world": pose.tolist(),
            }
            if alternative.get("similarity") is not None:
                row["local_calibration"] = alternative["similarity"]
            evidence.append(row)
            candidate_results.append((row, pose, validation_depth, K, confidence))
            if validation["status"] == "VALIDATED":
                valid_results.append((row, pose, validation_depth, K, confidence))

    if query.get("status") == "AMBIGUOUS":
        evidence.append({"source": "da3_pose_free", "status": "AMBIGUOUS",
                         "reason": "overlapping DA3 hypotheses disagree"})

    if not valid_results:
        pose_only_candidates = []
        for da3_result in candidate_results:
            da3_row, da3_pose, da3_depth, da3_K, da3_confidence = da3_result
            if da3_row["source"] != "da3_pose_free" or not da3_row.get("sim3"):
                continue
            for alternative in candidate_results:
                alt_row = alternative[0]
                if (alt_row["window_id"] != da3_row["window_id"]
                        or alt_row["source"] not in {"arcore", "original_colmap"}):
                    continue
                center_delta, orientation_delta = _pose_error(da3_pose, alternative[1])
                if (center_delta <= config.position_consistency_m
                        and orientation_delta <= config.orientation_consistency_deg):
                    pose_only_candidates.append((
                        da3_result, alt_row["source"], center_delta, orientation_delta))
        unique_pose_only = []
        for candidate in pose_only_candidates:
            if not any(_pose_error(candidate[0][1], kept[0][1])[0] <= config.position_consistency_m
                       and _pose_error(candidate[0][1], kept[0][1])[1] <= config.orientation_consistency_deg
                       for kept in unique_pose_only):
                unique_pose_only.append(candidate)
        if len(unique_pose_only) == 1:
            result, support_source, center_delta, orientation_delta = unique_pose_only[0]
            row, pose, depth, K, confidence = result
            pose_only = {
                **row,
                "pose_only": True,
                "depth_valid": False,
                "supporting_pose_sources": sorted({
                    item[1] for item in pose_only_candidates
                    if _pose_error(item[0][1], pose)[0] <= config.position_consistency_m
                    and _pose_error(item[0][1], pose)[1] <= config.orientation_consistency_deg
                }),
                "pose_hypothesis_center_agreement_m": center_delta,
                "pose_hypothesis_orientation_agreement_deg": orientation_delta,
            }
            return pose_only, evidence, pose, depth, K, confidence
        return None, evidence, None, None, None, None
    reference_pose = valid_results[0][1]
    disagreements = [
        {"source": row[0]["source"], "center_delta_m": _pose_error(reference_pose, row[1])[0],
         "orientation_delta_deg": _pose_error(reference_pose, row[1])[1]}
        for row in valid_results[1:]
        if (_pose_error(reference_pose, row[1])[0] > config.position_consistency_m
            or _pose_error(reference_pose, row[1])[1] > config.orientation_consistency_deg)
    ]
    if disagreements:
        return None, evidence + [{"status": "AMBIGUOUS", "conflicts": disagreements}], None, None, None, None
    chosen, pose, depth, K, confidence = valid_results[0]
    return chosen, evidence, pose, depth, K, confidence


def run_scan_frame_recovery(
    workspace: Path,
    frame_order: dict[str, Any],
    da3_model: Any,
    *,
    config: RecoveryConfig = RecoveryConfig(),
    image_sizes: dict[str, tuple[int, int]] | None = None,
    inference_lock: Any | None = None,
) -> dict[str, Any]:
    """Attempt bounded recovery without loading a model or changing Phase-2 inputs."""
    workspace = workspace.resolve()
    depth_dir = workspace / "depth"
    poses_path = depth_dir / "poses_da3.npz"
    if not poses_path.is_file():
        raise FileNotFoundError(f"Phase-2 poses are missing: {poses_path}")
    image_dir = workspace / "images"
    from step_colmap import _image_files

    image_names = [path.name for path in _image_files(image_dir)]
    image_names.sort(key=natural_image_key)
    with np.load(poses_path, allow_pickle=True) as poses:
        registered_names = [str(name) for name in poses["names"]]
        w2c_values = np.asarray(poses["w2c"], dtype=np.float64)
        K_values = np.asarray(poses["K"], dtype=np.float64)
    if len(registered_names) != len(set(registered_names)):
        raise ValueError(f"Phase-2 pose file contains duplicate names: {poses_path}")
    if w2c_values.shape != (len(registered_names), 4, 4) or K_values.shape != (len(registered_names), 3, 3):
        raise ValueError(f"Phase-2 pose arrays have inconsistent shapes: {poses_path}")
    if set(registered_names) - set(image_names):
        raise ValueError("Phase-2 registered pose names are absent from the source image directory")
    registered = set(registered_names)
    candidates = frame_order.get("ordered_frames", [])
    exclusion_reason_by_name = {
        row["image_name"]: row.get("exclusion_reason") for row in candidates
    }
    rejected = {row["image_name"] for row in candidates if row["status"] == DEPTH_REJECTED}
    order = DynamicRecoveryOrder(image_names, registered, rejected, max_attempts=config.max_attempts)
    if not candidates:
        return {"scan": workspace.name, "status": "SKIPPED", "reason": "no excluded source frames",
                "candidate_count": 0, "attempts": [], "frames": []}
    if da3_model is None:
        return {"scan": workspace.name, "status": "UNRESOLVED", "reason": "DA3 model is unavailable",
                "candidate_count": len(candidates), "attempts": [],
                "frames": order.frame_states()}

    rejected_set = rejected
    index = {name: i for i, name in enumerate(registered_names)}
    camera_to_world = {name: np.linalg.inv(w2c_values[i]) for name, i in index.items()}
    K_by_name = {name: K_values[i] for name, i in index.items()}
    original_accepted = registered - rejected_set
    accepted_references = {}
    for name in sorted(original_accepted, key=natural_image_key):
        map_path = depth_dir / "depth_maps" / f"{Path(name).stem}.npy"
        if not map_path.is_file():
            continue
        accepted_references[name] = {
            "name": name,
            "c2w": camera_to_world[name],
            "w2c": w2c_values[index[name]],
            "K": K_by_name[name],
            "depth_path": map_path,
        }
    fallback_K = _scan_intrinsics(workspace)
    source_arcore = _source_arcore_poses(workspace)
    metric_scale_report = _phase1_metric_scale(workspace)
    input_signature = _recovery_signature(workspace, frame_order, image_dir, config, da3_model)
    recovery_root = depth_dir / "frame_recovery" / input_signature[:16]
    recovery_root.mkdir(parents=True, exist_ok=True)
    report_path = recovery_root / "manifest.json"
    if report_path.is_file():
        cached_report = json.loads(report_path.read_text(encoding="utf-8"))
        if (cached_report.get("schema_version") == 2
                and cached_report.get("input_signature") == input_signature
                and cached_report.get("complete")):
            _publish_active_manifest(depth_dir, report_path, input_signature)
            return cached_report
    attempts: list[dict[str, Any]] = []
    frame_results: dict[str, dict[str, Any]] = {}
    recovered_poses: dict[str, np.ndarray] = {}
    recovered_anchor_state: dict[str, dict[str, Any]] = {}
    started = time.monotonic()

    while True:
        candidate = order.next_candidate()
        if candidate is None:
            break
        name = candidate["image_name"]
        attempt_number = candidate["attempt_count"]
        expanded = attempt_number > 1
        window_size = config.expanded_window_size if expanded else config.window_size
        max_anchors = config.expanded_anchor_count if expanded else config.initial_anchor_count
        target_hint = None
        anchor_selection_started = time.monotonic()
        selected = select_recovery_anchors(
            name, image_names, original_accepted, camera_to_world | recovered_poses,
            target_hint_c2w=target_hint,
            recovered=recovered_anchor_state,
            max_anchors=max_anchors,
        )
        selected_names = [row["image_name"] for row in selected]
        arcore_candidate = _local_arcore_hypothesis(
            name, selected_names, source_arcore, camera_to_world | recovered_poses, config,
            metric_scale_report=metric_scale_report,
        )
        arcore_hypothesis = (arcore_candidate if arcore_candidate is not None
                             and arcore_candidate.get("status") == "accepted" else None)
        if arcore_hypothesis is not None:
            selected = select_recovery_anchors(
                name, image_names, original_accepted, camera_to_world | recovered_poses,
                target_hint_c2w=arcore_hypothesis["pose"],
                recovered=recovered_anchor_state,
                max_anchors=max_anchors,
            )
            selected_names = [row["image_name"] for row in selected]
            arcore_candidate = _local_arcore_hypothesis(
                name, selected_names, source_arcore, camera_to_world | recovered_poses, config,
                metric_scale_report=metric_scale_report,
            )
            arcore_hypothesis = (arcore_candidate if arcore_candidate is not None
                                 and arcore_candidate.get("status") == "accepted" else None)
        anchor_selection_elapsed = time.monotonic() - anchor_selection_started
        record = {
            "image_name": name,
            "original_status": candidate["original_status"],
            "exclusion_reason": exclusion_reason_by_name.get(name),
            "attempt": attempt_number,
            "strategy": "expanded_local_window" if expanded else "compact_local_window",
            "window_size": window_size,
            "selected_anchors": selected,
            "da3_inference_calls": 0,
            "decision": "UNRESOLVED",
            "pose_valid": False,
            "depth_valid": False,
            "color_training_eligible": False,
            "dense_cloud_eligible": False,
            "anchor_eligible": False,
            "reason": None,
            "pose_hypotheses": [],
            "lightglue_matches": _lightglue_match_summary(workspace, name),
            "local_arcore_calibration": ({key: value for key, value in arcore_candidate.items()
                                           if key != "pose"} if arcore_candidate else None),
            "stage_timings_s": {"anchor_selection": round(anchor_selection_elapsed, 6)},
            "started_monotonic_s": time.monotonic(),
        }
        if len(selected_names) < 4:
            record["reason"] = "fewer than four validated pose anchors are available"
            order.defer(name, record["reason"])
            record["recovery_status"] = order.recovery_status[name]
            record["elapsed_s"] = time.monotonic() - record.pop("started_monotonic_s")
            attempts.append(record)
            frame_results[name] = record
            _write_json_atomic(report_path, {
                "schema_version": 2, "stage": "phase2_frame_recovery",
                "scan": workspace.name, "input_signature": input_signature,
                "complete": False, "attempts": attempts, "frames": order.frame_states(),
            })
            continue

        safe_stem = Path(name).stem
        attempt_dir = recovery_root / "attempts" / safe_stem / f"attempt_{attempt_number:02d}"
        anchor_records = {
            anchor_name: {
                "t_c2w": (camera_to_world | recovered_poses)[anchor_name][:3, 3],
                "R_c2w": (camera_to_world | recovered_poses)[anchor_name][:3, :3],
            }
            for anchor_name in selected_names
        }
        try:
            pose_free_started = time.monotonic()
            posefree = _cached_posefree_attempt(attempt_dir, image_dir, da3_model)
            inference_ran = posefree is None
            if posefree is None:
                if attempt_dir.exists():
                    shutil.rmtree(attempt_dir)
                posefree = run_pose_free_windows(
                    None, image_dir, [name], None, None, attempt_dir,
                    process_res=756,
                    window_size=window_size,
                    stride=window_size,
                    minimum_anchor_spread_fraction=config.minimum_anchor_spread_fraction,
                    position_consistency=config.position_consistency_m,
                    orientation_consistency_deg=config.orientation_consistency_deg,
                    model=da3_model,
                    anchor_records=anchor_records,
                    reference_similarity={"scale": 1.0, "rotation": np.eye(3).tolist(),
                                         "translation": [0.0, 0.0, 0.0]},
                    source_intrinsics=fallback_K,
                    image_sizes=image_sizes,
                    source_names=image_names,
                    center_queries=True,
                    inference_lock=inference_lock,
                )
            pose_free_elapsed = time.monotonic() - pose_free_started
            model_inference_elapsed = (
                float(posefree.get("summary", {}).get("model_inference_elapsed_s", 0.0))
                if inference_ran else 0.0
            )
            record["stage_timings_s"].update({
                "pose_free_total": round(pose_free_elapsed, 6),
                "da3_model_inference": round(model_inference_elapsed, 6),
                "pose_free_alignment_and_io": round(max(0.0, pose_free_elapsed - model_inference_elapsed), 6),
            })
            record["inference_resolution"] = posefree.get("settings", {}).get("process_res")
            record["da3_inference_calls"] = posefree["summary"]["windows"] if inference_ran else 0
            record["pose_free_cache_hit"] = not inference_ran
            record["pose_free_manifest"] = str((attempt_dir / "manifest.json").relative_to(depth_dir))
            validation_started = time.monotonic()
            try:
                chosen, evidence, pose, depth, K, confidence = _validate_hypotheses(
                    attempt_dir, posefree, name, candidate["original_status"],
                    camera_to_world.get(name), accepted_references,
                    fallback_K, config,
                    extra_pose_hypotheses=([arcore_hypothesis] if arcore_hypothesis else []),
                )
            finally:
                record["stage_timings_s"]["validation_and_refinement"] = round(
                    time.monotonic() - validation_started, 6)
            record["pose_hypotheses"] = evidence
            if (chosen is not None and chosen.get("pose_only") and pose is not None
                    and depth is not None and K is not None):
                sidecar_started = time.monotonic()
                output_path = recovery_root / "recovered_frames" / f"{safe_stem}.npz"
                output_path.parent.mkdir(parents=True, exist_ok=True)
                temp_path = output_path.with_name(output_path.stem + ".tmp.npz")
                np.savez_compressed(
                    temp_path,
                    image_name=np.asarray(name),
                    camera_to_world_cv=pose,
                    intrinsics=K,
                    depth=np.empty((0,), dtype=np.float16),
                    confidence=np.empty((0,), dtype=np.float16),
                    confidence_available=np.asarray(False),
                    pose_source=np.asarray("+".join(chosen["supporting_pose_sources"])),
                )
                temp_path.replace(output_path)
                record["stage_timings_s"]["sidecar_write"] = round(
                    time.monotonic() - sidecar_started, 6)
                reason = "independent pose hypotheses agree; depth remains unverified"
                record.update({
                    "decision": "POSE_ONLY",
                    "reason": reason,
                    "pose_valid": True,
                    "depth_valid": False,
                    "color_training_eligible": True,
                    "dense_cloud_eligible": False,
                    "anchor_eligible": False,
                    "selected_pose_source": chosen["source"],
                    "supporting_pose_sources": chosen["supporting_pose_sources"],
                    "recovered_data": str(output_path.relative_to(depth_dir)),
                    "final_pose": pose.tolist(),
                    "depth_shape": None,
                    "depth_validation": chosen.get("validation"),
                    "depth_alignment": chosen.get("depth_alignment"),
                    "pose_refinement": chosen.get("pose_refinement"),
                    "local_arcore_calibration": chosen.get("local_calibration"),
                })
                order.accept_pose_only(name, reason)
            elif chosen is not None and pose is not None and depth is not None and K is not None:
                sidecar_started = time.monotonic()
                anchor_names = set(chosen.get("anchor_names", []))
                original_anchor_count = len(anchor_names & original_accepted)
                best_validation = chosen.get("validation", {})
                anchor_eligible = (original_anchor_count >= 4
                                   and best_validation.get("independent_view_count", 0) >= 3
                                   and best_validation.get("support_condition_ratio", 0.0) >= 1e-2)
                output_path = recovery_root / "recovered_frames" / f"{safe_stem}.npz"
                output_path.parent.mkdir(parents=True, exist_ok=True)
                temp_path = output_path.with_name(output_path.stem + ".tmp.npz")
                np.savez_compressed(
                    temp_path,
                    image_name=np.asarray(name),
                    camera_to_world_cv=pose,
                    intrinsics=K,
                    depth=depth.astype(np.float16),
                    confidence=(confidence.astype(np.float16) if confidence is not None
                                else np.empty((0,), dtype=np.float16)),
                    confidence_available=np.asarray(confidence is not None),
                    pose_source=np.asarray(chosen["source"]),
                )
                temp_path.replace(output_path)
                record["stage_timings_s"]["sidecar_write"] = round(
                    time.monotonic() - sidecar_started, 6)
                record.update({
                    "decision": "ACCEPTED",
                    "reason": "pose and depth passed independent held-out geometry checks",
                    "pose_valid": True,
                    "depth_valid": True,
                    "color_training_eligible": True,
                    "dense_cloud_eligible": True,
                    "anchor_eligible": anchor_eligible,
                    "independent_original_anchor_count": original_anchor_count,
                    "selected_pose_source": chosen["source"],
                    "recovered_data": str(output_path.relative_to(depth_dir)),
                    "final_pose": pose.tolist(),
                    "depth_shape": list(depth.shape),
                    "valid_depth_pixel_count": int(np.count_nonzero(
                        np.isfinite(depth) & (depth > 0))),
                    "depth_validation": best_validation,
                    "depth_alignment": chosen.get("depth_alignment"),
                    "local_arcore_calibration": chosen.get("local_calibration"),
                })
                retry_candidates = []
                if anchor_eligible:
                    current = order.position[name]
                    retry_candidates = [
                        state["image_name"] for state in order.frame_states()
                        if state["recovery_status"] == "deferred"
                        and state["image_name"] in order.attempts
                        and abs(order.position[state["image_name"]] - current) <= 3
                    ]
                order.accept(name, anchor_eligible=anchor_eligible, reason=record["reason"],
                             retry_candidates=retry_candidates)
                recovered_poses[name] = pose
                recovered_anchor_state[name] = {
                    "anchor_eligible": anchor_eligible,
                    "independent_original_anchor_count": original_anchor_count,
                }
            else:
                record["reason"] = "no pose hypothesis passed independent held-out depth validation"
                order.defer(name, record["reason"])
        except Exception as error:
            record["reason"] = f"{type(error).__name__}: {error}"
            order.defer(name, record["reason"])
        record["recovery_status"] = order.recovery_status[name]
        record["elapsed_s"] = time.monotonic() - record.pop("started_monotonic_s")
        attempts.append(record)
        frame_results[name] = record
        _write_json_atomic(report_path, {
            "schema_version": 2, "stage": "phase2_frame_recovery",
            "scan": workspace.name, "input_signature": input_signature,
            "complete": False, "attempts": attempts, "frames": order.frame_states(),
        })

    finalized_candidates = order.finalize_deferred()
    states = order.frame_states()
    for state in states:
        attempt = frame_results.get(state["image_name"])
        if attempt is not None:
            attempt["recovery_status"] = state["recovery_status"]
            if "final_reason" in state:
                attempt["final_reason"] = state["final_reason"]
    per_status = {status: sum(row["recovery_status"] == status for row in states)
                  for status in ("original_accepted", "pending", "deferred", "recovered",
                                 "pose_valid_depth_rejected", "permanently_rejected")}
    by_original_status = {}
    for original_status in (DEPTH_REJECTED, COLMAP_UNREGISTERED):
        names = [row for row in states if row["original_status"] == original_status]
        by_original_status[original_status] = {
            "candidates": len(names),
            "recovered": sum(row["recovery_status"] == "recovered" for row in names),
            "pose_valid_depth_rejected": sum(
                row["recovery_status"] == "pose_valid_depth_rejected" for row in names),
            "deferred": sum(row["recovery_status"] == "deferred" for row in names),
            "permanently_rejected": sum(row["recovery_status"] == "permanently_rejected" for row in names),
        }
    attempts_by_frame: dict[str, list[dict[str, Any]]] = {}
    for attempt in attempts:
        attempts_by_frame.setdefault(attempt["image_name"], []).append(attempt)
    frame_rows = []
    for state in states:
        frame_attempts = attempts_by_frame.get(state["image_name"], [])
        stage_totals: dict[str, float] = {}
        for attempt in frame_attempts:
            for stage, seconds in attempt.get("stage_timings_s", {}).items():
                stage_totals[stage] = stage_totals.get(stage, 0.0) + float(seconds)
        frame = {**state, **frame_results.get(state["image_name"], {})}
        frame.update({
            "attempt_count": len(frame_attempts),
            "total_elapsed_s": round(sum(float(row.get("elapsed_s", 0.0))
                                          for row in frame_attempts), 6),
            "total_da3_inference_calls": sum(
                int(row.get("da3_inference_calls", 0)) for row in frame_attempts),
            "stage_timings_s": {key: round(value, 6) for key, value in sorted(stage_totals.items())},
            "pose_valid": (state["original_status"] == "depth_accepted"
                           or state["recovery_status"] in {"recovered", "pose_valid_depth_rejected"}),
            "depth_valid": (state["original_status"] == "depth_accepted"
                            or state["recovery_status"] == "recovered"),
            "color_training_eligible": (state["original_status"] == "depth_accepted"
                                         or state["recovery_status"] in {
                                             "recovered", "pose_valid_depth_rejected"}),
            "dense_cloud_eligible": (state["original_status"] == "depth_accepted"
                                      or state["recovery_status"] == "recovered"),
        })
        frame_rows.append(frame)
    elapsed_s = time.monotonic() - started
    timing_summary = _timing_metrics(attempts)
    try:
        import resource
        peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        peak_rss_unit = "KiB" if sys.platform.startswith("linux") else "bytes"
    except (ImportError, OSError, AttributeError):
        peak_rss, peak_rss_unit = None, None
    depth_valid_count = sum(row["depth_valid"] for row in frame_rows)
    pose_valid_count = sum(row["pose_valid"] for row in frame_rows)
    training_count = sum(row["color_training_eligible"] for row in frame_rows)
    cloud_eligible_count = sum(row["dense_cloud_eligible"] for row in frame_rows)
    rejected_reasons = Counter(
        row.get("reason") or row.get("final_reason")
        for row in frame_rows if row["recovery_status"] == "permanently_rejected"
    )
    candidate_count = len(candidates)
    for values in by_original_status.values():
        count = values["candidates"]
        values["full_depth_recovery_rate"] = values["recovered"] / count if count else None
        values["pose_valid_rate"] = (
            (values["recovered"] + values["pose_valid_depth_rejected"]) / count
            if count else None
        )
    additional_inference_calls = sum(int(row.get("da3_inference_calls", 0)) for row in attempts)
    report = {
        "schema_version": 2,
        "stage": "phase2_frame_recovery",
        "input_signature": input_signature,
        "complete": True,
        "scan": workspace.name,
        "model_reused_from_phase2": True,
        "model_revision": getattr(da3_model, "_commit_hash", None),
        "original_colmap_and_phase2_inputs_immutable": True,
        "initial_counts": {
            "total_source_frames": len(image_names),
            "registered_frames": len(registered),
            "depth_accepted_frames": len(original_accepted),
            "depth_rejected_frames": sum(row["status"] == DEPTH_REJECTED for row in candidates),
            "colmap_unregistered_frames": sum(row["status"] == COLMAP_UNREGISTERED for row in candidates),
        },
        "settings": {
            **{key: value for key, value in asdict(config).items() if key != "validation"},
            "validation": asdict(config.validation),
            "depth_scale_applied_once": True,
            "lightglue_required": False,
        },
        "recovery_status_counts": per_status,
        "finalized_without_retry_count": len(finalized_candidates),
        "by_original_status": by_original_status,
        "attempt_count": len(attempts),
        "elapsed_s": round(elapsed_s, 3),
        "metrics": {
            "candidate_count": candidate_count,
            "da3_inference_calls": additional_inference_calls,
            "additional_da3_model_loads": 0,
            "frame_eligibility": {
                "pose_valid": pose_valid_count,
                "depth_valid": depth_valid_count,
                "color_training_eligible": training_count,
                "dense_cloud_eligible": cloud_eligible_count,
            },
            "recovery_rates": {
                "full_depth": sum(row["recovery_status"] == "recovered" for row in states) / candidate_count
                if candidate_count else None,
                "pose_valid": sum(row["recovery_status"] in {
                    "recovered", "pose_valid_depth_rejected"} for row in states) / candidate_count
                if candidate_count else None,
            },
            "runtime": {"wall_elapsed_s": round(elapsed_s, 6), **timing_summary},
            "resources": {
                "device": str(getattr(da3_model, "device", "unknown")),
                "process_peak_rss": peak_rss,
                "process_peak_rss_unit": peak_rss_unit,
                "cpu_utilization_sampled": False,
                "gpu_utilization_percent": None,
                "gpu_utilization_sampled": False,
                "peak_vram_bytes": None,
            },
            "rejection_reason_counts": dict(sorted(rejected_reasons.items())),
            "incremental_coverage": None,
            "incremental_coverage_reason": "not measured by the dense-cloud assembly path",
        },
        "attempts": attempts,
        "frames": frame_rows,
        "outputs_are_sidecars": True,
        "summary_path": (recovery_root / "summary.md").relative_to(depth_dir).as_posix(),
    }
    _write_recovery_summary(recovery_root / "summary.md", report)
    _write_json_atomic(recovery_root / "manifest.json", report)
    _publish_active_manifest(depth_dir, recovery_root / "manifest.json", input_signature)
    return report
