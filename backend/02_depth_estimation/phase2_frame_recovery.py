"""Conservative, model-reusing recovery of Phase-2-excluded source frames."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from da3_pose_free_recovery import run_pose_free_windows, run_posed_recovery_window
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
    estimate_pose_from_lightglue_depth_pnp,
    refine_pose_against_references,
    score_cloud_overlap_for_anchors,
    select_recovery_anchors,
    select_recovery_anchor_sets,
    validate_depth_against_references,
)
from frame_recovery_geometry import fit_similarity

_FLIP_YZ = np.diag([1.0, -1.0, -1.0, 1.0])
RECOVERY_ANCHOR_COUNT = 4
RECOVERY_BATCH_SIZE = RECOVERY_ANCHOR_COUNT + 1
RECOVERY_ALGORITHM_VERSION = 7


@dataclass(frozen=True)
class RecoveryConfig:
    """Bounded defaults; geometric support gates are deliberately fail-closed."""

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
    view_cloud_path: Path | None = None,
) -> str:
    depth_dir = workspace / "depth"
    metadata = {
        "scan": workspace.name,
        "order": frame_order.get("ordered_frames", []),
        "settings": asdict(config),
        "algorithm_version": RECOVERY_ALGORITHM_VERSION,
        "anchor_count": RECOVERY_ANCHOR_COUNT,
        "model_revision": getattr(model, "_commit_hash", None),
        "phase2_inputs": {},
        "phase1_inputs": {},
        "reference_maps": [],
        "candidate_images": {},
        "view_cloud_sha256": (sha256_file(view_cloud_path)
                              if view_cloud_path is not None and view_cloud_path.is_file() else None),
    }
    for filename in ("poses_da3.npz", "depth_alignment.json"):
        path = depth_dir / filename
        if path.is_file():
            metadata["phase2_inputs"][filename] = sha256_file(path)
    phase2_manifest_path = depth_dir / "phase2_manifest.json"
    if phase2_manifest_path.is_file():
        try:
            metadata["phase2_run_signature"] = json.loads(
                phase2_manifest_path.read_text(encoding="utf-8")).get("run_signature")
        except (OSError, ValueError):
            metadata["phase2_run_signature"] = None
    # Hash immutable transforms.colmap.json when available so synchronizing recovered poses
    # into transforms.json never invalidates the recovery signature on subsequent runs.
    transforms_sig_name = ("transforms.colmap.json"
                           if (workspace / "transforms.colmap.json").is_file()
                           else "transforms.json")
    for filename in ("source_transforms.json", transforms_sig_name, "metric_scale.json",
                     "frame_matches/index.json"):
        path = workspace / filename
        if path.is_file():
            key = "transforms.json" if filename == transforms_sig_name else filename
            metadata["phase1_inputs"][key] = sha256_file(path)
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


def _image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:
        return image.size


def _interpolate_pose_hint(
    target_name: str,
    sequence_names: list[str],
    accepted_names: set[str],
    camera_to_world: dict[str, np.ndarray],
) -> np.ndarray | None:
    """Use neighboring registered COLMAP poses as a fallback candidate hint."""
    position = {name: index for index, name in enumerate(sequence_names)}
    target_index = position.get(target_name)
    if target_index is None:
        return None
    left = [name for name in accepted_names if position[name] < target_index]
    right = [name for name in accepted_names if position[name] > target_index]
    if left and right:
        before = max(left, key=position.__getitem__)
        after = min(right, key=position.__getitem__)
        alpha = (target_index - position[before]) / (position[after] - position[before])
        poses = np.stack([camera_to_world[before][:3, :3], camera_to_world[after][:3, :3]])
        from scipy.spatial.transform import Rotation, Slerp

        rotation = Slerp([0.0, 1.0], Rotation.from_matrix(poses))([alpha]).as_matrix()[0]
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = rotation
        pose[:3, 3] = ((1.0 - alpha) * camera_to_world[before][:3, 3]
                       + alpha * camera_to_world[after][:3, 3])
        return pose
    nearest = min(accepted_names, key=lambda name: abs(position[name] - target_index), default=None)
    return camera_to_world.get(nearest) if nearest is not None else None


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
    in_memory_predictions: dict[str, dict[str, Any]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    mem_key = f"{hypothesis.get('window_id')}::{image_name}"
    if in_memory_predictions and mem_key in in_memory_predictions:
        entry = in_memory_predictions[mem_key]
        depth = np.asarray(entry["depth"], dtype=np.float32)
        K = np.asarray(entry["intrinsics"], dtype=np.float64) if entry.get("intrinsics") is not None else fallback_K
        conf = np.asarray(entry["confidence"], dtype=np.float32) if entry.get("confidence") is not None else None
        return depth, K, conf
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


def _validate_pose_depth_candidate(
    depth: np.ndarray,
    K: np.ndarray,
    pose: np.ndarray,
    fit_anchors: set[str],
    accepted_references: dict[str, dict[str, Any]],
    config: RecoveryConfig,
    confidence: np.ndarray | None,
    *,
    original_reference_names: set[str] | None = None,
    skip_local_alignment: bool = False,
    locked_pose: bool = False,
    validation_policy: DepthValidationPolicy | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    """Run interleaved fit/held-out validation + bounded pose refinement on one (pose, depth) pair."""
    eff_policy = validation_policy if validation_policy is not None else config.validation
    references = _validation_references(
        accepted_references, pose, fit_anchors, config.max_validation_views)
    depth_alignment = {
        "status": "SKIPPED",
        "reason": (
            "depth already anchor-scaled at locked COLMAP pose"
            if locked_pose
            else "not enough independent references to split fit and validation views"
        ),
        "selected_scale": 1.0,
        "radial_shift_m": 0.0,
    }
    validation_depth = depth
    validation_references = references
    alignment_references: list[dict[str, Any]] = []
    if not locked_pose and len(references) >= 4:
        # Interleaved split ensures both alignment and held-out validation see high-overlap views
        alignment_references, validation_references = references[0::2], references[1::2]
        if not skip_local_alignment:
            validation_depth, depth_alignment = align_recovery_depth_to_references(
                depth, K, pose, alignment_references,
                confidence=confidence,
                min_confidence=eff_policy.min_confidence,
            )

    orig_pool = None
    if original_reference_names is not None:
        heldout_orig = {r["image_name"] for r in validation_references} & original_reference_names
        if len(heldout_orig) >= 1:
            orig_pool = original_reference_names

    validation = validate_depth_against_references(
        validation_depth, K, pose, validation_references,
        excluded_reference_names=fit_anchors,
        policy=eff_policy,
        confidence=confidence,
        original_reference_names=orig_pool,
        min_original_validation_views=1,
    )
    if validation_depth is not depth:
        raw_validation = validate_depth_against_references(
            depth, K, pose, validation_references,
            excluded_reference_names=fit_anchors,
            policy=eff_policy,
            confidence=confidence,
            original_reference_names=orig_pool,
            min_original_validation_views=1,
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
    refinement: dict[str, Any] = {
        "status": "SKIPPED",
        "reason": (
            "COLMAP pose is locked"
            if locked_pose
            else "initial pose passed or references cannot be held out"
        ),
    }
    if not locked_pose and validation.get("status") != "VALIDATED" and len(references) >= 4:
        refined_pose, refinement = refine_pose_against_references(
            validation_depth, K, pose, alignment_references,
            max_translation_m=config.max_pose_refinement_translation_m,
            max_rotation_deg=config.max_pose_refinement_rotation_deg,
            sample_stride=config.pose_refinement_sample_stride,
            confidence=confidence,
            min_confidence=eff_policy.min_confidence,
        )
        if refinement.get("status") == "REFINED":
            refined_validation = validate_depth_against_references(
                validation_depth, K, refined_pose, validation_references,
                excluded_reference_names=fit_anchors,
                policy=eff_policy,
                confidence=confidence,
                original_reference_names=orig_pool,
                min_original_validation_views=1,
            )
            refinement["heldout_validation"] = refined_validation
            if refined_validation.get("status") == "VALIDATED":
                pose = refined_pose
                validation = refined_validation
    return validation, pose, validation_depth, depth_alignment, refinement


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
    original_reference_names: set[str] | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], np.ndarray | None,
           np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    query = next((row for row in posefree["queries"] if row["image"] == image_name), None)
    if query is None:
        return None, [], None, None, None, None
    in_memory = posefree.get("_in_memory_predictions")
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
        depth, predicted_K, confidence = _candidate_depth_and_intrinsics(
            attempt_dir, hypothesis, image_name, fallback_K, in_memory_predictions=in_memory)
        if predicted_K.shape != (3, 3) or not np.isfinite(predicted_K).all():
            evidence.append({"source": "da3_pose_free", "window_id": hypothesis["window_id"],
                             "status": "UNRESOLVED", "reason": "missing or invalid intrinsics"})
            continue
        if not np.allclose(predicted_K[:2, :2], fallback_K[:2, :2], rtol=0.25):
            evidence.append({"source": "da3_pose_free", "window_id": hypothesis["window_id"],
                             "status": "UNRESOLVED",
                             "reason": "predicted intrinsics disagree with the scan calibration"})
            continue
        K = fallback_K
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
            validation, pose, validation_depth, depth_alignment, refinement = _validate_pose_depth_candidate(
                depth, K, pose, validation_anchors, accepted_references, config, confidence,
                original_reference_names=original_reference_names,
            )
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
            if alternative.get("pnp_metrics") is not None:
                row["pnp_metrics"] = alternative["pnp_metrics"]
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
                        or alt_row["source"] not in {"arcore", "original_colmap", "lightglue_depth_pnp"}):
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
    view_cloud_path: Path | None = None,
    publish_active: bool = True,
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
    eligible_anchors = set(original_accepted)
    view_cloud_path = Path(view_cloud_path or depth_dir / "recovery_view_cloud.npz").resolve()
    if not view_cloud_path.is_file():
        raise FileNotFoundError(f"Registered-only recovery view cloud is missing: {view_cloud_path}")
    with np.load(view_cloud_path, allow_pickle=False) as cloud_data:
        view_cloud = np.asarray(cloud_data["points_world"], dtype=np.float32)
    if view_cloud.ndim != 2 or view_cloud.shape[1] != 3 or not np.isfinite(view_cloud).all():
        raise ValueError(f"Invalid registered-only recovery cloud: {view_cloud_path}")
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
            "image_size": (image_sizes[name] if image_sizes and name in image_sizes
                           else _image_size(image_dir / name)),
        }
    fallback_K = _scan_intrinsics(workspace)
    source_arcore = _source_arcore_poses(workspace)
    metric_scale_report = _phase1_metric_scale(workspace)

    # Scale-normalize metric tolerances when Phase 1 did not confirm metric units
    eff_config = config
    if not (metric_scale_report and metric_scale_report.get("available") is True) and len(view_cloud) >= 16:
        cloud_center = np.median(view_cloud, axis=0)
        med_radius = float(np.median(np.linalg.norm(view_cloud - cloud_center, axis=1)))
        scale_factor = float(np.clip(med_radius / 2.5, 0.2, 20.0))
        if abs(scale_factor - 1.0) > 0.25:
            eff_validation = DepthValidationPolicy(
                max_abs_depth_error=config.validation.max_abs_depth_error * scale_factor,
                depth_relative_tolerance=config.validation.depth_relative_tolerance,
                sample_stride=config.validation.sample_stride,
                min_inliers_per_view=config.validation.min_inliers_per_view,
                min_inlier_ratio_per_view=config.validation.min_inlier_ratio_per_view,
                min_occupied_cells_per_view=config.validation.min_occupied_cells_per_view,
                min_validation_views=config.validation.min_validation_views,
                min_total_inliers=config.validation.min_total_inliers,
                min_condition_ratio=config.validation.min_condition_ratio,
                min_confidence=config.validation.min_confidence,
            )
            eff_config = RecoveryConfig(
                max_attempts=config.max_attempts,
                max_validation_views=config.max_validation_views,
                position_consistency_m=config.position_consistency_m * scale_factor,
                orientation_consistency_deg=config.orientation_consistency_deg,
                minimum_anchor_spread_fraction=config.minimum_anchor_spread_fraction,
                minimum_similarity_scale=config.minimum_similarity_scale,
                maximum_similarity_scale=config.maximum_similarity_scale,
                maximum_anchor_residual_m=config.maximum_anchor_residual_m * scale_factor,
                maximum_anchor_orientation_residual_deg=config.maximum_anchor_orientation_residual_deg,
                max_pose_refinement_translation_m=config.max_pose_refinement_translation_m * scale_factor,
                max_pose_refinement_rotation_deg=config.max_pose_refinement_rotation_deg,
                pose_refinement_sample_stride=config.pose_refinement_sample_stride,
                validation=eff_validation,
            )

    input_signature = _recovery_signature(
        workspace, frame_order, image_dir, config, da3_model,
        view_cloud_path=view_cloud_path,
    )
    recovery_root = depth_dir / "frame_recovery" / input_signature[:16]
    recovery_root.mkdir(parents=True, exist_ok=True)
    report_path = recovery_root / "manifest.json"
    if report_path.is_file():
        cached_report = json.loads(report_path.read_text(encoding="utf-8"))
        if (cached_report.get("schema_version") == 3
                and cached_report.get("input_signature") == input_signature
                and cached_report.get("complete")):
            if publish_active:
                _publish_active_manifest(depth_dir, report_path, input_signature)
            return cached_report
    attempts: list[dict[str, Any]] = []
    frame_results: dict[str, dict[str, Any]] = {}
    anchor_sets_by_candidate: dict[str, list[list[str]]] = {}
    selection_by_candidate: dict[str, dict[str, Any]] = {}
    started = time.monotonic()

    while True:
        candidate = order.next_candidate()
        if candidate is None:
            break
        name = candidate["image_name"]
        attempt_number = candidate["attempt_count"]
        anchor_selection_started = time.monotonic()
        selection = selection_by_candidate.get(name)
        if selection is None:
            pnp_result = None
            if candidate["original_status"] == DEPTH_REJECTED and name in camera_to_world:
                target_hint = camera_to_world[name]
                target_pose_source = "original_colmap"
                bootstrap_names: list[str] = []
            else:
                pnp_result = estimate_pose_from_lightglue_depth_pnp(
                    workspace, name, fallback_K, accepted_references,
                    original_only_names=original_accepted,
                )
                if pnp_result is not None:
                    target_hint = pnp_result["pose"]
                    target_pose_source = "lightglue_depth_pnp"
                    bootstrap_names = pnp_result["anchor_names"][:RECOVERY_ANCHOR_COUNT]
                else:
                    bootstrap = select_recovery_anchors(
                        name, image_names, eligible_anchors, camera_to_world,
                        max_anchors=RECOVERY_ANCHOR_COUNT,
                    )
                    bootstrap_names = [row["image_name"] for row in bootstrap]
                    bootstrap_arcore = _local_arcore_hypothesis(
                        name, bootstrap_names, source_arcore, camera_to_world, eff_config,
                        metric_scale_report=metric_scale_report,
                    )
                    if bootstrap_arcore is not None and bootstrap_arcore.get("status") == "accepted":
                        target_hint = bootstrap_arcore["pose"]
                        target_pose_source = "local_arcore_to_colmap"
                    else:
                        target_hint = _interpolate_pose_hint(
                            name, image_names, eligible_anchors, camera_to_world)
                        target_pose_source = "neighbor_pose_interpolation"
            nearby = select_recovery_anchors(
                name, image_names, eligible_anchors, camera_to_world,
                target_hint_c2w=target_hint,
                max_anchors=max(1, min(32, len(eligible_anchors))),
            )
            nearby_names = [row["image_name"] for row in nearby
                            if row["image_name"] in accepted_references]
            image_size = (image_sizes[name] if image_sizes and name in image_sizes
                          else _image_size(image_dir / name))
            overlap_scores = score_cloud_overlap_for_anchors(
                view_cloud, target_hint, fallback_K, image_size,
                [accepted_references[anchor] for anchor in nearby_names],
            ) if target_hint is not None else {}
            match_scores = pnp_result["matched_anchors"] if pnp_result is not None else None
            anchor_sets = select_recovery_anchor_sets(
                nearby_names, camera_to_world, overlap_scores,
                max_sets=eff_config.max_attempts,
                original_accepted=original_accepted,
                min_original_anchors=3,
                match_scores=match_scores,
            )
            selection = {
                "target_pose_source": target_pose_source,
                "target_pose_hint": target_hint,
                "pnp_result": pnp_result,
                "bootstrap_anchor_names": bootstrap_names,
                "nearby_registered_views": nearby_names,
                "overlap_scores": overlap_scores,
            }
            selection_by_candidate[name] = selection
            anchor_sets_by_candidate[name] = anchor_sets
        target_hint = selection["target_pose_hint"]
        pnp_result = selection.get("pnp_result")
        anchor_sets = anchor_sets_by_candidate[name]
        anchor_selection_elapsed = time.monotonic() - anchor_selection_started
        selected_names = (anchor_sets[attempt_number - 1]
                          if attempt_number <= len(anchor_sets) else [])
        selected = [{
            "image_name": anchor_name,
            "reliability": ("original_depth_accepted" if anchor_name in original_accepted
                            else "recovered_validated"),
            "cloud_overlap": selection["overlap_scores"].get(anchor_name),
        } for anchor_name in selected_names]
        arcore_candidate = _local_arcore_hypothesis(
            name, selected_names, source_arcore, camera_to_world, eff_config,
            metric_scale_report=metric_scale_report,
        ) if len(selected_names) == RECOVERY_ANCHOR_COUNT else None
        arcore_hypothesis = (arcore_candidate if arcore_candidate is not None
                             and arcore_candidate.get("status") == "accepted" else None)
        pnp_hypothesis = ({
            "source": "lightglue_depth_pnp",
            "pose": pnp_result["pose"],
            "anchor_names": pnp_result["anchor_names"],
            "pnp_metrics": {k: v for k, v in pnp_result.items() if k not in ("pose", "source")},
        } if pnp_result is not None else None)
        record = {
            "image_name": name,
            "original_status": candidate["original_status"],
            "exclusion_reason": exclusion_reason_by_name.get(name),
            "attempt": attempt_number,
            "strategy": f"cloud_overlap_anchor_set_{attempt_number}",
            "window_size": RECOVERY_BATCH_SIZE,
            "selected_anchors": selected,
            "view_selection": {
                "source": "registered_preview_cloud",
                "target_pose_source": selection["target_pose_source"],
                "scored_registered_views": len(selection["overlap_scores"]),
                "available_anchor_sets": len(anchor_sets),
            },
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
            "pnp_pose_estimate": ({key: value for key, value in pnp_result.items()
                                   if key != "pose"} if pnp_result else None),
            "stage_timings_s": {"anchor_selection": round(anchor_selection_elapsed, 6)},
            "started_monotonic_s": time.monotonic(),
        }
        if len(selected_names) != RECOVERY_ANCHOR_COUNT:
            record["decision"] = "REJECTED"
            record["reason"] = ("no geometrically valid four-anchor set is available"
                                 if not anchor_sets else "no untried valid four-anchor set remains")
            order.reject(name, record["reason"])
            record["recovery_status"] = order.recovery_status[name]
            record["elapsed_s"] = time.monotonic() - record.pop("started_monotonic_s")
            attempts.append(record)
            frame_results[name] = record
            _write_json_atomic(report_path, {
                "schema_version": 3, "stage": "phase2_frame_recovery",
                "scan": workspace.name, "input_signature": input_signature,
                "complete": False, "attempts": attempts, "frames": order.frame_states(),
            })
            continue

        safe_stem = Path(name).stem
        attempt_dir = recovery_root / "attempts" / safe_stem / f"attempt_{attempt_number:02d}"
        anchor_records = {
            anchor_name: {
                "t_c2w": camera_to_world[anchor_name][:3, 3],
                "R_c2w": camera_to_world[anchor_name][:3, :3],
            }
            for anchor_name in eligible_anchors
        }
        try:
            # Decide whether to use Posed-DA3 (P4 / P5) or Pose-Free DA3 on this attempt
            use_posed_colmap = (
                candidate["original_status"] == DEPTH_REJECTED
                and name in camera_to_world
                and (attempt_number == 1 or (eff_config.max_attempts >= 3 and attempt_number == 2))
            )
            use_posed_pnp = (
                candidate["original_status"] == COLMAP_UNREGISTERED
                and pnp_result is not None
                and attempt_number == 1
            )

            chosen = None
            evidence: list[dict[str, Any]] = []
            pose = depth = K = confidence = None
            posed_mode_used = False

            if use_posed_colmap or use_posed_pnp:
                posed_mode_used = True
                posed_pose = camera_to_world[name] if use_posed_colmap else pnp_result["pose"]
                posed_source = "original_colmap_posed_da3" if use_posed_colmap else "lightglue_depth_pnp_posed_da3"
                record["strategy"] = f"{posed_source}_set_{attempt_number}"
                posed_started = time.monotonic()
                anchor_depth_maps = {
                    a_name: np.load(accepted_references[a_name]["depth_path"], mmap_mode="r")
                    for a_name in selected_names if a_name in accepted_references
                }
                posed_out = run_posed_recovery_window(
                    image_dir, name, posed_pose, selected_names,
                    camera_to_world, anchor_depth_maps, fallback_K, da3_model,
                    process_res=756, image_sizes=image_sizes, inference_lock=inference_lock,
                )
                posed_elapsed = time.monotonic() - posed_started
                model_inf_s = float(posed_out.get("model_inference_elapsed_s", 0.0))
                record["stage_timings_s"].update({
                    "pose_free_total": round(posed_elapsed, 6),
                    "da3_model_inference": round(model_inf_s, 6),
                    "pose_free_alignment_and_io": round(max(0.0, posed_elapsed - model_inf_s), 6),
                })
                record["inference_resolution"] = 756
                record["da3_inference_calls"] = 1
                record["pose_free_cache_hit"] = False

                validation_started = time.monotonic()
                try:
                    fit_anchors = set(selected_names)
                    anchor_res = posed_out.get("anchor_scale_residual")
                    use_locked_policy = (
                        use_posed_colmap
                        and anchor_res is not None
                        and float(anchor_res) <= 0.06
                    )
                    posed_policy = (
                        replace(
                            eff_config.validation,
                            min_occupied_cells_per_view=2,
                            min_inlier_ratio_per_view=0.20,
                            max_severe_freespace_ratio=0.25,
                        )
                        if use_locked_policy
                        else eff_config.validation
                    )
                    validation, val_pose, val_depth, depth_alignment, refinement = _validate_pose_depth_candidate(
                        posed_out["depth"], fallback_K, posed_pose, fit_anchors,
                        accepted_references, eff_config, posed_out["confidence"],
                        original_reference_names=original_accepted,
                        locked_pose=bool(use_posed_colmap),
                        validation_policy=posed_policy,
                    )
                    if (
                        use_locked_policy
                        and validation.get("status") != "VALIDATED"
                        and validation.get("independent_view_count") == 1
                        and float(anchor_res) <= 0.055
                    ):
                        views_rep = validation.get("views", [])
                        passing_rep = [v for v in views_rep if v.get("passes")]
                        has_fs_contradiction = any(
                            v.get("valid_count", 0) >= posed_policy.min_freespace_check_samples
                            and float(v.get("severe_freespace_ratio", 0.0)) > 0.25
                            and float(v.get("inlier_ratio", 0.0)) < 0.15
                            for v in views_rep
                        )
                        if (
                            not has_fs_contradiction
                            and len(passing_rep) == 1
                            and passing_rep[0].get("image_name") in original_accepted
                            and int(passing_rep[0].get("inlier_count", 0)) >= 500
                            and float(passing_rep[0].get("inlier_ratio", 0.0)) >= 0.45
                            and float(passing_rep[0].get("median_abs_error") or 1.0) <= 0.05
                        ):
                            validation, val_pose, val_depth, depth_alignment, refinement = _validate_pose_depth_candidate(
                                posed_out["depth"], fallback_K, posed_pose, fit_anchors,
                                accepted_references, eff_config, posed_out["confidence"],
                                original_reference_names=original_accepted,
                                locked_pose=True,
                                validation_policy=replace(posed_policy, min_validation_views=1),
                            )
                    row = {
                        "source": posed_source,
                        "window_id": f"posed_{attempt_number:02d}",
                        "anchor_names": sorted(fit_anchors, key=natural_image_key),
                        "batch_scale": posed_out.get("batch_scale"),
                        "anchor_scale_residual": posed_out.get("anchor_scale_residual"),
                        "depth_alignment": depth_alignment,
                        "pose_refinement": refinement,
                        "validation": validation,
                        "camera_to_world": val_pose.tolist(),
                    }
                    evidence.append(row)
                    if validation.get("status") == "VALIDATED":
                        chosen = row
                        pose = val_pose
                        depth = val_depth
                        K = fallback_K
                        confidence = posed_out["confidence"]
                finally:
                    record["stage_timings_s"]["validation_and_refinement"] = round(
                        time.monotonic() - validation_started, 6)

            if not posed_mode_used:
                pose_free_started = time.monotonic()
                posefree = _cached_posefree_attempt(attempt_dir, image_dir, da3_model)
                inference_ran = posefree is None
                if posefree is None:
                    if attempt_dir.exists():
                        shutil.rmtree(attempt_dir)
                    posefree = run_pose_free_windows(
                        None, image_dir, [name], None, None, attempt_dir,
                        process_res=756,
                        window_size=RECOVERY_BATCH_SIZE,
                        stride=RECOVERY_BATCH_SIZE,
                        minimum_anchor_spread_fraction=eff_config.minimum_anchor_spread_fraction,
                        position_consistency=eff_config.position_consistency_m,
                        orientation_consistency_deg=eff_config.orientation_consistency_deg,
                        model=da3_model,
                        anchor_records=anchor_records,
                        reference_similarity={"scale": 1.0, "rotation": np.eye(3).tolist(),
                                             "translation": [0.0, 0.0, 0.0]},
                        source_intrinsics=fallback_K,
                        image_sizes=image_sizes,
                        source_names=[name, *selected_names],
                        center_queries=False,
                        inference_lock=inference_lock,
                        write_depth_files=False,
                    )
                windows = posefree.get("windows", [])
                if (len(windows) != 1
                        or posefree.get("summary", {}).get("inference_calls") != 1
                        or len(windows[0].get("image_names", [])) != RECOVERY_BATCH_SIZE
                        or len(set(windows[0].get("image_names", []))) != RECOVERY_BATCH_SIZE
                        or set(windows[0].get("image_names", [])) != {name, *selected_names}
                        or set(windows[0].get("anchor_names", [])) != set(selected_names)
                        or windows[0].get("query_names") != [name]):
                    raise RuntimeError("DA3 recovery must use one batch of the query and exactly four anchors")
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
                if (attempt_dir / "manifest.json").is_file():
                    record["pose_free_manifest"] = str((attempt_dir / "manifest.json").relative_to(depth_dir))
                extra_hyps = [h for h in (pnp_hypothesis, arcore_hypothesis) if h is not None]
                validation_started = time.monotonic()
                try:
                    chosen, evidence, pose, depth, K, confidence = _validate_hypotheses(
                        attempt_dir, posefree, name, candidate["original_status"],
                        camera_to_world.get(name), accepted_references,
                        fallback_K, eff_config,
                        extra_pose_hypotheses=extra_hyps,
                        original_reference_names=original_accepted,
                    )
                    # Two-stage depth upgrade (P5): if a pose validated (pose_only) on zero-match
                    # frame while pose-free depth failed, re-run one posed-DA3 pass at that pose.
                    if (chosen is not None and chosen.get("pose_only") and pose is not None):
                        anchor_depth_maps = {
                            a_name: np.load(accepted_references[a_name]["depth_path"], mmap_mode="r")
                            for a_name in selected_names if a_name in accepted_references
                        }
                        posed_upgrade = run_posed_recovery_window(
                            image_dir, name, pose, selected_names,
                            camera_to_world, anchor_depth_maps, fallback_K, da3_model,
                            process_res=756, image_sizes=image_sizes, inference_lock=inference_lock,
                        )
                        record["da3_inference_calls"] += 1
                        fit_anchors = set(selected_names)
                        val_up, pose_up, depth_up, da_up, pr_up = _validate_pose_depth_candidate(
                            posed_upgrade["depth"], fallback_K, pose, fit_anchors,
                            accepted_references, eff_config, posed_upgrade["confidence"],
                            original_reference_names=original_accepted,
                        )
                        up_row = {
                            "source": f"{chosen['source']}_two_stage_posed_da3",
                            "window_id": "two_stage_posed",
                            "anchor_names": sorted(fit_anchors, key=natural_image_key),
                            "batch_scale": posed_upgrade.get("batch_scale"),
                            "depth_alignment": da_up,
                            "pose_refinement": pr_up,
                            "validation": val_up,
                            "camera_to_world": pose_up.tolist(),
                        }
                        evidence.append(up_row)
                        if val_up.get("status") == "VALIDATED":
                            chosen = up_row
                            pose = pose_up
                            depth = depth_up
                            K = fallback_K
                            confidence = posed_upgrade["confidence"]
                finally:
                    record["stage_timings_s"]["validation_and_refinement"] = round(
                        time.monotonic() - validation_started, 6)

            record["pose_hypotheses"] = evidence
            if (chosen is not None and not chosen.get("pose_only") and pose is not None
                    and depth is not None and K is not None):
                sidecar_started = time.monotonic()
                anchor_names = set(chosen.get("anchor_names", []))
                original_anchor_count = len(anchor_names & original_accepted)
                best_validation = chosen.get("validation", {})
                # Provenance guard: only promote recovered frame as future anchor when
                # supported by >= 3 original registered anchors (never chain weak recoveries)
                anchor_eligible = original_anchor_count >= 3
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
                if anchor_eligible:
                    reference_path = recovery_root / "recovered_frames" / f"{safe_stem}.npy"
                    np.save(reference_path, depth.astype(np.float32))
                    reference_size = (image_sizes[name] if image_sizes and name in image_sizes
                                      else _image_size(image_dir / name))
                    camera_to_world[name] = pose
                    eligible_anchors.add(name)
                    accepted_references[name] = {
                        "name": name, "c2w": pose, "w2c": np.linalg.inv(pose),
                        "K": K, "depth_path": reference_path,
                        "image_size": reference_size,
                    }
                height, width = depth.shape
                v, u = np.mgrid[0:height:16, 0:width:16]
                z = depth[v, u]
                valid = np.isfinite(z) & (z > 0)
                camera_points = np.column_stack((
                    (u[valid] - K[0, 2]) * z[valid] / K[0, 0],
                    (v[valid] - K[1, 2]) * z[valid] / K[1, 1], z[valid],
                ))
                view_cloud = np.concatenate((view_cloud, camera_points @ pose[:3, :3].T + pose[:3, 3]))
                selection_by_candidate.clear()
                anchor_sets_by_candidate.clear()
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
            elif (chosen is not None and chosen.get("pose_only") and pose is not None
                  and K is not None and attempt_number >= len(anchor_sets)):
                # Pose-only consensus fallback on final attempt: keep pose for color training
                sidecar_started = time.monotonic()
                output_path = recovery_root / "recovered_frames" / f"{safe_stem}.npz"
                output_path.parent.mkdir(parents=True, exist_ok=True)
                temp_path = output_path.with_name(output_path.stem + ".tmp.npz")
                zero_depth = np.zeros(depth.shape, dtype=np.float16) if depth is not None else np.zeros((1, 1), dtype=np.float16)
                np.savez_compressed(
                    temp_path,
                    image_name=np.asarray(name),
                    camera_to_world_cv=pose,
                    intrinsics=K,
                    depth=zero_depth,
                    confidence=np.empty((0,), dtype=np.float16),
                    confidence_available=np.asarray(False),
                    pose_source=np.asarray(chosen["source"]),
                )
                temp_path.replace(output_path)
                record["stage_timings_s"]["sidecar_write"] = round(
                    time.monotonic() - sidecar_started, 6)
                reason_po = "pose hypotheses agreed strongly; depth rejected from dense cloud"
                order.accept_pose_only(name, reason_po)
                record.update({
                    "decision": "ACCEPTED_POSE_ONLY",
                    "reason": reason_po,
                    "pose_valid": True,
                    "depth_valid": False,
                    "color_training_eligible": True,
                    "dense_cloud_eligible": False,
                    "anchor_eligible": False,
                    "selected_pose_source": chosen["source"],
                    "supporting_pose_sources": chosen.get("supporting_pose_sources"),
                    "recovered_data": str(output_path.relative_to(depth_dir)),
                    "final_pose": pose.tolist(),
                })
            else:
                record["decision"] = "REJECTED"
                record["reason"] = (
                    "pose hypotheses passed but depth did not pass held-out validation"
                    if chosen is not None and chosen.get("pose_only")
                    else "no pose and depth hypothesis passed independent held-out validation"
                )
                order.defer(name, record["reason"])
                if attempt_number < len(anchor_sets) and order.retry_deferred(name):
                    record["retry_scheduled"] = True
        except Exception as error:
            record["decision"] = "REJECTED"
            record["reason"] = f"{type(error).__name__}: {error}"
            order.defer(name, record["reason"])
            if attempt_number < len(anchor_sets) and order.retry_deferred(name):
                record["retry_scheduled"] = True
        record["recovery_status"] = order.recovery_status[name]
        record["elapsed_s"] = time.monotonic() - record.pop("started_monotonic_s")
        attempts.append(record)
        frame_results[name] = record
        _write_json_atomic(report_path, {
                "schema_version": 3, "stage": "phase2_frame_recovery",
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
        "schema_version": 3,
        "stage": "phase2_frame_recovery",
        "input_signature": input_signature,
        "complete": True,
        "scan": workspace.name,
        "model_reused_from_phase2": True,
        "model_revision": getattr(da3_model, "_commit_hash", None),
        "original_colmap_and_phase2_inputs_immutable": True,
        "recovery_preview_cloud": (
            view_cloud_path.relative_to(depth_dir).as_posix()
            if view_cloud_path.is_relative_to(depth_dir.resolve()) else str(view_cloud_path)
        ),
        "initial_counts": {
            "total_source_frames": len(image_names),
            "registered_frames": len(registered),
            "depth_accepted_frames": len(original_accepted),
            "depth_rejected_frames": sum(row["status"] == DEPTH_REJECTED for row in candidates),
            "colmap_unregistered_frames": sum(row["status"] == COLMAP_UNREGISTERED for row in candidates),
        },
        "settings": {
            **{key: value for key, value in asdict(config).items() if key != "validation"},
            "anchor_count": RECOVERY_ANCHOR_COUNT,
            "batch_size": RECOVERY_BATCH_SIZE,
            "alternate_anchor_sets": max(0, config.max_attempts - 1),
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
    if publish_active:
        _publish_active_manifest(depth_dir, recovery_root / "manifest.json", input_signature)
    return report
