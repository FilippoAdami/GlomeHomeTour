"""Deterministic recovery-anchor selection and held-out depth validation."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import sqlite3
from typing import Any

import cv2
import numpy as np

from local_depth_alignment import (
    _apply_scale_and_radial_shift,
    _candidate_partners,
    _evaluate_trial,
    _robust_median,
    _scale_trials,
)

COLMAP_PAIR_ID_MAX = 2147483647


@dataclass(frozen=True)
class DepthValidationPolicy:
    """Conservative gates; the 8 cm residual reuses Phase 2's alignment limit."""

    max_abs_depth_error: float = 0.08
    depth_relative_tolerance: float = 0.03
    sample_stride: int = 8
    min_inliers_per_view: int = 64
    min_inlier_ratio_per_view: float = 0.25
    min_occupied_cells_per_view: int = 4
    min_validation_views: int = 2
    min_total_inliers: int = 128
    min_condition_ratio: float = 1e-3
    min_confidence: float = 0.01
    max_severe_freespace_ratio: float | None = 0.25
    min_freespace_check_samples: int = 250


def _rotation_delta_degrees(first: np.ndarray, second: np.ndarray) -> float:
    cosine = np.clip((np.trace(first @ second.T) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def select_recovery_anchors(
    target_name: str,
    sequence_names: list[str],
    original_accepted: set[str],
    camera_to_world: dict[str, np.ndarray],
    *,
    target_hint_c2w: np.ndarray | None = None,
    recovered: dict[str, dict[str, Any]] | None = None,
    max_anchors: int = 6,
    min_original_support_for_recovered_anchor: int = 4,
) -> list[dict[str, Any]]:
    """Choose temporally bracketing, reliable anchors in stable capture order.

    Recovered frames are eligible only when explicitly marked as anchors and
    independently supported by enough original accepted frames. Target hints
    affect selection only; they are never passed as DA3 extrinsics.
    """
    if max_anchors < 1:
        raise ValueError("max_anchors must be positive")
    if len(sequence_names) != len(set(sequence_names)):
        raise ValueError("sequence_names contains duplicate frames")
    position = {name: index for index, name in enumerate(sequence_names)}
    if target_name not in position:
        raise ValueError(f"Target frame is missing from sequence: {target_name}")
    if target_hint_c2w is not None:
        target_hint_c2w = np.asarray(target_hint_c2w, dtype=np.float64)
        if target_hint_c2w.shape != (4, 4) or not np.isfinite(target_hint_c2w).all():
            raise ValueError("target_hint_c2w must be a finite 4x4 pose")

    eligible: dict[str, str] = {}
    for name in original_accepted:
        if name != target_name and name in position and name in camera_to_world:
            eligible[name] = "original_depth_accepted"
    for name, state in (recovered or {}).items():
        if (name != target_name and name in position and name in camera_to_world
                and state.get("anchor_eligible")
                and int(state.get("independent_original_anchor_count", 0))
                >= min_original_support_for_recovered_anchor):
            eligible.setdefault(name, "recovered_independently_validated")

    target_position = position[target_name]

    def score(name: str) -> tuple:
        pose = np.asarray(camera_to_world[name], dtype=np.float64)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError(f"Anchor {name} has an invalid camera pose")
        temporal_distance = abs(position[name] - target_position)
        if target_hint_c2w is None:
            spatial_distance, view_angle = 0.0, 0.0
        else:
            spatial_distance = float(np.linalg.norm(pose[:3, 3] - target_hint_c2w[:3, 3]))
            view_angle = _rotation_delta_degrees(pose[:3, :3], target_hint_c2w[:3, :3])
        reliability = 0 if eligible[name] == "original_depth_accepted" else 1
        return reliability, spatial_distance, view_angle, temporal_distance, name

    left = sorted((name for name in eligible if position[name] < target_position), key=score)
    right = sorted((name for name in eligible if position[name] > target_position), key=score)
    selected: list[str] = []
    # Take one anchor on each side first whenever those original/reliable views exist.
    for side in (left, right):
        if side and len(selected) < max_anchors:
            selected.append(side.pop(0))
    for name in sorted((set(eligible) - set(selected)), key=score):
        if len(selected) == max_anchors:
            break
        selected.append(name)
    return [{"image_name": name, "reliability": eligible[name],
             "temporal_distance": abs(position[name] - target_position)}
            for name in selected]


def score_cloud_overlap_for_anchors(
    points_world: np.ndarray,
    target_c2w: np.ndarray,
    target_intrinsics: np.ndarray,
    target_size: tuple[int, int],
    references: list[dict[str, Any]],
    *,
    min_support_pixels: int = 64,
    min_overlap_ratio: float = 0.005,
) -> dict[str, dict[str, float | int]]:
    """Score registered views by visible provisional-cloud support in a target frustum."""
    points = np.asarray(points_world, dtype=np.float64)
    pose = np.asarray(target_c2w, dtype=np.float64)
    K = np.asarray(target_intrinsics, dtype=np.float64)
    width, height = map(int, target_size)
    if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or pose.shape != (4, 4) or not np.isfinite(pose).all()
            or K.shape != (3, 3) or not np.isfinite(K).all()
            or K[0, 0] <= 0 or K[1, 1] <= 0 or width < 1 or height < 1):
        raise ValueError("Invalid point cloud, target pose/intrinsics, or image size")
    if len(points) == 0:
        return {}

    def project(world: np.ndarray, c2w: np.ndarray, camera_K: np.ndarray):
        w2c = np.linalg.inv(np.asarray(c2w, dtype=np.float64))
        camera = world @ w2c[:3, :3].T + w2c[:3, 3]
        z = camera[:, 2]
        safe_z = np.maximum(z, 1e-9)
        u = camera_K[0, 0] * camera[:, 0] / safe_z + camera_K[0, 2]
        v = camera_K[1, 1] * camera[:, 1] / safe_z + camera_K[1, 2]
        return u, v, z

    u, v, z = project(points, pose, K)
    inside = ((z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height))
    if not np.any(inside):
        return {}
    pixel_ids = np.floor(v[inside]).astype(np.int64) * width + np.floor(u[inside]).astype(np.int64)
    visible_depth = z[inside]
    unique_pixels, inverse_pixels = np.unique(pixel_ids, return_inverse=True)
    z_buffer = np.full(len(unique_pixels), np.inf, dtype=np.float64)
    np.minimum.at(z_buffer, inverse_pixels, visible_depth)
    nearest_depth = z_buffer[inverse_pixels]
    visible = visible_depth <= nearest_depth + np.maximum(0.03, 0.02 * nearest_depth)
    world_visible = points[np.flatnonzero(inside)[visible]]
    pixel_ids = unique_pixels[inverse_pixels[visible]]
    candidate_pixels = max(1, len(unique_pixels))
    scores = {}

    for reference in references:
        depth = np.load(reference["depth_path"], mmap_mode="r")
        depth_height, depth_width = depth.shape[:2]
        source_width, source_height = reference["image_size"]
        ref_K = np.asarray(reference["K"], dtype=np.float64).copy()
        ref_K[0, :] *= depth_width / source_width
        ref_K[1, :] *= depth_height / source_height
        ru, rv, rz = project(world_visible, reference["c2w"], ref_K)
        ref_inside = ((rz > 0) & (ru >= 0) & (ru < depth_width)
                      & (rv >= 0) & (rv < depth_height))
        if not np.any(ref_inside):
            continue
        rows = np.floor(rv[ref_inside]).astype(np.int64)
        cols = np.floor(ru[ref_inside]).astype(np.int64)
        observed = np.asarray(depth[rows, cols], dtype=np.float32)
        predicted = rz[ref_inside]
        tolerance = np.maximum(0.08, 0.04 * observed)
        matched = (np.isfinite(observed) & (observed > 0)
                   & (np.abs(predicted - observed) <= tolerance))
        support = int(np.unique(pixel_ids[ref_inside][matched]).size)
        overlap_ratio = support / candidate_pixels
        if support >= min_support_pixels and overlap_ratio >= min_overlap_ratio:
            scores[reference["name"]] = {
                "support_pixels": support,
                "candidate_visible_pixels": candidate_pixels,
                "overlap_ratio": overlap_ratio,
            }
    return scores


def select_recovery_anchor_sets(
    candidate_names: list[str],
    camera_to_world: dict[str, np.ndarray],
    overlap_scores: dict[str, dict[str, float | int]],
    *,
    anchor_count: int = 4,
    max_sets: int = 2,
    candidate_limit: int = 12,
    min_condition_ratio: float = 1e-4,
    original_accepted: set[str] | None = None,
    min_original_anchors: int = 3,
    match_scores: dict[str, int] | None = None,
    max_shared_between_sets: int = 2,
) -> list[list[str]]:
    """Rank distinct, diverse 4-anchor sets, enforcing provenance and spatial spread."""
    if anchor_count != 4:
        raise ValueError("Frame recovery requires exactly four anchors")
    match_map = match_scores or {}
    max_match = max(match_map.values(), default=0)
    eligible_pool = [
        name for name in candidate_names
        if name in camera_to_world and (name in overlap_scores or match_map.get(name, 0) > 0)
    ]

    def _anchor_rank_score(name: str) -> tuple[float, int, int, str]:
        ov = float(overlap_scores[name]["overlap_ratio"]) if name in overlap_scores else 0.0
        sup = int(overlap_scores[name]["support_pixels"]) if name in overlap_scores else 0
        m_norm = (match_map.get(name, 0) / max_match) if max_match > 0 else 0.0
        combined = ov + 0.35 * m_norm
        return (-combined, -sup, -match_map.get(name, 0), name)

    eligible_pool.sort(key=_anchor_rank_score)
    ranked = eligible_pool[:max(anchor_count, candidate_limit)]
    if original_accepted is not None:
        orig_in_ranked = sum(name in original_accepted for name in ranked)
        if orig_in_ranked < min_original_anchors:
            extra_orig = [
                name for name in eligible_pool[len(ranked):]
                if name in original_accepted
            ]
            ranked.extend(extra_orig[:min_original_anchors - orig_in_ranked])

    enforce_orig = (
        original_accepted is not None
        and sum(name in original_accepted for name in ranked) >= min_original_anchors
    )
    if original_accepted is not None and not enforce_orig:
        return []

    candidates = []
    for names in combinations(ranked, anchor_count):
        if enforce_orig and sum(name in original_accepted for name in names) < min_original_anchors:  # type: ignore[operator]
            continue
        centers = np.asarray([camera_to_world[name][:3, 3] for name in names], dtype=np.float64)
        centered = centers - centers.mean(axis=0)
        eigenvalues = np.maximum(np.linalg.eigvalsh(centered.T @ centered / anchor_count), 0.0)
        condition_ratio = float(eigenvalues[-2] / max(eigenvalues[-1], 1e-12))
        if condition_ratio < min_condition_ratio:
            continue
        overlap = sum(
            (float(overlap_scores[name]["overlap_ratio"]) if name in overlap_scores else 0.0)
            + (0.35 * match_map.get(name, 0) / max_match if max_match > 0 else 0.0)
            for name in names
        )
        candidates.append((-overlap, -condition_ratio, names))
    candidates.sort()

    selected: list[list[str]] = []
    # Greedily prefer diverse sets sharing at most max_shared_between_sets anchors
    for _, _, names in candidates:
        if len(selected) >= max_sets:
            break
        if all(len(set(names) & set(prev)) <= max_shared_between_sets for prev in selected):
            selected.append(list(names))
    if len(selected) < max_sets:
        for _, _, names in candidates:
            if len(selected) >= max_sets:
                break
            if not any(set(names) == set(prev) for prev in selected):
                selected.append(list(names))

    # Only fall back to closest known views when fewer than max_sets valid sets exist
    if len(selected) < max_sets:
        if original_accepted is not None and not enforce_orig:
            return selected
        closest = [
            name for name in candidate_names
            if name in camera_to_world
            and (original_accepted is None or name in original_accepted)
        ]
        fallback = None
        for start_idx in range(max(0, len(closest) - anchor_count + 1)):
            candidate_fb = closest[start_idx:start_idx + anchor_count]
            fb_centers = np.asarray([camera_to_world[n][:3, 3] for n in candidate_fb], dtype=np.float64)
            spread = float(np.max(np.linalg.norm(fb_centers - fb_centers.mean(axis=0), axis=1)))
            if spread >= 0.02:
                fallback = candidate_fb
                break
        if fallback is None and len(closest) >= anchor_count:
            fallback = closest[:anchor_count]
        if fallback is not None and len(fallback) == anchor_count and not any(set(fallback) == set(row) for row in selected):
            selected.append(fallback)
    return selected


def validate_depth_against_references(
    target_depth: np.ndarray,
    target_intrinsics: np.ndarray,
    target_c2w: np.ndarray,
    references: list[dict[str, Any]],
    *,
    excluded_reference_names: set[str],
    policy: DepthValidationPolicy = DepthValidationPolicy(),
    confidence: np.ndarray | None = None,
    original_reference_names: set[str] | None = None,
    min_original_validation_views: int = 1,
) -> dict[str, Any]:
    """Check a candidate map against accepted depth maps withheld from pose fit.

    A point is supported only when its projected camera-Z agrees with the held-out
    registered depth map. The gate requires several views and spatially distributed
    support; a single planar match is reported as geometrically underconstrained.
    """
    depth = np.asarray(target_depth, dtype=np.float64)
    K = np.asarray(target_intrinsics, dtype=np.float64)
    c2w = np.asarray(target_c2w, dtype=np.float64)
    if depth.ndim != 2 or K.shape != (3, 3) or c2w.shape != (4, 4):
        raise ValueError("Target depth, intrinsics, or pose has an invalid shape")
    if not np.isfinite(K).all() or not np.isfinite(c2w).all():
        raise ValueError("Target intrinsics or pose contains non-finite values")
    if confidence is not None:
        confidence = np.asarray(confidence, dtype=np.float64)
        if confidence.shape != depth.shape or not np.isfinite(confidence).all():
            raise ValueError("Target confidence must be finite and match the depth shape")
    if K[0, 0] <= 0 or K[1, 1] <= 0 or policy.sample_stride < 1:
        raise ValueError("Target focal lengths and sample stride must be positive")
    if (policy.max_abs_depth_error <= 0 or policy.min_validation_views < 1
            or policy.min_confidence < 0 or policy.depth_relative_tolerance < 0):
        raise ValueError("Depth validation thresholds must be positive")

    height, width = depth.shape
    offset = policy.sample_stride // 2
    v, u = np.mgrid[offset:height:policy.sample_stride, offset:width:policy.sample_stride]
    u, v = u.reshape(-1), v.reshape(-1)
    sampled_depth = depth[v, u]
    valid_target = np.isfinite(sampled_depth) & (sampled_depth > 0)
    if confidence is not None:
        valid_target &= confidence[v, u] >= policy.min_confidence
    u, v, sampled_depth = u[valid_target], v[valid_target], sampled_depth[valid_target]
    if not len(sampled_depth):
        return _validation_failure("INSUFFICIENT_EVIDENCE", "target depth contains no valid samples")

    camera_points = np.column_stack((
        (u - K[0, 2]) * sampled_depth / K[0, 0],
        (v - K[1, 2]) * sampled_depth / K[1, 1],
        sampled_depth,
    ))
    world_points = camera_points @ c2w[:3, :3].T + c2w[:3, 3]
    excluded = set(excluded_reference_names)
    view_reports = []
    supported_world_points = []
    total_valid = total_inliers = 0
    for reference in references:
        name = str(reference["image_name"])
        if name in excluded:
            continue
        ref_depth = np.asarray(reference["depth"], dtype=np.float64)
        ref_K = np.asarray(reference["intrinsics"], dtype=np.float64)
        ref_w2c = np.asarray(reference["w2c"], dtype=np.float64)
        if ref_depth.ndim != 2 or ref_K.shape != (3, 3) or ref_w2c.shape != (4, 4):
            raise ValueError(f"Reference {name} has an invalid depth or camera shape")
        if not np.isfinite(ref_K).all() or not np.isfinite(ref_w2c).all():
            raise ValueError(f"Reference {name} contains non-finite camera data")
        ref_height, ref_width = ref_depth.shape
        reference_points = world_points @ ref_w2c[:3, :3].T + ref_w2c[:3, 3]
        z = reference_points[:, 2]
        projected_u = ref_K[0, 0] * reference_points[:, 0] / np.maximum(z, 1e-12) + ref_K[0, 2]
        projected_v = ref_K[1, 1] * reference_points[:, 1] / np.maximum(z, 1e-12) + ref_K[1, 2]
        inside = ((z > 0) & (projected_u >= 0) & (projected_u < ref_width)
                  & (projected_v >= 0) & (projected_v < ref_height))
        indices = np.flatnonzero(inside)
        if not len(indices):
            view_reports.append({"image_name": name, "valid_count": 0, "inlier_count": 0,
                                 "inlier_ratio": 0.0, "median_abs_error": None,
                                 "p95_abs_error": None, "occupied_4x4_cells": 0,
                                 "severe_freespace_ratio": 0.0})
            continue
        uu = np.clip(np.rint(projected_u[inside]).astype(int), 0, ref_width - 1)
        vv = np.clip(np.rint(projected_v[inside]).astype(int), 0, ref_height - 1)
        observed = ref_depth[vv, uu]
        predicted = z[inside]
        valid = np.isfinite(observed) & (observed > 0)
        observed_v = observed[valid]
        predicted_v = predicted[valid]
        residual = np.abs(observed_v - predicted_v)
        depth_threshold = np.maximum(policy.max_abs_depth_error, policy.depth_relative_tolerance * predicted_v)
        inlier_mask = residual <= depth_threshold
        inlier_count = int(inlier_mask.sum())
        valid_count = int(valid.sum())
        if valid_count > 0:
            severe_margin = np.maximum(0.25, 0.20 * predicted_v)
            severe_fs_count = int(np.sum(predicted_v < (observed_v - severe_margin)))
            severe_fs_ratio = float(severe_fs_count / valid_count)
        else:
            severe_fs_ratio = 0.0
        inlier_indices = indices[valid][inlier_mask]
        cell_x = np.clip((u[inlier_indices] / max(width, 1) * 4).astype(int), 0, 3)
        cell_y = np.clip((v[inlier_indices] / max(height, 1) * 4).astype(int), 0, 3)
        occupied = len(set(zip(cell_x.tolist(), cell_y.tolist())))
        view_ratio = inlier_count / valid_count if valid_count else 0.0
        median = float(np.median(residual[inlier_mask])) if inlier_count else None
        p95 = float(np.percentile(residual[inlier_mask], 95)) if inlier_count else None
        passes = (inlier_count >= policy.min_inliers_per_view
                  and view_ratio >= policy.min_inlier_ratio_per_view
                  and occupied >= policy.min_occupied_cells_per_view)
        view_reports.append({
            "image_name": name, "valid_count": valid_count, "inlier_count": inlier_count,
            "inlier_ratio": view_ratio, "median_abs_error": median,
            "p95_abs_error": p95, "occupied_4x4_cells": occupied,
            "severe_freespace_ratio": round(severe_fs_ratio, 4),
            "passes": passes,
        })
        total_valid += valid_count
        total_inliers += inlier_count
        if passes:
            supported_world_points.append(world_points[inlier_indices])

    if policy.max_severe_freespace_ratio is not None:
        contradicting_views = [
            row for row in view_reports
            if row["valid_count"] >= policy.min_freespace_check_samples
            and float(row.get("severe_freespace_ratio", 0.0)) > policy.max_severe_freespace_ratio
            and float(row.get("inlier_ratio", 0.0)) < 0.15
        ]
        if contradicting_views:
            return {
                **_validation_failure(
                    "INCONSISTENT",
                    "candidate severely violates free space of held-out reference views",
                ),
                "valid_reference_samples": total_valid,
                "inlier_samples": total_inliers,
                "independent_view_count": sum(1 for row in view_reports if row.get("passes")),
                "views": view_reports,
            }

    passing_views = [row for row in view_reports if row.get("passes")]
    if not passing_views or total_inliers < policy.min_total_inliers:
        return {
            **_validation_failure(
                "INSUFFICIENT_EVIDENCE" if total_valid < policy.min_total_inliers
                else "INCONSISTENT",
                "too few held-out depth observations agree with the candidate",
            ),
            "valid_reference_samples": total_valid,
            "inlier_samples": total_inliers,
            "independent_view_count": len(passing_views),
            "views": view_reports,
        }
    if len(passing_views) < policy.min_validation_views:
        return {
            **_validation_failure("INSUFFICIENT_EVIDENCE", "too few independent reference views pass"),
            "valid_reference_samples": total_valid,
            "inlier_samples": total_inliers,
            "independent_view_count": len(passing_views),
            "views": view_reports,
        }
    if original_reference_names is not None:
        orig_passing = sum(
            row["image_name"] in original_reference_names for row in passing_views
        )
        if orig_passing < min_original_validation_views:
            return {
                **_validation_failure(
                    "INSUFFICIENT_EVIDENCE",
                    "held-out validation lacks required original registered view support",
                ),
                "valid_reference_samples": total_valid,
                "inlier_samples": total_inliers,
                "independent_view_count": len(passing_views),
                "original_view_count": orig_passing,
                "views": view_reports,
            }

    support_points = np.concatenate(supported_world_points, axis=0)
    covariance = np.cov(support_points.T) if len(support_points) >= 3 else np.zeros((3, 3))
    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 0.0)
    condition_ratio = float(eigenvalues[0] / max(eigenvalues[-1], 1e-12))
    if condition_ratio < policy.min_condition_ratio:
        return {
            **_validation_failure("INSUFFICIENT_EVIDENCE", "held-out support is geometrically planar or degenerate"),
            "valid_reference_samples": total_valid,
            "inlier_samples": total_inliers,
            "independent_view_count": len(passing_views),
            "support_condition_ratio": condition_ratio,
            "views": view_reports,
        }
    return {
        "status": "VALIDATED",
        "reason": "candidate depth agrees with multiple held-out accepted maps",
        "valid_reference_samples": total_valid,
        "inlier_samples": total_inliers,
        "inlier_ratio": total_inliers / max(total_valid, 1),
        "independent_view_count": len(passing_views),
        "support_condition_ratio": condition_ratio,
        "median_abs_error": float(np.median([
            row["median_abs_error"] for row in passing_views
        ])),
        "p95_abs_error": float(max(row["p95_abs_error"] for row in passing_views)),
        "views": view_reports,
    }


def align_recovery_depth_to_references(
    depth: np.ndarray,
    intrinsics: np.ndarray,
    target_c2w: np.ndarray,
    references: list[dict[str, Any]],
    *,
    sample_stride: int = 8,
    min_pixels: int = 64,
    min_partners: int = 2,
    max_partners: int = 4,
    max_relative_residual: float = 0.08,
    confidence: np.ndarray | None = None,
    min_confidence: float = 0.01,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply continuous scale & bounded radial-shift search against reference maps."""
    depth = np.asarray(depth, dtype=np.float32)
    K = np.asarray(intrinsics, dtype=np.float64)
    c2w = np.asarray(target_c2w, dtype=np.float64)
    if depth.ndim != 2 or K.shape != (3, 3) or c2w.shape != (4, 4):
        raise ValueError("Recovery depth, intrinsics, or pose has an invalid shape")
    if confidence is not None:
        confidence = np.asarray(confidence, dtype=np.float32)
        if confidence.shape != depth.shape or not np.isfinite(confidence).all():
            raise ValueError("Recovery confidence must be finite and match the depth shape")
        depth = depth.copy()
        depth[confidence < min_confidence] = 0.0
    usable = []
    for reference in references:
        ref_depth = np.asarray(reference["depth"], dtype=np.float32)
        ref_K = np.asarray(reference["intrinsics"], dtype=np.float64)
        ref_w2c = np.asarray(reference["w2c"], dtype=np.float64)
        if (ref_depth.shape == depth.shape and ref_K.shape == (3, 3)
                and ref_w2c.shape == (4, 4) and np.isfinite(ref_depth).any()):
            usable.append((reference, ref_depth, ref_K, ref_w2c))
    if len(usable) < min_partners:
        return depth, {"status": "INSUFFICIENT_EVIDENCE", "reason": "too few co-sized reference maps",
                       "selected_scale": 1.0, "radial_shift_m": 0.0, "trials": []}

    c2w_values = np.stack([c2w] + [np.linalg.inv(row[3]) for row in usable])
    w2c_values = np.stack([np.linalg.inv(c2w)] + [row[3] for row in usable])
    K_values = np.stack([K] + [row[2] for row in usable])
    maps: list[np.ndarray | None] = [None] + [row[1] for row in usable]
    partners = _candidate_partners(0, c2w_values, maps, max_partners)
    if len(partners) < min_partners:
        return depth, {"status": "INSUFFICIENT_EVIDENCE", "reason": "too few overlapping reference views",
                       "selected_scale": 1.0, "radial_shift_m": 0.0, "trials": []}

    trials = []
    accepted = []
    best_coarse = None
    best_coarse_res = float("inf")
    for scale in _scale_trials():
        result = _evaluate_trial(
            depth, scale, 0, partners, maps, w2c_values, c2w_values, K_values,
            sample_stride, min_pixels,
        )
        if result is None:
            trials.append({"scale": scale, "status": "insufficient_overlap"})
            continue
        row = {"scale": scale, **result}
        trials.append(row)
        if result["residual"] is not None:
            if result["residual"] < best_coarse_res and result["partners"] >= min_partners:
                best_coarse_res = result["residual"]
                best_coarse = (scale, result)
            if result["residual"] <= max_relative_residual and result["partners"] >= min_partners:
                accepted.append((result["residual"], abs(result["shift"]), abs(scale - 1.0), scale, result))

    # Fine refinement around best coarse scale if coarse search missed threshold or had large shift
    if not accepted and best_coarse is not None:
        base_s, _ = best_coarse
        for delta in (-0.05, -0.025, 0.025, 0.05):
            fine_s = round(base_s + delta, 4)
            if fine_s < 0.2 or fine_s > 5.0:
                continue
            result = _evaluate_trial(
                depth, fine_s, 0, partners, maps, w2c_values, c2w_values, K_values,
                sample_stride, min_pixels,
            )
            if result is not None and result["residual"] is not None:
                trials.append({"scale": fine_s, **result})
                if result["residual"] <= max_relative_residual and result["partners"] >= min_partners:
                    accepted.append((result["residual"], abs(result["shift"]), abs(fine_s - 1.0), fine_s, result))

    if not accepted:
        return depth, {"status": "UNRESOLVED", "reason": "no scale and shift trial passed overlap gates",
                       "selected_scale": 1.0, "radial_shift_m": 0.0, "trials": trials}
    _, _, _, scale, result = min(accepted, key=lambda row: row[:3])
    corrected = _apply_scale_and_radial_shift(depth, scale, result["shift"], K)
    if not np.isfinite(corrected).all() or np.any(corrected < 0):
        return depth, {"status": "REJECTED", "reason": "depth correction produced invalid values",
                       "selected_scale": scale, "radial_shift_m": result["shift"], "trials": trials}
    return corrected, {
        "status": "ALIGNED",
        "selected_scale": scale,
        "radial_shift_m": float(result["shift"]),
        "relative_residual": float(result["residual"]),
        "support_count": int(result["support"]),
        "partner_count": int(result["partners"]),
        "trials": trials,
    }


def _build_view_projection_fn(
    candidate_points: np.ndarray,
    initial: np.ndarray,
    ref_depth: np.ndarray,
    ref_K: np.ndarray,
    ref_rotation: np.ndarray,
    ref_translation: np.ndarray,
    ref_w: int,
    ref_h: int,
):
    from scipy.ndimage import map_coordinates
    from scipy.spatial.transform import Rotation

    def project(parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        delta_rotation = Rotation.from_rotvec(parameters[:3]).as_matrix()
        world = candidate_points @ (delta_rotation @ initial[:3, :3]).T
        world += initial[:3, 3] + parameters[3:]
        camera = world @ ref_rotation.T + ref_translation
        z = camera[:, 2]
        projected_u = ref_K[0, 0] * camera[:, 0] / np.maximum(z, 1e-12) + ref_K[0, 2]
        projected_v = ref_K[1, 1] * camera[:, 1] / np.maximum(z, 1e-12) + ref_K[1, 2]
        inside = ((z > 0) & (projected_u >= 0) & (projected_u < ref_w - 1)
                  & (projected_v >= 0) & (projected_v < ref_h - 1))
        observed = np.zeros_like(z)
        if inside.any():
            observed[inside] = map_coordinates(
                ref_depth, [projected_v[inside], projected_u[inside]],
                order=1, mode="constant", cval=0.0, prefilter=False,
            )
        return z, projected_u, projected_v, observed

    return project


def _build_view_residual_fn(
    project_fn,
    keep: np.ndarray,
    ref_w: int,
    ref_h: int,
    max_initial_residual_m: float,
):
    def fixed_residual(parameters: np.ndarray) -> np.ndarray:
        z, projected_u, projected_v, sampled = project_fn(parameters)
        inside = ((z > 0) & (projected_u >= 0) & (projected_u < ref_w - 1)
                  & (projected_v >= 0) & (projected_v < ref_h - 1)
                  & (sampled > 0))
        active = inside[keep]
        output = np.full(int(keep.sum()), max_initial_residual_m, dtype=np.float64)
        output[active] = z[keep][active] - sampled[keep][active]
        return output

    return fixed_residual


def refine_pose_against_references(
    depth: np.ndarray,
    intrinsics: np.ndarray,
    initial_c2w: np.ndarray,
    references: list[dict[str, Any]],
    *,
    max_translation_m: float = 0.05,
    max_rotation_deg: float = 3.0,
    sample_stride: int = 8,
    minimum_points_per_view: int = 32,
    max_initial_residual_m: float = 0.5,
    minimum_condition_ratio: float = 1e-5,
    confidence: np.ndarray | None = None,
    min_confidence: float = 0.01,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Boundedly refine camera rotation and translation against reference depths.

    Depth values and local geometry remain fixed. The objective is projective
    camera-Z disagreement on multiple accepted reference maps; held-out maps
    should still be used by the caller to decide acceptance.
    """
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    depth = np.asarray(depth, dtype=np.float32)
    K = np.asarray(intrinsics, dtype=np.float64)
    initial = np.asarray(initial_c2w, dtype=np.float64)
    if depth.ndim != 2 or K.shape != (3, 3) or initial.shape != (4, 4):
        raise ValueError("Refinement depth, intrinsics, or pose has an invalid shape")
    if not np.isfinite(depth).all() or not np.isfinite(K).all() or not np.isfinite(initial).all():
        raise ValueError("Refinement inputs contain non-finite values")
    if confidence is not None:
        confidence = np.asarray(confidence, dtype=np.float32)
        if confidence.shape != depth.shape or not np.isfinite(confidence).all():
            raise ValueError("Refinement confidence must be finite and match the depth shape")
        depth = depth.copy()
        depth[confidence < min_confidence] = 0.0
    height, width = depth.shape
    offset = sample_stride // 2
    v, u = np.mgrid[offset:height:sample_stride, offset:width:sample_stride]
    u, v = u.reshape(-1), v.reshape(-1)
    values = depth[v, u]
    valid = np.isfinite(values) & (values > 0)
    u, v, values = u[valid], v[valid], values[valid]
    if len(values) < minimum_points_per_view:
        return initial, {"status": "INSUFFICIENT_EVIDENCE", "reason": "too few target depth samples"}
    candidate_points = np.column_stack((
        (u - K[0, 2]) * values / K[0, 0],
        (v - K[1, 2]) * values / K[1, 1],
        values,
    ))

    fit_views = []
    for reference in references:
        ref_depth = np.asarray(reference["depth"], dtype=np.float32)
        ref_K = np.asarray(reference["intrinsics"], dtype=np.float64)
        ref_w2c = np.asarray(reference["w2c"], dtype=np.float64)
        if ref_depth.ndim != 2 or ref_K.shape != (3, 3) or ref_w2c.shape != (4, 4):
            continue
        ref_h, ref_w = ref_depth.shape
        if not np.isfinite(ref_depth).any() or ref_K[0, 0] <= 0 or ref_K[1, 1] <= 0:
            continue
        ref_rotation, ref_translation = ref_w2c[:3, :3], ref_w2c[:3, 3]
        project_fn = _build_view_projection_fn(
            candidate_points, initial, ref_depth, ref_K, ref_rotation, ref_translation, ref_w, ref_h,
        )
        initial_z, _, _, observed = project_fn(np.zeros(6, dtype=np.float64))
        residual = initial_z - observed
        keep = ((observed > 0) & np.isfinite(observed) & (initial_z > 0)
                & (np.abs(residual) <= max_initial_residual_m))
        cells_x = np.clip((u[keep] / max(width, 1) * 4).astype(int), 0, 3)
        cells_y = np.clip((v[keep] / max(height, 1) * 4).astype(int), 0, 3)
        cells = len(set(zip(cells_x.tolist(), cells_y.tolist())))
        if int(keep.sum()) < minimum_points_per_view or cells < 4:
            continue

        fixed_residual = _build_view_residual_fn(
            project_fn, keep, ref_w, ref_h, max_initial_residual_m,
        )
        fit_views.append({"name": str(reference.get("image_name", "")),
                          "residual": fixed_residual, "initial_count": int(keep.sum()),
                          "initial_median": float(np.median(np.abs(residual[keep]))),
                          "initial_p95": float(np.percentile(np.abs(residual[keep]), 95))})

    if len(fit_views) < 2:
        return initial, {"status": "INSUFFICIENT_EVIDENCE", "reason": "fewer than two overlapping reference maps",
                         "overlapping_view_count": len(fit_views)}

    def objective(parameters: np.ndarray) -> np.ndarray:
        return np.concatenate([view["residual"](parameters) for view in fit_views])

    rotation_limit = np.radians(max_rotation_deg)
    lower = np.asarray([-rotation_limit] * 3 + [-max_translation_m] * 3)
    upper = -lower
    try:
        result = least_squares(
            objective, np.zeros(6), bounds=(lower, upper), loss="soft_l1", f_scale=0.03,
            max_nfev=40, ftol=1e-5, xtol=1e-5, gtol=1e-5,
        )
    except (ValueError, np.linalg.LinAlgError) as error:
        return initial, {"status": "UNRESOLVED", "reason": f"pose optimizer failed: {error}"}
    singular_values = np.linalg.svd(result.jac, compute_uv=False)
    if singular_values.size == 0 or singular_values[0] <= 0:
        return initial, {"status": "UNRESOLVED", "reason": "pose optimizer Jacobian is rank-deficient or empty"}
    condition_ratio = float(singular_values[-1] / max(singular_values[0], 1e-12))
    delta_rotation = Rotation.from_rotvec(result.x[:3]).as_matrix()
    refined = np.eye(4, dtype=np.float64)
    refined[:3, :3] = delta_rotation @ initial[:3, :3]
    refined[:3, 3] = initial[:3, 3] + result.x[3:]
    final_residual = objective(result.x)
    final_median = float(np.median(np.abs(final_residual)))
    initial_median = float(np.median([view["initial_median"] for view in fit_views]))
    correction_position = float(np.linalg.norm(result.x[3:]))
    correction_rotation = float(np.degrees(np.linalg.norm(result.x[:3])))
    metrics = {
        "status": "REFINED",
        "overlapping_view_count": len(fit_views),
        "overlap_samples": sum(view["initial_count"] for view in fit_views),
        "initial_median_abs_depth_error_m": initial_median,
        "final_median_abs_depth_error_m": final_median,
        "translation_correction_m": correction_position,
        "rotation_correction_deg": correction_rotation,
        "condition_ratio": condition_ratio,
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        "views": [{"image_name": view["name"], "inlier_count": view["initial_count"],
                   "initial_median_abs_depth_error_m": view["initial_median"],
                   "initial_p95_abs_depth_error_m": view["initial_p95"]}
                  for view in fit_views],
    }
    if (not np.isfinite(result.x).all() or condition_ratio < minimum_condition_ratio
            or correction_position > max_translation_m * 1.001
            or correction_rotation > max_rotation_deg * 1.001
            or final_median >= initial_median * 0.75):
        return initial, {**metrics, "status": "UNRESOLVED",
                         "reason": "refinement was underconstrained or did not improve residuals"}
    return refined, metrics


def _validation_failure(status: str, reason: str) -> dict[str, Any]:
    return {"status": status, "reason": reason, "valid_reference_samples": 0,
            "inlier_samples": 0, "independent_view_count": 0, "views": []}


def _decode_colmap_pair_id(pair_id: int) -> tuple[int, int]:
    id2 = int(pair_id % COLMAP_PAIR_ID_MAX)
    id1 = int((pair_id - id2) // COLMAP_PAIR_ID_MAX)
    return id1, id2


def _encode_colmap_pair_id(id_a: int, id_b: int) -> tuple[int, bool]:
    if id_a < id_b:
        return int(id_a * COLMAP_PAIR_ID_MAX + id_b), False
    return int(id_b * COLMAP_PAIR_ID_MAX + id_a), True


def estimate_pose_from_lightglue_depth_pnp(
    workspace: Path,
    target_name: str,
    target_K: np.ndarray,
    accepted_references: dict[str, dict[str, Any]],
    *,
    original_only_names: set[str] | None = None,
    min_inliers: int = 15,
    reprojection_error_px: float = 3.0,
    max_depth_gradient: float = 0.10,
    max_correspondences: int = 2000,
) -> dict[str, Any] | None:
    """Estimate target OpenCV c2w pose via 2D-3D PnP using Phase 1 matches lifted through Phase 2 depth."""
    db_path = Path(workspace) / "frame_matches" / "colmap_matches.db"
    if not db_path.is_file():
        return None
    target_K = np.asarray(target_K, dtype=np.float64)
    if target_K.shape != (3, 3) or not np.isfinite(target_K).all():
        return None

    candidate_anchors = {
        name: rec for name, rec in accepted_references.items()
        if original_only_names is None or name in original_only_names
    }
    if not candidate_anchors:
        return None

    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error:
        try:
            con = sqlite3.connect(str(db_path))
        except sqlite3.Error:
            return None

    try:
        cur = con.cursor()
        row = cur.execute(
            "SELECT image_id FROM images WHERE name = ? OR name LIKE ?",
            (target_name, f"%/{target_name}"),
        ).fetchone()
        if row is None:
            return None
        target_id = int(row[0])

        kp_row = cur.execute(
            "SELECT rows, cols, data FROM keypoints WHERE image_id = ?",
            (target_id,),
        ).fetchone()
        if kp_row is None or not kp_row[2] or int(kp_row[0]) < min_inliers:
            return None
        target_kp = np.frombuffer(kp_row[2], dtype=np.float32).reshape(int(kp_row[0]), int(kp_row[1]))[:, :2]

        id_to_name: dict[int, str] = {}
        for img_id, img_name in cur.execute("SELECT image_id, name FROM images"):
            basename = Path(str(img_name)).name
            if basename in candidate_anchors:
                id_to_name[int(img_id)] = basename
        if not id_to_name:
            return None

        # Collect verified two-view geometries first; fall back to raw matches if sparse
        pair_matches: dict[str, np.ndarray] = {}
        pair_meta: list[tuple[int, str, bool]] = []
        for anchor_id, anchor_name in id_to_name.items():
            pair_id, swapped = _encode_colmap_pair_id(target_id, anchor_id)
            pair_meta.append((pair_id, anchor_name, swapped))

        for table in ("two_view_geometries", "matches"):
            for pair_id, anchor_name, swapped in pair_meta:
                if anchor_name in pair_matches:
                    continue
                m_row = cur.execute(
                    f"SELECT rows, cols, data FROM {table} WHERE pair_id = ?",
                    (pair_id,),
                ).fetchone()
                if m_row is None or not m_row[2] or int(m_row[0]) < 4:
                    continue
                m_arr = np.frombuffer(m_row[2], dtype=np.uint32).reshape(int(m_row[0]), int(m_row[1]))
                if swapped:
                    m_arr = m_arr[:, [1, 0]]
                pair_matches[anchor_name] = m_arr
            total_matches = sum(len(v) for v in pair_matches.values())
            if total_matches >= min_inliers * 2:
                break

        if not pair_matches:
            return None

        # Load anchor keypoints once for matched anchors
        name_to_id = {v: k for k, v in id_to_name.items()}
        obj_chunks: list[np.ndarray] = []
        img_chunks: list[np.ndarray] = []
        anchor_tags: list[str] = []
        matched_counts: dict[str, int] = {}

        # Sort anchors by match count so dense correspondences stay balanced
        sorted_anchors = sorted(pair_matches.items(), key=lambda kv: -len(kv[1]))
        per_anchor_cap = max(64, max_correspondences // max(1, min(len(sorted_anchors), 12)))

        for anchor_name, m_arr in sorted_anchors:
            anchor_id = name_to_id[anchor_name]
            akp_row = cur.execute(
                "SELECT rows, cols, data FROM keypoints WHERE image_id = ?",
                (anchor_id,),
            ).fetchone()
            if akp_row is None or not akp_row[2]:
                continue
            anchor_kp = np.frombuffer(akp_row[2], dtype=np.float32).reshape(int(akp_row[0]), int(akp_row[1]))[:, :2]
            q_idx = m_arr[:, 0]
            a_idx = m_arr[:, 1]
            valid_idx = (q_idx < len(target_kp)) & (a_idx < len(anchor_kp))
            if not np.any(valid_idx):
                continue
            q_xy = target_kp[q_idx[valid_idx]].astype(np.float64)
            a_xy = anchor_kp[a_idx[valid_idx]].astype(np.float64)

            ref = candidate_anchors[anchor_name]
            if ref.get("depth") is not None:
                ref_depth = np.asarray(ref["depth"], dtype=np.float32)
            else:
                ref_depth = np.asarray(np.load(ref["depth_path"], mmap_mode="r"), dtype=np.float32)
            dh, dw = ref_depth.shape[:2]
            ref_w, ref_h = ref.get("image_size", (dw, dh))
            sx = dw / max(float(ref_w), 1.0)
            sy = dh / max(float(ref_h), 1.0)
            au = np.rint(a_xy[:, 0] * sx).astype(int)
            av = np.rint(a_xy[:, 1] * sy).astype(int)
            in_bounds = (au >= 1) & (au < dw - 1) & (av >= 1) & (av < dh - 1)
            if not np.any(in_bounds):
                continue
            au, av = au[in_bounds], av[in_bounds]
            q_xy = q_xy[in_bounds]
            a_xy = a_xy[in_bounds]

            d_val = ref_depth[av, au].astype(np.float64)
            dx = np.abs(ref_depth[av, au + 1].astype(np.float64) - ref_depth[av, au - 1].astype(np.float64)) * 0.5
            dy = np.abs(ref_depth[av + 1, au].astype(np.float64) - ref_depth[av - 1, au].astype(np.float64)) * 0.5
            rel_grad = np.hypot(dx, dy) / np.maximum(d_val, 1e-3)
            good_d = np.isfinite(d_val) & (d_val > 0.2) & (rel_grad <= max_depth_gradient)
            if not np.any(good_d):
                continue

            q_xy = q_xy[good_d]
            a_xy = a_xy[good_d]
            d_val = d_val[good_d]
            if len(d_val) > per_anchor_cap:
                step = max(1, len(d_val) // per_anchor_cap)
                q_xy, a_xy, d_val = q_xy[::step][:per_anchor_cap], a_xy[::step][:per_anchor_cap], d_val[::step][:per_anchor_cap]

            ref_K = np.asarray(ref["K"] if "K" in ref else ref["intrinsics"], dtype=np.float64)
            ref_c2w = np.asarray(ref["c2w"], dtype=np.float64)
            pts_cam = np.column_stack((
                (a_xy[:, 0] - ref_K[0, 2]) * d_val / ref_K[0, 0],
                (a_xy[:, 1] - ref_K[1, 2]) * d_val / ref_K[1, 1],
                d_val,
            ))
            pts_world = pts_cam @ ref_c2w[:3, :3].T + ref_c2w[:3, 3]
            obj_chunks.append(pts_world)
            img_chunks.append(q_xy)
            anchor_tags.extend([anchor_name] * len(pts_world))
            matched_counts[anchor_name] = int(len(pts_world))
            if sum(len(c) for c in obj_chunks) >= max_correspondences:
                break
    finally:
        con.close()

    if not obj_chunks:
        return None
    obj_pts = np.concatenate(obj_chunks, axis=0).astype(np.float64)
    img_pts = np.concatenate(img_chunks, axis=0).astype(np.float64)
    if len(obj_pts) < min_inliers:
        return None

    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        obj_pts, img_pts, target_K, None,
        iterationsCount=1000,
        reprojectionError=float(reprojection_error_px),
        confidence=0.999,
        flags=cv2.SOLVEPNP_SQPNP,
    )
    if not success or inliers is None or len(inliers) < min_inliers:
        return None

    inl = inliers.ravel()
    try:
        rvec, tvec = cv2.solvePnPRefineLM(
            obj_pts[inl], img_pts[inl], target_K, None, rvec, tvec,
        )
    except cv2.error:
        pass

    R_w2c, _ = cv2.Rodrigues(rvec)
    t_w2c = tvec.reshape(3)
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = R_w2c
    w2c[:3, 3] = t_w2c
    if not np.isfinite(w2c).all():
        return None
    c2w = np.linalg.inv(w2c)
    if not np.isfinite(c2w).all():
        return None

    # Check reprojection errors and spatial coverage on inliers
    proj, _ = cv2.projectPoints(obj_pts[inl], rvec, tvec, target_K, None)
    reproj_err = np.linalg.norm(proj.reshape(-1, 2) - img_pts[inl], axis=1)
    med_reproj = float(np.median(reproj_err))
    if med_reproj > reprojection_error_px:
        return None

    img_w = max(float(target_K[0, 2]) * 2.0, float(np.max(img_pts[:, 0])) + 1.0)
    img_h = max(float(target_K[1, 2]) * 2.0, float(np.max(img_pts[:, 1])) + 1.0)
    cx = np.clip((img_pts[inl, 0] / img_w * 4.0).astype(int), 0, 3)
    cy = np.clip((img_pts[inl, 1] / img_h * 4.0).astype(int), 0, 3)
    occupied_cells = len(set(zip(cx.tolist(), cy.tolist())))
    if occupied_cells < 4:
        return None

    inlier_anchor_counts: dict[str, int] = {}
    for idx_i in inl:
        a_name = anchor_tags[int(idx_i)]
        inlier_anchor_counts[a_name] = inlier_anchor_counts.get(a_name, 0) + 1

    return {
        "source": "lightglue_depth_pnp",
        "pose": c2w,
        "inlier_count": int(len(inl)),
        "total_correspondences": int(len(obj_pts)),
        "inlier_ratio": float(len(inl) / len(obj_pts)),
        "median_reprojection_px": med_reproj,
        "occupied_4x4_cells": int(occupied_cells),
        "matched_anchors": inlier_anchor_counts or matched_counts,
        "anchor_names": sorted(inlier_anchor_counts or matched_counts),
    }
