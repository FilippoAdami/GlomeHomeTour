"""Deterministic recovery-anchor selection and held-out depth validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from local_depth_alignment import (
    _apply_scale_and_radial_shift,
    _candidate_partners,
    _evaluate_trial,
    _scale_trials,
)


@dataclass(frozen=True)
class DepthValidationPolicy:
    """Conservative gates; the 8 cm residual reuses Phase 2's alignment limit."""

    max_abs_depth_error: float = 0.08
    sample_stride: int = 8
    min_inliers_per_view: int = 64
    min_inlier_ratio_per_view: float = 0.25
    min_occupied_cells_per_view: int = 4
    min_validation_views: int = 2
    min_total_inliers: int = 128
    min_condition_ratio: float = 1e-3
    min_confidence: float = 0.01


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


def validate_depth_against_references(
    target_depth: np.ndarray,
    target_intrinsics: np.ndarray,
    target_c2w: np.ndarray,
    references: list[dict[str, Any]],
    *,
    excluded_reference_names: set[str],
    policy: DepthValidationPolicy = DepthValidationPolicy(),
    confidence: np.ndarray | None = None,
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
            or policy.min_confidence < 0):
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
                                 "p95_abs_error": None, "occupied_4x4_cells": 0})
            continue
        uu = np.clip(np.rint(projected_u[inside]).astype(int), 0, ref_width - 1)
        vv = np.clip(np.rint(projected_v[inside]).astype(int), 0, ref_height - 1)
        observed = ref_depth[vv, uu]
        predicted = z[inside]
        valid = np.isfinite(observed) & (observed > 0)
        residual = np.abs(observed[valid] - predicted[valid])
        inlier_mask = residual <= policy.max_abs_depth_error
        inlier_count = int(inlier_mask.sum())
        valid_count = int(valid.sum())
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
            "p95_abs_error": p95, "occupied_4x4_cells": occupied, "passes": passes,
        })
        total_valid += valid_count
        total_inliers += inlier_count
        if passes:
            supported_world_points.append(world_points[inlier_indices])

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
    """Apply the existing fixed-pose scale and radial-shift search to one map."""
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
        if (result["residual"] is not None
                and result["residual"] <= max_relative_residual
                and result["partners"] >= min_partners):
            accepted.append((abs(scale - 1.0), result["residual"],
                             abs(result["shift"]), scale, result))
    if not accepted:
        return depth, {"status": "UNRESOLVED", "reason": "no scale and shift trial passed overlap gates",
                       "selected_scale": 1.0, "radial_shift_m": 0.0, "trials": trials}
    _, _, _, scale, result = min(accepted, key=lambda row: row[:3])
    corrected = _apply_scale_and_radial_shift(depth, scale, result["shift"], K)
    if not np.isfinite(corrected).all() or np.any(corrected <= 0):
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
    from scipy.ndimage import map_coordinates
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

        initial_z, initial_u, initial_v, observed = project(np.zeros(6, dtype=np.float64))
        residual = initial_z - observed
        keep = ((observed > 0) & np.isfinite(observed) & (initial_z > 0)
                & (np.abs(residual) <= max_initial_residual_m))
        cells_x = np.clip((u[keep] / max(width, 1) * 4).astype(int), 0, 3)
        cells_y = np.clip((v[keep] / max(height, 1) * 4).astype(int), 0, 3)
        cells = len(set(zip(cells_x.tolist(), cells_y.tolist())))
        if int(keep.sum()) < minimum_points_per_view or cells < 4:
            continue

        def fixed_residual(parameters: np.ndarray) -> np.ndarray:
            z, projected_u, projected_v, sampled = project(parameters)
            inside = ((z > 0) & (projected_u >= 0) & (projected_u < ref_w - 1)
                      & (projected_v >= 0) & (projected_v < ref_h - 1)
                      & (sampled > 0))
            active = inside[keep]
            output = np.full(int(keep.sum()), max_initial_residual_m, dtype=np.float64)
            output[active] = z[keep][active] - sampled[keep][active]
            return output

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
