"""Geometry shared by isolated frame-recovery and validation experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _rotation_angle_degrees(rotation: np.ndarray) -> float:
    cosine = np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def _project_to_rotation(matrix: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(matrix)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(u @ vt)
    return u @ correction @ vt


def _robust_limit(values: np.ndarray, floor: float, ceiling: float) -> float:
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    return min(ceiling, max(floor, median + 3.0 * 1.4826 * mad))


@dataclass(frozen=True)
class SimilarityFit:
    """Similarity mapping source-world coordinates into target-world coordinates."""

    scale: float
    rotation: np.ndarray
    translation: np.ndarray
    inliers: np.ndarray
    center_residuals: np.ndarray
    orientation_residuals_deg: np.ndarray
    center_condition_ratio: float

    def transform_centers(self, centers: np.ndarray) -> np.ndarray:
        centers = np.asarray(centers, dtype=np.float64)
        return self.scale * (centers @ self.rotation.T) + self.translation

    def transform_c2w(self, c2w: np.ndarray) -> np.ndarray:
        poses = np.asarray(c2w, dtype=np.float64)
        single = poses.ndim == 2
        if single:
            poses = poses[None]
        if poses.ndim != 3 or poses.shape[1:] != (4, 4):
            raise ValueError(f"Expected camera-to-world poses with shape (N,4,4), got {poses.shape}")
        transformed = np.repeat(np.eye(4, dtype=np.float64)[None], len(poses), axis=0)
        transformed[:, :3, :3] = self.rotation @ poses[:, :3, :3]
        transformed[:, :3, 3] = self.transform_centers(poses[:, :3, 3])
        return transformed[0] if single else transformed

    def transform_w2c(self, w2c: np.ndarray) -> np.ndarray:
        poses = np.asarray(w2c, dtype=np.float64)
        single = poses.ndim == 2
        if single:
            poses = poses[None]
        if poses.ndim != 3 or poses.shape[1:] != (4, 4):
            raise ValueError(f"Expected world-to-camera poses with shape (N,4,4), got {poses.shape}")
        aligned_c2w = self.transform_c2w(np.linalg.inv(poses))
        aligned_c2w = aligned_c2w[None] if aligned_c2w.ndim == 2 else aligned_c2w
        result = np.linalg.inv(aligned_c2w)
        return result[0] if single else result


def _orientation_rotation(
    source_rotations: np.ndarray,
    target_rotations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    relative = target_rotations @ np.transpose(source_rotations, (0, 2, 1))
    n = len(relative)
    pairwise = np.empty((n, n), dtype=np.float64)
    for index in range(n):
        cosines = (np.einsum("nii->n", relative @ relative[index].T) - 1.0) * 0.5
        pairwise[index] = np.degrees(np.arccos(np.clip(cosines, -1.0, 1.0)))
    seed_index = int(np.argmin(np.median(pairwise, axis=1)))
    seed_residuals = pairwise[seed_index]
    seed_limit = _robust_limit(seed_residuals, floor=3.5, ceiling=10.0)
    inliers = seed_residuals <= seed_limit
    if int(inliers.sum()) < max(3, n // 2):
        inliers = np.argsort(seed_residuals)[:max(3, (n * 4) // 5)]
        mask = np.zeros(n, dtype=bool)
        mask[inliers] = True
        inliers = mask
    rotation = _project_to_rotation(relative[inliers].sum(axis=0))
    residuals = np.array([
        _rotation_angle_degrees(candidate @ rotation.T) for candidate in relative
    ])
    limit = _robust_limit(residuals, floor=3.5, ceiling=10.0)
    inliers = residuals <= limit
    if int(inliers.sum()) >= 3:
        rotation = _project_to_rotation(relative[inliers].sum(axis=0))
        residuals = np.array([
            _rotation_angle_degrees(candidate @ rotation.T) for candidate in relative
        ])
    return rotation, residuals


def _fit_scale_translation(
    rotated_source: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> tuple[float, np.ndarray]:
    source = rotated_source[mask]
    destination = target[mask]
    source_mean = source.mean(axis=0)
    target_mean = destination.mean(axis=0)
    centered_source = source - source_mean
    centered_target = destination - target_mean
    denominator = float(np.einsum("ij,ij->", centered_source, centered_source))
    if denominator <= 1e-12:
        raise ValueError("Anchor camera centers do not constrain a positive scale")
    scale = float(np.einsum("ij,ij->", centered_source, centered_target) / denominator)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Estimated similarity scale is invalid: {scale}")
    return scale, target_mean - scale * source_mean


def fit_similarity(
    source_centers: np.ndarray,
    target_centers: np.ndarray,
    source_rotations: np.ndarray,
    target_rotations: np.ndarray,
    *,
    min_anchors: int = 12,
    min_inliers: int | None = None,
    min_center_condition_ratio: float = 1e-4,
) -> SimilarityFit:
    """Robustly fit Sim(3) using corresponding camera centers and orientations.

    The orientation differences estimate the global rotation. Camera centers then
    determine positive scale and translation. Outlier anchors are rejected using
    robust residual limits in orientation and target-world distance.
    """
    source_centers = np.asarray(source_centers, dtype=np.float64)
    target_centers = np.asarray(target_centers, dtype=np.float64)
    source_rotations = np.asarray(source_rotations, dtype=np.float64)
    target_rotations = np.asarray(target_rotations, dtype=np.float64)
    n = len(source_centers)
    if (source_centers.shape != (n, 3) or target_centers.shape != (n, 3)
            or source_rotations.shape != (n, 3, 3)
            or target_rotations.shape != (n, 3, 3)):
        raise ValueError("Centers must be (N,3) and rotations must be (N,3,3)")
    if n < min_anchors:
        raise ValueError(f"Need at least {min_anchors} shared anchor cameras, got {n}")
    if not all(np.isfinite(x).all() for x in (
            source_centers, target_centers, source_rotations, target_rotations)):
        raise ValueError("Similarity inputs contain non-finite values")

    if min_inliers is None:
        min_inliers = min(min_anchors, 3) if min_anchors <= 4 else max(3, min(min_anchors, int(np.ceil(0.75 * min_anchors))))

    rotation, orientation_residuals = _orientation_rotation(
        source_rotations, target_rotations)
    orientation_limit = _robust_limit(orientation_residuals, floor=3.5, ceiling=10.0)
    orientation_inliers = orientation_residuals <= orientation_limit
    if int(orientation_inliers.sum()) < min_inliers:
        raise ValueError(
            f"Only {int(orientation_inliers.sum())}/{n} anchor orientations agree "
            f"within {orientation_limit:.2f} degrees"
        )

    centered = source_centers[orientation_inliers] - source_centers[orientation_inliers].mean(axis=0)
    eigenvalues = np.maximum(np.linalg.eigvalsh(centered.T @ centered / max(len(centered), 1)), 0.0)
    condition_ratio = float(eigenvalues[-2] / max(eigenvalues[-1], 1e-12))
    if condition_ratio < min_center_condition_ratio:
        raise ValueError(
            f"Anchor camera centers are nearly collinear (condition ratio {condition_ratio:.2e})"
        )

    rotated_source = source_centers @ rotation.T
    extent = float(np.linalg.norm(np.ptp(target_centers, axis=0)))
    center_floor = max(0.02, extent * 0.02)
    inliers = orientation_inliers.copy()
    for _ in range(6):
        scale, translation = _fit_scale_translation(rotated_source, target_centers, inliers)
        residuals = np.linalg.norm(
            scale * rotated_source + translation - target_centers, axis=1)
        center_limit = _robust_limit(residuals[inliers], floor=center_floor, ceiling=max(center_floor, extent * 0.15))
        refined = orientation_inliers & (residuals <= center_limit)
        if int(refined.sum()) < min_inliers:
            raise ValueError(
                f"Only {int(refined.sum())}/{n} anchor centers agree within "
                f"{center_limit:.4f} target-world units"
            )
        if np.array_equal(refined, inliers):
            break
        inliers = refined

    scale, translation = _fit_scale_translation(rotated_source, target_centers, inliers)
    residuals = np.linalg.norm(
        scale * rotated_source + translation - target_centers, axis=1)
    return SimilarityFit(
        scale=scale,
        rotation=rotation,
        translation=translation,
        inliers=inliers,
        center_residuals=residuals,
        orientation_residuals_deg=orientation_residuals,
        center_condition_ratio=condition_ratio,
    )


def fit_colmap_model_alignment(
    reference_model: Path,
    source_model: Path,
    *,
    excluded_names: set[str] | None = None,
    min_anchors: int = 12,
) -> tuple[SimilarityFit, list[str]]:
    """Align a target-free COLMAP model to its frozen reference using shared cameras."""
    from colmap_diagnostics import parse_images_txt

    reference = {Path(name).name: item for name, item in parse_images_txt(reference_model).items()}
    source = {Path(name).name: item for name, item in parse_images_txt(source_model).items()}
    excluded = {Path(name).name for name in (excluded_names or set())}
    leaked = sorted(set(source) & excluded)
    if leaked:
        raise ValueError(f"Target-free anchor model contains held-out images: {leaked[:5]}")
    common = sorted((set(reference) & set(source)) - excluded)
    if len(common) < min_anchors:
        raise ValueError(f"Only {len(common)} shared non-target anchor cameras are available")
    fit = fit_similarity(
        np.asarray([source[name]["t_c2w"] for name in common]),
        np.asarray([reference[name]["t_c2w"] for name in common]),
        np.asarray([source[name]["R_c2w"] for name in common]),
        np.asarray([reference[name]["R_c2w"] for name in common]),
        min_anchors=min_anchors,
    )
    return fit, common
