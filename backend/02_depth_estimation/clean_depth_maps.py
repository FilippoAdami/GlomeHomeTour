#!/usr/bin/env python3
"""Clean depth maps in-place on disk using Sobel Depth Gradient Filtering and GPU PyTorch Free-Space Carving.

Zeroes out invalid pixels directly in the `.npy` depth map files so that:
1. Flying edge pixels at object silhouettes (Sobel depth gradient > max_depth_gradient) are removed.
2. Floating free-space phantom pixels (cross-view epipolar carving violations) are removed via GPU tensor operations.
3. Downstream tools (export_depth_plys.py, surfel initialization, TSDF fusion, etc.) consume clean depth maps.

Usage:
    python 02_depth_estimation/clean_depth_maps.py [--workspace DIR] [--max-depth-gradient 0.15] [--no-freespace]
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import dataclasses
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

_backend_dir = Path(__file__).resolve().parents[1]
if str(_backend_dir) not in sys.path:
    sys.path.insert(0, str(_backend_dir))
from Utilities.pipeline_paths import bootstrap

bootstrap()

from package_loader import CameraIntrinsics, Keyframe
from Utilities.scene_io import load_scene

from initialization import compute_overexposed_mask, estimate_adaptive_depth_ceiling

DEFAULT_WORKSPACE = _backend_dir / "current_scene"
STAGE_DIRNAME = "02_depth_estimation"
_FLIP_YZ = np.diag([1.0, -1.0, -1.0, 1.0])


def clean_single_depth_gradient(
    depth_map: np.ndarray,
    max_depth_gradient: float = 0.15,
) -> tuple[np.ndarray, int]:
    """Zero out pixels with high relative depth gradients (flying edge pixels)."""
    if max_depth_gradient <= 0.0:
        return depth_map, 0

    d = depth_map.copy()
    valid = np.isfinite(d) & (d > 0.1)

    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3) / np.maximum(d, 1e-3)
    gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3) / np.maximum(d, 1e-3)
    grad = np.sqrt(gx**2 + gy**2)

    invalid_grad = valid & (grad > max_depth_gradient)
    n_cleared = int(np.sum(invalid_grad))

    d[invalid_grad] = 0.0
    return d, n_cleared


def clean_saturation_mask(
    depth_map: np.ndarray,
    img_rgb: np.ndarray,
    min_threshold: int = 250,
    max_threshold: int = 255,
    percentile: float = 99.8,
    max_chroma_diff: float = 35.0,
    dilation_radius: int = 1,
) -> tuple[np.ndarray, int]:
    """Zero out overexposed / optical bloom pixels in depth map."""
    sat_mask = compute_overexposed_mask(
        img_rgb,
        min_threshold=min_threshold,
        max_threshold=max_threshold,
        percentile=percentile,
        max_chroma_diff=max_chroma_diff,
        dilation_kernel_size=dilation_radius * 2 + 1 if dilation_radius > 0 else 0,
    )
    if not np.any(sat_mask):
        return depth_map, 0
    d = depth_map.copy()
    invalid = sat_mask & (d > 0.0)
    n_cleared = int(np.sum(invalid))
    d[invalid] = 0.0
    return d, n_cleared


def clean_depth_ceiling(
    depth_map: np.ndarray,
    max_depth_ceiling: float,
) -> tuple[np.ndarray, int]:
    """Zero out depth pixels that exceed the room's adaptive depth ceiling."""
    if max_depth_ceiling <= 0.0 or not np.isfinite(max_depth_ceiling):
        return depth_map, 0
    d = depth_map.copy()
    invalid = (d > max_depth_ceiling) & (d > 0.0)
    n_cleared = int(np.sum(invalid))
    d[invalid] = 0.0
    return d, n_cleared


def clean_depth_discontinuities(
    depth_map: np.ndarray,
    img_rgb: np.ndarray | None,
    max_depth_gradient: float = 0.045,
    min_step_ratio: float = 0.08,
    edge_dilation: int = 2,
    canny_low: int = 30,
    canny_high: int = 80,
) -> tuple[np.ndarray, int]:
    """Sever curved neural interpolation ramps connecting foreground silhouettes to background surfaces.

    Combines:
    1. Relative Depth Gradient severing (||grad(D)|| / D > max_depth_gradient).
    2. RGB Edge-guided boundary correlation with dilation around object silhouettes.
    3. Planar step-ratio safeguard: only cuts where the local 11x11 window contains a true
       foreground-background jump (step_ratio > min_step_ratio), strictly protecting flat walls.
    """
    d = depth_map.copy()
    valid = (d > 0.1) & np.isfinite(d)
    if not np.any(valid):
        return depth_map, 0

    h, w = depth_map.shape[:2]

    # 1. Normalized depth gradient
    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
    rel_grad = np.sqrt(gx**2 + gy**2) / np.maximum(d, 1e-3)

    # 2. Local step ratio in an 11x11 window (safeguard for planar walls)
    ksize = 11
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    d_pos = np.where(valid, d, 999.0).astype(np.float32)
    d_min = cv2.erode(d_pos, kernel)
    d_zero = np.where(valid, d, 0.0).astype(np.float32)
    d_max = cv2.dilate(d_zero, kernel)
    step_ratio = (d_max - d_min) / np.maximum(d_min, 0.1)

    # Ramp detection: elevated gradient strictly within a real step zone
    is_ramp = valid & (rel_grad > max_depth_gradient) & (step_ratio > min_step_ratio)

    # 3. RGB Edge guidance
    if img_rgb is not None:
        if img_rgb.shape[:2] != (h, w):
            img_rgb = cv2.resize(img_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
        edges = cv2.Canny(blurred, canny_low, canny_high)
        dist_edge = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 5)
        # Along RGB contours, cut even milder ramps
        near_edge = dist_edge <= 5.0
        is_ramp |= (valid & near_edge & (rel_grad > (max_depth_gradient * 0.75)) & (step_ratio > (min_step_ratio * 0.75)))

    # Dilate cut along the boundary to completely sever curved webs
    if edge_dilation > 0:
        d_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * edge_dilation + 1, 2 * edge_dilation + 1))
        is_ramp = cv2.dilate(is_ramp.astype(np.uint8), d_kernel) > 0
        # STRICT SAFEGUARD: Never delete points on continuous planar surfaces
        is_ramp &= (step_ratio > (min_step_ratio * 0.75)) & valid

    n_cleared = int(np.sum(is_ramp))
    d[is_ramp] = 0.0
    return d, n_cleared


def clean_grazing_angles(
    depth_map: np.ndarray,
    normals_cam: np.ndarray,
    intrinsics: CameraIntrinsics,
    max_grazing_angle_deg: float = 85.0,
    precomputed_ray_dir: np.ndarray | None = None,
    c2w: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Zero out pixels where camera optical rays strike surface normals at glancing angles.

    Safeguard: Exempt downward-facing normals (ny_world < -0.65 in world coordinates)
    at high elevation (Y_world >= 2.2m) to protect ceilings viewed obliquely from below.
    """
    if max_grazing_angle_deg <= 0.0 or max_grazing_angle_deg >= 90.0:
        return depth_map, 0

    h, w = depth_map.shape[:2]
    normals_cam = np.asarray(normals_cam, dtype=np.float32)
    if normals_cam.shape[:2] != (h, w):
        normals_cam = cv2.resize(normals_cam, (w, h), interpolation=cv2.INTER_NEAREST)

    cos_min = float(np.cos(np.radians(max_grazing_angle_deg)))

    sx = w / float(intrinsics.w) if intrinsics.w > 0 else 1.0
    sy = h / float(intrinsics.h) if intrinsics.h > 0 else 1.0
    fx, fy = float(intrinsics.fl_x) * sx, float(intrinsics.fl_y) * sy
    cx, cy = float(intrinsics.cx) * sx, float(intrinsics.cy) * sy

    if precomputed_ray_dir is not None and precomputed_ray_dir.shape[:2] == (h, w):
        ray_dir = precomputed_ray_dir
    else:
        v_grid, u_grid = np.mgrid[0:h, 0:w].astype(np.float32)
        x_cam = (u_grid - cx) / fx
        y_cam = -(v_grid - cy) / fy
        z_cam = -np.ones((h, w), dtype=np.float32)
        ray_dir = np.stack([x_cam, y_cam, z_cam], axis=-1)
        ray_norm = np.linalg.norm(ray_dir, axis=-1, keepdims=True)
        ray_dir /= np.maximum(ray_norm, 1e-6)

    # In OpenGL camera coordinates, normals point towards camera (+Z).
    # Re-normalize valid normals and skip degenerate zero-normal pixels safely.
    n_norm = np.linalg.norm(normals_cam, axis=-1)
    has_normal = np.isfinite(n_norm) & (n_norm > 0.25)
    normals_unit = np.where(
        has_normal[..., None],
        normals_cam / np.maximum(n_norm[..., None], 1e-6),
        0.0,
    )
    cos_grazing = np.sum(-normals_unit * ray_dir, axis=-1)

    d = depth_map.copy()
    valid = (d > 0.1) & np.isfinite(d)
    invalid = valid & has_normal & (cos_grazing < cos_min)

    # Safeguard: protect ceiling surfaces from glancing ray excision (camera-relative & downward normal)
    if c2w is not None and np.any(invalid):
        R = c2w[:3, :3]
        t = c2w[:3, 3]
        v_grid, u_grid = np.mgrid[0:h, 0:w].astype(np.float32)
        x_c = (u_grid - cx) * d / fx
        y_c = -(v_grid - cy) * d / fy
        z_c = -d
        world_y = R[1, 0] * x_c + R[1, 1] * y_c + R[1, 2] * z_c + t[1]
        norm_world_y = R[1, 0] * normals_cam[..., 0] + R[1, 1] * normals_cam[..., 1] + R[1, 2] * normals_cam[..., 2]
        valid_vals = d[valid]
        med_d = float(np.median(valid_vals)) if valid_vals.size else 2.0
        min_ceiling_offset = max(0.3, 0.25 * med_d)
        is_ceiling = (world_y >= float(t[1]) + min_ceiling_offset) & (norm_world_y < -0.65)
        invalid &= ~is_ceiling

    n_cleared = int(np.sum(invalid))
    d[invalid] = 0.0
    return d, n_cleared


def clean_all_depth_maps(
    depth_maps: list[np.ndarray],
    images: Sequence[np.ndarray] | None,
    c2w_mats: np.ndarray,
    intrinsics: CameraIntrinsics,
    normal_maps: list[np.ndarray] | None = None,
    max_depth_gradient: float = 0.15,
    enable_saturation_mask: bool = True,
    enable_depth_ceiling: bool = True,
    max_grazing_angle_deg: float = 85.0,
    enable_discontinuity_cleaning: bool = True,
    discontinuity_gradient_threshold: float = 0.045,
    enable_freespace_filter: bool = True,
    freespace_margin_m: float = 0.08,
    max_freespace_violations: int = 0,
    enable_depth_alignment: bool = True,
    alignment_margin_m: float = 0.08,
    min_consensus_views: int = 0,
    min_frustum_views: int = 2,
    device: str = "cuda",
    in_place: bool = False,
) -> tuple[list[np.ndarray], dict[str, int | float]]:
    """Clean depth maps end-to-end with all masks applied directly to the single depth maps."""
    cleaned = list(depth_maps) if in_place else [d.copy() for d in depth_maps]
    stats: dict[str, int | float] = {
        "gradient": 0,
        "discontinuity": 0,
        "saturation": 0,
        "ceiling": 0,
        "grazing": 0,
        "freespace": 0,
        "uncorroborated": 0,
        "aligned_pixels": 0,
        "mean_adjustment_m": 0.0,
    }

    # 1. Depth ceiling
    if enable_depth_ceiling and len(cleaned) > 0:
        depth_ceiling = estimate_adaptive_depth_ceiling(cleaned)
        for i in range(len(cleaned)):
            cleaned[i], n_c = clean_depth_ceiling(cleaned[i], depth_ceiling)
            stats["ceiling"] += n_c

    # 2. Saturation masking, Sobel gradients, Grazing angles & Discontinuity severing
    if len(cleaned) > 0:
        h, w = cleaned[0].shape[:2]
        sx = w / float(intrinsics.w) if intrinsics.w > 0 else 1.0
        sy = h / float(intrinsics.h) if intrinsics.h > 0 else 1.0
        fx, fy = float(intrinsics.fl_x) * sx, float(intrinsics.fl_y) * sy
        cx, cy = float(intrinsics.cx) * sx, float(intrinsics.cy) * sy
        v_grid, u_grid = np.mgrid[0:h, 0:w].astype(np.float32)
        x_cam = (u_grid - cx) / fx
        y_cam = -(v_grid - cy) / fy
        z_cam = -np.ones((h, w), dtype=np.float32)
        cached_ray_dir = np.stack([x_cam, y_cam, z_cam], axis=-1)
        ray_norm = np.linalg.norm(cached_ray_dir, axis=-1, keepdims=True)
        cached_ray_dir /= np.maximum(ray_norm, 1e-6)

        def _clean_frame_substep(i: int):
            d = cleaned[i]
            n_s, n_g, n_gr, n_disc = 0, 0, 0, 0
            img_i = images[i] if (images is not None and i < len(images)) else None
            if enable_saturation_mask and img_i is not None:
                d, n_s = clean_saturation_mask(d, img_i)
            if max_depth_gradient > 0.0:
                d, n_g = clean_single_depth_gradient(d, max_depth_gradient=max_depth_gradient)
            norm_i = normal_maps[i] if (normal_maps is not None and i < len(normal_maps)) else None
            if norm_i is not None and max_grazing_angle_deg > 0.0:
                c2w_i = c2w_mats[i] if (c2w_mats is not None and i < len(c2w_mats)) else None
                d, n_gr = clean_grazing_angles(d, norm_i, intrinsics,
                                               max_grazing_angle_deg=max_grazing_angle_deg,
                                               precomputed_ray_dir=cached_ray_dir,
                                               c2w=c2w_i)
            if enable_discontinuity_cleaning:
                d, n_disc = clean_depth_discontinuities(d, img_i, max_depth_gradient=discontinuity_gradient_threshold)
            return i, d, n_s, n_g, n_gr, n_disc

        max_workers = min(8, os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for i, d, n_s, n_g, n_gr, n_disc in pool.map(_clean_frame_substep, range(len(cleaned))):
                cleaned[i] = d
                stats["saturation"] += n_s
                stats["gradient"] += n_g
                stats["grazing"] += n_gr
                stats["discontinuity"] += n_disc

    # 3. Cross-view free space carving & epipolar depth consensus alignment (GPU accelerated)
    if (enable_freespace_filter or enable_depth_alignment or min_consensus_views > 0) and len(cleaned) > 1:
        cleaned, mv_stats = gpu_multiview_depth_refine_and_carve(
            depth_maps=cleaned,
            c2w_mats=c2w_mats,
            intrinsics=intrinsics,
            normal_maps=normal_maps,
            freespace_margin_m=freespace_margin_m,
            max_freespace_violations=max_freespace_violations,
            enable_depth_alignment=enable_depth_alignment,
            alignment_margin_m=alignment_margin_m,
            min_consensus_views=min_consensus_views,
            min_frustum_views=min_frustum_views,
            device=device,
        )
        stats["freespace"] = mv_stats["freespace"]
        stats["uncorroborated"] = mv_stats["uncorroborated"]
        stats["aligned_pixels"] = mv_stats["aligned_pixels"]
        stats["mean_adjustment_m"] = mv_stats["mean_adjustment_m"]

    return cleaned, stats


def gpu_multiview_depth_refine_and_carve(
    depth_maps: list[np.ndarray],
    c2w_mats: np.ndarray,
    intrinsics: CameraIntrinsics,
    normal_maps: Sequence[np.ndarray | None] | None = None,
    max_neighbors: int = 8,
    freespace_margin_m: float = 0.08,
    max_freespace_violations: int = 0,
    enable_depth_alignment: bool = True,
    alignment_margin_m: float = 0.08,
    min_consensus_views: int = 0,
    min_frustum_views: int = 2,
    device: str = "cuda",
    target_indices: Sequence[int] | None = None,
    vram_cache_budget_mb: int = 256,
) -> tuple[list[np.ndarray], dict[str, int | float]]:
    """GPU PyTorch tensor vectorized Cross-View Epipolar Depth Alignment & Free-Space Carving.

    Performs:
    1. Multi-view epipolar ray alignment: aligns individual depth map surfaces to mutual 3D consensus.
    2. Free-space phantom carving: zeroes out pixels violating unobstructed empty space in other views.
    3. Multi-view corroboration filtering: removes isolated floaters seen by >= min_frustum_views with 0 agreeing views.
    """
    if not torch.cuda.is_available() and device == "cuda":
        device = "cpu"

    dev = torch.device(device)
    num_frames = len(depth_maps)
    h, w = depth_maps[0].shape[:2]

    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Scale-agnostic vertical ceiling reference derived from valid depth median on CPU
    step_n = max(1, num_frames // 256)
    step_h = max(1, h // 64)
    step_w = max(1, w // 64)
    sample_chunks: list[np.ndarray] = []
    for d_frame in depth_maps[::step_n]:
        sub = np.asarray(d_frame[::step_h, ::step_w], dtype=np.float32)
        valid_sub = sub[(sub > 0.2) & np.isfinite(sub)]
        if valid_sub.size:
            sample_chunks.append(valid_sub)
    if sample_chunks:
        sample_vals = np.concatenate(sample_chunks)
        if sample_vals.size > 65536:
            sample_vals = sample_vals[::max(1, sample_vals.size // 65536)]
        med_scene_depth = float(np.median(sample_vals))
    else:
        med_scene_depth = 2.0
    sample_chunks.clear()
    min_ceiling_offset = max(0.3, 0.25 * med_scene_depth)
    max_neighbor_dist = max(3.5, 1.4 * med_scene_depth)

    c2w_t = w2c_t = ray_x = ray_y = ray_z = rays_cam = centers = dirs = None
    total_cleared_fs_t = total_cleared_uncorr_t = total_aligned_pixels_t = total_adjustment_mag_t = None
    gpu_cache: OrderedDict[int, torch.Tensor] = OrderedDict()

    try:
        c2w_t = torch.from_numpy(np.asarray(c2w_mats, dtype=np.float32)).to(device=dev, dtype=torch.float32)  # (N, 4, 4)
        w2c_t = torch.linalg.inv(c2w_t)                                         # (N, 4, 4)

        sx = w / float(intrinsics.w) if intrinsics.w > 0 else 1.0
        sy = h / float(intrinsics.h) if intrinsics.h > 0 else 1.0
        fx, fy = float(intrinsics.fl_x) * sx, float(intrinsics.fl_y) * sy
        cx, cy = float(intrinsics.cx) * sx, float(intrinsics.cy) * sy

        v_grid, u_grid = torch.meshgrid(
            torch.arange(h, device=dev, dtype=torch.float32),
            torch.arange(w, device=dev, dtype=torch.float32),
            indexing="ij"
        )
        ray_x = (u_grid - cx) / fx
        ray_y = -(v_grid - cy) / fy
        ray_z = -torch.ones((h, w), device=dev, dtype=torch.float32)
        rays_cam = torch.stack([ray_x, ray_y, ray_z], dim=-1)  # (H, W, 3)

        # Compute neighboring camera indices per frame based on baseline & co-directionality
        centers = c2w_t[:, :3, 3]  # (N, 3)
        dirs = -c2w_t[:, :3, 2]    # (N, 3) viewing direction

        target_set = set(range(num_frames)) if target_indices is None else set(int(idx) for idx in target_indices)

        neighbor_indices_per_frame: dict[int, list[int]] = {}
        for i in sorted(target_set):
            cur_c = centers[i]
            cur_d = dirs[i]
            dists = torch.norm(centers - cur_c, dim=-1)
            cos_ang = torch.sum(dirs * cur_d, dim=-1)

            valid_cand = (torch.arange(num_frames, device=dev) != i) & (cos_ang > 0.1) & (dists < max_neighbor_dist)
            cand_indices = torch.where(valid_cand)[0]

            if len(cand_indices) == 0:
                dists_all = torch.norm(centers - cur_c, dim=-1)
                dists_all[i] = 1e9
                _, top_k = torch.topk(dists_all, k=min(max_neighbors, num_frames - 1), largest=False)
                neighbor_indices_per_frame[i] = top_k.tolist()
            else:
                scores = dists[cand_indices] / torch.clamp(cos_ang[cand_indices], min=0.2)
                if len(cand_indices) > max_neighbors and max_neighbors >= 4:
                    sorted_cands = cand_indices[torch.argsort(scores)].tolist()
                    nonlocal_picks = [j for j in sorted_cands if abs(j - i) > 6][:2]
                    selected = list(nonlocal_picks)
                    for j in sorted_cands:
                        if j not in selected:
                            selected.append(j)
                        if len(selected) >= max_neighbors:
                            break
                    neighbor_indices_per_frame[i] = selected[:max_neighbors]
                else:
                    _, top_k_rel = torch.topk(scores, k=min(max_neighbors, len(cand_indices)), largest=False)
                    neighbor_indices_per_frame[i] = cand_indices[top_k_rel].tolist()

        # Bounded VRAM LRU cache for depth maps (replaces full-scan GPU upload)
        frame_bytes = max(1, h * w * 4)
        budget_bytes = max(64, int(vram_cache_budget_mb)) * 1024 * 1024
        max_cached = max(16, int(max_neighbors) + 4, int(budget_bytes // frame_bytes))

        def _get_gpu_depth(idx: int) -> torch.Tensor:
            tensor = gpu_cache.get(idx)
            if tensor is not None:
                gpu_cache.move_to_end(idx)
                return tensor
            while len(gpu_cache) >= max_cached:
                _, evicted = gpu_cache.popitem(last=False)
                del evicted
            d_cpu = np.ascontiguousarray(depth_maps[idx], dtype=np.float32)
            tensor = torch.from_numpy(d_cpu).to(device=dev, dtype=torch.float32).unsqueeze(0)
            gpu_cache[idx] = tensor
            return tensor

        total_cleared_fs_t = torch.zeros((), device=dev, dtype=torch.int64)
        total_cleared_uncorr_t = torch.zeros((), device=dev, dtype=torch.int64)
        total_aligned_pixels_t = torch.zeros((), device=dev, dtype=torch.int64)
        total_adjustment_mag_t = torch.zeros((), device=dev, dtype=torch.float64)
        cleaned_maps: list[np.ndarray] = [None] * num_frames  # type: ignore[list-item]

        # Process alignment & carving on GPU using a single 2D row-GEMM (ROCm-safe)
        with torch.inference_mode():
            for i in range(num_frames):
                if i not in target_set:
                    cleaned_maps[i] = depth_maps[i]
                    continue

                d_i = _get_gpu_depth(i)[0]  # (H, W)
                valid_i = (d_i > 0.2) & torch.isfinite(d_i)
                if not torch.any(valid_i):
                    cleaned_maps[i] = d_i.cpu().numpy()
                    continue

                neighbors = neighbor_indices_per_frame[i]
                K = len(neighbors)
                if K == 0:
                    cleaned_maps[i] = d_i.cpu().numpy()
                    continue

                # Unproject current frame to OpenGL camera space: +X right, +Y up, -Z fwd
                pts_cam_3 = rays_cam * d_i.unsqueeze(-1)  # (H, W, 3)
                ones = torch.ones_like(d_i).unsqueeze(-1)
                pts_cam_4 = torch.cat([pts_cam_3, ones], dim=-1)  # (H, W, 4)

                # Transform to world space via standard 2D GEMM
                c2w_i = c2w_t[i]
                pts_world_flat = pts_cam_4.reshape(-1, 4) @ c2w_i.T  # (H*W, 4)
                del pts_cam_3, ones, pts_cam_4
                pts_world_y = pts_world_flat[:, 1].reshape(h, w).clone()

                # Single 2D GEMM for all K neighbors: avoids rocBLAS >65536 tiny-BMM bug
                w2c_k = w2c_t[neighbors]  # (K, 4, 4)
                w2c_k_cat = w2c_k.permute(2, 0, 1).reshape(4, K * 4)  # (4, 4*K)
                pts_cam_k = (pts_world_flat @ w2c_k_cat).reshape(h, w, K, 4).permute(2, 0, 1, 3)  # (K, H, W, 4)
                del pts_world_flat, w2c_k_cat

                proj_z = -pts_cam_k[..., 2]  # (K, H, W)
                proj_x = pts_cam_k[..., 0]   # (K, H, W)
                proj_y = pts_cam_k[..., 1]   # (K, H, W)

                in_front = proj_z > 0.2
                denom_z = torch.clamp(proj_z, min=1e-4)
                u_k = fx * (proj_x / denom_z) + cx
                v_k = -fy * (proj_y / denom_z) + cy

                valid_uv = in_front & (u_k >= 2) & (u_k < w - 2) & (v_k >= 2) & (v_k < h - 2)

                u_norm = (2.0 * u_k / (w - 1.0)) - 1.0
                v_norm = (2.0 * v_k / (h - 1.0)) - 1.0
                grid_k = torch.stack([u_norm, v_norm], dim=-1)  # (K, H, W, 2)
                del pts_cam_k, proj_x, proj_y, in_front, denom_z, u_k, v_k, u_norm, v_norm

                # Batched neighbor depth sampling in a single GPU kernel launch
                neighbor_depths = torch.stack([_get_gpu_depth(nb) for nb in neighbors], dim=0)  # (K, 1, H, W)
                obs_d_k = F.grid_sample(
                    neighbor_depths,
                    grid_k,
                    mode="nearest",
                    padding_mode="zeros",
                    align_corners=True,
                ).squeeze(1)  # (K, H, W)
                del neighbor_depths, grid_k

                valid_obs = valid_uv & torch.isfinite(obs_d_k) & (obs_d_k > 0.2)
                del valid_uv
                in_frustum_count = torch.sum(valid_obs.to(torch.int32), dim=0)  # (H, W)

                # Geometric consistency agreement
                tau_agree = alignment_margin_m + 0.03 * proj_z  # (K, H, W)
                diff_d = torch.abs(proj_z - obs_d_k)
                is_agree = valid_obs & valid_i.unsqueeze(0) & (diff_d <= tau_agree)
                consistent_count = torch.sum(is_agree.to(torch.int32), dim=0)  # (H, W)

                # Free-space violation: candidate point strictly in front of surface and not within agreement tolerance
                violation = valid_obs & valid_i.unsqueeze(0) & (~is_agree) & (proj_z < (obs_d_k - freespace_margin_m))
                violations_count = torch.sum(violation.to(torch.int32), dim=0)  # (H, W)
                del violation

                # 1. Exact Epipolar Depth Consensus Alignment along viewing ray
                if enable_depth_alignment:
                    # T_ji = w2c_k @ c2w_i -> proj_z_k = d_i * alpha_k + beta_k
                    T_ji = torch.matmul(w2c_k, c2w_i.unsqueeze(0))  # (K, 4, 4) — only K=8 small matrices
                    R_ji_row2 = T_ji[:, 2, :3]  # (K, 3)
                    t_ji_z = T_ji[:, 2, 3].view(K, 1, 1)  # (K, 1, 1)
                    alpha_k = -(
                        R_ji_row2[:, 0].view(K, 1, 1) * ray_x.unsqueeze(0)
                        + R_ji_row2[:, 1].view(K, 1, 1) * ray_y.unsqueeze(0)
                        + R_ji_row2[:, 2].view(K, 1, 1) * ray_z.unsqueeze(0)
                    )  # (K, H, W)
                    beta_k = -t_ji_z  # (K, 1, 1)
                    epipolar_valid = alpha_k > 0.25
                    d_j_to_i = (obs_d_k - beta_k) / torch.clamp(alpha_k, min=0.25)
                    epipolar_agree = is_agree & epipolar_valid & (d_j_to_i > 0.2) & (
                        torch.abs(d_j_to_i - d_i.unsqueeze(0)) <= tau_agree
                    )

                    cos_views = torch.clamp(torch.sum(dirs[i].unsqueeze(0) * dirs[neighbors], dim=-1), min=0.1, max=1.0).view(K, 1, 1)
                    w_j = cos_views / (1.0 + diff_d / torch.clamp(tau_agree, min=1e-3))  # (K, H, W)

                    w_j_masked = torch.where(epipolar_agree, w_j, torch.zeros_like(w_j))
                    d_j_weighted = w_j_masked * d_j_to_i

                    depth_accum = d_i + torch.sum(d_j_weighted, dim=0)
                    weight_accum = 1.0 + torch.sum(w_j_masked, dim=0)

                    d_aligned = depth_accum / torch.clamp(weight_accum, min=1.0)
                    diff = torch.abs(d_aligned - d_i)
                    aligned_mask = valid_i & (weight_accum > 1.05) & (diff > 1e-4)
                    total_aligned_pixels_t += torch.sum(aligned_mask)
                    total_adjustment_mag_t += torch.sum(torch.where(aligned_mask, diff, torch.zeros_like(diff)).to(torch.float64))
                    d_cur = torch.where(valid_i, d_aligned, d_i)
                    del (
                        T_ji, R_ji_row2, t_ji_z, alpha_k, beta_k, epipolar_valid,
                        d_j_to_i, epipolar_agree, cos_views, w_j, w_j_masked,
                        d_j_weighted, depth_accum, weight_accum, d_aligned, diff,
                        aligned_mask,
                    )
                else:
                    d_cur = d_i
                del tau_agree, diff_d

                # 2. Carve Free-Space Violations (multi-storey & scale-safe camera-relative ceiling safeguard)
                cam_i_y = centers[i, 1]
                is_ceiling = pts_world_y >= (cam_i_y + min_ceiling_offset)
                n_cam_i = normal_maps[i] if (normal_maps is not None and i < len(normal_maps)) else None
                if n_cam_i is not None:
                    n_cam_i = np.asarray(n_cam_i, dtype=np.float32)
                    if n_cam_i.shape[:2] != (h, w):
                        n_cam_i = cv2.resize(n_cam_i, (w, h), interpolation=cv2.INTER_NEAREST)
                    n_cam_t = torch.from_numpy(n_cam_i).to(device=dev)
                    norm_world_y = (
                        c2w_i[1, 0] * n_cam_t[..., 0]
                        + c2w_i[1, 1] * n_cam_t[..., 1]
                        + c2w_i[1, 2] * n_cam_t[..., 2]
                    )
                    is_ceiling = is_ceiling & (norm_world_y < -0.65)
                severe_margin = torch.clamp(0.20 * proj_z, min=0.25)
                severe_violation = valid_obs & valid_i.unsqueeze(0) & (~is_agree) & (proj_z < (obs_d_k - severe_margin))
                severe_viol_count = torch.sum(severe_violation.to(torch.int32), dim=0)
                nonlocal_mask = torch.tensor([abs(nb - i) > 6 for nb in neighbors], device=dev, dtype=torch.bool)
                if torch.any(nonlocal_mask):
                    nonlocal_agree = torch.sum((is_agree & nonlocal_mask.view(K, 1, 1)).to(torch.int32), dim=0)
                    nonlocal_severe = torch.sum((severe_violation & nonlocal_mask.view(K, 1, 1)).to(torch.int32), dim=0)
                    severe_ceiling_contradiction = (severe_viol_count >= 2) & (nonlocal_severe >= 1) & (nonlocal_agree == 0)
                else:
                    severe_ceiling_contradiction = torch.zeros_like(valid_i)
                carve_mask = (
                    ((violations_count > max_freespace_violations) & valid_i & (~is_ceiling))
                    | (valid_i & severe_ceiling_contradiction)
                )
                total_cleared_fs_t += torch.sum(carve_mask)
                d_cur = d_cur.masked_fill(carve_mask, 0.0)

                # 3. Prune Uncorroborated Floaters
                if min_consensus_views > 0:
                    uncorr_mask = valid_i & (in_frustum_count >= min_frustum_views) & (consistent_count < min_consensus_views) & (~is_ceiling)
                    total_cleared_uncorr_t += torch.sum(uncorr_mask)
                    d_cur = d_cur.masked_fill(uncorr_mask, 0.0)

                cleaned_maps[i] = d_cur.cpu().numpy()

                # Periodic VRAM hygiene
                if (i + 1) % 100 == 0 and dev.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()

        total_aligned_pixels = int(total_aligned_pixels_t.item())
        total_adjustment_mag = float(total_adjustment_mag_t.item())
        stats = {
            "freespace": int(total_cleared_fs_t.item()),
            "uncorroborated": int(total_cleared_uncorr_t.item()),
            "aligned_pixels": total_aligned_pixels,
            "mean_adjustment_m": (total_adjustment_mag / max(1, total_aligned_pixels)),
        }
        return cleaned_maps, stats
    finally:
        gpu_cache.clear()
        del (
            c2w_t, w2c_t, ray_x, ray_y, ray_z, rays_cam, centers, dirs,
            total_cleared_fs_t, total_cleared_uncorr_t, total_aligned_pixels_t,
            total_adjustment_mag_t,
        )
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


def clean_recovered_depth_maps(
    recovered_depth_maps: Sequence[np.ndarray],
    recovered_images: Sequence[np.ndarray | None],
    recovered_c2w_gl: np.ndarray,
    recovered_normal_maps: Sequence[np.ndarray | None] | None,
    registered_depth_maps: Sequence[np.ndarray],
    registered_c2w_gl: np.ndarray,
    intrinsics: CameraIntrinsics,
    *,
    max_depth_gradient: float = 0.15,
    enable_saturation_mask: bool = True,
    enable_depth_ceiling: bool = True,
    max_grazing_angle_deg: float = 85.0,
    enable_discontinuity_cleaning: bool = True,
    discontinuity_gradient_threshold: float = 0.045,
    enable_freespace_filter: bool = True,
    freespace_margin_m: float = 0.08,
    max_freespace_violations: int = 0,
    enable_depth_alignment: bool = True,
    alignment_margin_m: float = 0.08,
    device: str = "cuda",
) -> tuple[list[np.ndarray], dict[str, int | float]]:
    """Clean recovered depth maps against immutable registered references."""
    if not recovered_depth_maps:
        return [], {
            "gradient": 0, "discontinuity": 0, "saturation": 0, "ceiling": 0,
            "grazing": 0, "freespace": 0, "uncorroborated": 0,
            "aligned_pixels": 0, "mean_adjustment_m": 0.0,
        }
    cleaned = [np.asarray(d, dtype=np.float32).copy() for d in recovered_depth_maps]
    stats: dict[str, int | float] = {
        "gradient": 0, "discontinuity": 0, "saturation": 0, "ceiling": 0,
        "grazing": 0, "freespace": 0, "uncorroborated": 0,
        "aligned_pixels": 0, "mean_adjustment_m": 0.0,
    }
    if enable_depth_ceiling:
        ref_pool = list(registered_depth_maps) if registered_depth_maps else cleaned
        depth_ceiling = estimate_adaptive_depth_ceiling(ref_pool)
        for idx in range(len(cleaned)):
            cleaned[idx], n_c = clean_depth_ceiling(cleaned[idx], depth_ceiling)
            stats["ceiling"] += n_c

    h, w = cleaned[0].shape[:2]
    sx = w / float(intrinsics.w) if intrinsics.w > 0 else 1.0
    sy = h / float(intrinsics.h) if intrinsics.h > 0 else 1.0
    fx, fy = float(intrinsics.fl_x) * sx, float(intrinsics.fl_y) * sy
    cx, cy = float(intrinsics.cx) * sx, float(intrinsics.cy) * sy
    v_grid, u_grid = np.mgrid[0:h, 0:w].astype(np.float32)
    cached_ray_dir = np.stack([(u_grid - cx) / fx, -(v_grid - cy) / fy, -np.ones((h, w), dtype=np.float32)], axis=-1)
    cached_ray_dir /= np.maximum(np.linalg.norm(cached_ray_dir, axis=-1, keepdims=True), 1e-6)

    for idx in range(len(cleaned)):
        d = cleaned[idx]
        img_i = recovered_images[idx] if idx < len(recovered_images) else None
        if enable_saturation_mask and img_i is not None:
            d, n_s = clean_saturation_mask(d, img_i)
            stats["saturation"] += n_s
        if max_depth_gradient > 0.0:
            d, n_g = clean_single_depth_gradient(d, max_depth_gradient=max_depth_gradient)
            stats["gradient"] += n_g
        if recovered_normal_maps is not None and idx < len(recovered_normal_maps) and recovered_normal_maps[idx] is not None and max_grazing_angle_deg > 0.0:
            c2w_i = recovered_c2w_gl[idx] if idx < len(recovered_c2w_gl) else None
            d, n_gr = clean_grazing_angles(
                d, recovered_normal_maps[idx], intrinsics,
                max_grazing_angle_deg=max_grazing_angle_deg,
                precomputed_ray_dir=cached_ray_dir,
                c2w=c2w_i,
            )
            stats["grazing"] += n_gr
        if enable_discontinuity_cleaning:
            d, n_disc = clean_depth_discontinuities(d, img_i, max_depth_gradient=discontinuity_gradient_threshold)
            stats["discontinuity"] += n_disc
        cleaned[idx] = d

    if (enable_freespace_filter or enable_depth_alignment) and len(registered_depth_maps) > 0:
        n_rec = len(cleaned)
        combined_depths = cleaned + [np.asarray(d, dtype=np.float32) for d in registered_depth_maps]
        combined_c2w = np.concatenate([
            np.asarray(recovered_c2w_gl, dtype=np.float32),
            np.asarray(registered_c2w_gl, dtype=np.float32),
        ], axis=0)
        combined_normals: list[np.ndarray | None] | None = None
        if recovered_normal_maps is not None:
            combined_normals = list(recovered_normal_maps) + [None] * len(registered_depth_maps)
        refined, mv_stats = gpu_multiview_depth_refine_and_carve(
            depth_maps=combined_depths,
            c2w_mats=combined_c2w,
            intrinsics=intrinsics,
            normal_maps=combined_normals,
            freespace_margin_m=freespace_margin_m,
            max_freespace_violations=max_freespace_violations,
            enable_depth_alignment=enable_depth_alignment,
            alignment_margin_m=alignment_margin_m,
            min_consensus_views=0,
            device=device,
            target_indices=list(range(n_rec)),
        )
        cleaned = refined[:n_rec]
        stats["freespace"] = mv_stats["freespace"]
        stats["aligned_pixels"] = mv_stats["aligned_pixels"]
        stats["mean_adjustment_m"] = mv_stats["mean_adjustment_m"]

    return cleaned, stats


def gpu_free_space_carve(
    depth_maps: list[np.ndarray],
    c2w_mats: np.ndarray,
    intrinsics: CameraIntrinsics,
    max_neighbors: int = 8,
    freespace_margin_m: float = 0.08,
    max_freespace_violations: int = 0,
    device: str = "cuda",
) -> tuple[list[np.ndarray], int]:
    """Compatibility wrapper calling gpu_multiview_depth_refine_and_carve without depth alignment."""
    cleaned, stats = gpu_multiview_depth_refine_and_carve(
        depth_maps=depth_maps,
        c2w_mats=c2w_mats,
        intrinsics=intrinsics,
        max_neighbors=max_neighbors,
        freespace_margin_m=freespace_margin_m,
        max_freespace_violations=max_freespace_violations,
        enable_depth_alignment=False,
        device=device,
    )
    return cleaned, int(stats["freespace"])


def clean_depth_maps_in_place(
    workspace: Path,
    max_depth_gradient: float = 0.15,
    enable_saturation_mask: bool = True,
    enable_depth_ceiling: bool = True,
    max_grazing_angle_deg: float = 85.0,
    enable_discontinuity_cleaning: bool = True,
    discontinuity_gradient_threshold: float = 0.045,
    enable_freespace_filter: bool = True,
    max_freespace_violations: int = 0,
    freespace_margin_m: float = 0.08,
    enable_depth_alignment: bool = True,
    alignment_margin_m: float = 0.08,
    min_consensus_views: int = 0,
    min_frustum_views: int = 2,
) -> None:
    ws = Path(workspace).resolve()
    depth_dir = ws / STAGE_DIRNAME / "depth"
    if not depth_dir.exists():
        depth_dir = ws / "depth"

    maps_dir = depth_dir / "depth_maps"
    normals_dir = depth_dir / "normal_maps"
    if not maps_dir.is_dir():
        raise FileNotFoundError(f"Depth maps directory not found at: {maps_dir}")

    poses_path = depth_dir / "poses_da3.npz"
    if not poses_path.is_file():
        raise FileNotFoundError(f"Camera poses file not found at: {poses_path}")

    poses_data = np.load(poses_path)
    w2c = poses_data["w2c"]
    pose_names = [str(n) for n in poses_data["names"]]

    # Load scene intrinsics and keyframes
    scene = load_scene(ws)
    c2w_gl = np.stack([np.linalg.inv(p.astype(np.float64)) @ _FLIP_YZ for p in w2c])

    npy_paths = []
    depth_maps = []
    images = []
    normal_maps = []

    images_dir = ws / "images"

    for i, n in enumerate(pose_names):
        stem = Path(n).stem
        p = maps_dir / f"{stem}.npy"
        if not p.is_file():
            continue
        depth_maps.append(np.load(p).astype(np.float32))
        npy_paths.append(p)

        # Load RGB image if available
        img_path = images_dir / f"{stem}.jpg"
        if not img_path.is_file():
            img_path = images_dir / n
        if img_path.is_file():
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is not None:
                images.append(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            else:
                images.append(None)
        else:
            images.append(None)

        # Load Normal map if available
        norm_path = normals_dir / f"{stem}.npy"
        if norm_path.is_file():
            normal_maps.append(np.load(norm_path).astype(np.float32))
        else:
            normal_maps.append(None)

    num_frames = len(depth_maps)
    print(f"[GPU Clean Depth Maps] Loaded {num_frames} depth maps from {maps_dir}.")

    t0 = time.time()
    device_name = "cuda" if torch.cuda.is_available() else "cpu"

    cleaned_maps, stats = clean_all_depth_maps(
        depth_maps=depth_maps,
        images=images if any(im is not None for im in images) else None,
        c2w_mats=c2w_gl,
        intrinsics=scene.intrinsics,
        normal_maps=normal_maps if any(nm is not None for nm in normal_maps) else None,
        max_depth_gradient=max_depth_gradient,
        enable_saturation_mask=enable_saturation_mask,
        enable_depth_ceiling=enable_depth_ceiling,
        max_grazing_angle_deg=max_grazing_angle_deg,
        enable_discontinuity_cleaning=enable_discontinuity_cleaning,
        discontinuity_gradient_threshold=discontinuity_gradient_threshold,
        enable_freespace_filter=enable_freespace_filter,
        freespace_margin_m=freespace_margin_m,
        max_freespace_violations=max_freespace_violations,
        enable_depth_alignment=enable_depth_alignment,
        alignment_margin_m=alignment_margin_m,
        min_consensus_views=min_consensus_views,
        min_frustum_views=min_frustum_views,
        device=device_name,
    )

    t_elapsed = time.time() - t0
    print(f"[GPU Clean Depth Maps] Overwriting {len(npy_paths)} .npy files on disk...")
    for path, dmap in zip(npy_paths, cleaned_maps):
        np.save(path, dmap.astype(np.float16))

    print(
        f"[GPU Clean Depth Maps] Success in {t_elapsed:.2f}s across {num_frames} keyframes:\n"
        f"  - Saturation/Bloom pixels cleared: {int(stats['saturation']):,}\n"
        f"  - Depth ceiling outliers cleared: {int(stats['ceiling']):,}\n"
        f"  - Edge-gradient flying pixels cleared: {int(stats['gradient']):,}\n"
        f"  - Discontinuity ramp pixels cleared: {int(stats['discontinuity']):,}\n"
        f"  - Grazing angle pixels cleared: {int(stats['grazing']):,}\n"
        f"  - Free-space phantom pixels cleared: {int(stats['freespace']):,}\n"
        f"  - Uncorroborated floater pixels cleared: {int(stats['uncorroborated']):,}\n"
        f"  - Aligned pixels fused: {int(stats['aligned_pixels']):,} (mean adj: {stats['mean_adjustment_m']*100:.2f} cm)"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--workspace", default=str(DEFAULT_WORKSPACE), help="Path to workspace directory")
    parser.add_argument("--max-depth-gradient", type=float, default=0.15, help="Max relative depth gradient threshold (default: 0.15)")
    parser.add_argument("--no-saturation-mask", action="store_true", help="Disable dynamic saturation/bloom masking")
    parser.add_argument("--no-depth-ceiling", action="store_true", help="Disable adaptive depth ceiling clipping")
    parser.add_argument("--max-grazing-angle", type=float, default=85.0, help="Max grazing angle threshold in degrees (default: 85.0)")
    parser.add_argument("--no-discontinuity-cleaning", action="store_true", help="Disable depth discontinuity edge ramp cleaning")
    parser.add_argument("--discontinuity-gradient", type=float, default=0.045, help="Discontinuity relative gradient threshold (default: 0.045)")
    parser.add_argument("--no-freespace", action="store_true", help="Disable cross-view free-space carving")
    parser.add_argument("--no-depth-alignment", action="store_true", help="Disable continuous multi-view epipolar depth alignment")
    parser.add_argument("--alignment-margin", type=float, default=0.08, help="Geometric tolerance in meters for cross-view alignment")
    parser.add_argument("--min-consensus-views", type=int, default=0, help="Minimum number of agreeing views required when point is in >= 2 frustums")
    args = parser.parse_args(argv)

    clean_depth_maps_in_place(
        workspace=Path(args.workspace),
        max_depth_gradient=args.max_depth_gradient,
        enable_saturation_mask=not args.no_saturation_mask,
        enable_depth_ceiling=not args.no_depth_ceiling,
        max_grazing_angle_deg=args.max_grazing_angle,
        enable_discontinuity_cleaning=not args.no_discontinuity_cleaning,
        discontinuity_gradient_threshold=args.discontinuity_gradient,
        enable_freespace_filter=not args.no_freespace,
        freespace_margin_m=args.alignment_margin,
        enable_depth_alignment=not args.no_depth_alignment,
        alignment_margin_m=args.alignment_margin,
        min_consensus_views=args.min_consensus_views,
    )


if __name__ == "__main__":
    main()
