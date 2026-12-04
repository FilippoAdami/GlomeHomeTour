"""Global window-graph alignment and local dense depth alignment with fixed poses.

This module works on DA3's individual sliding-window predictions before they
are blended, keeping COLMAP poses and intrinsics authoritative:

1. ``solve_global_window_graph`` couples all sliding windows jointly via a
   sparse Huber-IRLS system over COLMAP tracks, dense 3-frame inter-window
   overlaps, spatial loop-closure pairs, and a multiplicative-dominant prior.
2. ``align_window_predictions`` verifies and refines each window prediction
   against overlapping co-visible frames using a continuous pure-scale solver
   first (zero projective warping), falling back to a tightly bounded radial
   shift only when needed, across a 2-pass clean-reference loop. Agreeing
   overlapping window predictions are retained for confidence-weighted fusion,
   while frames failing every overlapping candidate are fail-closed rejected.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch


def _scale_trials() -> list[float]:
    """Try the unmodified prediction, then expand outwards from it."""
    trials = [1.0]
    for tenth in range(1, 6):
        trials.extend((round(1.0 + 0.1 * tenth, 1), round(1.0 - 0.1 * tenth, 1)))
    return trials


def _robust_median(values: np.ndarray) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    centre = float(np.median(values))
    mad = float(np.median(np.abs(values - centre)))
    if mad > 0:
        values = values[np.abs(values - centre) <= 3.0 * 1.4826 * mad]
    return float(np.median(values)) if len(values) else centre


def _reference_maps(chunks: Sequence[Sequence[tuple[int, np.ndarray | None]]], n_frames: int) -> list[np.ndarray | None]:
    """Median the raw overlapping predictions to obtain comparison-only maps."""
    maps: list[list[np.ndarray]] = [[] for _ in range(n_frames)]
    for chunk in chunks:
        for global_index, depth in chunk:
            if depth is not None:
                maps[global_index].append(np.asarray(depth, dtype=np.float32))
    result: list[np.ndarray | None] = []
    for predictions in maps:
        if not predictions:
            result.append(None)
            continue
        shape = predictions[0].shape
        if any(prediction.ndim != 2 or prediction.shape != shape for prediction in predictions):
            raise ValueError("all predictions for one frame must be same-shaped 2D maps")
        if len(predictions) == 1:
            reference = predictions[0]
        elif len(predictions) == 2:
            reference = (predictions[0] + predictions[1]) * 0.5
        else:
            reference = np.median(np.stack(predictions), axis=0)
        result.append(np.asarray(reference, dtype=np.float16))
    return result


def _sample_grid(shape: tuple[int, int], stride: int) -> tuple[np.ndarray, np.ndarray]:
    height, width = shape
    start = max(0, stride // 2)
    v, u = np.mgrid[start:height:stride, start:width:stride]
    return u.ravel().astype(np.float64), v.ravel().astype(np.float64)


def _candidate_partners(
    index: int,
    c2w: np.ndarray,
    available: Sequence[np.ndarray | None],
    limit: int,
    *,
    anchored_indices: set[int] | None = None,
    nonlocal_gap: int = 6,
) -> list[int]:
    centre = c2w[index, :3, 3]
    distances = np.linalg.norm(c2w[:, :3, 3] - centre, axis=1)
    direction = c2w[index, :3, 2]
    directions = c2w[:, :3, 2]
    direction_cosines = directions @ direction / np.maximum(
        np.linalg.norm(directions, axis=1) * np.linalg.norm(direction), 1e-12)
    candidates = [j for j, depth in enumerate(available)
                  if j != index and depth is not None and distances[j] > 1e-8]
    overlapping = [j for j in candidates if direction_cosines[j] >= 0.2]
    ranked = sorted(overlapping, key=lambda j: float(distances[j] / direction_cosines[j]))
    if len(ranked) < limit:
        ranked.extend(j for j in sorted(candidates, key=lambda j: float(distances[j])) if j not in ranked)
    if limit >= 4 and len(ranked) > limit:
        diverse_pool = overlapping if overlapping else ranked
        diverse = [
            j for j in diverse_pool
            if abs(j - index) > nonlocal_gap or (anchored_indices is not None and j in anchored_indices)
        ][:2]
        selected = list(diverse)
        for j in ranked:
            if j not in selected:
                selected.append(j)
            if len(selected) >= limit:
                break
        return selected[:limit]
    return ranked[:max(1, limit)]


def _apply_scale_and_radial_shift(
    depth: np.ndarray, scale: float, shift_m: float, intrinsics: np.ndarray,
    min_valid_depth: float = 0.05,
) -> np.ndarray:
    """Scale valid camera-Z depth, then move valid pixels along their rays."""
    depth_f = np.asarray(depth, dtype=np.float32)
    valid = np.isfinite(depth_f) & (depth_f > 0.0)
    if not np.any(valid):
        return depth_f.copy()
    if abs(shift_m) < 1e-9:
        out = np.zeros_like(depth_f, dtype=np.float32)
        out[valid] = np.maximum(depth_f[valid] * float(scale), min_valid_depth)
        return out
    height, width = depth_f.shape
    fx, fy, cx, cy = (float(intrinsics[0, 0]), float(intrinsics[1, 1]),
                      float(intrinsics[0, 2]), float(intrinsics[1, 2]))
    v, u = np.mgrid[0:height, 0:width]
    ray_length = np.sqrt(((u - cx) / fx) ** 2 + ((v - cy) / fy) ** 2 + 1.0).astype(np.float32)
    out = np.zeros_like(depth_f, dtype=np.float32)
    out[valid] = np.maximum(float(scale) * depth_f[valid] + float(shift_m) / ray_length[valid], min_valid_depth)
    return out


def _evaluate_trial(
    depth: np.ndarray,
    scale: float,
    source: int,
    partners: Sequence[int],
    references: Sequence[np.ndarray | None],
    w2c: np.ndarray,
    c2w: np.ndarray,
    intrinsics: np.ndarray,
    sample_stride: int,
    min_pixels: int,
    *,
    shift_override: float | None = None,
) -> dict[str, Any] | None:
    """Fit and score one source-camera radial shift (or score a fixed shift) for one scale."""
    height, width = depth.shape
    K_i = intrinsics[source]
    fx, fy, cx, cy = K_i[0, 0], K_i[1, 1], K_i[0, 2], K_i[1, 2]
    if fx <= 0 or fy <= 0:
        raise ValueError("intrinsics must have positive focal lengths")
    u, v = _sample_grid((height, width), sample_stride)
    raw = depth[v.astype(int), u.astype(int)].astype(np.float64)
    valid = np.isfinite(raw) & (raw > 0)
    if int(valid.sum()) < min_pixels:
        return None
    u, v, raw = u[valid], v[valid], raw[valid] * scale
    rays_camera = np.column_stack(((u - cx) / fx, (v - cy) / fy, np.ones_like(u)))
    ray_world = rays_camera @ c2w[source, :3, :3].T
    ray_length = np.linalg.norm(ray_world, axis=1)
    ray_unit_world = ray_world / np.maximum(ray_length[:, None], 1e-12)
    origin = c2w[source, :3, 3]

    if shift_override is None:
        initial_supports: list[int] = []
        shift_samples = []
        for partner in partners:
            reference = references[partner]
            if reference is None or reference.shape != depth.shape:
                continue
            K_j = intrinsics[partner]
            points = origin + ray_world * raw[:, None]
            target = points @ w2c[partner, :3, :3].T + w2c[partner, :3, 3]
            target_z = target[:, 2]
            projected_u = K_j[0, 0] * target[:, 0] / np.maximum(target_z, 1e-9) + K_j[0, 2]
            projected_v = K_j[1, 1] * target[:, 1] / np.maximum(target_z, 1e-9) + K_j[1, 2]
            inside = ((target_z > 0) & (projected_u >= 0) & (projected_u < width - 1) &
                      (projected_v >= 0) & (projected_v < height - 1))
            if int(inside.sum()) < min_pixels:
                continue
            uu = np.round(projected_u[inside]).astype(int)
            vv = np.round(projected_v[inside]).astype(int)
            observed = reference[vv, uu].astype(np.float64)
            z = target_z[inside]
            visible = np.isfinite(observed) & (observed > 0) & (observed >= 0.25 * z) & (observed <= 4.0 * z)
            if int(visible.sum()) < min_pixels:
                continue
            indices = np.flatnonzero(inside)[visible]
            coefficient = ray_unit_world[indices] @ w2c[partner, 2, :3]
            usable = np.abs(coefficient) > 0.05
            if int(usable.sum()) < min_pixels:
                continue
            shift_samples.append((observed[visible][usable] - z[visible][usable]) / coefficient[usable])
            initial_supports.append(int(usable.sum()))

        if not initial_supports:
            return None
        shift = _robust_median(np.concatenate(shift_samples))
        if shift is None:
            return None
        max_shift = max(1e-6, 0.5 * float(np.median(raw * ray_length)))
        if abs(shift) > max_shift:
            return {"support": int(sum(initial_supports)), "partners": len(initial_supports),
                    "residual": None, "shift": float(shift)}
    else:
        shift = float(shift_override)

    residuals, supports = [], []
    for partner in partners:
        reference = references[partner]
        if reference is None or reference.shape != depth.shape:
            continue
        K_j = intrinsics[partner]
        points = origin + ray_world * raw[:, None] + ray_unit_world * shift
        target = points @ w2c[partner, :3, :3].T + w2c[partner, :3, 3]
        z = target[:, 2]
        pu = K_j[0, 0] * target[:, 0] / np.maximum(z, 1e-9) + K_j[0, 2]
        pv = K_j[1, 1] * target[:, 1] / np.maximum(z, 1e-9) + K_j[1, 2]
        inside = (z > 0) & (pu >= 0) & (pu < width - 1) & (pv >= 0) & (pv < height - 1)
        if int(inside.sum()) < min_pixels:
            continue
        observed = reference[np.round(pv[inside]).astype(int), np.round(pu[inside]).astype(int)].astype(np.float64)
        z_visible = z[inside]
        visible = np.isfinite(observed) & (observed > 0) & (observed >= 0.5 * z_visible) & (observed <= 2.0 * z_visible)
        if int(visible.sum()) < min_pixels:
            continue
        relative = np.abs(observed[visible] - z_visible[visible]) / np.maximum(observed[visible], z_visible[visible])
        residuals.append(relative)
        supports.append(int(visible.sum()))
    if not residuals:
        return None
    residual = _robust_median(np.concatenate(residuals))
    if residual is None:
        return None
    return {"support": int(sum(supports)), "partners": len(supports),
            "residual": float(residual), "shift": float(shift)}


def _compute_window_telemetry(
    windows: Sequence[tuple[int, int]],
    w2c: np.ndarray,
    colmap_tracks: dict[int, tuple[np.ndarray, np.ndarray]] | None,
) -> list[dict[str, Any]]:
    """Compute baseline spread and track conditioning telemetry per window (P10)."""
    c2w = np.linalg.inv(w2c)
    telemetry: list[dict[str, Any]] = []
    for w_idx, (start, end) in enumerate(windows):
        centers = c2w[start:end, :3, 3]
        if len(centers) >= 2:
            diffs = centers[:, None, :] - centers[None, :, :]
            dists = np.linalg.norm(diffs, axis=-1)
            upper = dists[np.triu_indices(len(centers), k=1)]
            baseline_max = float(np.max(upper)) if upper.size else 0.0
            baseline_med = float(np.median(upper)) if upper.size else 0.0
        else:
            baseline_max = baseline_med = 0.0
        track_count = 0
        z_vals = []
        if colmap_tracks:
            for g in range(start, end):
                tr = colmap_tracks.get(g)
                if tr is not None:
                    track_count += len(tr[1])
                    z_vals.append(tr[1])
        z_span = float(np.ptp(np.concatenate(z_vals))) if z_vals else 0.0
        weight = float(np.clip(0.35 + baseline_max * 0.5, 0.35, 1.0))
        telemetry.append({
            "window": w_idx,
            "start": int(start),
            "end": int(end),
            "baseline_max_m": round(baseline_max, 4),
            "baseline_median_m": round(baseline_med, 4),
            "track_count": int(track_count),
            "track_depth_span_m": round(z_span, 4),
            "conditioning_weight": round(weight, 4),
        })
    return telemetry


def solve_global_window_graph(
    windows: Sequence[tuple[int, int]],
    chunks: Sequence[Sequence[np.ndarray | None]],
    w2c: np.ndarray,
    intrinsics: np.ndarray,
    *,
    conf_chunks: Sequence[Sequence[np.ndarray | None]] | None = None,
    colmap_tracks: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    track_image_size: tuple[int, int] | None = None,
    sample_stride: int = 24,
    max_loop_neighbors: int = 3,
    n_irls_iters: int = 6,
    output_dtype: Any = np.float32,
    in_place: bool = False,
) -> tuple[list[list[np.ndarray | None]], dict[str, Any]]:
    """Jointly solve per-window (s_w, t_w) via sparse Huber IRLS across 6/3 overlaps & tracks.

    Couples every window using:
    - COLMAP triangulated track depth constraints (when available),
    - dense shared-frame overlap constraints across consecutive windows (3-frame overlap),
    - spatial loop-closure reprojection constraints between non-adjacent overlapping windows,
    - a strong shift-zero prior so multiplicative scale carries DA3 scale jumps.
    """
    n_windows = len(windows)
    telemetry = _compute_window_telemetry(windows, w2c, colmap_tracks)
    if n_windows <= 1:
        return [
            [None if d is None else np.asarray(d, dtype=output_dtype).copy() for d in chunk]
            for chunk in chunks
        ], {
            "enabled": False,
            "reason": "single_window",
            "windows": telemetry,
            "scales": [1.0] * n_windows,
            "shifts": [0.0] * n_windows,
        }

    c2w = np.linalg.inv(w2c)
    has_tracks = bool(colmap_tracks and any(len(v[1]) > 0 for v in colmap_tracks.values()))

    # Estimate characteristic depth scale for tolerances and shift bounds
    depth_samples = []
    for chunk in chunks:
        for d in chunk:
            if d is not None:
                sub = d[::16, ::16]
                v = sub[np.isfinite(sub) & (sub > 0.15)]
                if v.size:
                    depth_samples.append(v)
    if colmap_tracks:
        track_zs = np.concatenate([v[1] for v in colmap_tracks.values() if len(v[1]) > 0])
        med_depth = float(np.median(track_zs)) if track_zs.size else 2.0
    elif depth_samples:
        med_depth = float(np.median(np.concatenate(depth_samples)))
    else:
        med_depth = 2.0
    med_depth = max(0.3, med_depth)
    max_shift = min(0.08, 0.05 * med_depth)

    rows_i: list[np.ndarray] = []
    cols_i: list[np.ndarray] = []
    vals_f: list[np.ndarray] = []
    rhs_f: list[np.ndarray] = []
    weights_f: list[np.ndarray] = []
    row_cursor = 0

    def _add_equations(r_idx: np.ndarray, c_idx: np.ndarray, v: np.ndarray, b: np.ndarray, w: np.ndarray):
        nonlocal row_cursor
        n_new = len(b)
        if n_new == 0:
            return
        rows_i.append(r_idx + row_cursor)
        cols_i.append(c_idx)
        vals_f.append(v)
        rhs_f.append(b)
        weights_f.append(w)
        row_cursor += n_new

    track_constraints = 0
    overlap_constraints = 0
    loop_constraints = 0
    window_tracks: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    narrow_shift_windows: list[int] = []

    # 1. COLMAP track constraints per window (normalized by 1/sqrt(m_win))
    if has_tracks and colmap_tracks is not None:
        for w_idx, ((start, end), chunk) in enumerate(zip(windows, chunks)):
            w_cond = telemetry[w_idx]["conditioning_weight"]
            win_d_list: list[np.ndarray] = []
            win_z_list: list[np.ndarray] = []
            for l_idx, d in enumerate(chunk):
                if d is None:
                    continue
                g_idx = start + l_idx
                tr = colmap_tracks.get(g_idx)
                if tr is None:
                    continue
                uv, z_gt = tr
                h, w_img = d.shape[:2]
                if track_image_size is not None:
                    sx = w_img / max(float(track_image_size[0]), 1.0)
                    sy = h / max(float(track_image_size[1]), 1.0)
                else:
                    sx = sy = 1.0
                uu = np.clip(np.round(uv[:, 0] * sx).astype(int), 0, w_img - 1)
                vv = np.clip(np.round(uv[:, 1] * sy).astype(int), 0, h - 1)
                d_s = d[vv, uu].astype(np.float64)
                ok = np.isfinite(d_s) & (d_s > 0.15) & np.isfinite(z_gt) & (z_gt > 0.15)
                if not np.any(ok):
                    continue
                win_d_list.append(d_s[ok])
                win_z_list.append(z_gt[ok].astype(np.float64))
            if not win_d_list:
                continue
            d_ok = np.concatenate(win_d_list)
            z_ok = np.concatenate(win_z_list)
            window_tracks[w_idx] = (d_ok, z_ok)
            m = len(d_ok)
            r = np.repeat(np.arange(m, dtype=np.int64), 2)
            c = np.empty(2 * m, dtype=np.int64)
            c[0::2] = 2 * w_idx
            c[1::2] = 2 * w_idx + 1
            v = np.empty(2 * m, dtype=np.float64)
            v[0::2] = d_ok
            v[1::2] = 1.0
            wt = (4.0 * w_cond / max(1.0, np.sqrt(m))) / np.maximum(0.5, z_ok)
            _add_equations(r, c, v, z_ok, wt)
            track_constraints += m
            med_z_win = float(np.median(z_ok))
            z_span_win = float(np.ptp(z_ok))
            if z_span_win < 0.30 * max(med_z_win, 0.5):
                narrow_shift_windows.append(w_idx)

    # Map global frame -> list of (window_idx, local_idx, depth_map, conf_map)
    by_frame: dict[int, list[tuple[int, int, np.ndarray, np.ndarray | None]]] = {}
    for w_idx, ((start, end), chunk) in enumerate(zip(windows, chunks)):
        c_chunk = conf_chunks[w_idx] if conf_chunks is not None else None
        for l_idx, d in enumerate(chunk):
            if d is None:
                continue
            g_idx = start + l_idx
            conf = c_chunk[l_idx] if (c_chunk is not None and l_idx < len(c_chunk)) else None
            by_frame.setdefault(g_idx, []).append((w_idx, l_idx, d, conf))

    # 2. Dense shared-frame overlap constraints (every adjacent 6/3 pair shares 3 frames!)
    for g_idx, entries in by_frame.items():
        if len(entries) < 2:
            continue
        for a_i in range(len(entries)):
            w1, _, d1, c1 = entries[a_i]
            h, w_img = d1.shape[:2]
            stride = max(4, min(sample_stride, max(h, w_img) // 10))
            ug, vg = _sample_grid((h, w_img), stride)
            ui, vi = ug.astype(int), vg.astype(int)
            v1 = d1[vi, ui].astype(np.float64)
            for b_i in range(a_i + 1, len(entries)):
                w2, _, d2, c2 = entries[b_i]
                if d2.shape != d1.shape:
                    continue
                v2 = d2[vi, ui].astype(np.float64)
                ok = np.isfinite(v1) & np.isfinite(v2) & (v1 > 0.15) & (v2 > 0.15)
                if int(np.sum(ok)) < 8:
                    continue
                d1_ok, d2_ok = v1[ok], v2[ok]
                m = len(d1_ok)
                r = np.repeat(np.arange(m, dtype=np.int64), 4)
                c = np.tile(np.array([2 * w1, 2 * w1 + 1, 2 * w2, 2 * w2 + 1], dtype=np.int64), m)
                v = np.empty(4 * m, dtype=np.float64)
                v[0::4] = d1_ok
                v[1::4] = 1.0
                v[2::4] = -d2_ok
                v[3::4] = -1.0
                b = np.zeros(m, dtype=np.float64)
                conf_wt = np.ones(m, dtype=np.float64)
                if c1 is not None and c1.shape == d1.shape:
                    conf_wt *= np.clip(c1[vi, ui][ok], 0.1, 2.0)
                if c2 is not None and c2.shape == d2.shape:
                    conf_wt *= np.clip(c2[vi, ui][ok], 0.1, 2.0)
                w_pair = np.sqrt(telemetry[w1]["conditioning_weight"] * telemetry[w2]["conditioning_weight"])
                wt = (2.5 * w_pair / max(1.0, np.sqrt(m))) * conf_wt / np.maximum(0.5, 0.5 * (d1_ok + d2_ok))
                _add_equations(r, c, v, b, wt)
                overlap_constraints += m

    # 3. Spatial loop-closure window edges (non-adjacent windows with nearby co-directional views)
    mid_frames = [(start + end) // 2 for start, end in windows]
    mid_centers = np.asarray([c2w[m, :3, 3] for m in mid_frames], dtype=np.float64)
    mid_dirs = np.asarray([c2w[m, :3, 2] for m in mid_frames], dtype=np.float64)
    mid_dirs /= np.maximum(np.linalg.norm(mid_dirs, axis=1, keepdims=True), 1e-12)
    max_loop_dist = max(2.5, 1.2 * med_depth)

    for w1 in range(n_windows):
        g1 = mid_frames[w1]
        l1 = g1 - windows[w1][0]
        d1 = chunks[w1][l1] if l1 < len(chunks[w1]) else None
        if d1 is None:
            continue
        dists = np.linalg.norm(mid_centers - mid_centers[w1], axis=1)
        cos_ang = mid_dirs @ mid_dirs[w1]
        cands = [
            (float(dists[w2] / max(cos_ang[w2], 0.2)), w2)
            for w2 in range(w1 + 2, n_windows)
            if dists[w2] < max_loop_dist and cos_ang[w2] >= 0.45
        ]
        if not cands:
            continue
        cands.sort(key=lambda x: x[0])
        h, w_img = d1.shape[:2]
        stride = max(6, min(32, max(h, w_img) // 8))
        ug, vg = _sample_grid((h, w_img), stride)
        ui, vi = ug.astype(int), vg.astype(int)
        d1_s = d1[vi, ui].astype(np.float64)
        ok1 = np.isfinite(d1_s) & (d1_s > 0.2)
        if int(np.sum(ok1)) < 16:
            continue
        K1 = intrinsics[g1]
        rays1 = np.column_stack(((ug[ok1] - K1[0, 2]) / K1[0, 0], (vg[ok1] - K1[1, 2]) / K1[1, 1], np.ones(int(np.sum(ok1)))))
        d1_v = d1_s[ok1]

        added_loops = 0
        for _, w2 in cands:
            if added_loops >= max_loop_neighbors:
                break
            g2 = mid_frames[w2]
            l2 = g2 - windows[w2][0]
            d2 = chunks[w2][l2] if l2 < len(chunks[w2]) else None
            if d2 is None or d2.shape != d1.shape:
                continue
            T_21 = w2c[g2] @ c2w[g1]
            R_21 = T_21[:3, :3]
            t_21 = T_21[:3, 3]
            rot_rays = rays1 @ R_21.T
            alpha = rot_rays[:, 2]
            beta = t_21[2]
            pts_cam2 = rot_rays * d1_v[:, None] + t_21[None, :]
            z2_proj = pts_cam2[:, 2]
            K2 = intrinsics[g2]
            u2 = K2[0, 0] * pts_cam2[:, 0] / np.maximum(z2_proj, 1e-6) + K2[0, 2]
            v2 = K2[1, 1] * pts_cam2[:, 1] / np.maximum(z2_proj, 1e-6) + K2[1, 2]
            inside = (z2_proj > 0.2) & (alpha > 0.25) & (u2 >= 1) & (u2 < w_img - 1) & (v2 >= 1) & (v2 < h - 1)
            if int(np.sum(inside)) < 16:
                continue
            obs2 = d2[np.round(v2[inside]).astype(int), np.round(u2[inside]).astype(int)].astype(np.float64)
            z_p = z2_proj[inside]
            vis = np.isfinite(obs2) & (obs2 > 0.2) & (obs2 >= 0.4 * z_p) & (obs2 <= 2.5 * z_p)
            if int(np.sum(vis)) < 16:
                continue
            a_ok = alpha[inside][vis]
            d1_ok = d1_v[inside][vis]
            d2_ok = obs2[vis]
            m = len(d1_ok)
            # (-alpha * d1) * s1 + (-alpha) * t1 + d2 * s2 + 1 * t2 = beta
            r = np.repeat(np.arange(m, dtype=np.int64), 4)
            c = np.tile(np.array([2 * w1, 2 * w1 + 1, 2 * w2, 2 * w2 + 1], dtype=np.int64), m)
            v = np.empty(4 * m, dtype=np.float64)
            v[0::4] = -a_ok * d1_ok
            v[1::4] = -a_ok
            v[2::4] = d2_ok
            v[3::4] = 1.0
            b = np.full(m, beta, dtype=np.float64)
            wt = (1.2 / max(1.0, np.sqrt(m))) / np.maximum(0.5, d2_ok)
            _add_equations(r, c, v, b, wt)
            loop_constraints += m
            added_loops += 1

    # 4. Priors: strong shift-zero prior (plus hard lock on narrow depth spans) + soft scale prior
    shift_prior_w = 6.0 if has_tracks else 5.0
    scale_prior_w = 0.05 if has_tracks else 0.50
    narrow_set = set(narrow_shift_windows)
    for w_idx in range(n_windows):
        w_shift = 100.0 if w_idx in narrow_set else shift_prior_w
        _add_equations(
            np.array([0, 1], dtype=np.int64),
            np.array([2 * w_idx, 2 * w_idx + 1], dtype=np.int64),
            np.array([1.0, 1.0], dtype=np.float64),
            np.array([1.0, 0.0], dtype=np.float64),
            np.array([scale_prior_w, w_shift], dtype=np.float64),
        )

    n_prior_rows = 2 * n_windows

    A = sp.csr_matrix(
        (np.concatenate(vals_f), (np.concatenate(rows_i), np.concatenate(cols_i))),
        shape=(row_cursor, 2 * n_windows),
    )
    b_vec = np.concatenate(rhs_f)
    base_w = np.concatenate(weights_f)

    x = np.empty(2 * n_windows, dtype=np.float64)
    x[0::2] = 1.0
    x[1::2] = 0.0
    huber_delta = 0.08 * max(1.0, med_depth / 2.5)
    n_data_rows = row_cursor - n_prior_rows

    for it in range(max(1, n_irls_iters)):
        if it == 0:
            w_eff = base_w
        else:
            resid = np.abs(A @ x - b_vec)
            huber = np.where(resid[:n_data_rows] <= huber_delta, 1.0, huber_delta / np.maximum(resid[:n_data_rows], 1e-9))
            w_eff = base_w.copy()
            w_eff[:n_data_rows] *= np.sqrt(huber)
        Aw = A.multiply(w_eff[:, None])
        bw = b_vec * w_eff
        AtA = (Aw.T @ Aw).tocsc()
        Atb = Aw.T @ bw
        try:
            x_new = spla.spsolve(AtA, Atb)
        except Exception:
            x_new = spla.lsqr(Aw, bw)[0]
        if not np.isfinite(x_new).all():
            break
        x_new[0::2] = np.clip(x_new[0::2], 0.1, 10.0)
        x_new[1::2] = np.clip(x_new[1::2], -max_shift, max_shift)
        if np.max(np.abs(x_new - x)) < 1e-4:
            x = x_new
            break
        x = x_new

    scales = [float(x[2 * w_idx]) for w_idx in range(n_windows)]
    shifts = [float(x[2 * w_idx + 1]) for w_idx in range(n_windows)]

    # Non-degradation safeguard: never worsen an already-accurate window vs COLMAP tracks
    reverted_windows: list[int] = []
    for w_idx, (win_d, win_z) in window_tracks.items():
        if len(win_d) < 12:
            continue
        med_z_w = float(np.median(win_z))
        raw_mad = float(np.median(np.abs(win_d - win_z)))
        new_mad = float(np.median(np.abs(scales[w_idx] * win_d + shifts[w_idx] - win_z)))
        if raw_mad <= max(0.06, 0.03 * med_z_w) and new_mad > max(raw_mad + 0.015, raw_mad * 1.35):
            scales[w_idx] = 1.0
            shifts[w_idx] = 0.0
            reverted_windows.append(w_idx)

    aligned_chunks: list[list[np.ndarray | None]] = []
    for w_idx, chunk in enumerate(chunks):
        s_w, t_w = scales[w_idx], shifts[w_idx]
        can_clear = in_place and isinstance(chunk, list)
        aligned_chunk: list[np.ndarray | None] = []
        for l_idx, d in enumerate(chunk):
            if d is None:
                aligned_chunk.append(None)
                continue
            d_arr = np.asarray(d, dtype=np.float32)
            valid = np.isfinite(d_arr) & (d_arr > 0.0)
            out = np.zeros_like(d_arr, dtype=np.float32)
            out[valid] = np.maximum(d_arr[valid] * s_w + t_w, 0.05)
            aligned_chunk.append(out.astype(output_dtype, copy=False))
            if can_clear:
                chunk[l_idx] = None
        aligned_chunks.append(aligned_chunk)

    return aligned_chunks, {
        "enabled": True,
        "has_colmap_tracks": has_tracks,
        "track_constraints": int(track_constraints),
        "overlap_constraints": int(overlap_constraints),
        "loop_constraints": int(loop_constraints),
        "reverted_windows": reverted_windows,
        "scales": [round(s, 5) for s in scales],
        "shifts": [round(t, 5) for t in shifts],
        "windows": telemetry,
    }


def _solve_continuous_candidate(
    depth: np.ndarray,
    source: int,
    partners: Sequence[int],
    references: Sequence[np.ndarray | None],
    w2c: np.ndarray,
    c2w: np.ndarray,
    intrinsics: np.ndarray,
    sample_stride: int,
    min_pixels: int,
    min_partners: int,
    max_shift_cap: float,
    *,
    use_gpu: bool = False,
    frame_track: tuple[np.ndarray, np.ndarray] | None = None,
    track_image_size: tuple[int, int] | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Evaluate unmodified, continuous pure-scale, and tightly bounded shifted fit."""
    height, width = depth.shape
    K_i = intrinsics[source]
    fx, fy, cx, cy = float(K_i[0, 0]), float(K_i[1, 1]), float(K_i[0, 2]), float(K_i[1, 2])
    if fx <= 0 or fy <= 0:
        raise ValueError("intrinsics must have positive focal lengths")

    u, v = _sample_grid((height, width), sample_stride)
    raw = depth[v.astype(int), u.astype(int)].astype(np.float64)
    valid = np.isfinite(raw) & (raw > 0)
    if int(valid.sum()) < min_pixels:
        return None, [{"scale": 1.0, "shift": 0.0, "status": "insufficient_overlap"}]
    u, v, raw = u[valid], v[valid], raw[valid]
    rays_cam = np.column_stack(((u - cx) / fx, (v - cy) / fy, np.ones_like(u)))
    ray_world = rays_cam @ c2w[source, :3, :3].T
    ray_length = np.linalg.norm(ray_world, axis=1)
    ray_unit_world = ray_world / np.maximum(ray_length[:, None], 1e-12)
    origin = c2w[source, :3, 3]

    # COLMAP track consistency oracle: prevents corrupted neighbors from hijacking clean frames
    has_track_oracle = False
    s_track: float | None = None
    d_tr_ok = z_tr_ok = ray_len_tr_ok = np.empty(0, dtype=np.float64)
    med_z_tr = 2.0
    init_err_tr = init_rel_tr = 0.0
    if frame_track is not None:
        uv_t, z_gt_t = frame_track
        if track_image_size is not None:
            sx_t = width / max(float(track_image_size[0]), 1.0)
            sy_t = height / max(float(track_image_size[1]), 1.0)
        else:
            sx_t = sy_t = 1.0
        uu_t = np.clip(np.round(uv_t[:, 0] * sx_t).astype(int), 0, width - 1)
        vv_t = np.clip(np.round(uv_t[:, 1] * sy_t).astype(int), 0, height - 1)
        d_tr = depth[vv_t, uu_t].astype(np.float64)
        ok_tr = np.isfinite(d_tr) & (d_tr > 0.15) & np.isfinite(z_gt_t) & (z_gt_t > 0.15)
        if int(np.sum(ok_tr)) >= 12:
            d_tr_ok = d_tr[ok_tr]
            z_tr_ok = z_gt_t[ok_tr].astype(np.float64)
            u_sc = uv_t[ok_tr, 0] * sx_t
            v_sc = uv_t[ok_tr, 1] * sy_t
            rays_tr = np.column_stack(((u_sc - cx) / fx, (v_sc - cy) / fy, np.ones(len(d_tr_ok))))
            ray_len_tr_ok = np.linalg.norm(rays_tr @ c2w[source, :3, :3].T, axis=1)
            med_z_tr = float(np.median(z_tr_ok))
            s_track = float(np.median(z_tr_ok / d_tr_ok))
            has_track_oracle = True

    def _track_metrics(scale_val: float, shift_val: float) -> tuple[float, float]:
        pred_z = np.maximum(
            d_tr_ok * float(scale_val) + float(shift_val) / np.maximum(ray_len_tr_ok, 1e-6),
            0.05,
        )
        err = float(np.median(np.abs(pred_z - z_tr_ok)))
        rel = float(abs(float(np.median(pred_z / np.maximum(z_tr_ok, 1e-6))) - 1.0))
        return err, rel

    if has_track_oracle:
        init_err_tr, init_rel_tr = _track_metrics(1.0, 0.0)

    def _track_ok(scale_val: float, shift_val: float) -> tuple[bool, float | None]:
        if not has_track_oracle:
            return True, None
        err, rel = _track_metrics(scale_val, shift_val)
        if err > max(0.08, 0.04 * med_z_tr) or rel > 0.08:
            return False, err
        if init_err_tr <= 0.05 and (
            err > max(0.06, 0.03 * med_z_tr, init_err_tr + 0.02)
            or rel > max(0.06, init_rel_tr + 0.02)
        ):
            return False, err
        return True, err

    usable_partners = [p for p in partners if references[p] is not None and references[p].shape == depth.shape]
    if len(usable_partners) < min_partners:
        return None, [{"scale": 1.0, "shift": 0.0, "status": "insufficient_overlap"}]

    # Project & score helper (GPU-batched when available, NumPy otherwise)
    if use_gpu and torch.cuda.is_available():
        dev = torch.device("cuda")
        ref_stack = torch.from_numpy(np.stack([references[p].astype(np.float32) for p in usable_partners])).to(dev)
        w2c_p = torch.from_numpy(w2c[usable_partners].astype(np.float32)).to(dev)
        K_p = torch.from_numpy(intrinsics[usable_partners].astype(np.float32)).to(dev)
        origin_t = torch.from_numpy(origin.astype(np.float32)).to(dev)
        ray_w_t = torch.from_numpy(ray_world.astype(np.float32)).to(dev)
        ray_u_t = torch.from_numpy(ray_unit_world.astype(np.float32)).to(dev)
        raw_t = torch.from_numpy(raw.astype(np.float32)).to(dev)
        P = len(usable_partners)
        M = len(raw)

        def _score_and_collect(scale_val: float, shift_val: float):
            with torch.inference_mode():
                pts = origin_t + ray_w_t * (raw_t[:, None] * float(scale_val)) + ray_u_t * float(shift_val)
                pts_h = torch.cat([pts, torch.ones((M, 1), device=dev, dtype=torch.float32)], dim=-1)
                w2c_cat = w2c_p.permute(2, 0, 1).reshape(4, P * 4)
                tgt = (pts_h @ w2c_cat).reshape(M, P, 4).permute(1, 0, 2)  # (P, M, 4)
                pz = tgt[..., 2]
                pu = K_p[:, 0, 0:1] * tgt[..., 0] / torch.clamp(pz, min=1e-9) + K_p[:, 0, 2:3]
                pv = K_p[:, 1, 1:2] * tgt[..., 1] / torch.clamp(pz, min=1e-9) + K_p[:, 1, 2:3]
                inside = (pz > 0) & (pu >= 0) & (pu < width - 1) & (pv >= 0) & (pv < height - 1)
                uu = torch.clamp(torch.round(pu).long(), 0, width - 1)
                vv = torch.clamp(torch.round(pv).long(), 0, height - 1)
                p_idx = torch.arange(P, device=dev)[:, None].expand_as(uu)
                obs = ref_stack[p_idx, vv, uu]
                vis = inside & torch.isfinite(obs) & (obs > 0) & (obs >= 0.15 * pz) & (obs <= 6.0 * pz)
                counts = torch.sum(vis, dim=1).cpu().numpy()
                vis_np = vis.cpu().numpy()
                obs_np = obs.cpu().numpy()
                pz_np = pz.cpu().numpy()
            return counts, vis_np, obs_np, pz_np
    else:
        def _score_and_collect(scale_val: float, shift_val: float):
            P = len(usable_partners)
            M = len(raw)
            pts = origin + ray_world * (raw[:, None] * float(scale_val)) + ray_unit_world * float(shift_val)
            vis_np = np.zeros((P, M), dtype=bool)
            obs_np = np.zeros((P, M), dtype=np.float64)
            pz_np = np.zeros((P, M), dtype=np.float64)
            counts = np.zeros(P, dtype=np.int64)
            for pi, partner in enumerate(usable_partners):
                reference = references[partner]
                K_j = intrinsics[partner]
                tgt = pts @ w2c[partner, :3, :3].T + w2c[partner, :3, 3]
                pz = tgt[:, 2]
                pu = K_j[0, 0] * tgt[:, 0] / np.maximum(pz, 1e-9) + K_j[0, 2]
                pv = K_j[1, 1] * tgt[:, 1] / np.maximum(pz, 1e-9) + K_j[1, 2]
                inside = (pz > 0) & (pu >= 0) & (pu < width - 1) & (pv >= 0) & (pv < height - 1)
                if int(inside.sum()) < min_pixels:
                    continue
                obs = np.zeros(M, dtype=np.float64)
                obs[inside] = reference[np.round(pv[inside]).astype(int), np.round(pu[inside]).astype(int)].astype(np.float64)
                vis = inside & np.isfinite(obs) & (obs > 0) & (obs >= 0.15 * pz) & (obs <= 6.0 * pz)
                counts[pi] = int(vis.sum())
                vis_np[pi] = vis
                obs_np[pi] = obs
                pz_np[pi] = pz
            return counts, vis_np, obs_np, pz_np

    def _eval_fixed(scale_val: float, shift_val: float) -> tuple[dict[str, Any] | None, float | None]:
        counts, vis_np, obs_np, pz_np = _score_and_collect(scale_val, shift_val)
        residuals, supports = [], []
        scale_estimates = []
        for pi, partner in enumerate(usable_partners):
            if counts[pi] < min_pixels:
                continue
            vmask = vis_np[pi]
            obs = obs_np[pi, vmask]
            pz = pz_np[pi, vmask]
            # Tight mutual visibility for final scoring
            tight = (obs >= 0.5 * pz) & (obs <= 2.0 * pz)
            if int(tight.sum()) < min_pixels:
                # Still gather wide-range scale estimate for continuous convergence
                alpha_r = (ray_world[vmask] @ w2c[partner, 2, :3])
                beta_r = float((origin @ w2c[partner, 2, :3]) + w2c[partner, 2, 3])
                denom = alpha_r * raw[vmask]
                good_a = np.abs(denom) > 0.05
                if np.any(good_a):
                    s_pix = (obs[good_a] - beta_r) / denom[good_a]
                    s_pix = s_pix[(s_pix > 0.1) & (s_pix < 10.0)]
                    if s_pix.size:
                        scale_estimates.append(s_pix)
                continue
            rel = np.abs(obs[tight] - pz[tight]) / np.maximum(obs[tight], pz[tight])
            residuals.append(rel)
            supports.append(int(tight.sum()))
            alpha_r = (ray_world[vmask] @ w2c[partner, 2, :3])
            beta_r = float((origin @ w2c[partner, 2, :3]) + w2c[partner, 2, 3])
            denom = alpha_r * raw[vmask]
            good_a = np.abs(denom) > 0.05
            if np.any(good_a):
                s_pix = (obs[good_a] - beta_r) / denom[good_a]
                s_pix = s_pix[(s_pix > 0.1) & (s_pix < 10.0)]
                if s_pix.size:
                    scale_estimates.append(s_pix)

        next_s = _robust_median(np.concatenate(scale_estimates)) if scale_estimates else None
        if len(supports) < min_partners or not residuals:
            return None, next_s
        res = _robust_median(np.concatenate(residuals))
        if res is None:
            return None, next_s
        return {
            "scale": float(scale_val),
            "shift": float(shift_val),
            "residual": float(res),
            "support": int(sum(supports)),
            "partners": len(supports),
        }, next_s

    trials: list[dict[str, Any]] = []
    # Bound unanchored scale search to prevent self-reinforcing collapse (e.g. 0.27x)
    s_lo, s_hi = (0.1, 10.0) if has_track_oracle else (0.50, 2.00)

    def _register_trial(cand: dict[str, Any] | None, current_best: dict[str, Any] | None, *, require_margin: float = 0.0) -> dict[str, Any] | None:
        if cand is None:
            return current_best
        ok_tr, err_tr = _track_ok(cand["scale"], cand["shift"])
        in_bounds = bool(s_lo <= cand["scale"] <= s_hi)
        cand["track_consistent"] = bool(ok_tr)
        cand["scale_bounded"] = in_bounds
        if err_tr is not None:
            cand["track_err_m"] = round(err_tr, 4)
        trials.append(cand)
        if ok_tr and in_bounds and (current_best is None or cand["residual"] + require_margin < current_best["residual"]):
            return cand
        return current_best

    try:
        # 1. Evaluate unmodified (scale=1.0, shift=0.0) and direct track-scale hypothesis
        res_id, s_est = _eval_fixed(1.0, 0.0)
        best = _register_trial(res_id, None)
        if s_track is not None and 0.2 <= s_track <= 5.0 and abs(s_track - 1.0) > 0.01:
            res_tr, _ = _eval_fixed(s_track, 0.0)
            best = _register_trial(res_tr, best)

        # 2. Continuous pure-scale fixed-point iteration (3 steps, bounded on unanchored frames)
        if best is None or best["residual"] > 0.02:
            if s_track is not None and 0.2 <= s_track <= 5.0 and (best is None or init_err_tr > 0.05):
                cur_s = float(np.clip(s_track, s_lo, s_hi))
            else:
                cur_s = float(np.clip(s_est if s_est is not None else 1.0, s_lo, s_hi))
            for _ in range(3):
                res_s, next_s = _eval_fixed(cur_s, 0.0)
                best = _register_trial(res_s, best)
                if next_s is None:
                    break
                next_clamped = float(np.clip(next_s, s_lo, s_hi))
                if abs(next_clamped - cur_s) < 1e-3:
                    break
                cur_s = next_clamped

        # 3. Tightly bounded radial shift ONLY if pure scale still exceeds 3% residual
        if best is None or best["residual"] > 0.03:
            s_anchor = best["scale"] if best is not None else (
                float(np.clip(s_track, s_lo, s_hi)) if s_track is not None else float(np.clip(s_est if s_est is not None else 1.0, s_lo, s_hi))
            )
            counts, vis_np, obs_np, pz_np = _score_and_collect(s_anchor, 0.0)
            shift_samples = []
            for pi, partner in enumerate(usable_partners):
                if counts[pi] < min_pixels:
                    continue
                vmask = vis_np[pi]
                coeff = ray_unit_world[vmask] @ w2c[partner, 2, :3]
                usable = np.abs(coeff) > 0.05
                if int(usable.sum()) < min_pixels:
                    continue
                shift_samples.append((obs_np[pi, vmask][usable] - pz_np[pi, vmask][usable]) / coeff[usable])
            if shift_samples:
                raw_shift = _robust_median(np.concatenate(shift_samples))
                if raw_shift is not None:
                    bounded_shift = float(np.clip(raw_shift, -max_shift_cap, max_shift_cap))
                    if abs(bounded_shift) > 1e-3:
                        res_sh, _ = _eval_fixed(s_anchor, bounded_shift)
                        best = _register_trial(res_sh, best, require_margin=0.01)
    finally:
        if use_gpu and torch.cuda.is_available():
            del ref_stack, w2c_p, K_p, origin_t, ray_w_t, ray_u_t, raw_t

    if best is None and trials:
        # Sufficient overlap existed, but every candidate failed the COLMAP track oracle -> fail closed
        return {
            "scale": float(trials[0]["scale"]),
            "shift": float(trials[0]["shift"]),
            "residual": 1.0,
            "support": int(trials[0].get("support", 0)),
            "partners": int(trials[0].get("partners", 0)),
            "track_consistent": False,
        }, trials

    return best, trials


def align_window_predictions(
    windows: Sequence[tuple[int, int]],
    chunks: Sequence[Sequence[np.ndarray | None]],
    names: Sequence[str],
    w2c: np.ndarray,
    intrinsics: np.ndarray,
    *,
    sample_stride: int = 32,
    max_neighbors: int = 6,
    min_pixels: int = 300,
    min_partners: int = 2,
    max_relative_residual: float = 0.08,
    max_soft_relative_residual: float = 0.12,
    conf_chunks: Sequence[Sequence[np.ndarray | None]] | None = None,
    colmap_tracks: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    track_image_size: tuple[int, int] | None = None,
    enable_global_window_graph: bool = True,
    device: str = "auto",
    output_dtype: Any = np.float32,
    consume_inputs: bool = False,
) -> tuple[list[list[np.ndarray | None]], dict[str, Any]]:
    """Globally align overlapping windows, then verify/refine each prediction per frame.

    Agreeing overlapping window predictions for a frame are both retained in ``output``
    for confidence-weighted blending. A candidate with insufficient co-visible evidence
    remains available unchanged as ``unverified``. A frame is ``depth_rejected`` (all
    candidates nulled) whenever its candidates had enough overlap to evaluate and every
    one failed the soft residual gate.
    """
    n_frames = len(names)
    if len(windows) != len(chunks) or n_frames == 0:
        raise ValueError("windows, chunks, and names must describe a non-empty common sequence")
    if sample_stride < 1 or max_neighbors < 1 or min_pixels < 1 or min_partners < 1:
        raise ValueError("alignment sampling and support limits must be positive")
    w2c = np.asarray(w2c, dtype=np.float64)
    if w2c.shape != (n_frames, 4, 4):
        raise ValueError("w2c must have shape (len(names), 4, 4)")
    K = np.asarray(intrinsics, dtype=np.float64)
    if K.shape == (3, 3):
        K = np.broadcast_to(K, (n_frames, 3, 3))
    if K.shape != (n_frames, 3, 3):
        raise ValueError("intrinsics must have shape (3, 3) or (len(names), 3, 3)")

    use_gpu = (device == "cuda") or (device == "auto" and torch.cuda.is_available())

    # Validate chunk shapes without upcasting float16 predictions to float32 upfront
    raw_chunks: list[list[np.ndarray | None]] = []
    can_consume_outer = bool(consume_inputs and isinstance(chunks, list))
    for w_idx, ((start, end), chunk) in enumerate(zip(windows, chunks)):
        if not (0 <= start < end <= n_frames) or len(chunk) != end - start:
            raise ValueError("each chunk must match its declared [start, end) window")
        converted: list[np.ndarray | None] = []
        for depth in chunk:
            if depth is None:
                array = None
            elif isinstance(depth, np.ndarray) and depth.dtype in (np.float16, np.float32):
                array = depth
            else:
                array = np.asarray(depth, dtype=np.float32)
            if array is not None and (array.ndim != 2 or not np.isfinite(array).all()):
                raise ValueError("depth predictions must be finite 2D arrays or None")
            converted.append(array)
        raw_chunks.append(converted)
        if can_consume_outer:
            chunks[w_idx] = []

    if enable_global_window_graph and len(windows) > 1:
        working_chunks, graph_report = solve_global_window_graph(
            windows, raw_chunks, w2c, K,
            conf_chunks=conf_chunks,
            colmap_tracks=colmap_tracks,
            track_image_size=track_image_size,
            output_dtype=output_dtype,
            in_place=consume_inputs,
        )
        raw_chunks.clear()
    else:
        working_chunks = raw_chunks
        graph_report = {"enabled": False, "reason": "disabled_or_single_window"}

    indexed_chunks: list[list[tuple[int, np.ndarray | None]]] = []
    candidates: list[list[tuple[int, int, np.ndarray]]] = [[] for _ in range(n_frames)]
    for window_index, ((start, end), chunk) in enumerate(zip(windows, working_chunks)):
        indexed = []
        for local_index, array in enumerate(chunk):
            frame = start + local_index
            indexed.append((frame, array))
            if array is not None:
                candidates[frame].append((window_index, local_index, array))
        indexed_chunks.append(indexed)
    working_chunks.clear()

    # Characteristic scene depth for bounded radial shift cap
    med_samples = []
    for frame_cands in candidates:
        if frame_cands:
            sub = frame_cands[0][2][::16, ::16]
            v = sub[np.isfinite(sub) & (sub > 0.1)]
            if v.size:
                med_samples.append(v)
    med_scene_depth = float(np.median(np.concatenate(med_samples))) if med_samples else 2.0
    max_shift_cap = max(0.05, min(0.15 * max(1.0, med_scene_depth / 2.5), 0.08 * med_scene_depth))

    references = _reference_maps(indexed_chunks, n_frames)
    indexed_chunks.clear()
    c2w = np.linalg.inv(w2c)
    output: list[list[np.ndarray | None]] = [[None for _ in range(end - start)] for start, end in windows]
    frame_report: dict[str, Any] = {}
    window_report: list[dict[str, Any]] = [
        {"window": i, "start": start, "end": end, "candidates": []}
        for i, (start, end) in enumerate(windows)
    ]

    anchored_indices: set[int] | None = (
        {int(idx) for idx, tr in colmap_tracks.items() if len(tr[1]) >= 12}
        if colmap_tracks is not None else None
    )

    def _run_frame_pass(frame_indices: Sequence[int], refs: Sequence[np.ndarray | None]):
        pass_results: dict[int, dict[str, Any]] = {}
        for frame in frame_indices:
            frame_candidates = candidates[frame]
            partners = _candidate_partners(
                frame, c2w, refs, max_neighbors,
                anchored_indices=anchored_indices,
            )
            accepted: list[tuple[tuple[float, float, float], int, int, np.ndarray, dict[str, Any]]] = []
            soft_accepted: list[tuple[tuple[float, float, float], int, int, np.ndarray, dict[str, Any]]] = []
            unverified: list[tuple[int, int, np.ndarray]] = []
            cand_reports = []
            for window_index, local_index, depth in frame_candidates:
                best, trials = _solve_continuous_candidate(
                    depth, frame, partners, refs, w2c, c2w, K,
                    sample_stride, min_pixels, min_partners, max_shift_cap,
                    use_gpu=use_gpu,
                    frame_track=colmap_tracks.get(frame) if colmap_tracks is not None else None,
                    track_image_size=track_image_size,
                )
                if best is None:
                    unverified.append((window_index, local_index, depth))
                    formatted_trials = [{"scale": t["scale"], "status": "insufficient_overlap"} for t in trials]
                else:
                    formatted_trials = []
                    for t in trials:
                        soft_scale_ok = (t.get("track_err_m") is not None) or (0.75 <= t["scale"] <= 1.35)
                        if not t.get("track_consistent", True):
                            status_str = "track_inconsistent"
                        elif not t.get("scale_bounded", True):
                            status_str = "scale_drift_rejected"
                        elif t["residual"] <= max_relative_residual:
                            status_str = "accepted"
                        elif t["residual"] <= max_soft_relative_residual:
                            status_str = "soft_accepted" if soft_scale_ok else "scale_drift_rejected"
                        else:
                            status_str = "residual_too_high"
                        formatted_trials.append({**t, "status": status_str})
                    soft_scale_ok = (best.get("track_err_m") is not None) or (0.75 <= best["scale"] <= 1.35)
                    if best.get("track_consistent", True) and best.get("scale_bounded", True):
                        key = (best["residual"], abs(best["shift"]), abs(best["scale"] - 1.0))
                        if best["residual"] <= max_relative_residual:
                            accepted.append((key, window_index, local_index, depth, best))
                        elif best["residual"] <= max_soft_relative_residual and soft_scale_ok:
                            soft_accepted.append((key, window_index, local_index, depth, best))
                cand_reports.append({"window": window_index, "local_index": local_index, "trials": formatted_trials})
            pass_results[frame] = {
                "accepted": accepted,
                "soft_accepted": soft_accepted,
                "unverified": unverified,
                "cand_reports": cand_reports,
            }
        return pass_results

    # Pass 1 across all frames
    pass1 = _run_frame_pass(range(n_frames), references)
    references.clear()

    # Pass 2: rebuild clean references from Pass-1 accepted/soft_accepted frames and re-check remaining
    clean_refs: list[np.ndarray | None] = [None] * n_frames
    recheck_frames: list[int] = []
    for frame in range(n_frames):
        res1 = pass1[frame]
        pool = res1["accepted"] or res1["soft_accepted"]
        if pool:
            _, _, _, sel_d, info = min(pool, key=lambda item: item[0])
            clean_refs[frame] = _apply_scale_and_radial_shift(
                sel_d, info["scale"], info["shift"], K[frame]).astype(np.float16)
        if not res1["accepted"]:
            recheck_frames.append(frame)

    if recheck_frames and sum(r is not None for r in clean_refs) >= min_partners:
        pass2 = _run_frame_pass(recheck_frames, clean_refs)
        for frame in recheck_frames:
            res2 = pass2[frame]
            # Keep Pass 2 only if it improved acceptance over Pass 1
            if res2["accepted"] or (res2["soft_accepted"] and not pass1[frame]["soft_accepted"]):
                pass1[frame] = res2
    clean_refs.clear()

    rejected: list[str] = []
    for frame in range(n_frames):
        name = str(names[frame])
        res = pass1.pop(frame)
        accepted = res["accepted"]
        soft_accepted = res["soft_accepted"]
        unverified = res["unverified"]
        cand_reports = res["cand_reports"]
        frame_cand_count = len(candidates[frame])
        candidates[frame].clear()
        for cr in cand_reports:
            window_report[cr["window"]]["candidates"].append({
                "frame": name, "local_index": cr["local_index"], "trials": cr["trials"],
            })

        pool = accepted if accepted else soft_accepted
        if pool:
            is_soft = not bool(accepted)
            pool_sorted = sorted(pool, key=lambda item: item[0])
            _, best_w, best_l, best_d, best_info = pool_sorted[0]
            best_corrected = _apply_scale_and_radial_shift(
                best_d, best_info["scale"], best_info["shift"], K[frame])
            output[best_w][best_l] = best_corrected.astype(output_dtype, copy=False)
            kept_windows = [best_w]

            # Retain additional agreeing predictions for overlap blending (P3 + P10)
            all_passing = sorted(accepted + soft_accepted, key=lambda item: item[0])
            valid_best = best_corrected > 0
            for _, w_idx, l_idx, cand_d, cand_info in all_passing:
                if w_idx == best_w and l_idx == best_l:
                    continue
                cand_corrected = _apply_scale_and_radial_shift(
                    cand_d, cand_info["scale"], cand_info["shift"], K[frame])
                both_valid = valid_best & (cand_corrected > 0)
                if np.any(both_valid):
                    rel_diff = float(np.median(
                        np.abs(best_corrected[both_valid] - cand_corrected[both_valid])
                        / np.maximum(np.minimum(best_corrected[both_valid], cand_corrected[both_valid]), 0.1)
                    ))
                    if rel_diff <= 0.10:
                        output[w_idx][l_idx] = cand_corrected.astype(output_dtype, copy=False)
                        kept_windows.append(w_idx)

            frame_report[name] = {
                "status": "soft_accepted" if is_soft else "accepted",
                "soft_aligned": is_soft,
                "selected_window": best_w,
                "selected_local_index": best_l,
                "kept_windows": kept_windows,
                **best_info,
                "candidates": cand_reports,
            }
        elif len(unverified) == frame_cand_count and unverified:
            # Genuinely insufficient overlap to evaluate any candidate
            window_index, local_index, original = unverified[0]
            output[window_index][local_index] = np.asarray(original, dtype=output_dtype).copy()
            frame_report[name] = {
                "status": "unverified",
                "selected_window": window_index,
                "selected_local_index": local_index,
                "candidates": cand_reports,
            }
        else:
            # Fail-closed rejection: had sufficient overlap to evaluate and EVERY candidate failed
            rejected.append(name)
            reason = "no_window_prediction" if not frame_cand_count else "residual_too_high"
            frame_report[name] = {
                "status": "depth_rejected",
                "reason": reason,
                "candidates": cand_reports,
            }

    return output, {
        "algorithm": "global window graph + continuous local scale/shift search v2",
        "window_graph": graph_report,
        "scale_trials": _scale_trials(),
        "sample_stride": sample_stride,
        "max_relative_residual": max_relative_residual,
        "max_soft_relative_residual": max_soft_relative_residual,
        "frames": frame_report,
        "windows": window_report,
        "depth_rejected": rejected,
    }
