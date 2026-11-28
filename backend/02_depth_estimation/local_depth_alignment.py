"""Local dense depth alignment with fixed camera poses.

This module deliberately works on DA3's individual sliding-window predictions,
before they are blended.  It only changes camera-Z depth, so COLMAP poses and
intrinsics remain authoritative throughout the check.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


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


def _reference_maps(chunks: Sequence[Sequence[np.ndarray | None]], n_frames: int) -> list[np.ndarray | None]:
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
        # These are comparison-only maps. Half precision cuts reference storage in
        # half; the overlap scoring promotes sampled values back to float64.
        result.append(np.asarray(reference, dtype=np.float16))
    return result


def _sample_grid(shape: tuple[int, int], stride: int) -> tuple[np.ndarray, np.ndarray]:
    height, width = shape
    start = max(0, stride // 2)
    v, u = np.mgrid[start:height:stride, start:width:stride]
    return u.ravel().astype(np.float64), v.ravel().astype(np.float64)


def _candidate_partners(index: int, c2w: np.ndarray, available: Sequence[np.ndarray | None], limit: int) -> list[int]:
    centre = c2w[index, :3, 3]
    distances = np.linalg.norm(c2w[:, :3, 3] - centre, axis=1)
    direction = c2w[index, :3, 2]
    directions = c2w[:, :3, 2]
    direction_cosines = directions @ direction / np.maximum(
        np.linalg.norm(directions, axis=1) * np.linalg.norm(direction), 1e-12)
    candidates = [j for j, depth in enumerate(available)
                  if j != index and depth is not None and distances[j] > 1e-8]
    overlapping = [j for j in candidates if direction_cosines[j] >= 0.2]
    # Similar optical axes are a much stronger overlap prior than temporal order.
    ranked = sorted(overlapping, key=lambda j: float(distances[j] / direction_cosines[j]))
    if len(ranked) < limit:
        ranked.extend(j for j in sorted(candidates, key=lambda j: float(distances[j])) if j not in ranked)
    return ranked[:max(1, limit)]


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
) -> dict[str, Any] | None:
    """Fit and score one source-camera radial shift for one scale trial."""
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
        # Surfaces hidden by a foreground object cannot determine the shift.
        # This is intentionally broad: the searched scale range itself allows a
        # valid surface to differ by 0.5x--1.5x before its radial shift is fitted.
        # Only clear foreground/background contradictions are rejected here.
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

    # A half-scene-depth shift is evidence of a bad correspondence, not a local correction.
    max_shift = max(1e-6, 0.5 * float(np.median(raw * ray_length)))
    if abs(shift) > max_shift:
        return {"support": int(sum(initial_supports)), "partners": len(initial_supports),
                "residual": None, "shift": float(shift)}

    final_depth = raw + shift / np.maximum(ray_length, 1e-12)
    if np.any(final_depth <= 0):
        return {"support": int(sum(initial_supports)), "partners": len(initial_supports),
                "residual": None, "shift": float(shift)}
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
        # Re-evaluate after the fitted shift.  This tighter gate rejects pixels
        # that were only usable for the broad initial shift estimate.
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


def _apply_scale_and_radial_shift(
    depth: np.ndarray, scale: float, shift_m: float, intrinsics: np.ndarray,
) -> np.ndarray:
    """Scale camera-Z depth, then move every point the same distance along its ray."""
    height, width = depth.shape
    fx, fy, cx, cy = (intrinsics[0, 0], intrinsics[1, 1],
                      intrinsics[0, 2], intrinsics[1, 2])
    v, u = np.mgrid[0:height, 0:width]
    ray_length = np.sqrt(((u - cx) / fx) ** 2 + ((v - cy) / fy) ** 2 + 1.0)
    return (scale * depth + shift_m / ray_length).astype(np.float32)


def align_window_predictions(
    windows: Sequence[tuple[int, int]],
    chunks: Sequence[Sequence[np.ndarray | None]],
    names: Sequence[str],
    w2c: np.ndarray,
    intrinsics: np.ndarray,
    *,
    sample_stride: int = 32,
    max_neighbors: int = 4,
    min_pixels: int = 300,
    min_partners: int = 2,
    max_relative_residual: float = 0.08,
) -> tuple[list[list[np.ndarray | None]], dict[str, Any]]:
    """Choose one locally aligned prediction per frame without changing poses.

    A candidate with insufficient co-visible evidence remains available unchanged as
    ``unverified``.  A frame is ``depth_rejected`` only when its candidates had
    enough overlap to evaluate and every one failed the residual gate.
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

    indexed_chunks: list[list[tuple[int, np.ndarray | None]]] = []
    candidates: list[list[tuple[int, int, np.ndarray]]] = [[] for _ in range(n_frames)]
    for window_index, ((start, end), chunk) in enumerate(zip(windows, chunks)):
        if not (0 <= start < end <= n_frames) or len(chunk) != end - start:
            raise ValueError("each chunk must match its declared [start, end) window")
        indexed = []
        for local_index, depth in enumerate(chunk):
            frame = start + local_index
            array = None if depth is None else np.asarray(depth, dtype=np.float32)
            if array is not None and (array.ndim != 2 or not np.isfinite(array).all()):
                raise ValueError("depth predictions must be finite 2D arrays or None")
            indexed.append((frame, array))
            if array is not None:
                candidates[frame].append((window_index, local_index, array))
        indexed_chunks.append(indexed)

    references = _reference_maps(indexed_chunks, n_frames)
    c2w = np.linalg.inv(w2c)
    output = [[None for _ in chunk] for chunk in chunks]
    frame_report: dict[str, Any] = {}
    window_report: list[dict[str, Any]] = [{"window": i, "start": start, "end": end, "candidates": []}
                                            for i, (start, end) in enumerate(windows)]
    rejected: list[str] = []

    for frame, frame_candidates in enumerate(candidates):
        name = str(names[frame])
        partners = _candidate_partners(frame, c2w, references, max_neighbors)
        accepted: list[tuple[tuple[float, float, float], int, int, np.ndarray, dict[str, Any]]] = []
        unverified: list[tuple[int, int, np.ndarray]] = []
        candidate_reports = []
        for window_index, local_index, depth in frame_candidates:
            trials = []
            for scale in _scale_trials():
                result = _evaluate_trial(depth, scale, frame, partners, references, w2c, c2w, K,
                                         sample_stride, min_pixels)
                if result is None or result["partners"] < min_partners:
                    trials.append({"scale": scale, "status": "insufficient_overlap"})
                    continue
                accepted_trial = (result["residual"] is not None
                                  and result["residual"] <= max_relative_residual)
                trials.append({"scale": scale, "shift": result["shift"], "residual": result["residual"],
                               "support": result["support"], "partners": result["partners"],
                               "status": "accepted" if accepted_trial else "residual_too_high"})
                if accepted_trial:
                    # The scale schedule is ordered by closeness to the original
                    # prediction.  A candidate keeps its first acceptable trial.
                    key = (abs(scale - 1.0), result["residual"], abs(result["shift"]))
                    accepted.append((key, window_index, local_index, depth,
                                     {"scale": scale, **result}))
                    break
            if not any(t.get("status") != "insufficient_overlap" for t in trials):
                unverified.append((window_index, local_index, depth))
            candidate_reports.append({"window": window_index, "local_index": local_index, "trials": trials})
            window_report[window_index]["candidates"].append({"frame": name, "local_index": local_index,
                                                                 "trials": trials})

        if accepted:
            _, window_index, local_index, selected_depth, result = min(accepted, key=lambda item: item[0])
            corrected = _apply_scale_and_radial_shift(
                selected_depth, result["scale"], result["shift"], K[frame])
            output[window_index][local_index] = corrected
            frame_report[name] = {"status": "accepted", "selected_window": window_index,
                                  "selected_local_index": local_index, **result, "candidates": candidate_reports}
        elif unverified:
            window_index, local_index, original = unverified[0]
            output[window_index][local_index] = original.copy()
            frame_report[name] = {"status": "unverified", "selected_window": window_index,
                                  "selected_local_index": local_index, "candidates": candidate_reports}
        elif frame_candidates:
            rejected.append(name)
            frame_report[name] = {"status": "depth_rejected", "candidates": candidate_reports}
        else:
            rejected.append(name)
            frame_report[name] = {"status": "depth_rejected", "reason": "no_window_prediction"}

    return output, {"algorithm": "fixed-pose local scale and radial-shift search v1",
                    "scale_trials": _scale_trials(), "sample_stride": sample_stride,
                    "max_relative_residual": max_relative_residual,
                    "frames": frame_report, "windows": window_report,
                    "depth_rejected": rejected}
