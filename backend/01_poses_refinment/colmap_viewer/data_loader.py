"""Data loader and geometry utilities for the COLMAP Phase 1 quality viewer."""
from __future__ import annotations

import json
import re
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

_STAGE1_DIR = Path(__file__).resolve().parents[1]
_BACKEND_DIR = Path(__file__).resolve().parents[2]
for _p in (str(_STAGE1_DIR), str(_BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from colmap_diagnostics import parse_cameras_txt, parse_images_txt, parse_points3D_txt
from pytorch_lightglue_matcher import compute_frame_chunks

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
_FLIP_YZ_3 = np.diag([1.0, -1.0, -1.0])
_FLIP_YZ_4 = np.diag([1.0, -1.0, -1.0, 1.0])


def natural_sort_key(name: str) -> list[int | str]:
    """Return a natural-sort key splitting digit runs into ints."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def discover_scans(workspace: Path) -> list[Path]:
    """Discover single-scan or multi-scan COLMAP workspaces."""
    workspace = Path(workspace).resolve()
    if not workspace.exists():
        return []
    if (workspace / "sparse" / "0" / "images.txt").is_file() and (workspace / "images").is_dir():
        return [workspace]

    scan_dirs = sorted(
        (
            p
            for p in workspace.iterdir()
            if p.is_dir()
            and p.name.startswith("scan_")
            and p.name.removeprefix("scan_").isdigit()
            and (p / "images").is_dir()
            and (p / "sparse" / "0" / "images.txt").is_file()
        ),
        key=lambda p: int(p.name.removeprefix("scan_")),
    )
    return scan_dirs


def compute_neighbor_indices(
    registered_flags: list[bool], selected_idx: int
) -> tuple[list[int], list[int]]:
    """Return (backward_indices, forward_indices) reaching the nearest registered frame in each direction.

    If adjacent frames are unregistered, keeps walking outward until a registered frame
    is included (or sequence bounds are reached).
    """
    n = len(registered_flags)
    if n == 0 or selected_idx < 0 or selected_idx >= n:
        return [], []

    backward: list[int] = []
    for j in range(selected_idx - 1, -1, -1):
        backward.append(j)
        if registered_flags[j]:
            break

    forward: list[int] = []
    for j in range(selected_idx + 1, n):
        forward.append(j)
        if registered_flags[j]:
            break

    return backward, forward


def _extract_camera_intrinsics(cameras: dict[int, dict[str, Any]]) -> dict[str, Any]:
    if not cameras:
        return {"width": 1080, "height": 1920, "fx": 1000.0, "fy": 1000.0, "cx": 540.0, "cy": 960.0, "model": "UNKNOWN"}
    cam = cameras[sorted(cameras.keys())[0]]
    model = str(cam["model"])
    params = [float(x) for x in cam["params"]]
    w, h = int(cam["width"]), int(cam["height"])
    if model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"} and len(params) >= 3:
        fx = fy = params[0]
        cx, cy = params[1], params[2]
    elif len(params) >= 4:
        fx, fy, cx, cy = params[0], params[1], params[2], params[3]
    else:
        fx = fy = float(max(w, h))
        cx, cy = w / 2.0, h / 2.0
    return {
        "model": model,
        "width": w,
        "height": h,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
    }


def _slerp_pose(t1: np.ndarray, t2: np.ndarray, alpha: float) -> np.ndarray:
    """Interpolate two 4x4 SE(3) c2w matrices with SLERP + linear translation."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    out = np.eye(4, dtype=np.float64)
    out[:3, 3] = (1.0 - alpha) * t1[:3, 3] + alpha * t2[:3, 3]
    rots = Rotation.from_matrix(np.stack([t1[:3, :3], t2[:3, :3]]))
    slerp = Slerp([0.0, 1.0], rots)
    out[:3, :3] = slerp([alpha]).as_matrix()[0]
    return out


def _estimate_local_step_scale(
    names: list[str],
    colmap_c2w: dict[str, np.ndarray],
    arcore_c2w_cv: dict[str, np.ndarray],
    chunk_ids: dict[str, int],
    metric_available: bool,
) -> float:
    if metric_available:
        return 1.0
    ratios = []
    for i in range(len(names) - 1):
        n1, n2 = names[i], names[i + 1]
        if n1 in colmap_c2w and n2 in colmap_c2w and n1 in arcore_c2w_cv and n2 in arcore_c2w_cv:
            if chunk_ids.get(Path(n1).stem) != chunk_ids.get(Path(n2).stem):
                continue
            d_arc = float(np.linalg.norm(arcore_c2w_cv[n2][:3, 3] - arcore_c2w_cv[n1][:3, 3]))
            d_col = float(np.linalg.norm(colmap_c2w[n2][:3, 3] - colmap_c2w[n1][:3, 3]))
            if d_arc > 0.03 and d_col > 1e-6:
                ratios.append(d_col / d_arc)
    if ratios:
        return float(np.median(ratios))
    return 1.0


def load_scan_data(scan_dir: Path) -> dict[str, Any]:
    """Load Phase 1 COLMAP sparse model, camera trajectory, and match diagnostics."""
    scan_dir = Path(scan_dir).resolve()
    sparse_dir = scan_dir / "sparse" / "0"
    images_dir = scan_dir / "images"

    cameras = parse_cameras_txt(sparse_dir / "cameras.txt")
    cam_info = _extract_camera_intrinsics(cameras)
    parsed_images = parse_images_txt(sparse_dir / "images.txt")
    # Index parsed COLMAP images by basename for lookup
    colmap_by_name = {Path(k).name: v for k, v in parsed_images.items()}
    points3d = parse_points3D_txt(sparse_dir / "points3D.txt")

    image_paths = sorted(
        (p for p in images_dir.iterdir() if p.is_file() and p.suffix.casefold() in _IMAGE_EXTS),
        key=lambda p: natural_sort_key(p.name),
    )
    names = [p.name for p in image_paths]

    # Optional manifests & ARCore source metadata
    metric_scale_path = scan_dir / "metric_scale.json"
    metric_scale = json.loads(metric_scale_path.read_text(encoding="utf-8")) if metric_scale_path.is_file() else {}
    metric_available = bool(metric_scale.get("available", False))

    stage_manifest_path = scan_dir / "colmap_stage_manifest.json"
    stage_manifest = json.loads(stage_manifest_path.read_text(encoding="utf-8")) if stage_manifest_path.is_file() else {}

    source_tf_path = scan_dir / "source_transforms.json"
    arcore_c2w_cv: dict[str, np.ndarray] = {}
    arcore_timestamps: dict[str, int | float] = {}
    arcore_positions_gl: dict[str, np.ndarray] = {}
    if source_tf_path.is_file():
        src_tf = json.loads(source_tf_path.read_text(encoding="utf-8"))
        for fr in src_tf.get("frames", []):
            fname = Path(fr["file_path"]).name
            if "transform_matrix" in fr:
                mat_gl = np.asarray(fr["transform_matrix"], dtype=np.float64)
                arcore_positions_gl[fname] = mat_gl[:3, 3]
                arcore_c2w_cv[fname] = mat_gl @ _FLIP_YZ_4
            if "timestamp_ns" in fr:
                arcore_timestamps[fname] = fr["timestamp_ns"]

    chunk_ids = compute_frame_chunks(
        names,
        frame_timestamps=arcore_timestamps if arcore_timestamps else None,
        frame_positions=arcore_positions_gl if arcore_positions_gl else None,
    )

    # Convert registered COLMAP poses to 4x4 OpenCV c2w
    colmap_c2w: dict[str, np.ndarray] = {}
    for fname, img in colmap_by_name.items():
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = img["R_c2w"]
        c2w[:3, 3] = img["t_c2w"]
        colmap_c2w[fname] = c2w

    # Pack sparse points sorted by point3D_id
    sorted_pids = sorted(points3d.keys())
    pid_to_idx = {pid: idx for idx, pid in enumerate(sorted_pids)}
    num_pts = len(sorted_pids)
    if num_pts > 0:
        pts_xyz = np.asarray([points3d[pid]["xyz"] for pid in sorted_pids], dtype=np.float32)
        pts_rgb = np.asarray([points3d[pid]["rgb"] for pid in sorted_pids], dtype=np.uint8)
        pts_err = np.asarray([points3d[pid]["error"] for pid in sorted_pids], dtype=np.float32)
    else:
        pts_xyz = np.zeros((0, 3), dtype=np.float32)
        pts_rgb = np.zeros((0, 3), dtype=np.uint8)
        pts_err = np.zeros((0,), dtype=np.float32)

    # Header: uint32 M, then float32[M*3] xyz, float32[M] err, uint8[M*3] rgb (all floats 4-byte aligned)
    points_bin = (
        struct.pack("<I", num_pts)
        + pts_xyz.astype("<f4", copy=False).tobytes()
        + pts_err.astype("<f4", copy=False).tobytes()
        + pts_rgb.astype(np.uint8, copy=False).tobytes()
    )

    # Precompute registered flags and local scale for unregistered pose fitting
    reg_indices = [i for i, fname in enumerate(names) if fname in colmap_c2w]
    step_scale = _estimate_local_step_scale(names, colmap_c2w, arcore_c2w_cv, chunk_ids, metric_available)

    poses_c2w: list[np.ndarray] = []
    pose_sources: list[str] = []
    for i, fname in enumerate(names):
        if fname in colmap_c2w:
            poses_c2w.append(colmap_c2w[fname])
            pose_sources.append("colmap")
            continue

        # Estimate pose for unregistered frame using same-chunk ARCore relative motion or interpolation
        prev_r = max((r for r in reg_indices if r < i), default=None)
        next_r = min((r for r in reg_indices if r > i), default=None)
        c_cur = chunk_ids.get(Path(fname).stem)

        t_fwd = None
        if prev_r is not None and fname in arcore_c2w_cv and names[prev_r] in arcore_c2w_cv:
            if chunk_ids.get(Path(names[prev_r]).stem) == c_cur:
                t_rel = np.linalg.inv(arcore_c2w_cv[names[prev_r]]) @ arcore_c2w_cv[fname]
                t_rel[:3, 3] *= step_scale
                t_fwd = colmap_c2w[names[prev_r]] @ t_rel

        t_bwd = None
        if next_r is not None and fname in arcore_c2w_cv and names[next_r] in arcore_c2w_cv:
            if chunk_ids.get(Path(names[next_r]).stem) == c_cur:
                t_rel = np.linalg.inv(arcore_c2w_cv[names[next_r]]) @ arcore_c2w_cv[fname]
                t_rel[:3, 3] *= step_scale
                t_bwd = colmap_c2w[names[next_r]] @ t_rel

        if t_fwd is not None and t_bwd is not None and prev_r is not None and next_r is not None:
            alpha = (i - prev_r) / float(next_r - prev_r)
            poses_c2w.append(_slerp_pose(t_fwd, t_bwd, alpha))
            pose_sources.append("arcore_local_fit")
        elif t_fwd is not None:
            poses_c2w.append(t_fwd)
            pose_sources.append("arcore_local_fit")
        elif t_bwd is not None:
            poses_c2w.append(t_bwd)
            pose_sources.append("arcore_local_fit")
        elif prev_r is not None and next_r is not None:
            alpha = (i - prev_r) / float(next_r - prev_r)
            poses_c2w.append(_slerp_pose(colmap_c2w[names[prev_r]], colmap_c2w[names[next_r]], alpha))
            pose_sources.append("interpolated")
        elif prev_r is not None:
            poses_c2w.append(colmap_c2w[names[prev_r]].copy())
            pose_sources.append("nearest_registered")
        elif next_r is not None:
            poses_c2w.append(colmap_c2w[names[next_r]].copy())
            pose_sources.append("nearest_registered")
        else:
            poses_c2w.append(np.eye(4, dtype=np.float64))
            pose_sources.append("identity")

    # Build per-frame metadata and observation binary buffers
    matches_frames_dir = scan_dir / "frame_matches" / "frames"
    obs_offsets = [0]
    all_obs_pidx: list[np.ndarray] = []
    all_obs_uv: list[np.ndarray] = []
    frames_meta: list[dict[str, Any]] = []

    colmap_steps_for_med = []
    for i, fname in enumerate(names):
        is_reg = fname in colmap_c2w
        c2w = poses_c2w[i]
        chunk_id = chunk_ids.get(Path(fname).stem, 0)

        # Collect unique point observations for this frame
        obs_count = 0
        med_err = None
        if is_reg:
            img_rec = colmap_by_name[fname]
            p3d_ids = img_rec["p3d_ids"]
            obs_xy = img_rec["obs_xy"]
            valid_mask = p3d_ids != -1
            if np.any(valid_mask):
                seen_pidx: set[int] = set()
                pidx_list: list[int] = []
                uv_list: list[tuple[float, float]] = []
                errs_list: list[float] = []
                for pid_val, (ux, vy) in zip(p3d_ids[valid_mask], obs_xy[valid_mask]):
                    pidx = pid_to_idx.get(int(pid_val))
                    if pidx is not None and pidx not in seen_pidx:
                        seen_pidx.add(pidx)
                        pidx_list.append(pidx)
                        uv_list.append((float(ux), float(vy)))
                        errs_list.append(float(pts_err[pidx]))
                if pidx_list:
                    obs_count = len(pidx_list)
                    med_err = round(float(np.median(errs_list)), 3)
                    all_obs_pidx.append(np.asarray(pidx_list, dtype="<u4"))
                    all_obs_uv.append(np.asarray(uv_list, dtype="<f4"))
        obs_offsets.append(obs_offsets[-1] + obs_count)

        # Motion diagnostics relative to previous frame
        step_col_m = None
        step_arc_m = None
        step_ratio = None
        rot_diff_deg = None
        is_anomaly = False
        anomaly_reasons: list[str] = []

        if i > 0:
            prev_fname = names[i - 1]
            c2w_prev = poses_c2w[i - 1]
            d_col = float(np.linalg.norm(c2w[:3, 3] - c2w_prev[:3, 3]))
            step_col_m = round(d_col, 4)
            if is_reg and (prev_fname in colmap_c2w):
                colmap_steps_for_med.append(d_col)
            if fname in arcore_c2w_cv and prev_fname in arcore_c2w_cv:
                arc_cur = arcore_c2w_cv[fname]
                arc_prev = arcore_c2w_cv[prev_fname]
                d_arc = float(np.linalg.norm(arc_cur[:3, 3] - arc_prev[:3, 3]))
                step_arc_m = round(d_arc, 4)
                if d_arc > 0.05:
                    r_val = d_col / (d_arc * step_scale)
                    step_ratio = round(r_val, 3)
                    if chunk_id == chunk_ids.get(Path(prev_fname).stem, chunk_id) and (r_val < 0.35 or r_val > 2.8):
                        is_anomaly = True
                        anomaly_reasons.append(f"step_ratio={r_val:.2f}")

                r_rel_col = c2w[:3, :3].T @ c2w_prev[:3, :3]
                r_rel_arc = arc_cur[:3, :3].T @ arc_prev[:3, :3]
                cos_v = (np.trace(r_rel_col @ r_rel_arc.T) - 1.0) / 2.0
                r_deg = float(np.degrees(np.arccos(np.clip(cos_v, -1.0, 1.0))))
                rot_diff_deg = round(r_deg, 2)
                if chunk_id == chunk_ids.get(Path(prev_fname).stem, chunk_id) and r_deg > 20.0:
                    is_anomaly = True
                    anomaly_reasons.append(f"rot_diff={r_deg:.1f}deg")

        if is_reg and obs_count < 50:
            is_anomaly = True
            anomaly_reasons.append(f"low_obs={obs_count}")
        if not is_reg:
            anomaly_reasons.append("unregistered")

        match_file = matches_frames_dir / f"{Path(fname).stem}.json"
        reason = None
        verified_pair_count = 0
        raw_pair_count = 0
        top_peers: list[dict[str, Any]] = []
        if match_file.is_file():
            mdata = json.loads(match_file.read_text(encoding="utf-8"))
            reason = mdata.get("reason")
            verified_pair_count = int(mdata.get("verified_pair_count", 0))
            raw_pair_count = int(mdata.get("raw_pair_count", 0))
            peers_sorted = sorted(
                mdata.get("pairs", []),
                key=lambda x: (-int(x.get("verified_matches", 0)), str(x.get("image", ""))),
            )
            top_peers = [
                {"image": p["image"], "inliers": int(p.get("verified_matches", 0))}
                for p in peers_sorted[:8]
            ]

        frames_meta.append(
            {
                "index": i,
                "name": fname,
                "registered": is_reg,
                "pose_c2w": [round(float(x), 7) for x in c2w.reshape(-1)],
                "pose_source": pose_sources[i],
                "chunk_id": int(chunk_id),
                "obs_count": obs_count,
                "median_reproj_err_px": med_err,
                "step_colmap_m": step_col_m,
                "step_arcore_m": step_arc_m,
                "step_ratio": step_ratio,
                "rot_diff_prev_deg": rot_diff_deg,
                "is_anomaly": is_anomaly,
                "anomaly_reasons": anomaly_reasons,
                "reason": reason,
                "verified_pair_count": verified_pair_count,
                "raw_pair_count": raw_pair_count,
                "top_peers": top_peers,
            }
        )

    cat_pidx = np.concatenate(all_obs_pidx) if all_obs_pidx else np.zeros((0,), dtype="<u4")
    cat_uv = np.concatenate(all_obs_uv, axis=0) if all_obs_uv else np.zeros((0, 2), dtype="<f4")
    obs_bin = (
        struct.pack("<I", len(names))
        + np.asarray(obs_offsets, dtype="<u4").tobytes()
        + cat_pidx.astype("<u4", copy=False).tobytes()
        + cat_uv.astype("<f4", copy=False).tobytes()
    )

    # Compute robust bounds for framing (2nd..98th percentile of points + camera centers)
    cam_centers = np.asarray([poses_c2w[i][:3, 3] for i in reg_indices], dtype=np.float64) if reg_indices else np.zeros((1, 3))
    if num_pts >= 20:
        p2 = np.percentile(pts_xyz, 2, axis=0)
        p98 = np.percentile(pts_xyz, 98, axis=0)
        c_min = np.minimum(p2, cam_centers.min(axis=0))
        c_max = np.maximum(p98, cam_centers.max(axis=0))
    else:
        c_min = cam_centers.min(axis=0) - 1.0
        c_max = cam_centers.max(axis=0) + 1.0

    center = ((c_min + c_max) * 0.5).tolist()
    radius = float(max(np.linalg.norm(c_max - c_min) * 0.5, 0.5))
    median_step = float(np.median(colmap_steps_for_med)) if colmap_steps_for_med else 0.2

    reg_count = len(reg_indices)
    unreg_count = len(names) - reg_count

    metadata = {
        "scan": scan_dir.name,
        "total_frames": len(names),
        "registered_count": reg_count,
        "unregistered_count": unreg_count,
        "points3d_count": num_pts,
        "camera": cam_info,
        "coordinate_units": metric_scale.get("output_coordinate_units", "unknown"),
        "metric_scale_available": metric_available,
        "meters_per_colmap_unit": metric_scale.get("meters_per_colmap_unit"),
        "inferred_step_scale": round(step_scale, 5),
        "bounds": {
            "center": [round(float(v), 4) for v in center],
            "radius": round(radius, 4),
            "p2": [round(float(v), 4) for v in c_min.tolist()],
            "p98": [round(float(v), 4) for v in c_max.tolist()],
            "raw_min": [round(float(v), 4) for v in (pts_xyz.min(axis=0).tolist() if num_pts else c_min.tolist())],
            "raw_max": [round(float(v), 4) for v in (pts_xyz.max(axis=0).tolist() if num_pts else c_max.tolist())],
            "median_step": round(median_step, 4),
        },
        "stage_version": stage_manifest.get("stage_version"),
        "pair_search_method": stage_manifest.get("pair_search_method"),
        "frames": frames_meta,
    }

    return {
        "metadata": metadata,
        "points_bin": points_bin,
        "obs_bin": obs_bin,
        "images_dir": images_dir,
    }
