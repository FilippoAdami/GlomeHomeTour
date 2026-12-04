#!/usr/bin/env python3
"""Pure COLMAP multi-stage difficult-frame recovery, DSP-SIFT augmentation, and orientation guards."""

from __future__ import annotations

import gc
import itertools
import os
import shutil
import sqlite3
import subprocess
import tempfile
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from scipy.spatial import cKDTree

_backend_dir = Path(__file__).resolve().parents[1]
import sys
if str(_backend_dir) not in sys.path:
    sys.path.insert(0, str(_backend_dir))

from colmap_diagnostics import parse_cameras_txt, parse_images_txt, parse_points3D_txt
from export_keyframes import prune_model as prune_model_colmap
from pytorch_lightglue_matcher import (
    _VIO_OPENGL_TO_OPENCV,
    _natural_sort_key,
    _weighted_circular_ransac,
    _wrap_angle_deg,
    image_ids_to_pair_id,
    pair_id_to_image_ids,
)
from scene.colmap_loader import rotmat2qvec
from Utilities.pipeline_paths import subprocess_env


def _run_colmap_cmd(command: list[str]) -> subprocess.CompletedProcess:
    env = subprocess_env()
    env["QT_QPA_PLATFORM"] = "xcb"
    return subprocess.run(command, capture_output=True, text=True, env=env, check=True)


def _model_to_txt(model_dir: Path, txt_dir: Path) -> None:
    txt_dir.mkdir(parents=True, exist_ok=True)
    _run_colmap_cmd([
        "colmap", "model_converter",
        "--input_path", str(model_dir),
        "--output_path", str(txt_dir),
        "--output_type", "TXT",
    ])


def _model_to_bin(txt_dir: Path, bin_dir: Path) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    for binary in bin_dir.glob("*.bin"):
        binary.unlink()
    for aux in ("frames.txt", "rigs.txt"):
        (bin_dir / aux).unlink(missing_ok=True)
    _run_colmap_cmd([
        "colmap", "model_converter",
        "--input_path", str(txt_dir),
        "--output_path", str(bin_dir),
        "--output_type", "BIN",
    ])


def find_orientation_outlier_frames(
    sparse_dir: Path,
    frame_rotations: dict[str, np.ndarray],
    frame_chunk_ids: Optional[dict[str, int]] = None,
    max_gravity_error_deg: float = 25.0,
    max_yaw_fold_deg: float = 35.0,
) -> dict[str, tuple[str, float]]:
    """Detect frames failing either global gravity consistency or intra-chunk yaw consensus.

    Catches both 90-degree pitch/roll flips and 180-degree planar wall folds (like scan_5)
    while remaining tolerant of gradual continuous VIO yaw drift within long chunks.
    Returns {filename: (reason_tag, error_deg)}.
    """
    if not frame_rotations:
        return {}
    images_txt = Path(sparse_dir) / "images.txt"
    if not images_txt.is_file():
        return {}
    images = parse_images_txt(str(images_txt))
    if len(images) < 5:
        return {}

    matched: list[tuple[str, dict, np.ndarray, np.ndarray]] = []
    votes: list[np.ndarray] = []
    for raw_name, im in images.items():
        name = Path(raw_name).name
        rot_gl = frame_rotations.get(name, frame_rotations.get(Path(name).stem))
        if rot_gl is None:
            continue
        r_arc_cv = np.asarray(rot_gl, dtype=np.float64)[:3, :3] @ _VIO_OPENGL_TO_OPENCV
        g_arc = r_arc_cv[1, :]
        g_norm = float(np.linalg.norm(g_arc))
        if g_norm < 1e-6:
            continue
        g_arc = g_arc / g_norm
        v_world = im["R_c2w"] @ g_arc
        v_norm = float(np.linalg.norm(v_world))
        if v_norm < 1e-6:
            continue
        matched.append((name, im, r_arc_cv, g_arc))
        votes.append(v_world / v_norm)

    if len(votes) < 5:
        return {}

    votes_arr = np.asarray(votes, dtype=np.float64)
    u_world = np.median(votes_arr, axis=0)
    u_norm = float(np.linalg.norm(u_world))
    if u_norm < 1e-6:
        return {}
    u_world /= u_norm
    inliers = (votes_arr @ u_world) >= np.cos(np.radians(15.0))
    if int(np.sum(inliers)) >= 5:
        refined = np.mean(votes_arr[inliers], axis=0)
        r_norm = float(np.linalg.norm(refined))
        if r_norm > 1e-6:
            u_world = refined / r_norm

    outliers: dict[str, tuple[str, float]] = {}
    by_chunk: dict[int, list[tuple[str, float, float, np.ndarray, np.ndarray]]] = defaultdict(list)

    for name, im, r_arc_cv, g_arc in matched:
        g_col = im["R_c2w"].T @ u_world
        cos_val = float(np.clip(np.dot(g_col, g_arc), -1.0, 1.0))
        grav_err = float(np.degrees(np.arccos(cos_val)))
        if grav_err > max_gravity_error_deg:
            outliers[name] = ("gravity_flip", round(grav_err, 2))
            continue

        c_id = 0 if not frame_chunk_ids else frame_chunk_ids.get(Path(name).stem, frame_chunk_ids.get(name, 0))
        r_align = im["R_c2w"] @ r_arc_cv.T
        yaw = float(np.degrees(np.arctan2(r_align[0, 2], r_align[0, 0])))
        n_obs = sum(1 for pid in im.get("p3d_ids", []) if pid != -1)
        by_chunk[c_id].append((name, yaw, float(max(1, min(n_obs, 300))), im["R_c2w"], r_arc_cv))

    # Check intra-chunk yaw fold per continuous chunk using connected smooth-drift components
    for c_id, entries in by_chunk.items():
        if len(entries) < 3:
            continue
        entries.sort(key=lambda item: _natural_sort_key(item[0]))

        # Split at ARCore VIO relocalization snaps (smooth COLMAP rotation + large ARCore jump)
        sub_chunks: list[list[tuple[str, float, float, np.ndarray, np.ndarray]]] = [[entries[0]]]
        for item in entries[1:]:
            prev = sub_chunks[-1][-1]
            dR_col = _rot_err_deg(prev[3], item[3])
            dR_arc = _rot_err_deg(prev[4], item[4])
            if (
                abs(_wrap_angle_deg(item[1] - prev[1])) > 25.0
                and dR_col <= 25.0
                and dR_arc >= 30.0
                and (dR_arc - dR_col) >= 20.0
            ):
                sub_chunks.append([item])
            else:
                sub_chunks[-1].append(item)

        for sub_entries in sub_chunks:
            if len(sub_entries) < 3:
                continue
            consensus, inl_w, inl_cnt = _weighted_circular_ransac(
                [(yaw, w) for _, yaw, w, _, _ in sub_entries], tol_deg=25.0
            )
            min_inl = 2 if len(sub_entries) == 3 else 3
            if inl_cnt < min_inl:
                continue

            # Split chunk along sudden yaw jumps (> 25 deg); gradual drift (< 25 deg/step) stays connected
            segments: list[list[tuple[str, float, float]]] = [[(sub_entries[0][0], sub_entries[0][1], sub_entries[0][2])]]
            for name, yaw, w, _, _ in sub_entries[1:]:
                prev_yaw = segments[-1][-1][1]
                if abs(_wrap_angle_deg(yaw - prev_yaw)) > 25.0:
                    segments.append([(name, yaw, w)])
                else:
                    segments[-1].append((name, yaw, w))

            # Segments anchored to consensus (mean or any member within max_yaw_fold_deg) are valid;
            # discontinuous segments lying entirely beyond max_yaw_fold_deg are folded walls.
            for seg in segments:
                seg_yaws = [y for _, y, _ in seg]
                min_dist_to_cons = min(abs(_wrap_angle_deg(y - consensus)) for y in seg_yaws)
                if min_dist_to_cons > max_yaw_fold_deg:
                    for name, yaw, _ in seg:
                        err = abs(_wrap_angle_deg(yaw - consensus))
                        outliers[name] = ("yaw_fold", round(err, 2))
                else:
                    # Within an anchored segment, still flag individual extreme spikes beyond max_yaw_fold_deg
                    for name, yaw, _ in seg:
                        err = abs(_wrap_angle_deg(yaw - consensus))
                        # Allow up to 42 deg if smoothly connected along a very long chunk drift
                        if err > max(max_yaw_fold_deg + 8.0, 42.0):
                            outliers[name] = ("yaw_fold", round(err, 2))

    return outliers


def purge_outlier_db_edges(
    database_path: Path,
    outlier_names: set[str],
    frame_rotations: Optional[dict[str, np.ndarray]] = None,
    camera_params: Optional[tuple] = None,
) -> int:
    """Remove non-trivial corrupted verified edges touching pruned orientation outliers."""
    if not outlier_names or not Path(database_path).is_file():
        return 0
    import cv2

    with sqlite3.connect(database_path) as conn:
        rows = conn.execute("SELECT image_id, name FROM images").fetchall()
        rows.sort(key=lambda r: _natural_sort_key(r[1]))
        id_to_name = {r[0]: Path(r[1]).name for r in rows}
        name_to_idx = {Path(r[1]).name: idx for idx, r in enumerate(rows)}
        outlier_ids = {iid for iid, nm in id_to_name.items() if nm in outlier_names}
        if not outlier_ids:
            return 0

        K = None
        if camera_params and len(camera_params) >= 3:
            fx = float(camera_params[0])
            fy = float(camera_params[1]) if len(camera_params) >= 4 else fx
            cx = float(camera_params[-2])
            cy = float(camera_params[-1])
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

        to_delete: list[int] = []
        for pid, r, c, data, cfg in conn.execute(
            "SELECT pair_id, rows, cols, data, config FROM two_view_geometries WHERE rows > 0"
        ).fetchall():
            i1, i2 = pair_id_to_image_ids(pid)
            if i1 not in outlier_ids and i2 not in outlier_ids:
                continue
            n1, n2 = id_to_name[i1], id_to_name[i2]
            if abs(name_to_idx[n1] - name_to_idx[n2]) <= 3:
                continue
            if K is not None and frame_rotations and n1 in frame_rotations and n2 in frame_rotations and data and r >= 8:
                try:
                    k1_row = conn.execute("SELECT rows, cols, data FROM keypoints WHERE image_id=?", (i1,)).fetchone()
                    k2_row = conn.execute("SELECT rows, cols, data FROM keypoints WHERE image_id=?", (i2,)).fetchone()
                    kp1 = np.frombuffer(k1_row[2], dtype=np.float32).reshape(k1_row[0], k1_row[1])
                    kp2 = np.frombuffer(k2_row[2], dtype=np.float32).reshape(k2_row[0], k2_row[1])
                    matches = np.frombuffer(data, dtype=np.uint32).reshape(r, c)
                    E, mask = cv2.findEssentialMat(kp1[matches[:, 0], :2], kp2[matches[:, 1], :2], K, method=cv2.RANSAC, threshold=2.0)
                    if E is not None and E.shape == (3, 3):
                        _, R_est, _, _ = cv2.recoverPose(E, kp1[matches[:, 0], :2], kp2[matches[:, 1], :2], K)
                        R1_cv = np.asarray(frame_rotations[n1])[:3, :3] @ _VIO_OPENGL_TO_OPENCV
                        R2_cv = np.asarray(frame_rotations[n2])[:3, :3] @ _VIO_OPENGL_TO_OPENCV
                        R_rel = R2_cv.T @ R1_cv
                        err = float(np.degrees(np.arccos(np.clip((np.trace(R_est @ R_rel.T) - 1.0) / 2.0, -1.0, 1.0))))
                        if err <= 28.0:
                            continue
                except Exception:
                    pass
            to_delete.append(int(pid))

        if to_delete:
            conn.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", [(p,) for p in to_delete])
            conn.executemany("DELETE FROM matches WHERE pair_id = ?", [(p,) for p in to_delete])
            conn.commit()
    return len(to_delete)


def augment_difficult_frames_sift(
    database_path: Path,
    images_dir: Path,
    target_names: list[str],
    camera_params: Optional[tuple] = None,
    min_existing_kpts: int = 1800,
    min_verified_deg: int = 4,
    peak_threshold: float = 0.004,
    max_num_features: int = 4096,
) -> int:
    """Append DSP-SIFT high-sensitivity keypoints to difficult frames only (O(|target_names|)).

    Appends ONLY keypoints > 1.5 px away from existing keypoints so indices 0..M-1 remain
    unchanged and all prior Pass-1 tracks and DB matches stay valid.
    """
    database_path = Path(database_path)
    if not target_names or not database_path.is_file():
        return 0

    with sqlite3.connect(database_path) as conn:
        name_to_id = {Path(r[1]).name: int(r[0]) for r in conn.execute("SELECT image_id, name FROM images").fetchall()}
        kpt_counts = {int(r[0]): int(r[1]) for r in conn.execute("SELECT image_id, rows FROM keypoints").fetchall()}
        deg: dict[int, int] = defaultdict(int)
        for pid, in conn.execute("SELECT pair_id FROM two_view_geometries WHERE rows >= 12").fetchall():
            a, b = pair_id_to_image_ids(pid)
            deg[a] += 1
            deg[b] += 1

    to_augment = []
    for nm in target_names:
        iid = name_to_id.get(nm)
        if iid is None:
            continue
        if kpt_counts.get(iid, 0) < min_existing_kpts or deg.get(iid, 0) < min_verified_deg:
            to_augment.append(nm)

    if not to_augment:
        return 0

    augmented_count = 0
    with tempfile.TemporaryDirectory(prefix="sift_aug_") as tmp:
        tmp_dir = Path(tmp)
        aug_db = tmp_dir / "aug_sift.db"
        img_list = tmp_dir / "aug_list.txt"
        img_list.write_text("\n".join(to_augment) + "\n", encoding="utf-8")

        cmd = [
            "colmap", "feature_extractor",
            "--database_path", str(aug_db),
            "--image_path", str(images_dir),
            "--image_list_path", str(img_list),
            "--ImageReader.camera_model", "SIMPLE_PINHOLE",
            "--ImageReader.single_camera", "1",
            "--FeatureExtraction.use_gpu", os.environ.get("COLMAP_FEATURE_EXTRACTION_USE_GPU", "1"),
            "--SiftExtraction.domain_size_pooling", "1",
            "--SiftExtraction.peak_threshold", str(peak_threshold),
            "--SiftExtraction.max_num_features", str(max_num_features),
        ]
        if camera_params is not None:
            cmd.extend(["--ImageReader.camera_params", ",".join(map(str, camera_params))])
        _run_colmap_cmd(cmd)

        with sqlite3.connect(aug_db) as src_conn, sqlite3.connect(database_path) as dst_conn:
            aug_id_to_name = {int(r[0]): Path(r[1]).name for r in src_conn.execute("SELECT image_id, name FROM images").fetchall()}
            updates_kpts = []
            updates_desc = []
            for aug_iid, nm in aug_id_to_name.items():
                main_iid = name_to_id.get(nm)
                if main_iid is None:
                    continue
                nk_row = src_conn.execute("SELECT rows, cols, data FROM keypoints WHERE image_id=?", (aug_iid,)).fetchone()
                nd_row = src_conn.execute("SELECT rows, cols, data FROM descriptors WHERE image_id=?", (aug_iid,)).fetchone()
                if not nk_row or not nd_row or nk_row[0] == 0:
                    continue
                new_kpts = np.frombuffer(nk_row[2], dtype=np.float32).reshape(nk_row[0], nk_row[1])
                new_desc = np.frombuffer(nd_row[2], dtype=np.uint8).reshape(nd_row[0], nd_row[1])

                ok_row = dst_conn.execute("SELECT rows, cols, data FROM keypoints WHERE image_id=?", (main_iid,)).fetchone()
                od_row = dst_conn.execute("SELECT rows, cols, data FROM descriptors WHERE image_id=?", (main_iid,)).fetchone()
                if ok_row and od_row and ok_row[0] > 0:
                    old_kpts = np.frombuffer(ok_row[2], dtype=np.float32).reshape(ok_row[0], ok_row[1])
                    old_desc = np.frombuffer(od_row[2], dtype=np.uint8).reshape(od_row[0], od_row[1])
                    if new_kpts.shape[1] != old_kpts.shape[1]:
                        continue
                    tree = cKDTree(old_kpts[:, :2])
                    dists, _ = tree.query(new_kpts[:, :2], k=1)
                    keep_mask = dists > 1.5
                    if not np.any(keep_mask):
                        continue
                    merged_kpts = np.vstack([old_kpts, new_kpts[keep_mask]])
                    merged_desc = np.vstack([old_desc, new_desc[keep_mask]])
                    updates_kpts.append((len(merged_kpts), merged_kpts.shape[1], merged_kpts.astype(np.float32).tobytes(), main_iid))
                    updates_desc.append((len(merged_desc), merged_desc.shape[1], merged_desc.astype(np.uint8).tobytes(), main_iid))
                    augmented_count += 1
            if updates_kpts:
                dst_conn.executemany("UPDATE keypoints SET rows=?, cols=?, data=? WHERE image_id=?", updates_kpts)
                dst_conn.executemany("UPDATE descriptors SET rows=?, cols=?, data=? WHERE image_id=?", updates_desc)
                dst_conn.commit()
    return augmented_count


def solve_umeyama_sim3(src_pts: np.ndarray, dst_pts: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute exact similarity transform dst ≈ s * R @ src + t from K >= 3 3D point pairs."""
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.shape[0] < 3 or src.shape != dst.shape:
        raise ValueError("Need >= 3 matched 3D points for Umeyama Sim(3)")
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xs = src - mu_s
    xd = dst - mu_d
    var_s = float(np.mean(np.sum(xs ** 2, axis=1)))
    if var_s < 1e-10:
        raise ValueError("Degenerate source point configuration for Sim(3)")
    cov = (xd.T @ xs) / src.shape[0]
    u, svals, vt = np.linalg.svd(cov)
    d_mat = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d_mat[2, 2] = -1.0
    rot = u @ d_mat @ vt
    scale = float(np.sum(svals * np.diag(d_mat)) / var_s)
    trans = mu_d - scale * (rot @ mu_s)
    return scale, rot, trans


def _average_so3(rotations: list[np.ndarray]) -> np.ndarray:
    """Project average of 3x3 rotation matrices onto SO(3) via SVD."""
    mat = np.sum(rotations, axis=0)
    u, _, vt = np.linalg.svd(mat)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def _estimate_internal_step_scale(
    images_dict: dict[str, dict],
    target_names: set[str],
    frame_positions: dict[str, np.ndarray],
    frame_chunk_ids: Optional[dict[str, int]] = None,
) -> Optional[float]:
    """Estimate meters-per-model-unit inside target_names from continuous adjacent ARCore steps."""
    ordered = sorted([n for n in target_names if n in images_dict and n in frame_positions], key=_natural_sort_key)
    ratios = []
    for k in range(len(ordered) - 1):
        n1, n2 = ordered[k], ordered[k + 1]
        if frame_chunk_ids:
            c1 = frame_chunk_ids.get(Path(n1).stem)
            c2 = frame_chunk_ids.get(Path(n2).stem)
            if c1 is not None and c2 is not None and c1 != c2:
                continue
        da = float(np.linalg.norm(frame_positions[n1] - frame_positions[n2]))
        dc = float(np.linalg.norm(images_dict[n1]["t_c2w"] - images_dict[n2]["t_c2w"]))
        if da >= 0.08 and dc > 1e-6:
            ratios.append(da / dc)
    if len(ratios) < 3:
        return None
    med = float(np.median(ratios))
    mad = float(np.median(np.abs(np.asarray(ratios) - med)))
    if med <= 0 or (mad / med) > 0.25:
        return None
    return med


def _estimate_internal_chord_scale(
    images_dict: dict[str, dict],
    target_names: set[str],
    frame_positions: dict[str, np.ndarray],
    frame_chunk_ids: Optional[dict[str, int]] = None,
    max_pairs: int = 400,
) -> Optional[float]:
    """Estimate meters-per-model-unit inside target_names from all same-chunk pairwise chords."""
    ordered = sorted([n for n in target_names if n in images_dict and n in frame_positions], key=_natural_sort_key)
    if len(ordered) < 2:
        return None
    pairs = [(ordered[i], ordered[j]) for i in range(len(ordered)) for j in range(i + 1, len(ordered))]
    if frame_chunk_ids:
        pairs = [
            (n1, n2) for n1, n2 in pairs
            if (frame_chunk_ids.get(Path(n1).stem) is None
                or frame_chunk_ids.get(Path(n2).stem) is None
                or frame_chunk_ids.get(Path(n1).stem) == frame_chunk_ids.get(Path(n2).stem))
        ]
    if len(pairs) > max_pairs:
        stride = max(1, len(pairs) // max_pairs)
        pairs = pairs[::stride][:max_pairs]

    ratios = []
    for n1, n2 in pairs:
        da = float(np.linalg.norm(frame_positions[n1] - frame_positions[n2]))
        dc = float(np.linalg.norm(images_dict[n1]["t_c2w"] - images_dict[n2]["t_c2w"]))
        if da >= 0.12 and dc > 1e-4:
            ratios.append(da / dc)
    if len(ratios) < 2:
        return None
    med = float(np.median(ratios))
    mad = float(np.median(np.abs(np.asarray(ratios) - med)))
    max_mad = 0.25 if len(ratios) == 2 else 0.35
    if med <= 0 or (mad / med) > max_mad:
        return None
    return med


def _estimate_visual_depth_scale(
    main_by_name: dict[str, dict],
    sub_by_name: dict[str, dict],
    shared_list: list[str],
    main_pts: Optional[dict[int, dict]],
    sub_pts: Optional[dict[int, dict]],
) -> tuple[Optional[float], int]:
    """Estimate (scale_main / scale_sub, sample_count) visually from shared 2D-3D point depths."""
    if not main_pts or not sub_pts:
        return None, 0
    ratios = []
    for sh in shared_list:
        m_im = main_by_name.get(sh)
        s_im = sub_by_name.get(sh)
        if not m_im or not s_im:
            continue
        m_ids = m_im.get("p3d_ids", [])
        s_ids = s_im.get("p3d_ids", [])
        m_c = m_im["t_c2w"]
        s_c = s_im["t_c2w"]
        for k in range(min(len(m_ids), len(s_ids))):
            mpid, spid = m_ids[k], s_ids[k]
            if mpid != -1 and spid != -1 and mpid in main_pts and spid in sub_pts:
                dm = float(np.linalg.norm(main_pts[mpid]["xyz"] - m_c))
                ds = float(np.linalg.norm(sub_pts[spid]["xyz"] - s_c))
                if dm > 1e-4 and ds > 1e-4:
                    ratios.append(dm / ds)
    if len(ratios) < 5:
        return None, 0
    med = float(np.median(ratios))
    mad = float(np.median(np.abs(np.asarray(ratios) - med)))
    if med <= 0 or (mad / med) > 0.35:
        return None, 0
    return med, len(ratios)


def _rot_err_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(r1 @ r2.T) - 1.0) / 2.0, -1.0, 1.0))))


def compute_submodel_to_main_sim3(
    main_imgs: dict[str, dict],
    sub_imgs: dict[str, dict],
    shared_names: list[str],
    rescued_names: list[str],
    frame_positions: Optional[dict[str, np.ndarray]] = None,
    frame_chunk_ids: Optional[dict[str, int]] = None,
    main_pts: Optional[dict[int, dict]] = None,
    sub_pts: Optional[dict[int, dict]] = None,
) -> Optional[tuple[float, np.ndarray, np.ndarray]]:
    """Estimate (scale, R, t) mapping sub-model world coords into main-model world coords."""
    if not shared_names:
        return None
    main_by_name = {Path(k).name: v for k, v in main_imgs.items()}
    sub_by_name = {Path(k).name: v for k, v in sub_imgs.items()}
    active_shared = [n for n in shared_names if n in main_by_name and n in sub_by_name]
    if not active_shared:
        return None

    if len(active_shared) >= 3:
        rel_rs = [main_by_name[n]["R_c2w"] @ sub_by_name[n]["R_c2w"].T for n in active_shared]
        best_rot_cluster: list[int] = []
        for idx_r, r0 in enumerate(rel_rs):
            cluster = [k for k, rk in enumerate(rel_rs) if _rot_err_deg(r0, rk) <= 15.0]
            if len(cluster) > len(best_rot_cluster):
                best_rot_cluster = cluster
        if len(best_rot_cluster) < 3:
            if best_rot_cluster:
                active_shared = [active_shared[k] for k in best_rot_cluster]
            else:
                best_single = max(
                    active_shared,
                    key=lambda nm: sum(1 for pid in main_by_name[nm].get("p3d_ids", []) if pid != -1),
                )
                active_shared = [best_single]
        else:
            cons_names = [active_shared[k] for k in best_rot_cluster]
            pts_sub = np.asarray([sub_by_name[n]["t_c2w"] for n in cons_names], dtype=np.float64)
            pts_main = np.asarray([main_by_name[n]["t_c2w"] for n in cons_names], dtype=np.float64)

            if len(cons_names) >= 2:
                pw_dists = [
                    float(np.linalg.norm(pts_main[a] - pts_main[b]))
                    for a in range(len(cons_names)) for b in range(a + 1, len(cons_names))
                ]
                main_span = float(np.median(pw_dists)) if pw_dists else 1.0
            else:
                main_span = 1.0
            pos_tol = max(0.15 * main_span, 0.15)

            n_cons = len(cons_names)
            all_triplets = list(itertools.combinations(range(n_cons), 3))
            if len(all_triplets) > 200:
                stride = max(1, len(all_triplets) // 200)
                triplets = all_triplets[::stride][:200]
            else:
                triplets = all_triplets

            best_inliers: list[int] = []
            best_med_pos = float("inf")
            for trip in triplets:
                idx_arr = list(trip)
                try:
                    s_cand, r_cand, t_cand = solve_umeyama_sim3(pts_sub[idx_arr], pts_main[idx_arr])
                except ValueError:
                    continue
                if not np.isfinite(s_cand) or s_cand <= 1e-4 or s_cand >= 1e4:
                    continue
                pred_pos = s_cand * (pts_sub @ r_cand.T) + t_cand
                pos_errs = np.linalg.norm(pred_pos - pts_main, axis=1)
                inl = []
                for k, nm in enumerate(cons_names):
                    ang = _rot_err_deg(r_cand @ sub_by_name[nm]["R_c2w"], main_by_name[nm]["R_c2w"])
                    if ang <= 15.0 and pos_errs[k] <= pos_tol:
                        inl.append(k)
                if inl:
                    med_p = float(np.median(pos_errs[inl]))
                    if len(inl) > len(best_inliers) or (len(inl) == len(best_inliers) and med_p < best_med_pos):
                        best_inliers = inl
                        best_med_pos = med_p

            if len(best_inliers) >= 3:
                try:
                    scale, rot, trans = solve_umeyama_sim3(pts_sub[best_inliers], pts_main[best_inliers])
                    if np.isfinite(scale) and 1e-4 < scale < 1e4:
                        rot_errs = [
                            _rot_err_deg(rot @ sub_by_name[cons_names[k]]["R_c2w"], main_by_name[cons_names[k]]["R_c2w"])
                            for k in best_inliers
                        ]
                        if float(np.median(rot_errs)) <= 15.0:
                            return float(scale), rot, trans
                except ValueError:
                    pass

            # Fall back to best single/pair bridge from rotation-consensus cluster when positions are near-collinear
            active_shared = cons_names[:2] if len(cons_names) >= 2 else cons_names

    # 1 or 2 shared bridge cameras (e.g. articulation bridge frame_00430):
    if len(active_shared) == 2:
        r0 = main_by_name[active_shared[0]]["R_c2w"] @ sub_by_name[active_shared[0]]["R_c2w"].T
        r1 = main_by_name[active_shared[1]]["R_c2w"] @ sub_by_name[active_shared[1]]["R_c2w"].T
        if _rot_err_deg(r0, r1) > 15.0:
            active_shared = [
                max(
                    active_shared,
                    key=lambda nm: sum(1 for pid in main_by_name[nm].get("p3d_ids", []) if pid != -1),
                )
            ]

    rel_rots = [main_by_name[n]["R_c2w"] @ sub_by_name[n]["R_c2w"].T for n in active_shared]
    rot = _average_so3(rel_rots)
    rot_errs = [
        _rot_err_deg(rot @ sub_by_name[n]["R_c2w"], main_by_name[n]["R_c2w"])
        for n in active_shared
    ]
    if max(rot_errs) > 15.0:
        return None

    scale_cam: Optional[float] = None
    if len(active_shared) == 2:
        d_main = float(np.linalg.norm(main_by_name[active_shared[0]]["t_c2w"] - main_by_name[active_shared[1]]["t_c2w"]))
        d_sub = float(np.linalg.norm(sub_by_name[active_shared[0]]["t_c2w"] - sub_by_name[active_shared[1]]["t_c2w"]))
        if d_main > 0.10 and d_sub > 1e-4:
            scale_cam = d_main / d_sub

    scale_vis, n_vis = _estimate_visual_depth_scale(main_by_name, sub_by_name, active_shared, main_pts, sub_pts)

    scale_chord: Optional[float] = None
    if frame_positions:
        m_main_scale = _estimate_internal_chord_scale(
            main_by_name, set(main_by_name.keys()), frame_positions, frame_chunk_ids
        )
        m_sub_scale = _estimate_internal_chord_scale(
            sub_by_name, set(rescued_names) | set(active_shared), frame_positions, frame_chunk_ids
        )
        if m_main_scale and m_sub_scale and m_main_scale > 1e-6:
            scale_chord = m_sub_scale / m_main_scale

    scale: Optional[float] = None
    if scale_cam is not None and scale_vis is not None:
        ratio = scale_cam / max(scale_vis, 1e-9)
        if 0.5 <= ratio <= 2.0:
            scale = scale_cam
        elif scale_chord is not None and scale_chord > 1e-9:
            err_cam = abs(np.log(max(scale_cam, 1e-9) / scale_chord))
            err_vis = abs(np.log(max(scale_vis, 1e-9) / scale_chord))
            best_c = scale_cam if err_cam <= err_vis else scale_vis
            if min(err_cam, err_vis) <= np.log(1.5):
                scale = best_c
            else:
                scale = scale_chord
        else:
            scale = scale_vis
    elif scale_cam is None:
        if scale_vis is not None and scale_chord is not None:
            ratio = scale_vis / max(scale_chord, 1e-9)
            scale = scale_vis if (n_vis >= 15 and 0.74 <= ratio <= 1.35) else scale_chord
        else:
            scale = scale_vis if scale_vis is not None else scale_chord
    else:
        if scale_chord is not None and not (0.5 <= (scale_cam / max(scale_chord, 1e-9)) <= 2.0):
            scale = scale_chord
        else:
            scale = scale_cam

    if scale is None or not np.isfinite(scale) or scale <= 1e-4 or scale >= 1e4:
        return None

    trans_votes = [
        main_by_name[n]["t_c2w"] - scale * (rot @ sub_by_name[n]["t_c2w"])
        for n in active_shared
    ]
    trans = np.mean(trans_votes, axis=0)
    return float(scale), rot, trans


def compute_submodel_to_main_sim3_from_3d_corrs(
    main_imgs: dict[str, dict],
    sub_imgs: dict[str, dict],
    main_pts: dict[int, dict],
    sub_pts: dict[int, dict],
    database_path: Path,
    id_to_name: dict[int, str],
    frame_rotations: Optional[dict[str, np.ndarray]] = None,
) -> Optional[tuple[float, np.ndarray, np.ndarray]]:
    """Estimate (scale, R, t) from 3D-3D point correspondences induced by verified 2D-2D DB matches."""
    if not main_pts or not sub_pts or not Path(database_path).is_file():
        return None
    main_by_name = {Path(k).name: v for k, v in main_imgs.items()}
    sub_by_name = {Path(k).name: v for k, v in sub_imgs.items()}

    u_world: Optional[np.ndarray] = None
    if frame_rotations:
        votes = []
        for nm, im in main_by_name.items():
            rot_gl = frame_rotations.get(nm, frame_rotations.get(Path(nm).stem))
            if rot_gl is None:
                continue
            r_cv = np.asarray(rot_gl, dtype=np.float64)[:3, :3] @ _VIO_OPENGL_TO_OPENCV
            g_arc = r_cv[1, :]
            g_norm = float(np.linalg.norm(g_arc))
            if g_norm < 1e-6:
                continue
            v_w = im["R_c2w"] @ (g_arc / g_norm)
            v_norm = float(np.linalg.norm(v_w))
            if v_norm > 1e-6:
                votes.append(v_w / v_norm)
        if len(votes) >= 5:
            uw = np.median(np.asarray(votes, dtype=np.float64), axis=0)
            un = float(np.linalg.norm(uw))
            if un > 1e-6:
                u_world = uw / un

    sub_grav_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    if u_world is not None and frame_rotations:
        for nm, s_im in sub_by_name.items():
            rot_gl = frame_rotations.get(nm, frame_rotations.get(Path(nm).stem))
            if rot_gl is None:
                continue
            r_cv = np.asarray(rot_gl, dtype=np.float64)[:3, :3] @ _VIO_OPENGL_TO_OPENCV
            g_arc = r_cv[1, :]
            g_norm = float(np.linalg.norm(g_arc))
            if g_norm > 1e-6:
                sub_grav_pairs.append((s_im["R_c2w"], g_arc / g_norm))

    def _gravity_ok(rot_cand: np.ndarray) -> bool:
        if u_world is None or not sub_grav_pairs:
            return True
        errs = [
            float(np.degrees(np.arccos(np.clip(np.dot((rot_cand @ r_sub).T @ u_world, g_arc), -1.0, 1.0))))
            for r_sub, g_arc in sub_grav_pairs
        ]
        return float(np.median(errs)) <= 25.0

    corrs: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    with sqlite3.connect(database_path) as conn:
        rows = conn.execute(
            "SELECT pair_id, rows, cols, data FROM two_view_geometries WHERE rows >= 12"
        ).fetchall()
    for pid, r_cnt, c_cnt, data in rows:
        if not data or r_cnt <= 0 or c_cnt < 2:
            continue
        i1, i2 = pair_id_to_image_ids(pid)
        n1, n2 = id_to_name.get(i1), id_to_name.get(i2)
        if not n1 or not n2:
            continue
        if n1 in sub_by_name and n2 in main_by_name:
            sub_im, main_im = sub_by_name[n1], main_by_name[n2]
            sub_col, main_col = 0, 1
        elif n2 in sub_by_name and n1 in main_by_name:
            sub_im, main_im = sub_by_name[n2], main_by_name[n1]
            sub_col, main_col = 1, 0
        else:
            continue
        sub_pids = sub_im.get("p3d_ids", [])
        main_pids = main_im.get("p3d_ids", [])
        matches = np.frombuffer(data, dtype=np.uint32).reshape(r_cnt, c_cnt)
        for row_m in matches:
            kp_sub = int(row_m[sub_col])
            kp_main = int(row_m[main_col])
            if 0 <= kp_sub < len(sub_pids) and 0 <= kp_main < len(main_pids):
                ps = sub_pids[kp_sub]
                pm = main_pids[kp_main]
                if ps != -1 and pm != -1 and ps in sub_pts and pm in main_pts:
                    key = (ps, pm)
                    if key not in corrs:
                        corrs[key] = (sub_pts[ps]["xyz"], main_pts[pm]["xyz"])

    if len(corrs) < 8:
        return None

    pts_sub = np.asarray([c[0] for c in corrs.values()], dtype=np.float64)
    pts_main = np.asarray([c[1] for c in corrs.values()], dtype=np.float64)

    sample_idx = np.linspace(0, len(pts_main) - 1, num=min(len(pts_main), 64), dtype=int)
    sample_main = pts_main[sample_idx]
    if len(sample_main) >= 2:
        diffs = sample_main[:, None, :] - sample_main[None, :, :]
        tri_u = np.triu_indices(len(sample_main), k=1)
        pw_dists = np.linalg.norm(diffs[tri_u], axis=1)
        main_span = float(np.median(pw_dists)) if len(pw_dists) else 1.0
    else:
        main_span = 1.0
    pos_tol = max(0.15 * main_span, 0.15)

    rng = np.random.default_rng(42)
    n_pts = len(pts_sub)
    best_inliers: np.ndarray = np.array([], dtype=int)
    best_med_err = float("inf")
    for _ in range(300):
        trip = rng.choice(n_pts, size=3, replace=False)
        try:
            s_cand, r_cand, t_cand = solve_umeyama_sim3(pts_sub[trip], pts_main[trip])
        except ValueError:
            continue
        if not np.isfinite(s_cand) or s_cand <= 1e-4 or s_cand >= 1e4:
            continue
        if not _gravity_ok(r_cand):
            continue
        pred = s_cand * (pts_sub @ r_cand.T) + t_cand
        errs = np.linalg.norm(pred - pts_main, axis=1)
        inl = np.where(errs <= pos_tol)[0]
        if len(inl) > 0:
            med_e = float(np.median(errs[inl]))
            if len(inl) > len(best_inliers) or (len(inl) == len(best_inliers) and med_e < best_med_err):
                best_inliers = inl
                best_med_err = med_e

    if len(best_inliers) < 6:
        return None
    try:
        scale, rot, trans = solve_umeyama_sim3(pts_sub[best_inliers], pts_main[best_inliers])
    except ValueError:
        return None
    if not np.isfinite(scale) or scale <= 1e-4 or scale >= 1e4 or not _gravity_ok(rot):
        return None
    return float(scale), rot, trans


def _attach_bridges_to_submodel(
    sdir: Path,
    stxt: Path,
    database_path: Path,
    images_dir: Path,
    reg_set: set[str],
    unreg_set: set[str],
    comp_dir: Path,
    sdir_name: str,
) -> tuple[Path, Path, list[str], list[str]]:
    """Run triangulator + relaxed image_registrator on a finished sub-model to attach bridge cameras."""
    orig_imgs = parse_images_txt(str(stxt / "images.txt"))
    orig_names = {Path(k).name for k in orig_imgs}
    orig_shared = sorted(orig_names & reg_set, key=_natural_sort_key)
    orig_rescued = sorted(orig_names & unreg_set, key=_natural_sort_key)

    attach_dir = comp_dir / f"attach_{sdir_name}"
    tri_bin = attach_dir / "tri_bin"
    reg_bin = attach_dir / "reg_bin"
    reg_txt = attach_dir / "reg_txt"
    tri_bin.mkdir(parents=True, exist_ok=True)
    reg_bin.mkdir(parents=True, exist_ok=True)

    try:
        _run_colmap_cmd([
            "colmap", "point_triangulator",
            "--database_path", str(database_path),
            "--image_path", str(images_dir),
            "--input_path", str(sdir),
            "--output_path", str(tri_bin),
            "--clear_points", "0",
            "--Mapper.tri_ignore_two_view_tracks", "0",
            "--Mapper.tri_min_angle", "1.0",
            "--Mapper.filter_min_tri_angle", "1.0",
        ])
        _run_colmap_cmd([
            "colmap", "image_registrator",
            "--database_path", str(database_path),
            "--input_path", str(tri_bin),
            "--output_path", str(reg_bin),
            "--Mapper.abs_pose_min_num_inliers", "10",
            "--Mapper.abs_pose_min_inlier_ratio", "0.05",
            "--Mapper.max_reg_trials", "10",
        ])
        _model_to_txt(reg_bin, reg_txt)
        allowed = orig_names | reg_set
        post_names = {Path(k).name for k in parse_images_txt(str(reg_txt / "images.txt"))}
        extra_unwanted = post_names - allowed
        if extra_unwanted:
            prune_model_colmap(str(reg_txt), extra_unwanted)
            _model_to_bin(reg_txt, reg_bin)
            post_names -= extra_unwanted
        new_shared = sorted(post_names & reg_set, key=_natural_sort_key)
        new_rescued = sorted(post_names & unreg_set, key=_natural_sort_key)
        if len(new_shared) > len(orig_shared):
            return reg_bin, reg_txt, new_shared, new_rescued
    except subprocess.CalledProcessError:
        pass
    return sdir, stxt, orig_shared, orig_rescued


def _inject_rescued_cameras(
    main_txt_dir: Path,
    sub_txt_dir: Path,
    rescued_names: list[str],
    scale: float,
    rot: np.ndarray,
    trans: np.ndarray,
    out_txt_dir: Path,
    db_name_to_id: dict[str, int],
) -> None:
    """Append Sim(3)-aligned rescued images to main model text files for triangulation + BA."""
    out_txt_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("cameras.txt", "points3D.txt"):
        shutil.copy2(main_txt_dir / fn, out_txt_dir / fn)

    main_img_lines = (main_txt_dir / "images.txt").read_text(encoding="utf-8").splitlines()
    sub_imgs = parse_images_txt(str(sub_txt_dir / "images.txt"))
    sub_by_name = {Path(k).name: v for k, v in sub_imgs.items()}

    existing_names = {Path(n).name for n in parse_images_txt(str(main_txt_dir / "images.txt"))}
    extra_lines: list[str] = []
    for nm in sorted(rescued_names, key=_natural_sort_key):
        if nm in existing_names or nm not in sub_by_name or nm not in db_name_to_id:
            continue
        sim = sub_by_name[nm]
        r_new_w2c = sim["R_w2c"] @ rot.T
        c_new = scale * (rot @ sim["t_c2w"]) + trans
        t_new_w2c = -r_new_w2c @ c_new
        q_new = rotmat2qvec(r_new_w2c)
        iid = db_name_to_id[nm]
        cam_id = sim["camera_id"]
        header = (
            f"{iid} {q_new[0]:.12g} {q_new[1]:.12g} {q_new[2]:.12g} {q_new[3]:.12g} "
            f"{t_new_w2c[0]:.12g} {t_new_w2c[1]:.12g} {t_new_w2c[2]:.12g} {cam_id} {nm}"
        )
        pts_line = " ".join(f"{xy[0]:.6g} {xy[1]:.6g} -1" for xy in sim["obs_xy"])
        extra_lines.extend([header, pts_line])

    combined = [ln for ln in main_img_lines if ln.strip() or ln.startswith("#")]
    # Maintain exact COLMAP header/body lines intact and append new 2-line records
    full_lines = main_img_lines[:]
    while full_lines and not full_lines[-1].strip():
        full_lines.pop()
    full_lines.extend(extra_lines)
    (out_txt_dir / "images.txt").write_text("\n".join(full_lines) + "\n", encoding="utf-8")


def _find_step_jump_outliers(
    by_name: dict[str, dict],
    newly_added_names: set[str],
    pts: dict[int, dict],
    frame_positions: Optional[dict[str, np.ndarray]],
    frame_chunk_ids: Optional[dict[str, int]],
    main_step_scale: Optional[float],
    max_step_jump_m: float = 0.70,
    unvalidated_existing: Optional[set[str]] = None,
) -> tuple[set[str], list[str]]:
    """Identify newly added frames causing same-chunk adjacent step jumps vs ARCore."""
    bad: set[str] = set()
    details: list[str] = []
    if not (main_step_scale and frame_positions):
        return bad, details

    ordered = sorted(by_name.keys(), key=_natural_sort_key)
    obs_counts = {
        nm: sum(1 for pid in im.get("p3d_ids", []) if pid != -1 and pid in pts)
        for nm, im in by_name.items()
    }
    for k in range(1, len(ordered)):
        n1, n2 = ordered[k - 1], ordered[k]
        if n1 not in newly_added_names and n2 not in newly_added_names:
            continue
        if frame_chunk_ids:
            c1 = frame_chunk_ids.get(Path(n1).stem)
            c2 = frame_chunk_ids.get(Path(n2).stem)
            if c1 is not None and c2 is not None and c1 != c2:
                continue
        if n1 in frame_positions and n2 in frame_positions:
            d_col_m = float(np.linalg.norm(by_name[n1]["t_c2w"] - by_name[n2]["t_c2w"])) * main_step_scale
            d_arc_m = float(np.linalg.norm(frame_positions[n1] - frame_positions[n2]))
            diff = abs(d_col_m - d_arc_m)
            if diff > max_step_jump_m:
                details.append(f"step_jump:{n1}->{n2}(col={d_col_m:.2f}m,arc={d_arc_m:.2f}m)")
                if unvalidated_existing and n1 in unvalidated_existing and n2 in newly_added_names:
                    bad.add(n1)
                elif unvalidated_existing and n2 in unvalidated_existing and n1 in newly_added_names:
                    bad.add(n2)
                elif n1 in newly_added_names and n2 not in newly_added_names:
                    bad.add(n1)
                elif n2 in newly_added_names and n1 not in newly_added_names:
                    bad.add(n2)
                elif diff > 1.20:
                    bad.add(n1)
                    bad.add(n2)
                else:
                    bad.add(n1 if obs_counts.get(n1, 0) < obs_counts.get(n2, 0) else n2)
    return bad, details


def _validated_existing_frames(
    existing_names: set[str],
    frame_chunk_ids: Optional[dict[str, int]],
) -> set[str]:
    """Return existing frames whose continuous chunk had >= 3 registered frames (circular RANSAC validated)."""
    if not frame_chunk_ids:
        return set(existing_names)
    counts: dict[int, int] = defaultdict(int)
    for n in existing_names:
        cid = frame_chunk_ids.get(Path(n).stem, frame_chunk_ids.get(n, 0))
        counts[cid] += 1
    return {
        n for n in existing_names
        if counts[frame_chunk_ids.get(Path(n).stem, frame_chunk_ids.get(n, 0))] >= 3
    }


def _verify_candidate_merge(
    candidate_txt_dir: Path,
    newly_added_names: set[str],
    frame_rotations: Optional[dict[str, np.ndarray]],
    frame_positions: Optional[dict[str, np.ndarray]],
    frame_chunk_ids: Optional[dict[str, int]],
    main_step_scale: Optional[float],
    existing_main_names: Optional[set[str]] = None,
) -> tuple[bool, set[str], str]:
    """Verify orientation consistency, step continuity, and 3D tracks of newly recovered frames."""
    if not newly_added_names:
        return False, set(), "no_added_frames"

    bad_rescued: set[str] = set()
    bad_unvalidated: set[str] = set()
    reasons: list[str] = []

    if frame_rotations:
        bad_ori = find_orientation_outlier_frames(
            candidate_txt_dir,
            frame_rotations,
            frame_chunk_ids=frame_chunk_ids,
            max_gravity_error_deg=25.0,
            max_yaw_fold_deg=35.0,
        )
        if existing_main_names:
            validated_existing = _validated_existing_frames(existing_main_names, frame_chunk_ids)
            bad_validated = {n: info for n, info in bad_ori.items() if n in validated_existing}
            if bad_validated:
                return (
                    False,
                    set(newly_added_names),
                    f"hijacked_existing_chunk:{sorted(bad_validated.items())[:4]}",
                )
            bad_unvalidated = {n for n in bad_ori if n in existing_main_names and n not in validated_existing}
            if bad_unvalidated:
                bad_rescued.update(bad_unvalidated)
                reasons.append(f"unvalidated_existing_outliers:{sorted(bad_unvalidated)[:4]}")
        bad_added = {n: info for n, info in bad_ori.items() if n in newly_added_names}
        if bad_added:
            bad_rescued.update(bad_added.keys())
            reasons.append(f"orientation_outliers:{sorted(bad_added.items())[:4]}")

    imgs = parse_images_txt(str(candidate_txt_dir / "images.txt"))
    by_name = {Path(k).name: v for k, v in imgs.items()}
    pts = parse_points3D_txt(str(candidate_txt_dir / "points3D.txt"))

    if bad_unvalidated:
        by_name_step = {k: v for k, v in by_name.items() if k not in bad_unvalidated}
    else:
        by_name_step = by_name
    unvalidated_set = (
        (existing_main_names - _validated_existing_frames(existing_main_names, frame_chunk_ids))
        if existing_main_names else None
    )
    step_bad, step_details = _find_step_jump_outliers(
        by_name_step,
        newly_added_names,
        pts,
        frame_positions,
        frame_chunk_ids,
        main_step_scale,
        max_step_jump_m=0.70,
        unvalidated_existing=unvalidated_set,
    )
    if step_bad:
        bad_rescued.update(step_bad)
        reasons.extend(step_details[:3])

    valid_obs: list[int] = []
    low_track_frames: set[str] = set()
    for n in newly_added_names:
        cnt = sum(1 for pid in by_name[n]["p3d_ids"] if pid != -1 and pid in pts) if n in by_name else 0
        valid_obs.append(cnt)
        if cnt < 8:
            low_track_frames.add(n)
    if low_track_frames:
        bad_rescued.update(low_track_frames)
        reasons.append(f"low_tracks:{sorted(low_track_frames)[:4]}")

    med_obs = float(np.median(valid_obs)) if valid_obs else 0.0
    if not bad_rescued and med_obs >= 12.0:
        return True, set(), "ok"
    if med_obs < 12.0:
        reasons.append(f"insufficient_3d_tracks(med={med_obs:.1f})")
    return False, bad_rescued, "; ".join(reasons) or "failed_verification"


def _partition_unregistered_components(
    unreg_set: set[str],
    adj: dict[str, list[tuple[str, int]]],
) -> list[list[str]]:
    """Partition unregistered frames into strong (>=25 inliers) then fallback (>=15) components."""
    visited: set[str] = set()
    components: list[list[str]] = []

    def _bfs(start: str, min_rows: int) -> list[str]:
        q = deque([start])
        visited.add(start)
        comp = []
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nxt, r in adj[cur]:
                if r >= min_rows and nxt in unreg_set and nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        return sorted(comp, key=_natural_sort_key)

    for u in sorted(unreg_set, key=_natural_sort_key):
        if u in visited:
            continue
        strong_nbrs = [nxt for nxt, r in adj[u] if r >= 25 and nxt in unreg_set and nxt not in visited]
        if strong_nbrs:
            comp = _bfs(u, 25)
            if len(comp) >= 2:
                components.append(comp)

    remaining = unreg_set - {n for comp in components for n in comp}
    visited = set()
    for u in sorted(remaining, key=_natural_sort_key):
        if u in visited:
            continue
        comp = _bfs(u, 15)
        if len(comp) >= 2:
            components.append(comp)

    return components


def _load_verified_adj(database_path: Path, id_to_name: dict[int, str], min_rows: int = 15) -> dict[str, list[tuple[str, int]]]:
    """Load symmetric verified adjacency graph from two_view_geometries."""
    adj: dict[str, list[tuple[str, int]]] = defaultdict(list)
    with sqlite3.connect(database_path) as conn:
        for pid, rows in conn.execute("SELECT pair_id, rows FROM two_view_geometries WHERE rows >= ?", (min_rows,)).fetchall():
            i1, i2 = pair_id_to_image_ids(pid)
            n1, n2 = id_to_name.get(i1), id_to_name.get(i2)
            if n1 and n2:
                adj[n1].append((n2, int(rows)))
                adj[n2].append((n1, int(rows)))
    return adj


def _run_targeted_lightglue_pairs(
    database_path: Path,
    pairs_to_match: list[tuple[int, int]],
    cur_txt_dir: Path,
    n_threads: int,
    frame_rotations: Optional[dict[str, np.ndarray]] = None,
    camera_params: Optional[tuple] = None,
    frame_chunk_ids: Optional[dict[str, int]] = None,
) -> int:
    """Match bounded unverified candidate pairs with GPU LightGlue and VIO/cycle filters."""
    if not pairs_to_match:
        return 0
    try:
        import torch
        if not torch.cuda.is_available():
            return 0
    except Exception:
        return 0

    with sqlite3.connect(database_path) as conn:
        existing_ver = {
            pair_id_to_image_ids(row[0])
            for row in conn.execute("SELECT pair_id FROM two_view_geometries WHERE rows >= 15").fetchall()
        }
    todo = [
        (min(a, b), max(a, b))
        for a, b in set(pairs_to_match)
        if a != b and (min(a, b), max(a, b)) not in existing_ver
    ]
    todo.sort()
    if not todo:
        return 0

    from pytorch_lightglue_matcher import run_pytorch_lightglue_matcher
    reg_poses = {
        Path(k).name: v["R_c2w"]
        for k, v in parse_images_txt(str(cur_txt_dir / "images.txt")).items()
    }
    run_pytorch_lightglue_matcher(
        database_path,
        pairs=todo,
        min_matches=10,
        device="cuda",
        max_keypoints=4096,
        num_threads=n_threads,
        frame_rotations=frame_rotations,
        camera_params=camera_params,
        frame_chunk_ids=frame_chunk_ids,
        registered_poses=reg_poses,
    )
    return len(todo)


def _inject_pnp_poses(
    main_txt_dir: Path,
    pnp_poses: dict[str, tuple[np.ndarray, np.ndarray]],
    db_path: Path,
    db_name_to_id: dict[str, int],
    out_txt_dir: Path,
) -> None:
    """Append PnP-estimated camera poses (with unlinked DB 2D keypoints) into COLMAP TXT files."""
    out_txt_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("cameras.txt", "points3D.txt"):
        shutil.copy2(main_txt_dir / fn, out_txt_dir / fn)
    cams = parse_cameras_txt(str(main_txt_dir / "cameras.txt"))
    cam_id = next(iter(sorted(cams.keys())))
    main_img_lines = (main_txt_dir / "images.txt").read_text(encoding="utf-8").splitlines()
    existing_names = {Path(n).name for n in parse_images_txt(str(main_txt_dir / "images.txt"))}

    extra_lines: list[str] = []
    with sqlite3.connect(db_path) as conn:
        for nm in sorted(pnp_poses.keys(), key=_natural_sort_key):
            if nm in existing_names or nm not in db_name_to_id:
                continue
            iid = db_name_to_id[nm]
            k_row = conn.execute("SELECT rows, cols, data FROM keypoints WHERE image_id=?", (iid,)).fetchone()
            if not k_row or k_row[0] == 0:
                continue
            kpts = np.frombuffer(k_row[2], dtype=np.float32).reshape(k_row[0], k_row[1])
            r_c2w, c_w = pnp_poses[nm]
            r_w2c = r_c2w.T
            t_w2c = -r_w2c @ c_w
            q_new = rotmat2qvec(r_w2c)
            header = (
                f"{iid} {q_new[0]:.12g} {q_new[1]:.12g} {q_new[2]:.12g} {q_new[3]:.12g} "
                f"{t_w2c[0]:.12g} {t_w2c[1]:.12g} {t_w2c[2]:.12g} {cam_id} {nm}"
            )
            pts_line = " ".join(f"{float(xy[0]):.6g} {float(xy[1]):.6g} -1" for xy in kpts[:, :2])
            extra_lines.extend([header, pts_line])

    full_lines = main_img_lines[:]
    while full_lines and not full_lines[-1].strip():
        full_lines.pop()
    full_lines.extend(extra_lines)
    (out_txt_dir / "images.txt").write_text("\n".join(full_lines) + "\n", encoding="utf-8")


def _stage4d_guided_pnp_rescue(
    database_path: Path,
    images_dir: Path,
    rec_dir: Path,
    cur_bin: Path,
    cur_txt: Path,
    all_image_names: list[str],
    reg_set: set[str],
    unreg_set: set[str],
    db_name_to_id: dict[str, int],
    id_to_name: dict[int, str],
    frame_rotations: Optional[dict[str, np.ndarray]],
    frame_positions: Optional[dict[str, np.ndarray]],
    frame_chunk_ids: Optional[dict[str, int]],
    main_step_scale: Optional[float],
    min_feature_prune: int,
    log: Callable[[str], None],
) -> tuple[Path, Path, set[str], set[str]]:
    """Stage 4D: Strictly VIO- & step-gated OpenCV RANSAC PnP + triangulation + BA for singletons."""
    import cv2

    cams = parse_cameras_txt(str(cur_txt / "cameras.txt"))
    if not cams:
        return cur_bin, cur_txt, reg_set, unreg_set
    cam = next(iter(cams.values()))
    p = cam["params"]
    if cam["model"] == "SIMPLE_PINHOLE":
        fx = fy = float(p[0])
        cx, cy = float(p[1]), float(p[2])
    else:
        fx, fy, cx, cy = float(p[0]), float(p[1]), float(p[2]), float(p[3])
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    with sqlite3.connect(database_path) as conn:
        kpt_map = {
            id_to_name[iid]: np.frombuffer(blob, dtype=np.float32).reshape(rows, cols)[:, :2]
            for iid, rows, cols, blob in conn.execute("SELECT image_id, rows, cols, data FROM keypoints").fetchall()
            if iid in id_to_name and rows > 0 and blob
        }
        ver_pairs: dict[str, list[tuple[str, int, np.ndarray]]] = defaultdict(list)
        for pid, rows, cols, blob in conn.execute(
            "SELECT pair_id, rows, cols, data FROM two_view_geometries WHERE rows >= 10"
        ).fetchall():
            if not blob:
                continue
            i1, i2 = pair_id_to_image_ids(pid)
            n1, n2 = id_to_name.get(i1), id_to_name.get(i2)
            if not n1 or not n2:
                continue
            m = np.frombuffer(blob, dtype=np.uint32).reshape(rows, cols)
            ver_pairs[n1].append((n2, int(rows), m))
            ver_pairs[n2].append((n1, int(rows), m[:, [1, 0]]))

    try:
        for pnp_it in range(2):
            if not unreg_set:
                break
            main_imgs = {Path(k).name: v for k, v in parse_images_txt(str(cur_txt / "images.txt")).items()}
            main_pts = parse_points3D_txt(str(cur_txt / "points3D.txt"))

            u_world = None
            chunk_yaw_cons: dict[int, float] = {}
            if frame_rotations:
                votes = []
                by_chunk_yaws: dict[int, list[tuple[float, float]]] = defaultdict(list)
                for nm, im in main_imgs.items():
                    r_gl = frame_rotations.get(nm, frame_rotations.get(Path(nm).stem))
                    if r_gl is None:
                        continue
                    r_cv = np.asarray(r_gl, dtype=np.float64)[:3, :3] @ _VIO_OPENGL_TO_OPENCV
                    v_w = im["R_c2w"] @ r_cv[1, :]
                    nv = float(np.linalg.norm(v_w))
                    if nv > 1e-6:
                        votes.append(v_w / nv)
                    c_id = 0 if not frame_chunk_ids else frame_chunk_ids.get(Path(nm).stem, frame_chunk_ids.get(nm, 0))
                    ra = im["R_c2w"] @ r_cv.T
                    yaw = float(np.degrees(np.arctan2(ra[0, 2], ra[0, 0])))
                    n_obs = float(max(1, min(300, sum(1 for pid in im["p3d_ids"] if pid != -1 and pid in main_pts))))
                    by_chunk_yaws[c_id].append((yaw, n_obs))
                if len(votes) >= 5:
                    uw = np.median(votes, axis=0)
                    nuw = float(np.linalg.norm(uw))
                    if nuw > 1e-6:
                        u_world = uw / nuw
                for c_id, items in by_chunk_yaws.items():
                    if len(items) >= 3:
                        cons, _, cnt = _weighted_circular_ransac(items, tol_deg=25.0)
                        if cnt >= 2:
                            chunk_yaw_cons[c_id] = cons

            pnp_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for u in sorted(unreg_set, key=_natural_sort_key):
                if u not in kpt_map:
                    continue
                uk = kpt_map[u]
                seen: set[tuple[int, int]] = set()
                pts2d: list[np.ndarray] = []
                pts3d: list[np.ndarray] = []
                for peer, _, m in ver_pairs.get(u, ()):
                    if peer not in main_imgs:
                        continue
                    p_ids = main_imgs[peer]["p3d_ids"]
                    for ui, pi in m:
                        ui_i, pi_i = int(ui), int(pi)
                        if ui_i < len(uk) and pi_i < len(p_ids):
                            p3id = p_ids[pi_i]
                            if p3id != -1 and p3id in main_pts and (ui_i, p3id) not in seen:
                                seen.add((ui_i, p3id))
                                pts2d.append(uk[ui_i])
                                pts3d.append(main_pts[p3id]["xyz"])
                if len(pts3d) < 8:
                    continue
                ok, rvec, tvec, inl = cv2.solvePnPRansac(
                    np.asarray(pts3d, dtype=np.float64),
                    np.asarray(pts2d, dtype=np.float64),
                    K,
                    None,
                    iterationsCount=1000,
                    reprojectionError=10.0,
                    confidence=0.999,
                )
                if not ok or inl is None or len(inl) < 8:
                    continue
                if (len(inl) / len(pts3d)) < 0.18 and len(inl) < 12:
                    continue

                r_w2c, _ = cv2.Rodrigues(rvec)
                r_c2w = r_w2c.T
                c_w = (-r_c2w @ tvec).ravel()

                if frame_rotations:
                    r_gl = frame_rotations.get(u, frame_rotations.get(Path(u).stem))
                    if r_gl is not None:
                        r_cv = np.asarray(r_gl, dtype=np.float64)[:3, :3] @ _VIO_OPENGL_TO_OPENCV
                        if u_world is not None:
                            grav_err = float(np.degrees(np.arccos(np.clip(np.dot(r_c2w.T @ u_world, r_cv[1, :]), -1.0, 1.0))))
                            if grav_err > 15.0:
                                continue
                        c_u = 0 if not frame_chunk_ids else frame_chunk_ids.get(Path(u).stem, frame_chunk_ids.get(u, 0))
                        if c_u in chunk_yaw_cons:
                            ra = r_c2w @ r_cv.T
                            yaw_u = float(np.degrees(np.arctan2(ra[0, 2], ra[0, 0])))
                            if abs(_wrap_angle_deg(yaw_u - chunk_yaw_cons[c_u])) > 20.0:
                                continue

                if main_step_scale and frame_positions and u in frame_positions:
                    c_u = 0 if not frame_chunk_ids else frame_chunk_ids.get(Path(u).stem, frame_chunk_ids.get(u, 0))
                    same_chunk_reg = [
                        nm for nm in main_imgs
                        if (0 if not frame_chunk_ids else frame_chunk_ids.get(Path(nm).stem, frame_chunk_ids.get(nm, 0))) == c_u
                        and nm in frame_positions
                    ]
                    ordered_sc = sorted(same_chunk_reg + [u], key=_natural_sort_key)
                    pos_u_idx = ordered_sc.index(u)
                    step_ok = True
                    for off in (-1, 1):
                        nb_idx = pos_u_idx + off
                        if 0 <= nb_idx < len(ordered_sc):
                            nbr = ordered_sc[nb_idx]
                            d_col_m = float(np.linalg.norm(c_w - main_imgs[nbr]["t_c2w"])) * main_step_scale
                            d_arc_m = float(np.linalg.norm(frame_positions[u] - frame_positions[nbr]))
                            if abs(d_col_m - d_arc_m) > 0.40:
                                step_ok = False
                                break
                    if not step_ok:
                        continue

                pnp_poses[u] = (r_c2w, c_w)

            if not pnp_poses:
                break

            cand_init_txt = rec_dir / f"stage4d_it{pnp_it}_init_txt"
            cand_init_bin = rec_dir / f"stage4d_it{pnp_it}_init_bin"
            cand_tri_bin = rec_dir / f"stage4d_it{pnp_it}_tri_bin"
            cand_tri_txt = rec_dir / f"stage4d_it{pnp_it}_tri_txt"
            _inject_pnp_poses(cur_txt, pnp_poses, database_path, db_name_to_id, cand_init_txt)
            _model_to_bin(cand_init_txt, cand_init_bin)
            cand_tri_bin.mkdir(parents=True, exist_ok=True)
            try:
                _run_colmap_cmd([
                    "colmap", "point_triangulator",
                    "--database_path", str(database_path),
                    "--image_path", str(images_dir),
                    "--input_path", str(cand_init_bin),
                    "--output_path", str(cand_tri_bin),
                    "--clear_points", "0",
                    "--Mapper.tri_ignore_two_view_tracks", "0",
                    "--Mapper.tri_min_angle", "1.0",
                    "--Mapper.filter_min_tri_angle", "1.0",
                ])
                _run_colmap_cmd([
                    "colmap", "bundle_adjuster",
                    "--input_path", str(cand_tri_bin),
                    "--output_path", str(cand_tri_bin),
                    "--BundleAdjustment.refine_focal_length", "0",
                    "--BundleAdjustment.refine_extra_params", "0",
                    "--BundleAdjustmentCeres.max_num_iterations", "50",
                ])
            except subprocess.CalledProcessError as exc:
                log(f"[colmap_recovery] Stage 4D iter {pnp_it} PnP triangulation/BA skipped ({exc}).")
                break

            _model_to_txt(cand_tri_bin, cand_tri_txt)
            newly = set(pnp_poses.keys())
            bad_new: set[str] = set()
            if frame_rotations:
                bad_4d = find_orientation_outlier_frames(
                    cand_tri_txt, frame_rotations, frame_chunk_ids=frame_chunk_ids,
                    max_gravity_error_deg=25.0, max_yaw_fold_deg=35.0,
                )
                validated_4d = _validated_existing_frames(reg_set, frame_chunk_ids)
                if any(n in validated_4d for n in bad_4d):
                    log(f"[colmap_recovery] Stage 4D iter {pnp_it} aborted: existing chunk consensus disturbed.")
                    break
                bad_new.update(set(bad_4d.keys()) & newly)

            tri_imgs = {Path(k).name: v for k, v in parse_images_txt(str(cand_tri_txt / "images.txt")).items()}
            tri_pts = parse_points3D_txt(str(cand_tri_txt / "points3D.txt"))
            step_bad_4d, _ = _find_step_jump_outliers(
                tri_imgs, newly, tri_pts, frame_positions, frame_chunk_ids, main_step_scale, max_step_jump_m=0.55
            )
            bad_new.update(step_bad_4d & newly)
            for nm in newly:
                obs_cnt = sum(1 for pid in tri_imgs[nm]["p3d_ids"] if pid != -1 and pid in tri_pts) if nm in tri_imgs else 0
                if obs_cnt < min_feature_prune:
                    bad_new.add(nm)

            if bad_new:
                prune_model_colmap(str(cand_tri_txt), bad_new)
                _model_to_bin(cand_tri_txt, cand_tri_bin)
                newly -= bad_new

            if newly:
                cur_bin = cand_tri_bin
                cur_txt = cand_tri_txt
                reg_set = {Path(k).name for k in parse_images_txt(str(cur_txt / "images.txt"))}
                unreg_set = set(all_image_names) - reg_set
                log(f"[colmap_recovery] Stage 4D PnP iter {pnp_it} rescued +{len(newly)} frame(s): {sorted(newly, key=_natural_sort_key)}")
            else:
                break
    finally:
        # Promptly free per-image keypoint/match arrays cached for OpenCV PnP
        kpt_map.clear()
        ver_pairs.clear()
        gc.collect()

    return cur_bin, cur_txt, reg_set, unreg_set


def recover_unregistered_submodels(
    database_path: Path,
    images_dir: Path,
    main_bin_dir: Path,
    work_dir: Path,
    all_image_names: list[str],
    frame_rotations: Optional[dict[str, np.ndarray]] = None,
    frame_positions: Optional[dict[str, np.ndarray]] = None,
    frame_chunk_ids: Optional[dict[str, int]] = None,
    num_threads: Optional[int] = None,
    log: Callable[[str], None] = print,
    camera_params: Optional[tuple] = None,
    min_feature_prune: int = 12,
    timings_out: Optional[dict[str, float]] = None,
) -> tuple[Path, Path]:
    """Recover unregistered frame clusters and singletons via iterative overlap sub-models, PnP, and BA.

    Runs only on unregistered frames `U` and their immediate boundary bridges so total runtime
    scales linearly with |U| rather than N. When `timings_out` is provided, populates atomic
    per-substage durations and frame recovery counts for telemetry and bottleneck analysis.

    Returns (updated_bin_dir, updated_txt_dir).
    """
    t_rec_total0 = time.perf_counter()
    n_threads_int = num_threads if (num_threads and num_threads > 0) else min(os.cpu_count() or 8, 16)
    n_threads = str(n_threads_int)
    rec_dir = work_dir / "colmap_recovery"
    rec_dir.mkdir(parents=True, exist_ok=True)

    cur_bin = rec_dir / "cur_bin"
    cur_txt = rec_dir / "cur_txt"
    shutil.copytree(main_bin_dir, cur_bin, dirs_exist_ok=True)
    _model_to_txt(cur_bin, cur_txt)

    main_imgs = parse_images_txt(str(cur_txt / "images.txt"))
    reg_set = {Path(k).name for k in main_imgs}
    unreg_set = set(all_image_names) - reg_set
    if not unreg_set:
        return cur_bin, cur_txt

    t_4b_intra = 0.0
    t_4b_map = 0.0
    t_4b_ba = 0.0
    t_4c_recycle = 0.0
    t_4c_nbr = 0.0
    t_4c_pretri = 0.0
    t_4c_reg = 0.0
    t_4d_pnp = 0.0
    reg_start = len(reg_set)

def _run_stage4b_stitch_rounds(
    *,
    database_path: Path,
    images_dir: Path,
    rec_dir: Path,
    cur_bin: Path,
    cur_txt: Path,
    all_image_names: list[str],
    reg_set: set[str],
    unreg_set: set[str],
    adj: dict[str, list[tuple[str, int]]],
    db_name_to_id: dict[str, int],
    id_to_name: dict[int, str],
    frame_rotations: Optional[dict[str, np.ndarray]],
    frame_positions: Optional[dict[str, np.ndarray]],
    frame_chunk_ids: Optional[dict[str, int]],
    main_step_scale: Optional[float],
    n_threads: str,
    log: Callable[[str], None],
    max_rounds: int = 4,
    prefix: str = "",
) -> tuple[Path, Path, set[str], set[str], Optional[float], bool]:
    """Run iterative overlap-included local sub-model mapping and Sim(3) stitching."""
    stage4b_merged = False
    for round_idx in range(max_rounds):
        if not unreg_set:
            break
        components = _partition_unregistered_components(unreg_set, adj)
        if not components:
            break

        round_progress = False
        for ci, comp in enumerate(components):
            comp_unreg = [u for u in comp if u in unreg_set]
            if len(comp_unreg) < 2:
                continue
            b_score: dict[str, int] = defaultdict(int)
            for u in comp_unreg:
                for nxt, r in adj[u]:
                    if nxt in reg_set and r >= 15:
                        b_score[nxt] += r
            if not b_score:
                continue

            ranked_bridges = sorted(b_score.items(), key=lambda item: (-item[1], _natural_sort_key(item[0])))
            top_bridges = [b for b, _ in ranked_bridges[:8]]
            sub_list = sorted(set(comp_unreg) | set(top_bridges), key=_natural_sort_key)

            comp_dir = rec_dir / f"{prefix}round{round_idx}_comp_{ci}"
            comp_dir.mkdir(parents=True, exist_ok=True)
            list_file = comp_dir / "image_list.txt"
            list_file.write_text("\n".join(sub_list) + "\n", encoding="utf-8")
            sub_out = comp_dir / "models"
            sub_out.mkdir(exist_ok=True)

            try:
                _run_colmap_cmd([
                    "colmap", "mapper",
                    "--database_path", str(database_path),
                    "--image_path", str(images_dir),
                    "--Mapper.image_list_path", str(list_file),
                    "--output_path", str(sub_out),
                    "--Mapper.multiple_models", "1",
                    "--Mapper.min_model_size", "3",
                    "--Mapper.init_min_tri_angle", "4",
                    "--Mapper.init_min_num_inliers", "25",
                    "--Mapper.ba_refine_focal_length", "0",
                    "--Mapper.ba_refine_extra_params", "0",
                    "--Mapper.structure_less_registration_fallback", "0",
                    "--Mapper.abs_pose_min_num_inliers", "10",
                    "--Mapper.abs_pose_min_inlier_ratio", "0.06",
                    "--Mapper.max_reg_trials", "10",
                    "--Mapper.tri_ignore_two_view_tracks", "0",
                    "--Mapper.tri_min_angle", "1.0",
                    "--Mapper.filter_min_tri_angle", "1.0",
                    "--Mapper.num_threads", n_threads,
                ])
            except subprocess.CalledProcessError:
                continue

            sub_dirs = sorted([d for d in sub_out.iterdir() if d.is_dir()])
            scored_subs = []
            for sdir in sub_dirs:
                stxt = comp_dir / f"txt_{sdir.name}"
                _model_to_txt(sdir, stxt)
                s_imgs = parse_images_txt(str(stxt / "images.txt"))
                s_names = {Path(k).name for k in s_imgs}
                shared = sorted(s_names & reg_set, key=_natural_sort_key)
                rescued = sorted(s_names & unreg_set, key=_natural_sort_key)
                if rescued and (shared or len(rescued) >= 3):
                    scored_subs.append((len(rescued), len(shared), sdir, stxt, shared, rescued))
            scored_subs.sort(key=lambda item: (-item[0], -item[1]))

            for _, _, sdir, stxt, shared, rescued in scored_subs:
                rescued = [n for n in rescued if n in unreg_set]
                if not rescued:
                    continue

                sdir_name = sdir.name
                if len(rescued) >= 3 and len(shared) < 2:
                    sdir, stxt, shared, rescued = _attach_bridges_to_submodel(
                        sdir, stxt, database_path, images_dir, reg_set, unreg_set, comp_dir, sdir_name
                    )
                    rescued = [n for n in rescued if n in unreg_set]
                    if not rescued:
                        continue

                if frame_rotations:
                    bad_sub = find_orientation_outlier_frames(
                        stxt, frame_rotations, frame_chunk_ids=frame_chunk_ids,
                        max_gravity_error_deg=25.0, max_yaw_fold_deg=35.0,
                    )
                    bad_rescued_pre = set(bad_sub.keys()) & set(rescued)
                    if len(bad_rescued_pre) > max(1, int(0.35 * len(rescued))):
                        log(f"[colmap_recovery] Skipping {prefix}round{round_idx}_comp_{ci}/{sdir_name}: {len(bad_rescued_pre)}/{len(rescued)} rescued frames failed internal orientation guard.")
                        continue
                    rescued = [n for n in rescued if n not in bad_rescued_pre]
                    if not rescued:
                        continue

                main_imgs = parse_images_txt(str(cur_txt / "images.txt"))
                main_pts = parse_points3D_txt(str(cur_txt / "points3D.txt"))
                sub_imgs = parse_images_txt(str(stxt / "images.txt"))
                sub_pts = parse_points3D_txt(str(stxt / "points3D.txt"))
                validated_existing = _validated_existing_frames(reg_set, frame_chunk_ids)
                unval_existing = reg_set - validated_existing

                sim3 = None
                if shared:
                    shared_for_sim3 = [n for n in shared if n in validated_existing] or shared
                    sim3 = compute_submodel_to_main_sim3(
                        main_imgs, sub_imgs, shared_for_sim3, rescued,
                        frame_positions=frame_positions, frame_chunk_ids=frame_chunk_ids,
                        main_pts=main_pts, sub_pts=sub_pts,
                    )
                if sim3 is None and len(rescued) >= 3:
                    sim3 = compute_submodel_to_main_sim3_from_3d_corrs(
                        main_imgs, sub_imgs, main_pts, sub_pts, database_path, id_to_name,
                        frame_rotations=frame_rotations,
                    )
                if sim3 is None:
                    log(f"[colmap_recovery] {prefix}round{round_idx} Comp {ci}/{sdir_name}: Sim(3) unavailable (shared={len(shared)}).")
                    continue
                scale, rot, trans = sim3

                cand_txt_init = comp_dir / f"cand_init_{sdir_name}"
                cand_bin_init = comp_dir / f"cand_bin_init_{sdir_name}"
                cand_bin_tri = comp_dir / f"cand_bin_tri_{sdir_name}"
                cand_txt_tri = comp_dir / f"cand_txt_tri_{sdir_name}"
                _inject_rescued_cameras(cur_txt, stxt, rescued, scale, rot, trans, cand_txt_init, db_name_to_id)

                # Pre-triangulation / pre-BA fast sanity check in 0.02s
                unval_pruned: set[str] = set()
                if frame_rotations:
                    bad_init = find_orientation_outlier_frames(
                        cand_txt_init, frame_rotations, frame_chunk_ids=frame_chunk_ids,
                        max_gravity_error_deg=25.0, max_yaw_fold_deg=35.0,
                    )
                    bad_existing_init = {n: info for n, info in bad_init.items() if n in validated_existing}
                    if bad_existing_init:
                        log(f"[colmap_recovery] Fast-rejected {prefix}round{round_idx}_comp_{ci}/{sdir_name}: hijacked_existing_chunk_pre:{sorted(bad_existing_init.items())[:4]}")
                        continue
                    unval_bad = (set(bad_init.keys()) & reg_set) - validated_existing
                    bad_init_rescued = set(bad_init.keys()) & set(rescued)
                    max_trim = max(2, int(0.25 * len(rescued)))
                    if len(bad_init_rescued) > max_trim or (bad_init_rescued and (len(rescued) - len(bad_init_rescued)) < 2):
                        log(f"[colmap_recovery] Fast-rejected {prefix}round{round_idx}_comp_{ci}/{sdir_name} ({len(rescued)} frames): pre_ori_outliers={sorted(bad_init_rescued)[:4]}")
                        continue
                    if bad_init_rescued:
                        rescued = [n for n in rescued if n not in bad_init_rescued]
                        _inject_rescued_cameras(cur_txt, stxt, rescued, scale, rot, trans, cand_txt_init, db_name_to_id)
                    if unval_bad:
                        prune_model_colmap(str(cand_txt_init), unval_bad)
                        unval_pruned.update(unval_bad)
                        log(f"[colmap_recovery] Pre-pruned {len(unval_bad)} unvalidated <3-frame chunk outlier(s): {sorted(unval_bad)}")

                if main_step_scale and frame_positions:
                    init_by = {Path(k).name: v for k, v in parse_images_txt(str(cand_txt_init / "images.txt")).items()}
                    step_bad_init, step_det_init = _find_step_jump_outliers(
                        init_by, set(rescued), main_pts, frame_positions, frame_chunk_ids, main_step_scale,
                        max_step_jump_m=0.90, unvalidated_existing=(unval_existing - unval_pruned),
                    )
                    step_bad_unval = step_bad_init & unval_existing
                    if step_bad_unval:
                        prune_model_colmap(str(cand_txt_init), step_bad_unval)
                        unval_pruned.update(step_bad_unval)
                        log(f"[colmap_recovery] Pre-pruned {len(step_bad_unval)} unvalidated step-jump outlier(s): {sorted(step_bad_unval)}")
                    if len(step_bad_init & set(rescued)) > max(2, int(0.25 * len(rescued))):
                        log(f"[colmap_recovery] Fast-rejected {prefix}round{round_idx}_comp_{ci}/{sdir_name}: pre_step_jumps={step_det_init[:3]}")
                        continue

                _model_to_bin(cand_txt_init, cand_bin_init)
                cand_bin_tri.mkdir(parents=True, exist_ok=True)
                try:
                    _run_colmap_cmd([
                        "colmap", "point_triangulator",
                        "--database_path", str(database_path),
                        "--image_path", str(images_dir),
                        "--input_path", str(cand_bin_init),
                        "--output_path", str(cand_bin_tri),
                        "--clear_points", "0",
                        "--Mapper.tri_ignore_two_view_tracks", "0",
                        "--Mapper.tri_min_angle", "1.0",
                        "--Mapper.filter_min_tri_angle", "1.0",
                    ])
                except subprocess.CalledProcessError as exc:
                    log(f"[colmap_recovery] {prefix}round{round_idx} Comp {ci}/{sdir_name}: triangulation failed ({exc}).")
                    continue

                _model_to_txt(cand_bin_tri, cand_txt_tri)
                final_rescued = set(rescued)
                ok, bad_post, reason = _verify_candidate_merge(
                    cand_txt_tri, final_rescued, frame_rotations, frame_positions, frame_chunk_ids, main_step_scale,
                    existing_main_names=(reg_set - unval_pruned),
                )
                if (
                    not ok
                    and bad_post
                    and len(bad_post & final_rescued) <= max(2, int(0.25 * len(final_rescued)))
                    and (len(final_rescued) - len(bad_post & final_rescued)) >= 2
                ):
                    try:
                        prune_model_colmap(str(cand_txt_tri), bad_post)
                        _model_to_bin(cand_txt_tri, cand_bin_tri)
                        final_rescued -= bad_post
                        ok, _, reason = _verify_candidate_merge(
                            cand_txt_tri, final_rescued, frame_rotations, frame_positions, frame_chunk_ids, main_step_scale,
                            existing_main_names=(reg_set - unval_pruned - bad_post),
                        )
                    except subprocess.CalledProcessError as exc:
                        ok = False
                        reason = f"surgical_prune_failed:{exc}"

                if not ok:
                    log(f"[colmap_recovery] Rejected sub-model {prefix}round{round_idx}_comp_{ci}/{sdir_name} ({len(rescued)} frames, shared={len(shared)}): {reason}")
                    continue

                cur_bin = cand_bin_tri
                cur_txt = cand_txt_tri
                reg_set = {Path(k).name for k in parse_images_txt(str(cur_txt / "images.txt"))}
                unreg_set = set(all_image_names) - reg_set
                main_step_scale = (
                    _estimate_internal_step_scale(
                        {Path(k).name: v for k, v in parse_images_txt(str(cur_txt / "images.txt")).items()},
                        reg_set,
                        frame_positions,
                        frame_chunk_ids,
                    )
                    if frame_positions else main_step_scale
                )
                round_progress = True
                stage4b_merged = True
                log(
                    f"[colmap_recovery] Merged sub-model {prefix}round{round_idx}_comp_{ci}/{sdir_name}: "
                    f"+{len(final_rescued)} frames (shared={len(shared)}, scale={scale:.4f}), "
                    f"total registered={len(reg_set)}/{len(all_image_names)}."
                )

        if not round_progress:
            break

    return cur_bin, cur_txt, reg_set, unreg_set, main_step_scale, stage4b_merged


def recover_unregistered_submodels(
    database_path: Path,
    images_dir: Path,
    main_bin_dir: Path,
    work_dir: Path,
    all_image_names: list[str],
    frame_rotations: Optional[dict[str, np.ndarray]] = None,
    frame_positions: Optional[dict[str, np.ndarray]] = None,
    frame_chunk_ids: Optional[dict[str, int]] = None,
    num_threads: Optional[int] = None,
    log: Callable[[str], None] = print,
    camera_params: Optional[tuple] = None,
    min_feature_prune: int = 12,
    timings_out: Optional[dict[str, float]] = None,
) -> tuple[Path, Path]:
    """Recover unregistered frame clusters and singletons via iterative overlap sub-models, PnP, and BA.

    Runs only on unregistered frames `U` and their immediate boundary bridges so total runtime
    scales linearly with |U| rather than N. When `timings_out` is provided, populates atomic
    per-substage durations and frame recovery counts for telemetry and bottleneck analysis.

    Returns (updated_bin_dir, updated_txt_dir).
    """
    t_rec_total0 = time.perf_counter()
    n_threads_int = num_threads if (num_threads and num_threads > 0) else min(os.cpu_count() or 8, 16)
    n_threads = str(n_threads_int)
    rec_dir = work_dir / "colmap_recovery"
    rec_dir.mkdir(parents=True, exist_ok=True)

    cur_bin = rec_dir / "cur_bin"
    cur_txt = rec_dir / "cur_txt"
    shutil.copytree(main_bin_dir, cur_bin, dirs_exist_ok=True)
    _model_to_txt(cur_bin, cur_txt)

    main_imgs = parse_images_txt(str(cur_txt / "images.txt"))
    reg_set = {Path(k).name for k in main_imgs}
    unreg_set = set(all_image_names) - reg_set
    if not unreg_set:
        return cur_bin, cur_txt

    t_4b_intra = 0.0
    t_4b_map = 0.0
    t_4b_ba = 0.0
    t_4c_recycle = 0.0
    t_4c_nbr = 0.0
    t_4c_pretri = 0.0
    t_4c_reg = 0.0
    t_4d_pnp = 0.0
    reg_start = len(reg_set)

    with sqlite3.connect(database_path) as conn:
        db_name_to_id = {Path(r[1]).name: int(r[0]) for r in conn.execute("SELECT image_id, name FROM images").fetchall()}
        id_to_name = {v: k for k, v in db_name_to_id.items()}
    adj = _load_verified_adj(database_path, id_to_name, min_rows=15)

    # Stage 4B-1: Bounded O(|U|) dense intra-component GPU LightGlue matching (for |comp| <= 30)
    t_4b_intra0 = time.perf_counter()
    init_components = _partition_unregistered_components(unreg_set, adj)
    intra_pairs: list[tuple[int, int]] = []
    for comp in init_components:
        if not (2 <= len(comp) <= 30):
            continue
        comp_ids = [db_name_to_id[nm] for nm in comp if nm in db_name_to_id]
        for a_idx in range(len(comp_ids)):
            for b_idx in range(a_idx + 1, len(comp_ids)):
                u_id, v_id = comp_ids[a_idx], comp_ids[b_idx]
                intra_pairs.append((min(u_id, v_id), max(u_id, v_id)))
        b_score_init: dict[str, int] = defaultdict(int)
        for u in comp:
            for nxt, r in adj[u]:
                if nxt in reg_set and r >= 15:
                    b_score_init[nxt] += r
        for bridge, _ in sorted(b_score_init.items(), key=lambda item: (-item[1], _natural_sort_key(item[0])))[:6]:
            bid = db_name_to_id.get(bridge)
            if bid is not None:
                for u_id in comp_ids:
                    intra_pairs.append((min(u_id, bid), max(u_id, bid)))
    if intra_pairs:
        matched_intra = _run_targeted_lightglue_pairs(
            database_path, intra_pairs, cur_txt, n_threads_int,
            frame_rotations=frame_rotations, camera_params=camera_params, frame_chunk_ids=frame_chunk_ids,
        )
        if matched_intra > 0:
            log(f"[colmap_recovery] Stage 4B intra-component LightGlue matched {matched_intra} dense O(|U|) pair(s).")
            adj = _load_verified_adj(database_path, id_to_name, min_rows=15)
    t_4b_intra = time.perf_counter() - t_4b_intra0

    # Stage 4B-2: Iterative overlap-included local sub-model mapping + cross-checked Sim(3) stitching
    t_4b_map0 = time.perf_counter()
    main_step_scale = (
        _estimate_internal_step_scale(
            {Path(k).name: v for k, v in main_imgs.items()},
            reg_set,
            frame_positions,
            frame_chunk_ids,
        )
        if frame_positions else None
    )

    cur_bin, cur_txt, reg_set, unreg_set, main_step_scale, stage4b_merged = _run_stage4b_stitch_rounds(
        database_path=database_path,
        images_dir=images_dir,
        rec_dir=rec_dir,
        cur_bin=cur_bin,
        cur_txt=cur_txt,
        all_image_names=all_image_names,
        reg_set=reg_set,
        unreg_set=unreg_set,
        adj=adj,
        db_name_to_id=db_name_to_id,
        id_to_name=id_to_name,
        frame_rotations=frame_rotations,
        frame_positions=frame_positions,
        frame_chunk_ids=frame_chunk_ids,
        main_step_scale=main_step_scale,
        n_threads=n_threads,
        log=log,
        max_rounds=4,
        prefix="",
    )
    t_4b_map = time.perf_counter() - t_4b_map0
    reg_after_4b = len(reg_set)

    if stage4b_merged:
        t_4b_ba0 = time.perf_counter()
        try:
            _run_colmap_cmd([
                "colmap", "bundle_adjuster",
                "--input_path", str(cur_bin),
                "--output_path", str(cur_bin),
                "--BundleAdjustment.refine_focal_length", "0",
                "--BundleAdjustment.refine_extra_params", "0",
                "--BundleAdjustmentCeres.max_num_iterations", "60",
            ])
            _model_to_txt(cur_bin, cur_txt)
            reg_set = {Path(k).name for k in parse_images_txt(str(cur_txt / "images.txt"))}
            unreg_set = set(all_image_names) - reg_set
            main_step_scale = (
                _estimate_internal_step_scale(
                    {Path(k).name: v for k, v in parse_images_txt(str(cur_txt / "images.txt")).items()},
                    reg_set,
                    frame_positions,
                    frame_chunk_ids,
                )
                if frame_positions else main_step_scale
            )
        except subprocess.CalledProcessError as exc:
            log(f"[colmap_recovery] Post-Stage-4B global BA skipped ({exc}).")
        t_4b_ba = time.perf_counter() - t_4b_ba0

    # Stage 4C-1: Recycle isolated low-obs registered frames (< min_feature_prune) for clean Stage 4C/4D re-registration
    t_4c_recycle0 = time.perf_counter()
    cur_imgs_check = {Path(k).name: v for k, v in parse_images_txt(str(cur_txt / "images.txt")).items()}
    cur_pts_check = parse_points3D_txt(str(cur_txt / "points3D.txt"))
    low_obs_reg = sorted([
        nm for nm, im in cur_imgs_check.items()
        if sum(1 for pid in im.get("p3d_ids", []) if pid != -1 and pid in cur_pts_check) < min_feature_prune
    ], key=_natural_sort_key)
    if 0 < len(low_obs_reg) <= 5:
        prune_model_colmap(str(cur_txt), set(low_obs_reg))
        _model_to_bin(cur_txt, cur_bin)
        reg_set = {Path(k).name for k in parse_images_txt(str(cur_txt / "images.txt"))}
        unreg_set = set(all_image_names) - reg_set
        log(f"[colmap_recovery] Recycled {len(low_obs_reg)} low-obs (<{min_feature_prune}) frame(s) for clean re-registration: {low_obs_reg}")
    del cur_imgs_check, cur_pts_check
    t_4c_recycle = time.perf_counter() - t_4c_recycle0

    # Stage 4C-2: Neighbor-pair triangulation boost among top-5 registered peers of remaining unregistered frames
    if unreg_set:
        t_4c_nbr0 = time.perf_counter()
        adj12 = _load_verified_adj(database_path, id_to_name, min_rows=12)
        nbr_pairs: list[tuple[int, int]] = []
        for u in sorted(unreg_set, key=_natural_sort_key):
            reg_nbrs = sorted(
                [(nbr, r) for nbr, r in adj12.get(u, ()) if nbr in reg_set],
                key=lambda item: (-item[1], _natural_sort_key(item[0])),
            )[:5]
            nbr_ids = [db_name_to_id[nm] for nm, _ in reg_nbrs if nm in db_name_to_id]
            for a_i in range(len(nbr_ids)):
                for b_i in range(a_i + 1, len(nbr_ids)):
                    nbr_pairs.append((min(nbr_ids[a_i], nbr_ids[b_i]), max(nbr_ids[a_i], nbr_ids[b_i])))
            if len(nbr_pairs) >= 150:
                nbr_pairs = nbr_pairs[:150]
                break
        if nbr_pairs:
            matched_nbr = _run_targeted_lightglue_pairs(
                database_path, nbr_pairs, cur_txt, n_threads_int,
                frame_rotations=frame_rotations, camera_params=camera_params, frame_chunk_ids=frame_chunk_ids,
            )
            if matched_nbr > 0:
                log(f"[colmap_recovery] Stage 4C neighbor-pair boost matched {matched_nbr} pair(s) among registered border peers.")
        adj12.clear()
        t_4c_nbr = time.perf_counter() - t_4c_nbr0

    # Stage 4C-3: Pre-triangulation + two-pass guided image_registrator for remaining singletons
    reg_before_4c = len(reg_set)
    if unreg_set:
        t_4c_pretri0 = time.perf_counter()
        pre_tri_bin = rec_dir / "stage4c_pre_tri"
        pre_tri_bin.mkdir(parents=True, exist_ok=True)
        try:
            _run_colmap_cmd([
                "colmap", "point_triangulator",
                "--database_path", str(database_path),
                "--image_path", str(images_dir),
                "--input_path", str(cur_bin),
                "--output_path", str(pre_tri_bin),
                "--clear_points", "0",
                "--Mapper.tri_ignore_two_view_tracks", "0",
                "--Mapper.tri_min_angle", "1.0",
                "--Mapper.filter_min_tri_angle", "1.0",
            ])
            cur_bin = pre_tri_bin
            _model_to_txt(cur_bin, cur_txt)
        except subprocess.CalledProcessError as exc:
            log(f"[colmap_recovery] Stage 4C pre-triangulation skipped ({exc}).")
        t_4c_pretri = time.perf_counter() - t_4c_pretri0

        t_4c_reg0 = time.perf_counter()
        for it in range(2):
            if not unreg_set:
                break
            reg_bin = rec_dir / f"stage4c_it{it}_reg"
            tri_bin = rec_dir / f"stage4c_it{it}_tri"
            reg_bin.mkdir(parents=True, exist_ok=True)
            tri_bin.mkdir(parents=True, exist_ok=True)
            try:
                _run_colmap_cmd([
                    "colmap", "image_registrator",
                    "--database_path", str(database_path),
                    "--input_path", str(cur_bin),
                    "--output_path", str(reg_bin),
                    "--Mapper.abs_pose_min_num_inliers", "12",
                    "--Mapper.abs_pose_min_inlier_ratio", "0.18",
                    "--Mapper.max_reg_trials", "10",
                ])
                reg_txt = rec_dir / f"stage4c_it{it}_reg_txt"
                _model_to_txt(reg_bin, reg_txt)
                post_names = {Path(k).name for k in parse_images_txt(str(reg_txt / "images.txt"))}
                newly = post_names - reg_set
                if not newly:
                    break

                _run_colmap_cmd([
                    "colmap", "point_triangulator",
                    "--database_path", str(database_path),
                    "--image_path", str(images_dir),
                    "--input_path", str(reg_bin),
                    "--output_path", str(tri_bin),
                    "--clear_points", "0",
                    "--Mapper.tri_ignore_two_view_tracks", "0",
                    "--Mapper.tri_min_angle", "1.0",
                    "--Mapper.filter_min_tri_angle", "1.0",
                ])
                _run_colmap_cmd([
                    "colmap", "bundle_adjuster",
                    "--input_path", str(tri_bin),
                    "--output_path", str(tri_bin),
                    "--BundleAdjustment.refine_focal_length", "0",
                    "--BundleAdjustment.refine_extra_params", "0",
                    "--BundleAdjustmentCeres.max_num_iterations", "50",
                ])
                tri_txt = rec_dir / f"stage4c_it{it}_tri_txt"
                _model_to_txt(tri_bin, tri_txt)

                bad_new: set[str] = set()
                if frame_rotations:
                    bad_4c = find_orientation_outlier_frames(
                        tri_txt, frame_rotations, frame_chunk_ids=frame_chunk_ids,
                        max_gravity_error_deg=25.0, max_yaw_fold_deg=35.0,
                    )
                    validated_4c = _validated_existing_frames(reg_set, frame_chunk_ids)
                    if any(n in validated_4c for n in bad_4c):
                        bad_new = set(newly)
                    else:
                        bad_new.update(set(bad_4c.keys()) & (newly | (reg_set - validated_4c)))

                tri_imgs = {Path(k).name: v for k, v in parse_images_txt(str(tri_txt / "images.txt")).items()}
                tri_pts = parse_points3D_txt(str(tri_txt / "points3D.txt"))
                step_bad_4c, _ = _find_step_jump_outliers(
                    tri_imgs, newly, tri_pts, frame_positions, frame_chunk_ids, main_step_scale, max_step_jump_m=0.70
                )
                bad_new.update(step_bad_4c & newly)

                if bad_new:
                    prune_model_colmap(str(tri_txt), bad_new)
                    _model_to_bin(tri_txt, tri_bin)
                    newly -= bad_new

                if newly:
                    cur_bin = tri_bin
                    cur_txt = tri_txt
                    reg_set = {Path(k).name for k in parse_images_txt(str(cur_txt / "images.txt"))}
                    unreg_set = set(all_image_names) - reg_set
                    log(f"[colmap_recovery] Stage 4C iter {it} rescued +{len(newly)} frame(s): {sorted(newly, key=_natural_sort_key)}")
                else:
                    break
            except subprocess.CalledProcessError as exc:
                log(f"[colmap_recovery] Stage 4C iter {it} image_registrator skipped ({exc}).")
                break
        t_4c_reg = time.perf_counter() - t_4c_reg0
    reg_after_4c = len(reg_set)

    # Post-Stage-4C follow-up Stage 4B pass if Stage 4C newly bridged an unregistered cluster
    post4c_rescued = 0
    if reg_after_4c > reg_before_4c and unreg_set:
        adj_post4c = _load_verified_adj(database_path, id_to_name, min_rows=15)
        post4c_comps = _partition_unregistered_components(unreg_set, adj_post4c)
        if any(len(c) >= 2 for c in post4c_comps):
            t_post4c0 = time.perf_counter()
            reg_pre_post4c = len(reg_set)
            cur_bin, cur_txt, reg_set, unreg_set, main_step_scale, post4c_merged = _run_stage4b_stitch_rounds(
                database_path=database_path,
                images_dir=images_dir,
                rec_dir=rec_dir,
                cur_bin=cur_bin,
                cur_txt=cur_txt,
                all_image_names=all_image_names,
                reg_set=reg_set,
                unreg_set=unreg_set,
                adj=adj_post4c,
                db_name_to_id=db_name_to_id,
                id_to_name=id_to_name,
                frame_rotations=frame_rotations,
                frame_positions=frame_positions,
                frame_chunk_ids=frame_chunk_ids,
                main_step_scale=main_step_scale,
                n_threads=n_threads,
                log=log,
                max_rounds=2,
                prefix="post4c_",
            )
            t_4b_map += time.perf_counter() - t_post4c0
            if post4c_merged:
                post4c_rescued = max(0, len(reg_set) - reg_pre_post4c)
                t_post4c_ba0 = time.perf_counter()
                try:
                    _run_colmap_cmd([
                        "colmap", "bundle_adjuster",
                        "--input_path", str(cur_bin),
                        "--output_path", str(cur_bin),
                        "--BundleAdjustment.refine_focal_length", "0",
                        "--BundleAdjustment.refine_extra_params", "0",
                        "--BundleAdjustmentCeres.max_num_iterations", "60",
                    ])
                    _model_to_txt(cur_bin, cur_txt)
                    reg_set = {Path(k).name for k in parse_images_txt(str(cur_txt / "images.txt"))}
                    unreg_set = set(all_image_names) - reg_set
                    main_step_scale = (
                        _estimate_internal_step_scale(
                            {Path(k).name: v for k, v in parse_images_txt(str(cur_txt / "images.txt")).items()},
                            reg_set,
                            frame_positions,
                            frame_chunk_ids,
                        )
                        if frame_positions else main_step_scale
                    )
                except subprocess.CalledProcessError as exc:
                    log(f"[colmap_recovery] Post-4C Stage-4B global BA skipped ({exc}).")
                t_4b_ba += time.perf_counter() - t_post4c_ba0
        adj_post4c.clear()
    reg_before_4d = len(reg_set)

    # Stage 4D: Strictly VIO- and step-guarded OpenCV RANSAC PnP + triangulation + BA
    if unreg_set:
        t_4d0 = time.perf_counter()
        cur_bin, cur_txt, reg_set, unreg_set = _stage4d_guided_pnp_rescue(
            database_path=database_path,
            images_dir=images_dir,
            rec_dir=rec_dir,
            cur_bin=cur_bin,
            cur_txt=cur_txt,
            all_image_names=all_image_names,
            reg_set=reg_set,
            unreg_set=unreg_set,
            db_name_to_id=db_name_to_id,
            id_to_name=id_to_name,
            frame_rotations=frame_rotations,
            frame_positions=frame_positions,
            frame_chunk_ids=frame_chunk_ids,
            main_step_scale=main_step_scale,
            min_feature_prune=min_feature_prune,
            log=log,
        )
        t_4d_pnp = time.perf_counter() - t_4d0
    reg_after_4d = len(reg_set)

    t_rec_total = time.perf_counter() - t_rec_total0
    if timings_out is not None:
        timings_out["stage4b_intra_lightglue_s"] = round(t_4b_intra, 3)
        timings_out["stage4b_submodel_mapping_s"] = round(t_4b_map, 3)
        timings_out["stage4b_global_ba_s"] = round(t_4b_ba, 3)
        timings_out["stage4c_low_obs_recycle_s"] = round(t_4c_recycle, 3)
        timings_out["stage4c_neighbor_boost_s"] = round(t_4c_nbr, 3)
        timings_out["stage4c_pre_triangulation_s"] = round(t_4c_pretri, 3)
        timings_out["stage4c_registrator_s"] = round(t_4c_reg, 3)
        timings_out["stage4d_guided_pnp_s"] = round(t_4d_pnp, 3)
        timings_out["recovery_total_s"] = round(t_rec_total, 3)
        timings_out["stage4b_rescued_frames"] = float(max(0, reg_after_4b - reg_start) + post4c_rescued)
        timings_out["stage4c_rescued_frames"] = float(max(0, reg_after_4c - reg_before_4c))
        timings_out["stage4d_rescued_frames"] = float(max(0, reg_after_4d - reg_before_4d))

    log(
        f"[colmap_recovery] Atomic recovery timings (total={t_rec_total:.2f}s, {reg_start}->{reg_after_4d}): "
        f"4B_intra={t_4b_intra:.2f}s, 4B_map={t_4b_map:.2f}s, 4B_ba={t_4b_ba:.2f}s, "
        f"4C_recycle={t_4c_recycle:.2f}s, 4C_nbr={t_4c_nbr:.2f}s, 4C_pretri={t_4c_pretri:.2f}s, "
        f"4C_reg={t_4c_reg:.2f}s, 4D_pnp={t_4d_pnp:.2f}s."
    )
    adj.clear()
    gc.collect()
    return cur_bin, cur_txt
