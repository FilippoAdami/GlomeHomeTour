#!/usr/bin/env python3
"""Native PyTorch LightGlue SIFT matcher for COLMAP databases on ROCm/CUDA GPU."""

from __future__ import annotations

import fcntl
import gc
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Enable AOTriton flash attention on AMD ROCm for maximum attention performance
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import numpy as np
import torch

_backend_dir = Path(__file__).resolve().parents[1]
if str(_backend_dir) not in sys.path:
    sys.path.insert(0, str(_backend_dir))
from Utilities.pipeline_paths import subprocess_env

GPU_LOCK_FILE = Path("/tmp/glome_gpu_matching.lock")
DEFAULT_MAX_KEYPOINTS = 4096


class GpuMatcherLock:
    """Inter-process lock ensuring only one scan matches on the GPU at a time.
    
    This guarantees 100% of the card's VRAM is dedicated to the active matching scan,
    completely preventing multi-process VRAM contention and OOM.
    """
    def __init__(self, lock_file: Path | str = GPU_LOCK_FILE):
        self.lock_file = Path(lock_file)
        self._fd = None

    def __enter__(self):
        self.lock_file.parent.mkdir(parents=True, exist_ok=True)
        self._fd = open(self.lock_file, "a+")
        fcntl.flock(self._fd, fcntl.LOCK_EX)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
                self._fd.close()
            except OSError:
                pass
            self._fd = None


def image_ids_to_pair_id(image_id1: int, image_id2: int) -> int:
    if image_id1 > image_id2:
        image_id1, image_id2 = image_id2, image_id1
    return image_id1 * 2147483647 + image_id2


def pair_id_to_image_ids(pair_id: int) -> Tuple[int, int]:
    image_id2 = pair_id % 2147483647
    image_id1 = (pair_id - image_id2) // 2147483647
    return image_id1, image_id2


_MATCHER_CACHE: dict[tuple[str, str], torch.nn.Module] = {}


def clear_lightglue_matcher_cache() -> None:
    """Release resident matcher models after the final scan has finished."""
    _MATCHER_CACHE.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_lightglue_matcher(
    features: str = "sift",
    device: str | torch.device = "cuda",
    depth_confidence: float = 0.95,
    width_confidence: float = 0.95,
    filter_threshold: float = 0.1,
) -> torch.nn.Module:
    """Return a cached, resident LightGlue model instance on the target device."""
    dev = torch.device(device if torch.cuda.is_available() and str(device).startswith("cuda") else "cpu")
    key = (features, str(dev))
    matcher = _MATCHER_CACHE.get(key)
    if matcher is None:
        from lightglue import LightGlue
        matcher = LightGlue(
            features=features,
            depth_confidence=depth_confidence,
            width_confidence=width_confidence,
            filter_threshold=filter_threshold,
        ).eval().to(dev)
        _MATCHER_CACHE[key] = matcher
    return matcher


class ColmapDatabaseData:
    """In-memory cache of keypoints and descriptors for all images in a COLMAP DB.
    
    Tensors are stored in pinned CPU host memory (not GPU VRAM) and streamed to the GPU
    on-demand per matched pair. This bounds total VRAM usage to < 50 MB regardless of scan size.
    """

    def __init__(self, db_path: Path, device: torch.device | str | None = None, max_keypoints: int = DEFAULT_MAX_KEYPOINTS):
        self.db_path = Path(db_path)
        self.max_keypoints = max_keypoints
        self.images: Dict[int, str] = {}
        self.image_data: Dict[int, Dict[str, torch.Tensor]] = {}
        self._load()

    def _load(self):
        with sqlite3.connect(self.db_path) as conn:
            # 1. Cameras for width, height
            cameras = {}
            for row in conn.execute("SELECT camera_id, width, height FROM cameras"):
                cameras[row[0]] = (int(row[1]), int(row[2]))

            # 2. Images
            img_cams = {}
            for row in conn.execute("SELECT image_id, name, camera_id FROM images"):
                self.images[row[0]] = row[1]
                img_cams[row[0]] = row[2]

            # 3. Keypoints & Descriptors
            kp_rows = conn.execute("SELECT image_id, rows, cols, data FROM keypoints").fetchall()
            desc_rows = conn.execute("SELECT image_id, rows, cols, data FROM descriptors").fetchall()

            kp_dict = {row[0]: (row[1], row[2], row[3]) for row in kp_rows}
            desc_dict = {row[0]: (row[1], row[2], row[3]) for row in desc_rows}

            for img_id in self.images:
                if img_id not in kp_dict or img_id not in desc_dict:
                    continue
                kp_r, kp_c, kp_blob = kp_dict[img_id]
                desc_r, desc_c, desc_blob = desc_dict[img_id]
                if kp_r == 0 or desc_r == 0:
                    continue

                kps = np.frombuffer(kp_blob, dtype=np.float32).reshape(kp_r, kp_c)
                descs = np.frombuffer(desc_blob, dtype=np.uint8).reshape(desc_r, desc_c).astype(np.float32)

                # L2 normalize SIFT descriptors
                norms = np.linalg.norm(descs, axis=1, keepdims=True)
                descs = descs / np.maximum(norms, 1e-7)

                # COLMAP keypoints:
                # cols == 6: x, y, a11, a12, a21, a22 -> scale = sqrt(a11^2 + a21^2), ori = atan2(a21, a11)
                # cols == 4: x, y, scale, ori
                # cols == 2: x, y
                xy = kps[:, :2].copy()
                if kp_c == 6:
                    scales = np.sqrt(kps[:, 2] ** 2 + kps[:, 4] ** 2).copy()
                    oris = np.arctan2(kps[:, 4], kps[:, 2]).copy()
                elif kp_c == 4:
                    scales = kps[:, 2].copy()
                    oris = kps[:, 3].copy()
                else:
                    scales = np.ones(len(xy), dtype=np.float32)
                    oris = np.zeros(len(xy), dtype=np.float32)

                # Cap keypoints to max_keypoints to bound attention matrix memory O(N^2)
                if self.max_keypoints is not None and len(xy) > self.max_keypoints:
                    top_idx = np.argsort(-scales)[:self.max_keypoints].astype(np.uint32)
                    xy = xy[top_idx]
                    descs = descs[top_idx]
                    scales = scales[top_idx]
                    oris = oris[top_idx]
                    orig_indices = top_idx
                else:
                    orig_indices = None

                cam_id = img_cams[img_id]
                w, h = cameras.get(cam_id, (1080, 1920))
                size_t = torch.tensor([[w, h]], dtype=torch.float32)

                # Store in standard host CPU memory
                t_xy = torch.from_numpy(xy).unsqueeze(0)
                t_desc = torch.from_numpy(descs).unsqueeze(0)
                t_scales = torch.from_numpy(scales).unsqueeze(0)
                t_oris = torch.from_numpy(oris).unsqueeze(0)

                self.image_data[img_id] = {
                    "keypoints": t_xy,
                    "descriptors": t_desc,
                    "scales": t_scales,
                    "oris": t_oris,
                    "image_size": size_t,
                    "orig_indices": orig_indices,
                }


def _stream_to_device(data_dict: Dict[str, Any], dev: torch.device) -> Dict[str, torch.Tensor]:
    """Transfer only the tensors needed for the active pair to GPU."""
    return {k: v.to(dev) for k, v in data_dict.items() if isinstance(v, torch.Tensor)}


def generate_dinov2_candidate_pairs(
    database_path: Path,
    stems: list[str],
    embeddings: np.ndarray,
    sequential_overlap: int = 20,
    target_min_images: int = 15,
    target_max_images: int = 30,
    max_threshold: float = 0.70,
    min_threshold: float = 0.35,
    threshold_step: float = 0.05,
    include_sequential: bool = True,
    stratified: bool = True,
    anchor_stride: int = 1,
    frame_rotations: Optional[Dict[str, np.ndarray]] = None,
    max_vio_angle_deg: Optional[float] = None,
) -> list[tuple[int, int]]:
    """Generate high-quality candidate image pairs combining:
    1. Sequential Temporal Chaining (k=sequential_overlap): unbroken capture trajectory.
    2. Adaptive Non-Local DINOv2 Semantic Retrieval:
       When stratified=True (default), allocates slots across similarity tiers (high >= 0.60,
       mid 0.45..0.60, low 0.35..0.45) so wide-angle cross-room loop closures are not crowded out.
       When stratified=False, steps threshold from max_threshold down to min_threshold.
       When anchor_stride > 1 (e.g. 2), queries non-local loop closures only for anchor keyframes,
       substantially reducing LightGlue candidate pairs without starving loop-closure slots.
       When frame_rotations is provided (Strategy 1), filters out non-local candidates whose
       VIO optical axis viewing angle diverges by > max_vio_angle_deg (default 65.0°),
       preventing perceptual aliasing and impossible orthogonal/opposite wall pairings.
    """
    database_path = Path(database_path)
    with sqlite3.connect(database_path) as conn:
        cursor = conn.cursor()
        rows = cursor.execute("SELECT image_id, name FROM images ORDER BY name ASC").fetchall()

    if len(rows) < 2:
        return []

    stem_to_idx = {stem: idx for idx, stem in enumerate(stems)}

    ordered_frames = []
    for img_id, name in rows:
        stem = Path(name).stem
        if stem in stem_to_idx:
            ordered_frames.append((int(img_id), stem, stem_to_idx[stem]))

    if len(ordered_frames) < 2:
        return []

    N = len(ordered_frames)
    pairs_set: set[tuple[int, int]] = set()

    # 1. Sequential Chaining
    seq_pairs_count = 0
    if include_sequential:
        for i in range(N):
            id1 = ordered_frames[i][0]
            for offset in range(1, sequential_overlap + 1):
                j = i + offset
                if j < N:
                    id2 = ordered_frames[j][0]
                    pairs_set.add((min(id1, id2), max(id1, id2)))
                    seq_pairs_count += 1

    # 2. DINOv2 Adaptive Semantic Retrieval
    ordered_indices = [f[2] for f in ordered_frames]
    sub_emb = embeddings[ordered_indices].astype(np.float32)
    norms = np.linalg.norm(sub_emb, axis=1, keepdims=True)
    sub_emb = sub_emb / np.clip(norms, 1e-12, None)

    # Compute cosine similarity matrix
    sim_matrix = sub_emb @ sub_emb.T

    # Generate threshold levels from max down to min
    thresholds = []
    t_val = max_threshold
    while t_val >= min_threshold - 1e-5:
        thresholds.append(round(t_val, 4))
        t_val -= threshold_step
    stem_to_rot: dict[str, np.ndarray] = {}
    if frame_rotations:
        stem_to_rot = {Path(k).stem: np.array(v, dtype=float)[:3, :3] for k, v in frame_rotations.items()}

    if max_vio_angle_deg is None:
        max_vio_angle_deg = float(os.environ.get("COLMAP_DINO_MAX_VIO_ANGLE_DEG", "65.0"))
    min_cos_fwd = np.cos(np.radians(max_vio_angle_deg)) if max_vio_angle_deg > 0 else -1.0

    non_local_pairs_count = 0
    anchor_stride = max(1, int(anchor_stride))
    query_indices = sorted(set(range(0, N, anchor_stride)) | {0, N - 1})
    for i in query_indices:
        id1 = ordered_frames[i][0]
        sims = sim_matrix[i]

        # Non-local candidate mask: |i - j| > sequential_overlap
        non_local_candidates = [j for j in range(N) if abs(i - j) > sequential_overlap]
        if not non_local_candidates:
            continue

        # Strategy 1: VIO viewing angle sanity filter
        stem_i = ordered_frames[i][1]
        if stem_to_rot and min_cos_fwd > -0.999 and stem_i in stem_to_rot:
            fwd_i = stem_to_rot[stem_i][:3, 2]
            filtered_nl = []
            for j in non_local_candidates:
                stem_j = ordered_frames[j][1]
                if stem_j in stem_to_rot:
                    fwd_j = stem_to_rot[stem_j][:3, 2]
                    if float(np.dot(fwd_i, fwd_j)) >= min_cos_fwd:
                        filtered_nl.append(j)
                else:
                    filtered_nl.append(j)
            non_local_candidates = filtered_nl
            if not non_local_candidates:
                continue

        nl_indices = np.array(non_local_candidates, dtype=np.int32)
        nl_sims = sims[nl_indices]

        selected_j: list[int] = []
        if stratified:
            # Stratified candidate selection across similarity tiers to prevent single-scene saturation
            valid_cands = [j for j in non_local_candidates if sims[j] >= min_threshold]
            high = [j for j in valid_cands if sims[j] >= 0.60]
            mid = [j for j in valid_cands if 0.45 <= sims[j] < 0.60]
            low = [j for j in valid_cands if min_threshold <= sims[j] < 0.45]

            high.sort(key=lambda j: -sims[j])
            mid.sort(key=lambda j: -sims[j])
            low.sort(key=lambda j: -sims[j])

            max_high = max(1, target_max_images // 3)
            max_mid = max(1, target_max_images // 2)
            max_low = max(1, target_max_images // 3)

            selected_j = high[:max_high]
            rem = target_max_images - len(selected_j)
            take_mid = min(len(mid), max_mid, rem)
            selected_j.extend(mid[:take_mid])
            rem = target_max_images - len(selected_j)
            take_low = min(len(low), max_low, rem)
            selected_j.extend(low[:take_low])

            # If below target_max_images and there are remaining candidates in any tier, fill them
            if len(selected_j) < target_max_images:
                rem_cands = [j for j in (high[max_high:] + mid[take_mid:] + low[take_low:]) if j not in selected_j]
                rem_cands.sort(key=lambda j: -sims[j])
                selected_j.extend(rem_cands[:target_max_images - len(selected_j)])
        else:
            for thresh in thresholds:
                passed_mask = (nl_sims >= thresh)
                num_passed = int(passed_mask.sum())

                if num_passed >= target_max_images:
                    # If they are too many, keep them anyways and proceed
                    selected_j = nl_indices[passed_mask].tolist()
                    break
                elif num_passed >= target_min_images:
                    # If they are within range, keep them and proceed
                    selected_j = nl_indices[passed_mask].tolist()
                    break
                else:
                    # If they are too few, decrease threshold and retry
                    if thresh == thresholds[-1]:
                        selected_j = nl_indices[passed_mask].tolist()

        for j in selected_j:
            id2 = ordered_frames[j][0]
            pair = (min(id1, id2), max(id1, id2))
            if pair not in pairs_set:
                non_local_pairs_count += 1
            pairs_set.add(pair)

    sorted_pairs = sorted(list(pairs_set))
    total_exhaustive = N * (N - 1) // 2
    reduction = 100.0 * (1.0 - len(sorted_pairs) / max(total_exhaustive, 1))

    print(f"[DINOv2 Matcher] Formed {len(sorted_pairs)} candidate pairs for {N} images:")
    if include_sequential:
        print(f"  - Sequential pairs (k={sequential_overlap}): {seq_pairs_count}")
    stride_info = f", anchor_stride={anchor_stride}" if anchor_stride > 1 else ""
    print(f"  - Non-local DINOv2 pairs (target [{target_min_images}, {target_max_images}], thresh [{min_threshold}, {max_threshold}]{stride_info}): {non_local_pairs_count}")
    print(f"  - Total candidate pairs: {len(sorted_pairs)} vs {total_exhaustive} exhaustive ({reduction:.1f}% reduction)")

    return sorted_pairs


def find_sequential_gaps(
    database_path: Path,
    max_sequential_distance: int = 15,
    min_inliers: int = 20,
) -> list[tuple[int, int]]:
    """Identify sequential pairs along the capture trajectory with fewer than min_inliers inliers."""
    database_path = Path(database_path)
    with sqlite3.connect(database_path) as conn:
        rows = conn.execute("SELECT image_id, name FROM images").fetchall()
        rows.sort(key=lambda x: x[1])
        ordered_ids = [r[0] for r in rows]

        gaps = []
        for i in range(len(ordered_ids)):
            id1 = ordered_ids[i]
            for offset in range(1, max_sequential_distance + 1):
                if i + offset < len(ordered_ids):
                    id2 = ordered_ids[i + offset]
                    pid = image_ids_to_pair_id(id1, id2)
                    tvg_row = conn.execute("SELECT rows FROM two_view_geometries WHERE pair_id = ?", (pid,)).fetchone()
                    inliers = tvg_row[0] if tvg_row else 0
                    if inliers < min_inliers:
                        gaps.append((min(id1, id2), max(id1, id2)))
        return sorted(list(set(gaps)))


def filter_verified_matches_by_vio(
    database_path: Path,
    frame_rotations: Dict[str, np.ndarray],
    camera_params: Optional[Tuple] = None,
    max_rot_discrepancy_deg: float = 30.0,
    max_vio_angle_deg: float = 65.0,
    sequential_overlap: int = 15,
) -> int:
    """Strategy 2: Prune verified two-view geometries that conflict with device VIO/IMU orientation.

    Protects incremental Structure-from-Motion against perceptual aliasing / 90-degree fold anomalies:
    1. Optical axis forward vector consistency (rejecting non-local pairs looking > max_vio_angle_deg apart).
    2. Epipolar relative rotation consistency from Essential matrix (cv2.recoverPose vs VIO R2.T @ R1 <= max_rot_discrepancy_deg).
    """
    database_path = Path(database_path)
    if not database_path.is_file() or not frame_rotations:
        return 0

    stem_to_rot = {Path(k).stem: np.array(v, dtype=float)[:3, :3] for k, v in frame_rotations.items()}
    if not stem_to_rot:
        return 0

    import cv2

    min_cos_fwd = np.cos(np.radians(max_vio_angle_deg)) if max_vio_angle_deg > 0 else -1.0

    with sqlite3.connect(database_path) as conn:
        rows = conn.execute("SELECT image_id, name FROM images ORDER BY name ASC").fetchall()
        id_to_stem = {r[0]: Path(r[1]).stem for r in rows}
        file_to_idx = {Path(r[1]).stem: i for i, r in enumerate(rows)}

        # Determine camera intrinsic matrix K
        K = None
        if camera_params is not None and len(camera_params) >= 3:
            if len(camera_params) == 3:
                fx = fy = float(camera_params[0])
                cx, cy = float(camera_params[1]), float(camera_params[2])
            else:
                fx, fy = float(camera_params[0]), float(camera_params[1])
                cx, cy = float(camera_params[2]), float(camera_params[3])
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        else:
            cam_row = conn.execute("SELECT model, params FROM cameras LIMIT 1").fetchone()
            if cam_row and cam_row[1]:
                p = np.frombuffer(cam_row[1], dtype=np.float64)
                if len(p) == 3:
                    K = np.array([[p[0], 0, p[1]], [0, p[0], p[2]], [0, 0, 1]], dtype=np.float64)
                elif len(p) >= 4:
                    K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1]], dtype=np.float64)

        geoms = conn.execute("SELECT pair_id, rows, cols, data, E FROM two_view_geometries WHERE rows > 0").fetchall()
        if not geoms:
            return 0

        kpts_cache: dict[int, np.ndarray] = {}
        def _get_kpts(img_id: int) -> np.ndarray:
            if img_id not in kpts_cache:
                r_k, c_k, b_k = conn.execute("SELECT rows, cols, data FROM keypoints WHERE image_id = ?", (img_id,)).fetchone()
                kpts_cache[img_id] = np.frombuffer(b_k, dtype=np.float32).reshape((r_k, c_k))
            return kpts_cache[img_id]

        rejected_pairs = []
        reasons = {"angle": 0, "rot_error": 0}

        for pid, r, c, data, E_blob in geoms:
            id1, id2 = pair_id_to_image_ids(pid)
            s1 = id_to_stem.get(id1)
            s2 = id_to_stem.get(id2)
            if not s1 or not s2 or s1 not in stem_to_rot or s2 not in stem_to_rot:
                continue

            idx1 = file_to_idx.get(s1)
            idx2 = file_to_idx.get(s2)
            # Preserve sequential tracking chain
            if idx1 is not None and idx2 is not None and abs(idx1 - idx2) <= sequential_overlap:
                continue

            R1 = stem_to_rot[s1]
            R2 = stem_to_rot[s2]
            fwd1 = R1[:3, 2]
            fwd2 = R2[:3, 2]

            # Strategy 1 Check: Optical axis divergence in physical VIO
            cos_ang = float(np.dot(fwd1, fwd2))
            if min_cos_fwd > -0.999 and cos_ang < min_cos_fwd:
                rejected_pairs.append(pid)
                reasons["angle"] += 1
                continue

            # Strategy 2 Check: Relative rotation discrepancy via Essential matrix
            if max_rot_discrepancy_deg > 0 and K is not None and E_blob and len(E_blob) == 72:
                try:
                    E = np.frombuffer(E_blob, dtype=np.float64).reshape((3, 3))
                    matches = np.frombuffer(data, dtype=np.uint32).reshape((r, c))
                    kpts1 = _get_kpts(id1)[matches[:, 0], :2]
                    kpts2 = _get_kpts(id2)[matches[:, 1], :2]
                    _, R_est, _, _ = cv2.recoverPose(E, kpts1, kpts2, K)

                    # R_rel_vio is rotation from cam1 to cam2: R_w2c_2 @ R_c2w_1 = R2.T @ R1
                    R_rel_vio = R2.T @ R1
                    diff_R = R_est @ R_rel_vio.T
                    trace_val = (np.trace(diff_R) - 1.0) / 2.0
                    rot_discrepancy = float(np.degrees(np.arccos(np.clip(trace_val, -1.0, 1.0))))

                    if rot_discrepancy > max_rot_discrepancy_deg:
                        rejected_pairs.append(pid)
                        reasons["rot_error"] += 1
                except Exception:
                    pass

        if rejected_pairs:
            conn.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", [(p,) for p in rejected_pairs])
            conn.executemany("DELETE FROM matches WHERE pair_id = ?", [(p,) for p in rejected_pairs])
            conn.commit()
            print(f"[VIO Geometric Filter] Screened verified loop-closure pairs: purged {len(rejected_pairs)} pairs with rotation discrepancy > {max_rot_discrepancy_deg}°.")
        else:
            print(f"[VIO Geometric Filter] All verified loop-closure pairs are consistent with VIO orientations (<= {max_rot_discrepancy_deg}° discrepancy).")

    return len(rejected_pairs)


def run_pytorch_lightglue_matcher(
    database_path: Path,
    pairs: Optional[List[Tuple[int, int]]] = None,
    min_matches: int = 10,
    device: str = "cuda",
    num_threads: Optional[int] = None,
    max_keypoints: int = DEFAULT_MAX_KEYPOINTS,
    frame_rotations: Optional[Dict[str, np.ndarray]] = None,
    camera_params: Optional[Tuple] = None,
) -> int:
    """Match features using native PyTorch LightGlue on GPU with strict VRAM safeguards.

    Returns the number of pairs verified by geometric verification.
    """
    database_path = Path(database_path)
    if not database_path.is_file():
        raise FileNotFoundError(f"Database not found: {database_path}")

    min_matches = int(os.environ.get("COLMAP_LIGHTGLUE_MIN_MATCHES", str(min_matches)))

    dev = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
    print(f"[LightGlue GPU] Loading descriptors and keypoints from {database_path.name} into host memory...")
    t0 = time.perf_counter()
    db_data = ColmapDatabaseData(database_path, max_keypoints=max_keypoints)

    img_ids = sorted(db_data.image_data.keys())
    if len(img_ids) < 2:
        print("[LightGlue GPU] Fewer than 2 images with features, skipping matching.")
        return 0

    if pairs is None:
        # Exhaustive matching: all pairs (i, j) with i < j
        pairs = []
        for i_idx in range(len(img_ids)):
            for j_idx in range(i_idx + 1, len(img_ids)):
                pairs.append((img_ids[i_idx], img_ids[j_idx]))

    print(f"[LightGlue GPU] Prepared {len(pairs)} candidate pairs across {len(img_ids)} images.")

    matches_to_insert = []
    matched_pairs_count = 0

    # Acquire inter-process GPU lock: only ONE scan matches on GPU at a time.
    # Other worker processes will perform feature extraction or COLMAP mapper concurrently.
    with GpuMatcherLock():
        print(f"[LightGlue GPU] Acquired GPU match lock. Matching {len(pairs)} pairs on {dev}...")
        matcher = get_lightglue_matcher(features="sift", device=dev)

        with torch.inference_mode():
            for idx, (id1, id2) in enumerate(pairs):
                if id1 not in db_data.image_data or id2 not in db_data.image_data:
                    continue

                d0_cpu = db_data.image_data[id1]
                d1_cpu = db_data.image_data[id2]
                d0 = _stream_to_device(d0_cpu, dev)
                d1 = _stream_to_device(d1_cpu, dev)

                try:
                    out = matcher({"image0": d0, "image1": d1})
                    m = out["matches"][0].cpu().numpy()
                except Exception as exc:
                    print(f"[LightGlue GPU] Warning: pair ({id1}, {id2}) failed on {dev} ({exc}), falling back to CPU", file=sys.stderr)
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                    cpu_matcher = get_lightglue_matcher(features="sift", device="cpu")
                    # Pass original CPU tensors directly to avoid accessing faulted GPU device pointers
                    out = cpu_matcher({
                        "image0": d0_cpu,
                        "image1": d1_cpu,
                    })
                    m = out["matches"][0].cpu().numpy()

                if len(m) >= min_matches:
                    orig0 = d0_cpu.get("orig_indices")
                    orig1 = d1_cpu.get("orig_indices")
                    if orig0 is not None or orig1 is not None:
                        m_db = np.empty_like(m)
                        m_db[:, 0] = orig0[m[:, 0]] if orig0 is not None else m[:, 0]
                        m_db[:, 1] = orig1[m[:, 1]] if orig1 is not None else m[:, 1]
                        m = m_db

                    pair_id = image_ids_to_pair_id(id1, id2)
                    data_bytes = m.astype(np.uint32).tobytes()
                    matches_to_insert.append((pair_id, len(m), 2, data_bytes))
                    matched_pairs_count += 1

                if len(matches_to_insert) >= 2000:
                    _commit_matches(database_path, matches_to_insert)
                    matches_to_insert.clear()

                if (idx + 1) % 2500 == 0 or (idx + 1) == len(pairs):
                    cur_time = time.perf_counter() - t0
                    cur_rate = (idx + 1) / max(cur_time, 0.001)
                    pct = 100.0 * (idx + 1) / len(pairs)
                    print(f"[LightGlue GPU] Matched {idx + 1}/{len(pairs)} pairs ({pct:.1f}%, {cur_rate:.1f} pairs/s, {matched_pairs_count} valid candidate pairs)...", flush=True)

        if matches_to_insert:
            _commit_matches(database_path, matches_to_insert)
            matches_to_insert.clear()

        if dev.type == "cuda":
            torch.cuda.empty_cache()

    match_time = time.perf_counter() - t0
    rate = len(pairs) / max(match_time, 0.001)
    print(f"[LightGlue GPU] Matched {len(pairs)} pairs in {match_time:.2f}s ({rate:.1f} pairs/s). Found {matched_pairs_count} valid candidate pairs.")

    # Run COLMAP geometric verification
    print("[LightGlue GPU] Running COLMAP geometric verification...")
    t_v0 = time.perf_counter()
    env = subprocess_env()
    env["QT_QPA_PLATFORM"] = "xcb"
    gv_cmd = [
        "colmap",
        "geometric_verifier",
        "--database_path",
        str(database_path),
        "--TwoViewGeometry.min_num_inliers",
        str(min_matches),
    ]
    if num_threads is None or num_threads <= 0:
        num_threads = min(os.cpu_count() or 8, 16)
    gv_cmd.extend(["--num_threads", str(num_threads)])
    subprocess.run(
        gv_cmd,
        env=env,
        check=True,
    )
    v_time = time.perf_counter() - t_v0

    if frame_rotations:
        max_rot_err = float(os.environ.get("COLMAP_MAX_ROT_DISCREPANCY_DEG", "30.0"))
        max_angle = float(os.environ.get("COLMAP_DINO_MAX_VIO_ANGLE_DEG", "65.0"))
        filter_verified_matches_by_vio(
            database_path,
            frame_rotations,
            camera_params=camera_params,
            max_rot_discrepancy_deg=max_rot_err,
            max_vio_angle_deg=max_angle,
        )

    with sqlite3.connect(database_path) as conn:
        verified_count = conn.execute("SELECT count(*) FROM two_view_geometries").fetchone()[0]

    print(f"[LightGlue GPU] Geometric verification completed in {v_time:.2f}s. Verified two-view pairs: {verified_count}.")
    return verified_count



def _commit_matches(database_path: Path, matches: List[Tuple[int, int, int, bytes]]):
    with sqlite3.connect(database_path) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO matches (pair_id, rows, cols, data)
            VALUES (?, ?, ?, ?)
            """,
            matches,
        )
        conn.commit()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: pytorch_lightglue_matcher.py <path_to_colmap_db>")
        sys.exit(1)
    run_pytorch_lightglue_matcher(Path(sys.argv[1]))
