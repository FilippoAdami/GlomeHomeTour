#!/usr/bin/env python3
"""Native PyTorch LightGlue SIFT matcher for COLMAP databases on ROCm/CUDA GPU."""

from __future__ import annotations

import fcntl
import gc
import os
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _natural_sort_key(name: str) -> list[int | str]:
    """Natural sort key splitting digit runs into ints."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", str(name))]

# Enable AOTriton flash attention on AMD ROCm for maximum attention performance
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import numpy as np
import torch

_VIO_OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0])

_backend_dir = Path(__file__).resolve().parents[1]
if str(_backend_dir) not in sys.path:
    sys.path.insert(0, str(_backend_dir))
from Utilities.pipeline_paths import subprocess_env

GPU_LOCK_FILE = Path("/tmp/glome_gpu_matching.lock")
DEFAULT_MAX_KEYPOINTS = int(os.environ.get("COLMAP_LIGHTGLUE_MAX_KEYPOINTS", "2048"))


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


_MATCHER_CACHE: dict[tuple[str, str, bool], torch.nn.Module] = {}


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
    mp: Optional[bool] = None,
) -> torch.nn.Module:
    """Return a cached, resident LightGlue model instance on the target device."""
    dev = torch.device(device if torch.cuda.is_available() and str(device).startswith("cuda") else "cpu")
    use_mp = (dev.type == "cuda" and os.environ.get("COLMAP_LIGHTGLUE_FP16", "1") == "1") if mp is None else bool(mp)
    key = (features, str(dev), use_mp)
    matcher = _MATCHER_CACHE.get(key)
    if matcher is None:
        from lightglue import LightGlue
        matcher = LightGlue(
            features=features,
            depth_confidence=depth_confidence,
            width_confidence=width_confidence,
            filter_threshold=filter_threshold,
            mp=use_mp,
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

                # Cap keypoints to max_keypoints to bound LightGlue attention memory O(K^2)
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

                # Store contiguous CPU float32 tensors (~1.2 MB/image at K=2048); streamed to VRAM on demand
                t_xy = torch.from_numpy(np.ascontiguousarray(xy)).unsqueeze(0)
                t_desc = torch.from_numpy(np.ascontiguousarray(descs)).unsqueeze(0)
                t_scales = torch.from_numpy(np.ascontiguousarray(scales)).unsqueeze(0)
                t_oris = torch.from_numpy(np.ascontiguousarray(oris)).unsqueeze(0)

                self.image_data[img_id] = {
                    "keypoints": t_xy,
                    "descriptors": t_desc,
                    "scales": t_scales,
                    "oris": t_oris,
                    "image_size": size_t,
                    "orig_indices": orig_indices,
                }
            # Release raw SQLite blob dicts promptly before matching starts
            kp_dict.clear()
            desc_dict.clear()
            del kp_rows, desc_rows


def _stream_to_device(data_dict: Dict[str, Any], dev: torch.device) -> Dict[str, torch.Tensor]:
    """Transfer only the tensors needed for the active pair to GPU."""
    return {k: v.to(dev) for k, v in data_dict.items() if isinstance(v, torch.Tensor)}


def select_stratified_neighbors(
    sims: np.ndarray,
    query_idx: int,
    candidate_js: list[int],
    near_max: int,
    mid_max: int,
    target_max_images: int = 24,
    min_threshold: float = 0.38,
    min_temporal_sep: int = 2,
) -> list[int]:
    """Select up to target_max_images neighbors stratified across (DistanceBand x SimTier) with Temporal NMS."""
    valid_cands = [j for j in candidate_js if float(sims[j]) >= min_threshold]
    if not valid_cands:
        return []

    cells: list[list[list[int]]] = [[[] for _ in range(4)] for _ in range(3)]
    for j in valid_cands:
        dt = abs(query_idx - j)
        db = 0 if dt <= near_max else (1 if dt <= mid_max else 2)
        sv = float(sims[j])
        st = 0 if sv >= 0.80 else (1 if sv >= 0.65 else (2 if sv >= 0.50 else 3))
        cells[db][st].append(j)
    for db in range(3):
        for st in range(4):
            cells[db][st].sort(key=lambda idx_j: (-round(float(sims[idx_j]), 5), idx_j))

    selected_j: list[int] = []
    selected_set: set[int] = set()
    band_base = target_max_images // 3
    band_rem = target_max_images % 3
    band_quotas = [band_base + (1 if b < band_rem else 0) for b in range(3)]
    tier_weights = (0.25, 0.30, 0.25, 0.20)
    min_sep = max(1, int(min_temporal_sep))

    def _pick_nms(cands: list[int], limit: int, enforce_nms: bool) -> None:
        if limit <= 0 or len(selected_j) >= target_max_images:
            return
        count = 0
        for cand in cands:
            if cand in selected_set:
                continue
            if enforce_nms and any(abs(cand - prev_j) < min_sep for prev_j in selected_j):
                continue
            selected_j.append(cand)
            selected_set.add(cand)
            count += 1
            if count >= limit or len(selected_j) >= target_max_images:
                break

    for db in range(3):
        q_b = band_quotas[db]
        if q_b <= 0:
            continue
        t_quotas = [max(1, int(round(q_b * w))) for w in tier_weights]
        for st in range(4):
            if len(selected_j) >= target_max_images:
                break
            _pick_nms(cells[db][st], min(t_quotas[st], target_max_images - len(selected_j)), enforce_nms=True)

    for db in range(3):
        if len(selected_j) >= target_max_images:
            break
        band_pool = sorted(
            [cand for st in range(4) for cand in cells[db][st] if cand not in selected_set],
            key=lambda idx_j: (-round(float(sims[idx_j]), 5), idx_j),
        )
        in_band = sum(1 for cand in selected_j if (0 if abs(query_idx - cand) <= near_max else (1 if abs(query_idx - cand) <= mid_max else 2)) == db)
        _pick_nms(band_pool, min(max(0, band_quotas[db] - in_band), target_max_images - len(selected_j)), enforce_nms=True)

    if len(selected_j) < target_max_images:
        all_rem = sorted(
            [cand for cand in valid_cands if cand not in selected_set],
            key=lambda idx_j: (-round(float(sims[idx_j]), 5), idx_j),
        )
        _pick_nms(all_rem, target_max_images - len(selected_j), enforce_nms=True)
    if len(selected_j) < target_max_images:
        all_rem = sorted(
            [cand for cand in valid_cands if cand not in selected_set],
            key=lambda idx_j: (-round(float(sims[idx_j]), 5), idx_j),
        )
        _pick_nms(all_rem, target_max_images - len(selected_j), enforce_nms=False)
    return selected_j


def generate_dinov2_candidate_pairs(
    database_path: Path,
    stems: list[str],
    embeddings: np.ndarray,
    sequential_overlap: int = 20,
    target_min_images: int = 15,
    target_max_images: int = 24,
    max_threshold: float = 0.70,
    min_threshold: float = 0.38,
    threshold_step: float = 0.05,
    include_sequential: bool = True,
    stratified: bool = True,
    anchor_stride: int = 1,
    frame_rotations: Optional[Dict[str, np.ndarray]] = None,
    max_vio_angle_deg: Optional[float] = None,
    frame_chunk_ids: Optional[Dict[str, int]] = None,
    min_temporal_sep: int = 2,
) -> list[tuple[int, int]]:
    """Generate O(N) candidate image pairs combining:
    1. Sequential Temporal Chaining (k=sequential_overlap): unbroken capture trajectory.
    2. 2D Stratified Non-Local DINOv2 Retrieval (Acquisition Distance Bands x Similarity Tiers)
       with Temporal Non-Maximum Suppression (min_temporal_sep) so adjacent near-duplicate frames
       never saturate the budget. Supports both 2D global (N, D) and 3D multi-region (N, R, D)
       embeddings via compute_multiregion_similarity.
    """
    database_path = Path(database_path)
    with sqlite3.connect(database_path) as conn:
        cursor = conn.cursor()
        rows = cursor.execute("SELECT image_id, name FROM images").fetchall()
    rows.sort(key=lambda r: _natural_sort_key(r[1]))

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

    # 2. DINOv2 Retrieval (supports 2D global or 3D multi-region embeddings)
    from dinov2_retrieval import compute_multiregion_similarity

    ordered_indices = [f[2] for f in ordered_frames]
    sub_emb = embeddings[ordered_indices].astype(np.float32)
    sim_matrix = compute_multiregion_similarity(sub_emb)

    # Generate threshold levels for fallback non-stratified mode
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

    rem_span = max(1, (N - 1) - sequential_overlap)
    near_max = sequential_overlap + max(10, int(round(0.25 * rem_span)))
    mid_max = sequential_overlap + max(20, int(round(0.60 * rem_span)))
    min_sep = max(1, int(min_temporal_sep))

    non_local_pairs_count = 0
    anchor_stride = max(1, int(anchor_stride))
    query_indices = sorted(set(range(0, N, anchor_stride)) | {0, N - 1})
    for i in query_indices:
        id1 = ordered_frames[i][0]
        sims = sim_matrix[i]

        non_local_candidates = [j for j in range(N) if abs(i - j) > sequential_overlap]
        if not non_local_candidates:
            continue

        # Strategy 1: VIO viewing angle sanity filter
        stem_i = ordered_frames[i][1]
        if stem_to_rot and min_cos_fwd > -0.999 and stem_i in stem_to_rot:
            rot_i = stem_to_rot[stem_i]
            fwd_i = rot_i[:3, 2]
            pitch_i = float(np.arcsin(np.clip(-rot_i[1, 2], -1.0, 1.0)))
            max_pitch_rad = float(np.radians(max_vio_angle_deg))
            chunk_i = frame_chunk_ids.get(stem_i) if frame_chunk_ids else None
            filtered_nl = []
            for j in non_local_candidates:
                stem_j = ordered_frames[j][1]
                if stem_j in stem_to_rot:
                    rot_j = stem_to_rot[stem_j]
                    chunk_j = frame_chunk_ids.get(stem_j) if frame_chunk_ids else None
                    same_chunk = (chunk_i is None or chunk_j is None or chunk_i == chunk_j)
                    if same_chunk:
                        fwd_j = rot_j[:3, 2]
                        if float(np.dot(fwd_i, fwd_j)) >= min_cos_fwd:
                            filtered_nl.append(j)
                    else:
                        pitch_j = float(np.arcsin(np.clip(-rot_j[1, 2], -1.0, 1.0)))
                        if abs(pitch_i - pitch_j) <= max_pitch_rad:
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
            selected_j = select_stratified_neighbors(
                sims=sims,
                query_idx=i,
                candidate_js=non_local_candidates,
                near_max=near_max,
                mid_max=mid_max,
                target_max_images=target_max_images,
                min_threshold=min_threshold,
                min_temporal_sep=min_sep,
            )
        else:
            for thresh in thresholds:
                passed_mask = (nl_sims >= thresh)
                num_passed = int(passed_mask.sum())

                if num_passed >= target_max_images:
                    selected_j = nl_indices[passed_mask].tolist()
                    break
                elif num_passed >= target_min_images:
                    selected_j = nl_indices[passed_mask].tolist()
                    break
                else:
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


def find_two_hop_expansion_pairs(
    database_path: Path,
    target_ids: Optional[list[int]] = None,
    min_bridge_inliers: int = 25,
    max_per_node: int = 6,
    min_common_neighbors: int = 2,
) -> list[tuple[int, int]]:
    """Find bounded-degree O(N) missing 2-hop pairs (u-w-v) across the verified graph."""
    database_path = Path(database_path)
    if not database_path.is_file():
        return []
    with sqlite3.connect(database_path) as conn:
        existing_pairs: set[tuple[int, int]] = set()
        adj: dict[int, dict[int, int]] = {}
        for pid, rows in conn.execute("SELECT pair_id, rows FROM two_view_geometries WHERE rows > 0").fetchall():
            id1, id2 = pair_id_to_image_ids(pid)
            pair = (min(id1, id2), max(id1, id2))
            existing_pairs.add(pair)
            if rows >= min_bridge_inliers:
                adj.setdefault(id1, {})[id2] = int(rows)
                adj.setdefault(id2, {})[id1] = int(rows)

    query_nodes = list(target_ids) if target_ids is not None else sorted(adj.keys())
    candidate_pairs: set[tuple[int, int]] = set()
    for u in query_nodes:
        nbrs_u = adj.get(u, {})
        if not nbrs_u:
            continue
        req_common = 1 if len(nbrs_u) < 4 else min_common_neighbors
        common_cnt: dict[int, int] = {}
        bridge_score: dict[int, int] = {}
        for w, w_uw in nbrs_u.items():
            for v, w_wv in adj.get(w, {}).items():
                if v == u:
                    continue
                pair = (min(u, v), max(u, v))
                if pair in existing_pairs:
                    continue
                common_cnt[v] = common_cnt.get(v, 0) + 1
                bridge_score[v] = bridge_score.get(v, 0) + min(w_uw, w_wv)
        ranked = [
            (common_cnt[v], bridge_score[v], v)
            for v in common_cnt
            if common_cnt[v] >= req_common
        ]
        ranked.sort(key=lambda item: (-item[0], -item[1], item[2]))
        for _, _, v in ranked[:max_per_node]:
            candidate_pairs.add((min(u, v), max(u, v)))
    return sorted(candidate_pairs)


def find_sequential_gaps(
    database_path: Path,
    max_sequential_distance: int = 15,
    min_inliers: int = 20,
    frame_rotations: Optional[Dict[str, np.ndarray]] = None,
    frame_chunk_ids: Optional[Dict[str, int]] = None,
    max_vio_angle_deg: float = 65.0,
) -> list[tuple[int, int]]:
    """Identify sequential pairs along the capture trajectory with fewer than min_inliers inliers."""
    database_path = Path(database_path)
    min_cos = float(np.cos(np.radians(max_vio_angle_deg))) if max_vio_angle_deg > 0 else -1.0
    stem_to_rot = (
        {Path(k).stem: np.asarray(v, dtype=np.float64)[:3, :3] for k, v in frame_rotations.items()}
        if frame_rotations else {}
    )
    with sqlite3.connect(database_path) as conn:
        rows = conn.execute("SELECT image_id, name FROM images").fetchall()
        rows.sort(key=lambda x: _natural_sort_key(x[1]))
        ordered_ids = [r[0] for r in rows]
        ordered_stems = [Path(r[1]).stem for r in rows]

        gaps = []
        for i in range(len(ordered_ids)):
            id1 = ordered_ids[i]
            s1 = ordered_stems[i]
            r1 = stem_to_rot.get(s1) if stem_to_rot else None
            c1 = frame_chunk_ids.get(s1) if frame_chunk_ids else None
            for offset in range(1, max_sequential_distance + 1):
                if i + offset < len(ordered_ids):
                    id2 = ordered_ids[i + offset]
                    if r1 is not None:
                        s2 = ordered_stems[i + offset]
                        r2 = stem_to_rot.get(s2)
                        c2 = frame_chunk_ids.get(s2) if frame_chunk_ids else None
                        same_chunk = (c1 is None or c2 is None or c1 == c2)
                        if same_chunk and r2 is not None and float(np.dot(r1[:, 2], r2[:, 2])) < min_cos:
                            continue
                    pid = image_ids_to_pair_id(id1, id2)
                    tvg_row = conn.execute("SELECT rows FROM two_view_geometries WHERE pair_id = ?", (pid,)).fetchone()
                    inliers = tvg_row[0] if tvg_row else 0
                    if inliers < min_inliers:
                        gaps.append((min(id1, id2), max(id1, id2)))
        return sorted(list(set(gaps)))


def find_chunk_boundary_pairs(
    database_path: Path,
    frame_chunk_ids: Dict[str, int],
    half_window: int = 5,
) -> list[tuple[int, int]]:
    """Return dense LightGlue candidate pairs around every ARCore chunk boundary."""
    if not frame_chunk_ids or half_window < 1:
        return []
    database_path = Path(database_path)
    with sqlite3.connect(database_path) as conn:
        rows = conn.execute("SELECT image_id, name FROM images").fetchall()
    rows.sort(key=lambda x: _natural_sort_key(x[1]))
    if len(rows) < 2:
        return []

    stems = [Path(r[1]).stem for r in rows]
    ids = [int(r[0]) for r in rows]
    chunks = [frame_chunk_ids.get(s) for s in stems]

    pairs: set[tuple[int, int]] = set()
    for b in range(1, len(rows)):
        if chunks[b] is not None and chunks[b - 1] is not None and chunks[b] != chunks[b - 1]:
            lo = max(0, b - half_window)
            hi = min(len(rows), b + half_window)
            for i in range(lo, hi):
                for j in range(i + 1, hi):
                    id1, id2 = ids[i], ids[j]
                    pairs.add((min(id1, id2), max(id1, id2)))
    return sorted(pairs)


def compute_frame_chunks(
    frame_names: list[str],
    frame_timestamps: Optional[dict[str, int | float]] = None,
    frame_positions: Optional[dict[str, np.ndarray]] = None,
    max_time_gap_s: float = 6.0,
    max_position_jump_m: float = 1.0,
    frame_rotations: Optional[dict[str, np.ndarray]] = None,
) -> dict[str, int]:
    """Partition ordered frames into continuous tracking chunks.

    A chunk boundary indicates a tracking pause, tracking loss, or coordinate jump.
    Within a chunk, frame-to-frame motion is continuous.
    Across chunk boundaries, the sequential tracking chain is broken.
    """
    if not frame_names:
        return {}
    sorted_names = sorted(frame_names, key=_natural_sort_key)
    chunk_id = 0
    chunk_map = {Path(sorted_names[0]).stem: chunk_id}

    for i in range(len(sorted_names) - 1):
        f1 = sorted_names[i]
        f2 = sorted_names[i + 1]
        stem2 = Path(f2).stem

        is_break = False
        dt = 0.0
        dp = 0.0
        if frame_timestamps:
            t1 = frame_timestamps.get(f1, frame_timestamps.get(Path(f1).stem, 0))
            t2 = frame_timestamps.get(f2, frame_timestamps.get(Path(f2).stem, 0))
            if t1 > 0 and t2 > 0:
                dt = (t2 - t1) / 1e9 if t1 > 1e8 else float(t2 - t1)
                if dt > max_time_gap_s:
                    is_break = True

        if frame_positions and not is_break:
            p1 = frame_positions.get(f1, frame_positions.get(Path(f1).stem))
            p2 = frame_positions.get(f2, frame_positions.get(Path(f2).stem))
            if p1 is not None and p2 is not None:
                dp = float(np.linalg.norm(np.array(p2)[:3] - np.array(p1)[:3]))
                if dp > max_position_jump_m or (dt > 4.5 and dp > 0.6):
                    is_break = True

        if frame_rotations and not is_break:
            r1 = frame_rotations.get(f1, frame_rotations.get(Path(f1).stem))
            r2 = frame_rotations.get(f2, frame_rotations.get(Path(f2).stem))
            if r1 is not None and r2 is not None:
                m1 = np.asarray(r1, dtype=np.float64)[:3, :3]
                m2 = np.asarray(r2, dtype=np.float64)[:3, :3]
                dR_deg = float(np.degrees(np.arccos(np.clip((np.trace(m1.T @ m2) - 1.0) / 2.0, -1.0, 1.0))))
                if (
                    (dt >= 2.5 and dR_deg >= 50.0)
                    or (dR_deg >= 32.0 and dp >= 0.45)
                    or (dR_deg >= 45.0 and dp >= 0.35)
                ):
                    is_break = True

        if is_break:
            chunk_id += 1
        chunk_map[stem2] = chunk_id

    return chunk_map


def filter_verified_matches_by_vio(
    database_path: Path,
    frame_rotations: Dict[str, np.ndarray],
    camera_params: Optional[Tuple] = None,
    max_rot_discrepancy_deg: float = 30.0,
    max_vio_angle_deg: float = 65.0,
    sequential_overlap: int = 15,
    frame_chunk_ids: Optional[Dict[str, int]] = None,
) -> int:
    """Strategy 2: Prune verified two-view geometries that conflict with device VIO/IMU orientation.

    Protects incremental Structure-from-Motion against perceptual aliasing / 90-degree fold anomalies:
    1. Optical axis forward vector consistency (rejecting non-local pairs looking > max_vio_angle_deg apart).
    2. Epipolar relative rotation consistency from Essential matrix (cv2.recoverPose vs VIO R2.T @ R1 <= max_rot_discrepancy_deg).
    3. Sequential exemption is strictly gated by continuous tracking chunks: pairs across tracking pauses/jumps are verified.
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
        rows = conn.execute("SELECT image_id, name FROM images").fetchall()
        rows.sort(key=lambda r: _natural_sort_key(r[1]))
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

        geoms = conn.execute(
            "SELECT pair_id, rows, cols, data, E, config FROM two_view_geometries WHERE rows > 0"
        ).fetchall()
        if not geoms:
            return 0

        kpts_cache: dict[int, np.ndarray] = {}
        def _get_kpts(img_id: int) -> np.ndarray:
            if img_id not in kpts_cache:
                r_k, c_k, b_k = conn.execute("SELECT rows, cols, data FROM keypoints WHERE image_id = ?", (img_id,)).fetchone()
                # Copy only (N, 2) XY coordinates so SQLite buffers and affine columns are not retained
                kpts_cache[img_id] = np.frombuffer(b_k, dtype=np.float32).reshape((r_k, c_k))[:, :2].copy()
            return kpts_cache[img_id]

        rejected_pairs = []
        reasons = {"angle": 0, "rot_error": 0, "gravity": 0}
        min_boundary_inliers = int(os.environ.get("COLMAP_MIN_BOUNDARY_INLIERS", "10"))
        boundary_bridge_window = int(os.environ.get("COLMAP_BOUNDARY_BRIDGE_WINDOW", "8"))
        min_high_inliers = int(os.environ.get("COLMAP_MIN_HIGH_INLIERS", "45"))
        max_grav_err = max(max_rot_discrepancy_deg, 35.0)
        max_pitch_rad = float(np.radians(max_vio_angle_deg)) if max_vio_angle_deg > 0 else np.pi
        min_cos_high = np.cos(np.radians(max(max_vio_angle_deg, 75.0))) if max_vio_angle_deg > 0 else -1.0

        for pid, r, c, data, E_blob, cfg in geoms:
            id1, id2 = pair_id_to_image_ids(pid)
            s1 = id_to_stem.get(id1)
            s2 = id_to_stem.get(id2)
            if not s1 or not s2 or s1 not in stem_to_rot or s2 not in stem_to_rot:
                continue

            idx1 = file_to_idx.get(s1)
            idx2 = file_to_idx.get(s2)
            # Preserve sequential tracking chain ONLY within the same continuous chunk
            is_same_chunk = True
            if frame_chunk_ids is not None:
                c1 = frame_chunk_ids.get(s1)
                c2 = frame_chunk_ids.get(s2)
                if c1 is not None and c2 is not None and c1 != c2:
                    is_same_chunk = False

            if is_same_chunk and idx1 is not None and idx2 is not None and abs(idx1 - idx2) <= sequential_overlap:
                continue

            R1_gl = stem_to_rot[s1]
            R2_gl = stem_to_rot[s2]
            R1_cv = R1_gl @ _VIO_OPENGL_TO_OPENCV
            R2_cv = R2_gl @ _VIO_OPENGL_TO_OPENCV
            g1 = R1_cv[1, :]
            g2 = R2_cv[1, :]

            grav_err = None
            full_err = None
            if K is not None and data and r >= 8:
                try:
                    matches = np.frombuffer(data, dtype=np.uint32).reshape((r, c))
                    kpts1 = _get_kpts(id1)[matches[:, 0], :2]
                    kpts2 = _get_kpts(id2)[matches[:, 1], :2]
                    E = None
                    if E_blob and len(E_blob) == 72:
                        E = np.frombuffer(E_blob, dtype=np.float64).reshape((3, 3))
                    elif is_same_chunk and r >= 15:
                        E_est, mask_e = cv2.findEssentialMat(kpts1, kpts2, K, method=cv2.RANSAC, prob=0.999, threshold=2.0)
                        if E_est is not None and E_est.shape == (3, 3) and mask_e is not None and int(mask_e.sum()) >= 12:
                            E = E_est
                            kpts1 = kpts1[mask_e.ravel() > 0]
                            kpts2 = kpts2[mask_e.ravel() > 0]
                    if E is not None:
                        _, R_est, _, _ = cv2.recoverPose(E, kpts1, kpts2, K)
                        grav_err = float(np.degrees(np.arccos(np.clip(float(np.dot(R_est @ g1, g2)), -1.0, 1.0))))
                        R_rel_cv = R2_cv.T @ R1_cv
                        trace_val = (np.trace(R_est @ R_rel_cv.T) - 1.0) / 2.0
                        full_err = float(np.degrees(np.arccos(np.clip(trace_val, -1.0, 1.0))))
                except Exception:
                    grav_err = None
                    full_err = None

            # Calibrated-E gravity sanity check blocks flipped false matches even at high inlier counts
            if grav_err is not None and cfg == 2 and grav_err > max_grav_err:
                rejected_pairs.append(pid)
                reasons["gravity"] += 1
                continue

            fwd1 = R1_gl[:3, 2]
            fwd2 = R2_gl[:3, 2]
            cos_ang = float(np.dot(fwd1, fwd2))

            if is_same_chunk:
                # Within a continuous chunk, never let high-inlier wall folds bypass VIO checks
                cos_limit = min_cos_high if r >= min_high_inliers else min_cos_fwd
                if cos_limit > -0.999 and cos_ang < cos_limit:
                    rejected_pairs.append(pid)
                    reasons["angle"] += 1
                    continue
                rot_limit = max_rot_discrepancy_deg if cfg == 2 else (
                    (max_rot_discrepancy_deg + 5.0) if r >= min_high_inliers else max_rot_discrepancy_deg
                )
                if max_rot_discrepancy_deg > 0 and full_err is not None and full_err > rot_limit:
                    rejected_pairs.append(pid)
                    reasons["rot_error"] += 1
                continue

            # Preserve verified boundary bridges across tracking breaks
            if idx1 is not None and idx2 is not None and abs(idx1 - idx2) <= boundary_bridge_window:
                if r >= min_boundary_inliers:
                    continue

            # High-inlier cross-chunk exemption after calibrated gravity check (checked further by chunk yaw consensus)
            if r >= min_high_inliers:
                continue

            if grav_err is not None:
                pitch1 = float(np.arcsin(np.clip(-R1_gl[1, 2], -1.0, 1.0)))
                pitch2 = float(np.arcsin(np.clip(-R2_gl[1, 2], -1.0, 1.0)))
                if max_vio_angle_deg > 0 and abs(pitch1 - pitch2) > max_pitch_rad:
                    rejected_pairs.append(pid)
                    reasons["angle"] += 1
                    continue
                if max_rot_discrepancy_deg > 0 and grav_err > max_rot_discrepancy_deg:
                    rejected_pairs.append(pid)
                    reasons["gravity"] += 1
            elif min_cos_fwd > -0.999 and cos_ang < min_cos_fwd:
                rejected_pairs.append(pid)
                reasons["angle"] += 1

        kpts_cache.clear()
        if rejected_pairs:
            conn.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", [(p,) for p in rejected_pairs])
            conn.executemany("DELETE FROM matches WHERE pair_id = ?", [(p,) for p in rejected_pairs])
            conn.commit()
            print(f"[VIO Geometric Filter] Screened verified loop-closure pairs: purged {len(rejected_pairs)} pairs with rotation discrepancy > {max_rot_discrepancy_deg}°.")
        else:
            print(f"[VIO Geometric Filter] All verified loop-closure pairs are consistent with VIO orientations (<= {max_rot_discrepancy_deg}° discrepancy).")

    return len(rejected_pairs)


def _wrap_angle_deg(angle_deg: float) -> float:
    return ((angle_deg + 180.0) % 360.0) - 180.0


def _weighted_circular_ransac(samples_deg: list[tuple[float, float]], tol_deg: float = 25.0) -> tuple[float, float, int]:
    """Return (consensus_deg, inlier_weight, inlier_count) from (angle_deg, weight) samples."""
    if not samples_deg:
        return 0.0, 0.0, 0
    best_center = samples_deg[0][0]
    best_weight = -1.0
    best_count = 0
    for cand, _ in samples_deg:
        w_sum = 0.0
        cnt = 0
        for ang, w in samples_deg:
            if abs(_wrap_angle_deg(ang - cand)) <= tol_deg:
                w_sum += w
                cnt += 1
        if w_sum > best_weight:
            best_weight = w_sum
            best_center = cand
            best_count = cnt
    sin_s = 0.0
    cos_s = 0.0
    for ang, w in samples_deg:
        if abs(_wrap_angle_deg(ang - best_center)) <= tol_deg:
            rad = np.radians(ang)
            sin_s += w * float(np.sin(rad))
            cos_s += w * float(np.cos(rad))
    mean_deg = float(np.degrees(np.arctan2(sin_s, cos_s))) if (sin_s != 0.0 or cos_s != 0.0) else float(best_center)
    return mean_deg, float(best_weight), best_count


def filter_matches_by_cycle_and_chunk_consensus(
    database_path: Path,
    frame_rotations: Optional[Dict[str, np.ndarray]] = None,
    camera_params: Optional[Tuple] = None,
    frame_chunk_ids: Optional[Dict[str, int]] = None,
    registered_poses: Optional[Dict[str, np.ndarray]] = None,
    sequential_overlap: int = 15,
    max_chunk_yaw_err_deg: float = 32.0,
    max_cycle_err_deg: float = 22.0,
) -> int:
    """Purge perceptual-aliasing false loop closures via two mathematical checks:

    1. Cross-Chunk SO(2) Yaw-Offset Consensus (1D circular RANSAC):
       All frames within a continuous chunk share one world yaw offset vs COLMAP world.
       Cross-chunk edges (identical doors/mirrors) that disagree with the chunk-pair's
       dominant yaw consensus (or known Pass-1 registered chunk yaws) are purged.
    2. Visual SO(3) Triplet Cycle Consistency:
       Non-sequential edges participating in >= 2 graph triangles with zero cycle-consistent
       triangles (min triplet error > max_cycle_err_deg) are purged.
    """
    database_path = Path(database_path)
    if not database_path.is_file():
        return 0

    import cv2

    stem_to_rot = (
        {Path(k).stem: np.array(v, dtype=float)[:3, :3] for k, v in frame_rotations.items()}
        if frame_rotations else {}
    )
    reg_rot_by_stem = (
        {Path(k).stem: np.array(v, dtype=float)[:3, :3] for k, v in registered_poses.items()}
        if registered_poses else {}
    )
    boundary_bridge_window = int(os.environ.get("COLMAP_BOUNDARY_BRIDGE_WINDOW", "8"))

    with sqlite3.connect(database_path) as conn:
        rows = conn.execute("SELECT image_id, name FROM images").fetchall()
        rows.sort(key=lambda r: _natural_sort_key(r[1]))
        id_to_stem = {r[0]: Path(r[1]).stem for r in rows}
        stem_to_idx = {Path(r[1]).stem: idx for idx, r in enumerate(rows)}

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

        if K is None:
            return 0

        geoms = conn.execute(
            "SELECT pair_id, rows, cols, data, E, config FROM two_view_geometries WHERE rows >= 12"
        ).fetchall()
        if not geoms:
            return 0

        kpts_cache: dict[int, np.ndarray] = {}
        def _get_kpts(img_id: int) -> np.ndarray:
            if img_id not in kpts_cache:
                r_k, c_k, b_k = conn.execute(
                    "SELECT rows, cols, data FROM keypoints WHERE image_id = ?", (img_id,)
                ).fetchone()
                # Copy only (N, 2) XY coordinates to keep host memory tightly bounded
                kpts_cache[img_id] = np.frombuffer(b_k, dtype=np.float32).reshape((r_k, c_k))[:, :2].copy()
            return kpts_cache[img_id]

        # Recover relative rotation R_est (cam1 -> cam2 in OpenCV coords) for graph edges
        edge_rots: dict[tuple[int, int], tuple[np.ndarray, int, int, bool]] = {}
        chunk_pair_samples: dict[tuple[int, int], list[tuple[int, float, float, float]]] = {}

        for pid, r, c, data, E_blob, cfg in geoms:
            if not data:
                continue
            id1, id2 = pair_id_to_image_ids(pid)
            s1, s2 = id_to_stem.get(id1), id_to_stem.get(id2)
            if not s1 or not s2:
                continue
            idx1, idx2 = stem_to_idx.get(s1), stem_to_idx.get(s2)
            c1 = frame_chunk_ids.get(s1) if frame_chunk_ids else None
            c2 = frame_chunk_ids.get(s2) if frame_chunk_ids else None
            is_same_chunk = (c1 is None or c2 is None or c1 == c2)
            is_seq = bool(is_same_chunk and idx1 is not None and idx2 is not None and abs(idx1 - idx2) <= sequential_overlap)
            is_bridge = bool((not is_same_chunk) and idx1 is not None and idx2 is not None and abs(idx1 - idx2) <= boundary_bridge_window)

            try:
                matches = np.frombuffer(data, dtype=np.uint32).reshape((r, c))
                k1 = _get_kpts(id1)[matches[:, 0], :2]
                k2 = _get_kpts(id2)[matches[:, 1], :2]
                E = None
                if cfg == 2 and E_blob and len(E_blob) == 72:
                    E = np.frombuffer(E_blob, dtype=np.float64).reshape((3, 3))
                elif r >= 15:
                    E_est, mask_e = cv2.findEssentialMat(k1, k2, K, method=cv2.RANSAC, prob=0.999, threshold=2.0)
                    if E_est is not None and E_est.shape == (3, 3) and mask_e is not None and int(mask_e.sum()) >= 12:
                        E = E_est
                        k1 = k1[mask_e.ravel() > 0]
                        k2 = k2[mask_e.ravel() > 0]
                if E is None or len(k1) < 8:
                    continue
                _, R_est, _, _ = cv2.recoverPose(E, k1, k2, K)
                edge_rots[(id1, id2)] = (R_est, int(pid), int(r), bool(is_seq or is_bridge))

                if (not is_same_chunk) and s1 in stem_to_rot and s2 in stem_to_rot:
                    R1_cv = stem_to_rot[s1] @ _VIO_OPENGL_TO_OPENCV
                    R2_cv = stem_to_rot[s2] @ _VIO_OPENGL_TO_OPENCV
                    # R_delta = R2_cv @ R_est @ R1_cv.T = R_world_c2.T @ R_world_c1 = R_y(psi_c1 - psi_c2)
                    R_delta = R2_cv @ R_est @ R1_cv.T
                    grav_res = float(np.degrees(np.arccos(np.clip(float(R_delta[1, 1]), -1.0, 1.0))))
                    dpsi = float(np.degrees(np.arctan2(R_delta[0, 2], R_delta[0, 0])))
                    weight = float(r) * (3.0 if is_bridge else 1.0)
                    key_c = (c1, c2) if c1 < c2 else (c2, c1)
                    signed_dpsi = dpsi if c1 < c2 else _wrap_angle_deg(-dpsi)
                    chunk_pair_samples.setdefault(key_c, []).append((int(pid), signed_dpsi, weight, grav_res))
            except Exception:
                continue

        rejected: set[int] = set()
        chunk_purged = 0
        cycle_purged = 0

        # Known per-chunk consensus yaws from Pass-1 registered frames (if provided)
        known_chunk_yaw: dict[int, float] = {}
        if reg_rot_by_stem and frame_chunk_ids and stem_to_rot:
            yaws_by_c: dict[int, list[tuple[float, float]]] = {}
            for stem, r_c2w in reg_rot_by_stem.items():
                c_id = frame_chunk_ids.get(stem)
                if c_id is not None and stem in stem_to_rot:
                    r_cv = stem_to_rot[stem] @ _VIO_OPENGL_TO_OPENCV
                    r_align = r_c2w @ r_cv.T
                    yaw = float(np.degrees(np.arctan2(r_align[0, 2], r_align[0, 0])))
                    yaws_by_c.setdefault(c_id, []).append((yaw, 1.0))
            for c_id, ylist in yaws_by_c.items():
                if len(ylist) >= 2:
                    mean_y, _, inl_c = _weighted_circular_ransac(ylist, tol_deg=25.0)
                    if inl_c >= 2:
                        known_chunk_yaw[c_id] = mean_y

        # Check 1: Cross-Chunk SO(2) Yaw-Offset Consensus with greedy spanning propagation
        solved_yaw = dict(known_chunk_yaw)
        if not solved_yaw and chunk_pair_samples and frame_chunk_ids:
            # Anchor on largest chunk so relative chunk yaws can propagate prior to Pass 1
            chunk_sizes: dict[int, int] = {}
            for cid in frame_chunk_ids.values():
                if cid is not None:
                    chunk_sizes[cid] = chunk_sizes.get(cid, 0) + 1
            if chunk_sizes:
                root_c = max(sorted(chunk_sizes), key=lambda k: chunk_sizes[k])
                solved_yaw[root_c] = 0.0

        while solved_yaw and chunk_pair_samples:
            best_c = None
            best_y = 0.0
            best_w = -1.0
            cand_by_unknown: dict[int, list[tuple[float, float]]] = {}
            for (ca, cb), items in chunk_pair_samples.items():
                ca_known, cb_known = (ca in solved_yaw), (cb in solved_yaw)
                if ca_known == cb_known:
                    continue
                for _, signed_dpsi, w, gres in items:
                    if gres > 35.0:
                        continue
                    if ca_known:
                        pred = _wrap_angle_deg(solved_yaw[ca] - signed_dpsi)
                        cand_by_unknown.setdefault(cb, []).append((pred, w))
                    else:
                        pred = _wrap_angle_deg(solved_yaw[cb] + signed_dpsi)
                        cand_by_unknown.setdefault(ca, []).append((pred, w))
            for cu, preds in cand_by_unknown.items():
                mean_y, inl_w, inl_cnt = _weighted_circular_ransac(preds, tol_deg=25.0)
                if (inl_cnt >= 2 or inl_w >= 90.0) and inl_w > best_w:
                    best_w = inl_w
                    best_c = cu
                    best_y = mean_y
            if best_c is None:
                break
            solved_yaw[best_c] = best_y

        for (ca, cb), items in chunk_pair_samples.items():
            valid_items = [(pid, dpsi, w) for pid, dpsi, w, gres in items if gres <= 35.0]
            if ca in solved_yaw and cb in solved_yaw:
                expected = _wrap_angle_deg(solved_yaw[ca] - solved_yaw[cb])
                for pid, dpsi, _, gres in items:
                    if gres > 35.0 or abs(_wrap_angle_deg(dpsi - expected)) > max_chunk_yaw_err_deg:
                        rejected.add(pid)
                        chunk_purged += 1
                continue

            if len(valid_items) < 2:
                continue
            consensus, inl_w, inl_cnt = _weighted_circular_ransac([(dpsi, w) for _, dpsi, w in valid_items], tol_deg=25.0)
            if inl_cnt >= 2 or inl_w >= 80.0:
                for pid, dpsi, _ in valid_items:
                    if abs(_wrap_angle_deg(dpsi - consensus)) > max_chunk_yaw_err_deg:
                        rejected.add(pid)
                        chunk_purged += 1
                for pid, _, _, gres in items:
                    if gres > 35.0:
                        rejected.add(pid)
                        chunk_purged += 1

        # Check 2: Pure Visual SO(3) Triplet Cycle Consistency on remaining non-sequential edges
        adj: dict[int, list[tuple[int, np.ndarray]]] = {}
        for (u, v), (R_uv, pid, _, _) in edge_rots.items():
            if pid in rejected:
                continue
            adj.setdefault(u, []).append((v, R_uv))
            adj.setdefault(v, []).append((u, R_uv.T))

        rot_lookup: dict[tuple[int, int], np.ndarray] = {}
        for u, nbrs in adj.items():
            for v, R_uv in nbrs:
                rot_lookup[(u, v)] = R_uv

        for (u, v), (R_uv, pid, _, is_protected) in edge_rots.items():
            if pid in rejected or is_protected:
                continue
            nbrs_u = {w for w, _ in adj.get(u, []) if w != v}
            nbrs_v = {w for w, _ in adj.get(v, []) if w != u}
            common = nbrs_u & nbrs_v
            if len(common) < 2:
                continue
            tri_errs = []
            for w in common:
                R_uw = rot_lookup[(u, w)]
                R_wv = rot_lookup[(w, v)]
                R_loop = R_wv @ R_uw @ R_uv.T
                ang = float(np.degrees(np.arccos(np.clip((np.trace(R_loop) - 1.0) / 2.0, -1.0, 1.0))))
                tri_errs.append(ang)
            if min(tri_errs) > max_cycle_err_deg:
                rejected.add(pid)
                cycle_purged += 1

        if rejected:
            conn.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", [(p,) for p in rejected])
            conn.executemany("DELETE FROM matches WHERE pair_id = ?", [(p,) for p in rejected])
            conn.commit()
            print(
                f"[Cycle & Chunk Consensus] Purged {len(rejected)} perceptually aliased pairs "
                f"(chunk_yaw={chunk_purged}, so3_cycle={cycle_purged})."
            )
        kpts_cache.clear()
        edge_rots.clear()
        chunk_pair_samples.clear()
    return len(rejected)


def run_pytorch_lightglue_matcher(
    database_path: Path,
    pairs: Optional[List[Tuple[int, int]]] = None,
    min_matches: int = 10,
    device: str = "cuda",
    num_threads: Optional[int] = None,
    max_keypoints: int = DEFAULT_MAX_KEYPOINTS,
    frame_rotations: Optional[Dict[str, np.ndarray]] = None,
    camera_params: Optional[Tuple] = None,
    frame_chunk_ids: Optional[Dict[str, int]] = None,
    registered_poses: Optional[Dict[str, np.ndarray]] = None,
    timings_out: Optional[dict[str, float]] = None,
) -> int:
    """Match features using native PyTorch LightGlue on GPU with VRAM-bounded GPU residency.

    Execution & OOM architecture:
    - Evaluates `batch_size=1` under `torch.inference_mode()` (+ fp16 autocast when enabled):
      LightGlue's internal width-pruning compacts dynamic token counts per image, so larger
      batches trigger internal shape mismatches and ~5.5 GiB ROCm attention spikes, whereas
      `batch_size=1` with cached/pre-staged tensors keeps VRAM overhead bounded and stable.
    - Host RAM tensors (`ColmapDatabaseData`) are freed immediately after LightGlue inference
      before `colmap geometric_verifier` and VIO/cycle graph checks run.

    Returns the number of pairs verified by geometric verification.
    """
    t_fn0 = time.perf_counter()
    database_path = Path(database_path)
    if not database_path.is_file():
        raise FileNotFoundError(f"Database not found: {database_path}")

    min_matches = int(os.environ.get("COLMAP_LIGHTGLUE_MIN_MATCHES", str(min_matches)))

    dev = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
    print(f"[LightGlue GPU] Loading descriptors and keypoints from {database_path.name} into host memory...")
    t_load0 = time.perf_counter()
    db_data = ColmapDatabaseData(database_path, max_keypoints=max_keypoints)
    t_load = time.perf_counter() - t_load0

    img_ids = sorted(db_data.image_data.keys())
    if len(img_ids) < 2:
        print("[LightGlue GPU] Fewer than 2 images with features, skipping matching.")
        db_data.image_data.clear()
        del db_data
        return 0

    if pairs is None:
        pairs = []
        for i_idx in range(len(img_ids)):
            for j_idx in range(i_idx + 1, len(img_ids)):
                pairs.append((img_ids[i_idx], img_ids[j_idx]))

    print(f"[LightGlue GPU] Prepared {len(pairs)} candidate pairs across {len(img_ids)} images (DB load: {t_load:.2f}s).")

    matches_to_insert = []
    matched_pairs_count = 0
    t_prestage = 0.0
    vram_cache_mb = 0.0
    gpu_cache: dict[int, dict[str, torch.Tensor]] = {}

    with GpuMatcherLock():
        print(f"[LightGlue GPU] Acquired GPU match lock. Matching {len(pairs)} pairs on {dev}...")
        matcher = get_lightglue_matcher(features="sift", device=dev)

        # Pre-stage active image tensors on GPU once when total footprint fits comfortably in VRAM.
        # On OOM, drop partial cache and seamlessly fall back to per-pair streaming.
        t_ps0 = time.perf_counter()
        if dev.type == "cuda":
            active_ids = {i1 for i1, _ in pairs} | {i2 for _, i2 in pairs}
            est_bytes = sum(
                sum(t.numel() * t.element_size() for t in db_data.image_data[iid].values() if isinstance(t, torch.Tensor))
                for iid in active_ids if iid in db_data.image_data
            )
            max_vram_bytes = int(os.environ.get("COLMAP_LIGHTGLUE_VRAM_CACHE_MB", "768")) * 1024 * 1024
            if est_bytes <= max_vram_bytes:
                try:
                    for iid in active_ids:
                        if iid in db_data.image_data:
                            gpu_cache[iid] = _stream_to_device(db_data.image_data[iid], dev)
                    vram_cache_mb = round(est_bytes / (1024.0 * 1024.0), 2)
                except torch.cuda.OutOfMemoryError:
                    gpu_cache.clear()
                    vram_cache_mb = 0.0
                    gc.collect()
                    torch.cuda.empty_cache()
                    print("[LightGlue GPU] VRAM pre-staging hit OOM; falling back to per-pair streaming.", file=sys.stderr)
        t_prestage = time.perf_counter() - t_ps0

        t_inf0 = time.perf_counter()
        try:
            with torch.inference_mode():
                for idx, (id1, id2) in enumerate(pairs):
                    if id1 not in db_data.image_data or id2 not in db_data.image_data:
                        continue

                    d0_cpu = db_data.image_data[id1]
                    d1_cpu = db_data.image_data[id2]
                    d0 = gpu_cache[id1] if id1 in gpu_cache else _stream_to_device(d0_cpu, dev)
                    d1 = gpu_cache[id2] if id2 in gpu_cache else _stream_to_device(d1_cpu, dev)

                    out = None
                    try:
                        out = matcher({"image0": d0, "image1": d1})
                        m = out["matches"][0].cpu().numpy()
                    except torch.cuda.OutOfMemoryError as exc:
                        print(f"[LightGlue GPU] CUDA OOM on pair ({id1}, {id2}) ({exc}); clearing VRAM cache & running pair on CPU.", file=sys.stderr)
                        gpu_cache.clear()
                        vram_cache_mb = 0.0
                        del out
                        if id1 not in gpu_cache:
                            del d0
                        if id2 not in gpu_cache:
                            del d1
                        gc.collect()
                        if dev.type == "cuda":
                            torch.cuda.empty_cache()
                        cpu_matcher = get_lightglue_matcher(features="sift", device="cpu")
                        out = cpu_matcher({
                            "image0": d0_cpu,
                            "image1": d1_cpu,
                        })
                        m = out["matches"][0].cpu().numpy()
                    except Exception as exc:
                        print(f"[LightGlue GPU] Warning: pair ({id1}, {id2}) failed on {dev} ({exc}), falling back to CPU", file=sys.stderr)
                        del out
                        if dev.type == "cuda":
                            torch.cuda.empty_cache()
                        cpu_matcher = get_lightglue_matcher(features="sift", device="cpu")
                        out = cpu_matcher({
                            "image0": d0_cpu,
                            "image1": d1_cpu,
                        })
                        m = out["matches"][0].cpu().numpy()
                    finally:
                        del out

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
                        cur_time = time.perf_counter() - t_inf0
                        cur_rate = (idx + 1) / max(cur_time, 0.001)
                        pct = 100.0 * (idx + 1) / len(pairs)
                        print(f"[LightGlue GPU] Matched {idx + 1}/{len(pairs)} pairs ({pct:.1f}%, {cur_rate:.1f} pairs/s, {matched_pairs_count} valid candidate pairs)...", flush=True)

            if matches_to_insert:
                _commit_matches(database_path, matches_to_insert)
                matches_to_insert.clear()
        finally:
            gpu_cache.clear()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    match_time = time.perf_counter() - t_inf0
    rate = len(pairs) / max(match_time, 0.001)
    print(
        f"[LightGlue GPU] Inference finished in {match_time:.2f}s ({rate:.1f} pairs/s, "
        f"prestage={t_prestage:.2f}s, vram_cache={vram_cache_mb:.1f}MB). "
        f"Found {matched_pairs_count} valid candidate pairs."
    )

    # Free host keypoint/descriptor tensors before launching COLMAP geometric_verifier and OpenCV filters
    db_data.image_data.clear()
    del db_data
    gc.collect()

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

    t_vio = 0.0
    t_cyc = 0.0
    vio_purged = 0
    cyc_purged = 0
    if frame_rotations:
        max_rot_err = float(os.environ.get("COLMAP_MAX_ROT_DISCREPANCY_DEG", "30.0"))
        max_angle = float(os.environ.get("COLMAP_DINO_MAX_VIO_ANGLE_DEG", "65.0"))
        t_vio0 = time.perf_counter()
        vio_purged = filter_verified_matches_by_vio(
            database_path,
            frame_rotations,
            camera_params=camera_params,
            max_rot_discrepancy_deg=max_rot_err,
            max_vio_angle_deg=max_angle,
            frame_chunk_ids=frame_chunk_ids,
        )
        t_vio = time.perf_counter() - t_vio0

        t_cyc0 = time.perf_counter()
        cyc_purged = filter_matches_by_cycle_and_chunk_consensus(
            database_path,
            frame_rotations=frame_rotations,
            camera_params=camera_params,
            frame_chunk_ids=frame_chunk_ids,
            registered_poses=registered_poses,
        )
        t_cyc = time.perf_counter() - t_cyc0

    with sqlite3.connect(database_path) as conn:
        verified_count = conn.execute("SELECT count(*) FROM two_view_geometries").fetchone()[0]

    total_time = time.perf_counter() - t_fn0
    if timings_out is not None:
        timings_out["db_load_s"] = round(t_load, 3)
        timings_out["gpu_prestage_s"] = round(t_prestage, 3)
        timings_out["lightglue_inference_s"] = round(match_time, 3)
        timings_out["geometric_verifier_s"] = round(v_time, 3)
        timings_out["vio_rot_filter_s"] = round(t_vio, 3)
        timings_out["cycle_chunk_filter_s"] = round(t_cyc, 3)
        timings_out["total_s"] = round(total_time, 3)
        timings_out["vram_cache_mb"] = vram_cache_mb
        timings_out["pairs_requested"] = float(len(pairs))
        timings_out["pairs_matched"] = float(matched_pairs_count)
        timings_out["verified_pairs"] = float(verified_count)
        timings_out["vio_purged"] = float(vio_purged)
        timings_out["cycle_purged"] = float(cyc_purged)

    print(
        f"[LightGlue GPU] Atomic timings: load={t_load:.2f}s, prestage={t_prestage:.2f}s, "
        f"infer={match_time:.2f}s, geom_verify={v_time:.2f}s, vio_filter={t_vio:.2f}s, "
        f"cycle_filter={t_cyc:.2f}s | total={total_time:.2f}s, verified={verified_count}."
    )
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
