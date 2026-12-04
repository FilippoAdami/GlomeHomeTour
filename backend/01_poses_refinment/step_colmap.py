#!/usr/bin/env python3
"""Refine and axis-align every scene described by ingestion results."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import gc
import hashlib
import json
import multiprocessing as mp
import os
import re
import sqlite3
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import jsonschema

_FILE_HASH_CACHE: dict[tuple[str, int, int], str] = {}


_backend_dir = Path(__file__).resolve().parents[1]
if str(_backend_dir) not in sys.path:
    sys.path.insert(0, str(_backend_dir))
_stage05_dir = _backend_dir / "05_semantic_segmentation"
if str(_stage05_dir) not in sys.path:
    sys.path.insert(0, str(_stage05_dir))
from Utilities.pipeline_paths import bootstrap, subprocess_env

bootstrap()

_env = subprocess_env()
if "PYTHONPATH" in _env:
    os.environ["PYTHONPATH"] = _env["PYTHONPATH"]

if __name__ != "step_colmap" and __name__ in sys.modules:
    sys.modules.setdefault("step_colmap", sys.modules[__name__])

from Utilities.pipeline_step import StepContext, is_done, read_pipeline_stats, update_pipeline_stats
from Utilities.metric_scale import estimate_metric_scale
from colmap_diagnostics import parse_cameras_txt, parse_points3D_txt, parse_images_txt
from densify_pointcloud import remove_outliers, voxel_dedup
from export_keyframes import prune_model as prune_model_colmap
from scene.colmap_loader import qvec2rotmat, rotmat2qvec
from scene.dataset_readers import storePly
from Utilities.scene_alignment import horizontal_align_deg

RESULT_SCHEMA = _backend_dir.parent / "mobile_app" / "shared" / "schemas" / "ingestion_results.schema.json"
TRANSFORMS_SCHEMA = _backend_dir.parent / "mobile_app" / "shared" / "schemas" / "transforms.schema.json"
RESULT_FILENAME = "ingestion_results.json"
VOXEL_SIZE = 0.01
OUTLIER_NEIGHBOURS, OUTLIER_STD_RATIO = 20, 2.0
MIN_FEATURE_PRUNE = int(os.environ.get("COLMAP_MIN_FEATURE_PRUNE", "12"))
MIN_SIFT_FEATURES = 200
COLMAP_STAGE_MANIFEST = "colmap_stage_manifest.json"
COLMAP_STAGE_VERSION = 12
FRAME_MATCHES_DIRNAME = "frame_matches"
_COLMAP_MAX_IMAGE_ID = 2_147_483_647
LEGACY_OUTPUTS = (
    "colmap_model",
    "01_poses_refinment", "colmap_discarded_images", "colmap_non_keyframes",
    "colmap_diagnostics", "sparse_manual", "sparse_triangulated", "sparse_held",
    "images_2", "images_4", "images_8", "images_all", "images_keyframes",
    "images_zoomgroups", "distorted", "camera_path.obj", "transforms_keyframes.json",
    "scene_extent.json", "scene_size.txt", "scene_extent_side.png", "scene_extent_topdown.png",
)


def discover_scenes(workspace: Path) -> list[tuple[Path, Path]]:
    """Return (scene directory, result manifest) pairs from the ingestion layout."""
    root_result = workspace / RESULT_FILENAME
    scan_dirs = sorted((p for p in workspace.iterdir()
                        if p.is_dir() and p.name.startswith("scan_")
                        and p.name.removeprefix("scan_").isdigit()),
                       key=lambda p: int(p.name.removeprefix("scan_"))) if workspace.exists() else []
    scan_results = [(scan, scan / RESULT_FILENAME) for scan in scan_dirs
                    if (scan / RESULT_FILENAME).is_file()]
    if scan_dirs:
        if root_result.exists() or len(scan_results) != len(scan_dirs):
            raise ValueError("Expected either one root ingestion_results.json or one in every scan_N folder")
        return scan_results
    if root_result.is_file():
        return [(workspace, root_result)]
    raise FileNotFoundError(f"No {RESULT_FILENAME} found in {workspace} or its scan_N folders")


def resolve_result_path(scene_dir: Path, value: str | None, field: str,
                        *, required: bool = False) -> Path | None:
    if value is None:
        if required:
            raise ValueError(f"ingestion result is missing {field}")
        return None
    if not isinstance(value, str) or Path(value).is_absolute():
        raise ValueError(f"{field} must be a relative path within its scan folder")
    candidate = (scene_dir / value).resolve()
    if not candidate.is_relative_to(scene_dir.resolve()):
        raise ValueError(f"{field} escapes its scan folder: {value}")
    if not candidate.exists():
        raise FileNotFoundError(f"{field} does not exist: {candidate}")
    if field == "images_path" and not candidate.is_dir():
        raise ValueError(f"{field} must point to a directory: {candidate}")
    if field == "transforms_path" and not candidate.is_file():
        raise ValueError(f"{field} must point to a file: {candidate}")
    if field == "colmap_model_path" and not candidate.is_dir():
        raise ValueError(f"{field} must point to a model directory: {candidate}")
    return candidate


def load_ingestion_result(result_path: Path) -> tuple[dict, Path, Path | None]:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    try:
        schema = json.loads(RESULT_SCHEMA.read_text(encoding="utf-8"))
        jsonschema.validate(result, schema)
    except jsonschema.ValidationError as exc:
        raise ValueError(f"Invalid ingestion result {result_path}: {exc.message}") from exc
    if result.get("schema_version") != "1.0.0" or result.get("status") != "ready":
        raise ValueError(f"Unsupported or incomplete ingestion result: {result_path}")
    if result.get("source_format") not in {"arcore", "arcore_app_certified", "colmap"}:
        raise ValueError(f"Unsupported source_format in {result_path}: {result.get('source_format')!r}")
    if result.get("poses_format") not in {"arcore", "colmap"}:
        raise ValueError(f"Unsupported poses_format in {result_path}: {result.get('poses_format')!r}")
    if result["source_format"] == "colmap" and result["poses_format"] != "colmap":
        raise ValueError(f"COLMAP source must retain COLMAP poses in {result_path}")
    scene_dir = result_path.parent
    images_dir = resolve_result_path(scene_dir, result.get("images_path"), "images_path", required=True)
    transforms_path = resolve_result_path(scene_dir, result.get("transforms_path"), "transforms_path")
    is_arcore = result["source_format"] in {"arcore", "arcore_app_certified"}
    if is_arcore:
        if transforms_path is None:
            raise ValueError(f"ARCore-origin result has no transforms file: {result_path}")
        model_path = None
        colmap_val = result.get("colmap_model_path")
        if colmap_val:
            candidate = (scene_dir / colmap_val).resolve()
            if candidate.is_relative_to(scene_dir.resolve()) and candidate.is_dir():
                model_path = candidate
    else:
        model_path = resolve_result_path(scene_dir, result.get("colmap_model_path"), "colmap_model_path")
        if model_path is None:
            raise ValueError(f"COLMAP ingestion result has no model: {result_path}")
    result["_scene_dir"] = scene_dir
    result["_images_dir"] = images_dir
    result["_transforms_path"] = transforms_path
    result["_model_path"] = model_path
    return result, images_dir, transforms_path


def count_registered_features(sparse_dir: Path) -> dict[str, int]:
    """Count triangulated 3D observations per image in a COLMAP text model."""
    images_txt = sparse_dir / "images.txt"
    if not images_txt.exists():
        return {}
    counts = {}
    lines = [line for line in images_txt.read_text(encoding="utf-8").splitlines()
             if not line.startswith("#")]
    i = 0
    while i < len(lines):
        parts = lines[i].split(maxsplit=9)
        i += 1
        if len(parts) != 10:
            continue
        name = Path(parts[9]).name
        obs = lines[i].split() if i < len(lines) else []
        i += 1
        counts[name] = sum(int(obs[k]) != -1 for k in range(2, len(obs), 3))
    return counts


def _largest_verified_component_size(database: Path, min_rows: int = 15) -> int:
    """Return the size of the largest connected component in two_view_geometries."""
    if not database.exists():
        return 0
    try:
        with sqlite3.connect(database) as conn:
            rows = conn.execute(
                "SELECT pair_id FROM two_view_geometries WHERE rows >= ?", (min_rows,)
            ).fetchall()
    except sqlite3.OperationalError:
        return 0
    if not rows:
        return 0
    adj: dict[int, list[int]] = defaultdict(list)
    for (pid,) in rows:
        i1, i2 = divmod(int(pid), _COLMAP_MAX_IMAGE_ID)
        adj[i1].append(i2)
        adj[i2].append(i1)
    visited: set[int] = set()
    best = 0
    for start in adj:
        if start in visited:
            continue
        stack = [start]
        comp_size = 0
        while stack:
            u = stack.pop()
            if u in visited:
                continue
            visited.add(u)
            comp_size += 1
            for v in adj[u]:
                if v not in visited:
                    stack.append(v)
        if comp_size > best:
            best = comp_size
    return best


def find_gravity_flipped_frames(
    sparse_dir: Path,
    frame_rotations: dict[str, np.ndarray],
    max_gravity_error_deg: float = 25.0,
) -> dict[str, float]:
    """Identify registered COLMAP frames whose recovered gravity direction disagrees with VIO pitch/roll."""
    if not frame_rotations:
        return {}
    images = parse_images_txt(sparse_dir / "images.txt")
    if len(images) < 5:
        return {}

    flip_yz = np.diag([1.0, -1.0, -1.0])
    matched: list[tuple[str, np.ndarray, np.ndarray]] = []
    votes: list[np.ndarray] = []
    for raw_name, im in images.items():
        name = Path(raw_name).name
        rot_gl = frame_rotations.get(name, frame_rotations.get(Path(name).stem))
        if rot_gl is None:
            continue
        r_arc_cv = np.asarray(rot_gl, dtype=np.float64)[:3, :3] @ flip_yz
        g_arc = r_arc_cv[1, :]
        g_norm = float(np.linalg.norm(g_arc))
        if g_norm < 1e-6:
            continue
        g_arc = g_arc / g_norm
        v_world = im["R_c2w"] @ g_arc
        v_norm = float(np.linalg.norm(v_world))
        if v_norm < 1e-6:
            continue
        v_world = v_world / v_norm
        matched.append((name, im["R_c2w"], g_arc))
        votes.append(v_world)

    if len(votes) < 5:
        return {}

    votes_arr = np.asarray(votes, dtype=np.float64)
    u_world = np.median(votes_arr, axis=0)
    u_norm = float(np.linalg.norm(u_world))
    if u_norm < 1e-6:
        return {}
    u_world /= u_norm

    cos_inlier = votes_arr @ u_world
    inliers = cos_inlier >= np.cos(np.radians(15.0))
    if int(np.sum(inliers)) >= 5:
        refined = np.mean(votes_arr[inliers], axis=0)
        r_norm = float(np.linalg.norm(refined))
        if r_norm > 1e-6:
            u_world = refined / r_norm

    flipped: dict[str, float] = {}
    for name, r_col_c2w, g_arc in matched:
        g_col = r_col_c2w.T @ u_world
        cos_val = float(np.clip(np.dot(g_col, g_arc), -1.0, 1.0))
        err_deg = float(np.degrees(np.arccos(cos_val)))
        if err_deg > max_gravity_error_deg:
            flipped[name] = round(err_deg, 2)
    return flipped


def scale_colmap_model(sparse_dir: Path, scale: float) -> None:
    """Convert COLMAP point positions and camera translations into metric units."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Metric scale must be finite and positive, got {scale}")

    points_path = sparse_dir / "points3D.txt"
    points = []
    for line in points_path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            points.append(line)
            continue
        fields = line.split()
        fields[1:4] = [f"{float(value) * scale:.12g}" for value in fields[1:4]]
        points.append(" ".join(fields))
    points_path.write_text("\n".join(points) + "\n", encoding="utf-8")

    images_path = sparse_dir / "images.txt"
    lines = images_path.read_text(encoding="utf-8").splitlines()
    scaled, i = [], 0
    while i < len(lines):
        line = lines[i]
        if not line or line.startswith("#"):
            scaled.append(line)
            i += 1
            continue
        fields = line.split(maxsplit=9)
        if len(fields) != 10 or i + 1 >= len(lines):
            raise ValueError(f"Malformed COLMAP images.txt record: {line}")
        fields[5:8] = [f"{float(value) * scale:.12g}" for value in fields[5:8]]
        scaled.extend((" ".join(fields), lines[i + 1]))
        i += 2
    images_path.write_text("\n".join(scaled) + "\n", encoding="utf-8")


def _run_colmap(command: list[str]) -> None:
    env = subprocess_env()
    env["QT_QPA_PLATFORM"] = "xcb"
    subprocess.run(command, check=True, env=env)


def _feature_matching_args() -> list[str]:
    matcher_type = os.environ.get(
        "COLMAP_FEATURE_MATCHING_TYPE", "SIFT_LIGHTGLUE")
    use_gpu = os.environ.get("COLMAP_FEATURE_MATCHING_USE_GPU", "0")
    # COLMAP LightGlue matchers do not implement guided geometric rematching.
    guided_matching = "0" if "LIGHTGLUE" in matcher_type else "1"
    return ["--FeatureMatching.type", matcher_type,
            "--FeatureMatching.guided_matching", guided_matching,
            "--FeatureMatching.use_gpu", use_gpu]


def discard_low_sift_images(database: Path) -> set[str]:
    """Remove images with too few extracted SIFT keypoints before matching."""
    if not database.exists():
        return set()
    with sqlite3.connect(database) as connection:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "images" not in tables:
            return set()
        weak = connection.execute(
            """SELECT images.image_id, images.name
               FROM images LEFT JOIN keypoints USING (image_id)
               WHERE COALESCE(keypoints.rows, 0) < ?""",
            (MIN_SIFT_FEATURES,),
        ).fetchall()
        for image_id, _ in weak:
            connection.execute("DELETE FROM keypoints WHERE image_id = ?", (image_id,))
            connection.execute("DELETE FROM descriptors WHERE image_id = ?", (image_id,))
            connection.execute("DELETE FROM images WHERE image_id = ?", (image_id,))
    return {Path(name).name for _, name in weak}


def run_image_only_colmap(images_dir: Path, files: list[Path],
                          work_dir: Path, matcher: str = "exhaustive",
                          frame_positions: dict[str, np.ndarray] | None = None,
                          frame_rotations: dict[str, np.ndarray] | None = None,
                          camera_params: tuple[float, float, float] | None = None,
                          num_threads: int | None = None,
                          stage_timings: dict[str, float] | None = None,
                          frame_chunk_ids: dict[str, int] | None = None,
                          substep_timings: dict[str, float] | None = None) -> tuple[Path, set[str]]:
    """Build image-only COLMAP components using spatial, exhaustive, or sequential matching."""
    if stage_timings is not None:
        stage_timings.setdefault("feature_extraction_s", 0.0)
        stage_timings.setdefault("sequential_matching_s", 0.0)
        stage_timings.setdefault("dinov2_pairing_s", 0.0)
        stage_timings.setdefault("lightglue_matching_s", 0.0)
        stage_timings.setdefault("pass1_mapper_s", 0.0)
        stage_timings.setdefault("pass2_rescue_matching_s", 0.0)
        stage_timings.setdefault("pass2_mapper_s", 0.0)

    def _rec_sub(key: str, val: float) -> None:
        if substep_timings is not None:
            substep_timings[key] = round(val, 3)

    database = work_dir / "colmap_database.db"
    image_list = work_dir / "image_list.txt"
    image_list.write_text("\n".join(str(path.relative_to(images_dir)) for path in files) + "\n",
                          encoding="utf-8")
    # 2DGS supports pinhole cameras; ingestion supplies undistorted images.
    extractor = [
        "colmap", "feature_extractor", "--database_path", str(database),
        "--image_path", str(images_dir), "--image_list_path", str(image_list),
        "--ImageReader.camera_model", "SIMPLE_PINHOLE",
        "--ImageReader.single_camera", "1", "--FeatureExtraction.use_gpu",
        os.environ.get("COLMAP_FEATURE_EXTRACTION_USE_GPU", "1"),
    ]
    if camera_params is not None:
        extractor.extend(["--ImageReader.camera_params", ",".join(map(str, camera_params))])
    t_fe0 = time.perf_counter()
    _run_colmap(extractor)
    t_fe = time.perf_counter() - t_fe0
    _rec_sub("sift_extraction_s", t_fe)
    t_pf0 = time.perf_counter()
    low_sift = discard_low_sift_images(database)
    t_pf = time.perf_counter() - t_pf0
    _rec_sub("sift_low_prefilter_s", t_pf)
    if stage_timings is not None:
        stage_timings["feature_extraction_s"] = round(t_fe + t_pf, 2)
    if len(low_sift) == len(files):
        raise RuntimeError(f"SIFT prefilter rejected every image in {images_dir}")

    if matcher == "spatial" and frame_positions:
        # Spatial Candidate Pairing:
        # 1. Coarse proximity lookup using ARCore translations as candidate pair filter (R <= 3.5m)
        sigma_m = 0.05
        covariance = np.diag([sigma_m ** 2] * 3)
        gravity = np.full(3, np.nan)
        with sqlite3.connect(database) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS pose_priors (
                    corr_data_id INTEGER PRIMARY KEY,
                    corr_sensor_id INTEGER NOT NULL,
                    corr_sensor_type INTEGER NOT NULL,
                    position BLOB NOT NULL,
                    position_covariance BLOB,
                    gravity BLOB,
                    coordinate_system INTEGER NOT NULL
                )
            """)
            name_to_ids = {name: (image_id, camera_id) for image_id, camera_id, name
                           in conn.execute("SELECT image_id, camera_id, name FROM images")}
            rows = []
            for name, pos in frame_positions.items():
                if name in name_to_ids:
                    img_id, cam_id = name_to_ids[name]
                    rows.append((img_id, cam_id, 0,
                                 pos.astype("<f8").tobytes(),
                                 covariance.astype("<f8").tobytes(),
                                 gravity.astype("<f8").tobytes(),
                                 1))
            conn.execute("DELETE FROM pose_priors")
            conn.executemany("""
                INSERT INTO pose_priors (corr_data_id, corr_sensor_id, corr_sensor_type,
                                         position, position_covariance, gravity,
                                         coordinate_system)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, rows)
            conn.commit()

        # Step A: Sequential matching along capture timeline (overlap 20)
        _run_colmap([
            "colmap", "sequential_matcher", "--database_path", str(database),
            *_feature_matching_args(),
            "--SequentialMatching.overlap", "20",
            "--SequentialMatching.loop_detection", "0"
        ])

        # Step B: Spatial proximity candidate matching (3.5m radius, up to 80 neighbors)
        _run_colmap([
            "colmap", "spatial_matcher", "--database_path", str(database),
            *_feature_matching_args(),
            "--SpatialMatching.max_distance", "3.5",
            "--SpatialMatching.ignore_z", "0",
            "--SpatialMatching.max_num_neighbors", "80"
        ])

        # CRITICAL SAFETY: Purge pose_priors table so colmap mapper runs 100% pure visual!
        with sqlite3.connect(database) as conn:
            conn.execute("DELETE FROM pose_priors")
            conn.commit()

    elif matcher in {"exhaustive", "dinov2"} or (matcher == "spatial" and not frame_positions):
        scene_dir = images_dir.parent
        num_images = len(files)
        force_exhaustive = os.environ.get("COLMAP_FORCE_EXHAUSTIVE", "0") == "1"

        if num_images > 50 and not force_exhaustive:
            seq_overlap = int(os.environ.get("COLMAP_SEQUENTIAL_OVERLAP", "15"))
            print(f"[step_colmap] Scan {scene_dir.name} has {num_images} images (> 50).")
            print(f"[step_colmap] [Hybrid Matcher] Step 1/2: Tier-1 Fast Native GPU Sequential Matcher (k={seq_overlap})...")
            t_seq0 = time.perf_counter()
            _run_colmap([
                "colmap", "sequential_matcher", "--database_path", str(database),
                "--FeatureMatching.type", "SIFT_BRUTEFORCE",
                "--FeatureMatching.use_gpu", "1",
                "--FeatureMatching.guided_matching", "1",
                "--SequentialMatching.overlap", str(seq_overlap),
                "--SequentialMatching.loop_detection", "0",
            ])
            t_seq = time.perf_counter() - t_seq0
            _rec_sub("tier1_sequential_s", t_seq)
            if stage_timings is not None:
                stage_timings["sequential_matching_s"] = round(t_seq, 2)
            print(f"[step_colmap] Scan {scene_dir.name}: Tier-1 Sequential Matcher completed in {t_seq:.2f}s.")

            print(f"[step_colmap] [Hybrid Matcher] Step 2/2: Tier-2 Multi-Region DINOv2 Semantic Loop Closures via PyTorch LightGlue...")
            panoptic_dir = scene_dir / "segmentation" / "panoptic_data"
            emb_file = panoptic_dir / "dinov2_image_embeddings.npy"
            stems_file = panoptic_dir / "dinov2_image_stems.json"

            stems = None
            embeddings = None
            dino_emb_timings: dict[str, float] = {}
            try:
                from dinov2_retrieval import ensure_dinov2_region_embeddings
                stems, embeddings = ensure_dinov2_region_embeddings(scene_dir, files, timings_out=dino_emb_timings)
            except Exception as exc:
                print(f"[step_colmap] Warning: Multi-region DINOv2 extractor failed ({exc}), falling back to panoptic cache.", file=sys.stderr)
                if emb_file.is_file() and stems_file.is_file():
                    t_emb_fb0 = time.perf_counter()
                    embeddings = np.load(emb_file)
                    stems = json.loads(stems_file.read_text(encoding="utf-8"))
                    dino_emb_timings["dinov2_embedding_s"] = round(time.perf_counter() - t_emb_fb0, 3)
            _rec_sub("dinov2_embedding_s", dino_emb_timings.get("dinov2_embedding_s", 0.0))

            hybrid_strategy = os.environ.get("COLMAP_HYBRID_STRATEGY", "gap_rescue")
            candidate_pairs = None
            t_dino0 = time.perf_counter()
            if stems is not None and embeddings is not None:
                try:
                    from pytorch_lightglue_matcher import generate_dinov2_candidate_pairs, find_sequential_gaps

                    if hybrid_strategy == "guaranteed_k3":
                        t_dp0 = time.perf_counter()
                        candidate_pairs = generate_dinov2_candidate_pairs(
                            database_path=database,
                            stems=stems,
                            embeddings=embeddings,
                            sequential_overlap=3,
                            include_sequential=True,
                            target_min_images=10,
                            target_max_images=24,
                            max_threshold=0.70,
                            min_threshold=0.38,
                            threshold_step=0.05,
                        )
                        _rec_sub("dinov2_candidate_pairing_s", time.perf_counter() - t_dp0)
                        print(f"[step_colmap] Scan {scene_dir.name}: Option 2 (Guaranteed k=3) LightGlue candidate pairs: {len(candidate_pairs)}")
                    elif hybrid_strategy == "guaranteed_k5":
                        t_dp0 = time.perf_counter()
                        candidate_pairs = generate_dinov2_candidate_pairs(
                            database_path=database,
                            stems=stems,
                            embeddings=embeddings,
                            sequential_overlap=5,
                            include_sequential=True,
                            target_min_images=10,
                            target_max_images=24,
                            max_threshold=0.70,
                            min_threshold=0.38,
                            threshold_step=0.05,
                        )
                        _rec_sub("dinov2_candidate_pairing_s", time.perf_counter() - t_dp0)
                        print(f"[step_colmap] Scan {scene_dir.name}: Option 2 (Guaranteed k=5) LightGlue candidate pairs: {len(candidate_pairs)}")
                    else:  # default "gap_rescue" (Option 1)
                        target_min = int(os.environ.get("COLMAP_DINO_MIN_IMAGES", "8"))
                        target_max = int(os.environ.get("COLMAP_DINO_MAX_IMAGES", "16"))
                        min_thresh = float(os.environ.get("COLMAP_DINO_MIN_THRESHOLD", "0.38"))
                        max_thresh = float(os.environ.get("COLMAP_DINO_MAX_THRESHOLD", "0.70"))
                        gap_dist = int(os.environ.get("COLMAP_GAP_RESCUE_MAX_DISTANCE", "5"))
                        gap_min_inliers = int(os.environ.get("COLMAP_GAP_RESCUE_MIN_INLIERS", "20"))
                        anchor_stride = int(os.environ.get("COLMAP_DINO_ANCHOR_STRIDE", "1"))
                        max_vio_angle = float(os.environ.get("COLMAP_DINO_MAX_VIO_ANGLE_DEG", "65.0"))

                        t_dp0 = time.perf_counter()
                        non_local_pairs = generate_dinov2_candidate_pairs(
                            database_path=database,
                            stems=stems,
                            embeddings=embeddings,
                            sequential_overlap=seq_overlap,
                            include_sequential=False,
                            target_min_images=target_min,
                            target_max_images=target_max,
                            max_threshold=max_thresh,
                            min_threshold=min_thresh,
                            threshold_step=0.05,
                            anchor_stride=anchor_stride,
                            frame_rotations=frame_rotations,
                            max_vio_angle_deg=max_vio_angle,
                            frame_chunk_ids=frame_chunk_ids,
                        )
                        _rec_sub("dinov2_candidate_pairing_s", time.perf_counter() - t_dp0)

                        t_gap0 = time.perf_counter()
                        gap_pairs = find_sequential_gaps(
                            database,
                            max_sequential_distance=gap_dist,
                            min_inliers=gap_min_inliers,
                            frame_rotations=frame_rotations,
                            frame_chunk_ids=frame_chunk_ids,
                            max_vio_angle_deg=max_vio_angle,
                        )
                        boundary_pairs: list[tuple[int, int]] = []
                        if frame_chunk_ids:
                            from pytorch_lightglue_matcher import find_chunk_boundary_pairs
                            boundary_half_win = int(os.environ.get("COLMAP_BOUNDARY_HALF_WINDOW", "5"))
                            boundary_pairs = find_chunk_boundary_pairs(database, frame_chunk_ids, half_window=boundary_half_win)
                        _rec_sub("seq_gap_and_boundary_pairing_s", time.perf_counter() - t_gap0)
                        candidate_pairs = sorted(set(non_local_pairs) | set(gap_pairs) | set(boundary_pairs))
                        print(
                            f"[step_colmap] Scan {scene_dir.name}: Option 1 (Gap Rescue, k={gap_dist}, anchor_stride={anchor_stride}) "
                            f"found {len(gap_pairs)} weak sequential pairs (< {gap_min_inliers} inliers), "
                            f"{len(boundary_pairs)} chunk-boundary pairs. Total LightGlue pairs: {len(candidate_pairs)} (vs {len(non_local_pairs)} non-local)"
                        )
                except Exception as exc:
                    print(f"[step_colmap] Warning: Failed to generate DINOv2 candidate pairs ({exc}).", file=sys.stderr)
                    candidate_pairs = None
                finally:
                    # Free full-scan embedding matrix before GPU LightGlue pre-staging
                    del embeddings
                    gc.collect()
            t_dino = time.perf_counter() - t_dino0
            if stage_timings is not None:
                stage_timings["dinov2_pairing_s"] = round(t_dino + dino_emb_timings.get("dinov2_embedding_s", 0.0), 2)

            if candidate_pairs:
                matching_type = os.environ.get("COLMAP_FEATURE_MATCHING_TYPE", "SIFT_LIGHTGLUE")
                if matching_type == "SIFT_LIGHTGLUE" and torch.cuda.is_available():
                    try:
                        print(f"[step_colmap] Scan {scene_dir.name}: Matching {len(candidate_pairs)} non-local pairs with LightGlue on GPU...")
                        t_lg0 = time.perf_counter()
                        lg_timings: dict[str, float] = {}
                        from pytorch_lightglue_matcher import run_pytorch_lightglue_matcher
                        run_pytorch_lightglue_matcher(
                            database,
                            pairs=candidate_pairs,
                            min_matches=10,
                            device="cuda",
                            num_threads=num_threads,
                            frame_rotations=frame_rotations,
                            camera_params=camera_params,
                            frame_chunk_ids=frame_chunk_ids,
                            timings_out=lg_timings,
                        )
                        t_lg = time.perf_counter() - t_lg0
                        if stage_timings is not None:
                            stage_timings["lightglue_matching_s"] = round(t_lg, 2)
                        for src_k, dst_k in (
                            ("db_load_s", "tier2_lg_db_load_s"),
                            ("gpu_prestage_s", "tier2_lg_prestage_s"),
                            ("lightglue_inference_s", "tier2_lg_inference_s"),
                            ("geometric_verifier_s", "tier2_lg_geom_verifier_s"),
                            ("vio_rot_filter_s", "tier2_vio_rot_filter_s"),
                            ("cycle_chunk_filter_s", "tier2_cycle_chunk_filter_s"),
                        ):
                            if src_k in lg_timings:
                                _rec_sub(dst_k, lg_timings[src_k])
                        print(f"[step_colmap] Scan {scene_dir.name}: Tier-2 LightGlue completed in {t_lg:.2f}s.")
                    except Exception as exc:
                        print(f"[step_colmap] Warning: GPU LightGlue loop closure matcher failed ({exc})", file=sys.stderr)
            else:
                print(f"[step_colmap] Scan {scene_dir.name}: No non-local loop closures needed or found.")
        else:
            print(f"[step_colmap] Scan {scene_dir.name} has {num_images} images (<= 50) or force_exhaustive=True. Using exhaustive pairs.")
            matching_type = os.environ.get("COLMAP_FEATURE_MATCHING_TYPE", "SIFT_LIGHTGLUE")
            matched_on_gpu = False
            t_ex0 = time.perf_counter()
            if matching_type == "SIFT_LIGHTGLUE" and torch.cuda.is_available():
                try:
                    ex_timings: dict[str, float] = {}
                    from pytorch_lightglue_matcher import run_pytorch_lightglue_matcher
                    run_pytorch_lightglue_matcher(
                        database,
                        pairs=None,
                        device="cuda",
                        num_threads=num_threads,
                        frame_rotations=frame_rotations,
                        camera_params=camera_params,
                        frame_chunk_ids=frame_chunk_ids,
                        timings_out=ex_timings,
                    )
                    for src_k, dst_k in (
                        ("db_load_s", "tier2_lg_db_load_s"),
                        ("gpu_prestage_s", "tier2_lg_prestage_s"),
                        ("lightglue_inference_s", "tier2_lg_inference_s"),
                        ("geometric_verifier_s", "tier2_lg_geom_verifier_s"),
                        ("vio_rot_filter_s", "tier2_vio_rot_filter_s"),
                        ("cycle_chunk_filter_s", "tier2_cycle_chunk_filter_s"),
                    ):
                        if src_k in ex_timings:
                            _rec_sub(dst_k, ex_timings[src_k])
                    matched_on_gpu = True
                except Exception as exc:
                    print(f"Warning: GPU LightGlue matcher failed ({exc}), falling back to colmap matcher", file=sys.stderr)
            if not matched_on_gpu:
                _run_colmap([
                    "colmap", "exhaustive_matcher", "--database_path", str(database),
                    *_feature_matching_args(),
                ])
            t_ex = time.perf_counter() - t_ex0
            if stage_timings is not None:
                stage_timings["lightglue_matching_s"] = round(t_ex, 2)
    elif matcher == "sequential":
        t_seq0 = time.perf_counter()
        _run_colmap([
            "colmap", "sequential_matcher", "--database_path", str(database),
            *_feature_matching_args(),
            "--SequentialMatching.overlap", "20",
            "--SequentialMatching.loop_detection", "0"
        ])
        t_seq = time.perf_counter() - t_seq0
        if stage_timings is not None:
            stage_timings["sequential_matching_s"] = round(t_seq, 2)
    else:
        raise ValueError(f"Unsupported matcher: {matcher}")

    mapper_output = work_dir / "mapper_models"
    # COLMAP requires mapper output_path to exist before it starts.
    mapper_output.mkdir(parents=True, exist_ok=True)
    ba_frames_ratio = os.environ.get("COLMAP_BA_GLOBAL_FRAMES_RATIO", "1.5")
    ba_points_ratio = os.environ.get("COLMAP_BA_GLOBAL_POINTS_RATIO", "1.5")
    ba_max_refinements = os.environ.get("COLMAP_BA_GLOBAL_MAX_REFINEMENTS", "1")
    multiple_models = os.environ.get("COLMAP_MULTIPLE_MODELS", "0")
    pass1_min_inliers = os.environ.get("COLMAP_PASS1_MIN_INLIERS", "18")
    tri_min_angle = os.environ.get("COLMAP_TRI_MIN_ANGLE", "2.0")
    filter_min_tri_angle = os.environ.get("COLMAP_FILTER_MIN_TRI_ANGLE", "1.5")
    tri_ignore_two_view = os.environ.get("COLMAP_TRI_IGNORE_TWO_VIEW_TRACKS", "1")
    structure_less_fallback = os.environ.get("COLMAP_STRUCTURE_LESS_FALLBACK", "0")
    mapper_random_seed = os.environ.get("COLMAP_MAPPER_RANDOM_SEED", "0")

    def _build_pass1_mapper_cmd(
        out_dir: Path,
        *,
        multi_models: str = multiple_models,
        init_tri_angle: str = "12",
        ignore_two_view: str = tri_ignore_two_view,
        seed: str = mapper_random_seed,
        min_model_size: str | None = None,
    ) -> list[str]:
        cmd = [
            "colmap", "mapper", "--database_path", str(database),
            "--image_path", str(images_dir), "--output_path", str(out_dir),
            "--Mapper.multiple_models", multi_models,
            "--Mapper.abs_pose_min_num_inliers", pass1_min_inliers,
            "--Mapper.init_min_tri_angle", init_tri_angle,
            "--Mapper.tri_ignore_two_view_tracks", ignore_two_view,
            "--Mapper.tri_min_angle", tri_min_angle,
            "--Mapper.filter_min_tri_angle", filter_min_tri_angle,
            "--Mapper.structure_less_registration_fallback", structure_less_fallback,
            "--Mapper.max_reg_trials", "5",
            "--Mapper.ba_global_frames_ratio", ba_frames_ratio,
            "--Mapper.ba_global_points_ratio", ba_points_ratio,
            "--Mapper.ba_global_max_refinements", ba_max_refinements,
            "--Mapper.random_seed", seed,
        ]
        if min_model_size is not None:
            cmd.extend(["--Mapper.min_model_size", min_model_size])
        if num_threads is not None and num_threads > 0:
            cmd.extend(["--Mapper.num_threads", str(num_threads)])
        return cmd

    def _collect_mapper_candidates(out_dir: Path, txt_root: Path, merge_tag: str) -> tuple[int, str, Path, Path] | None:
        dirs = (sorted(path for path in out_dir.iterdir() if path.is_dir())
                if out_dir.is_dir() else [])
        if len(dirs) > 1:
            merged = merge_colmap_models(dirs, work_dir / merge_tag)
            if merged is not None and merged not in dirs:
                dirs = [merged] + dirs
        cands = []
        for m_dir in dirs:
            t_dir = txt_root / m_dir.name
            write_model_text(m_dir, t_dir)
            cnt = len(parse_images_txt(t_dir / "images.txt"))
            if cnt:
                cands.append((cnt, m_dir.name, t_dir, m_dir))
        if not cands:
            return None
        return max(cands, key=lambda item: (item[0], item[1]))

    t_m1_0 = time.perf_counter()
    _run_colmap(_build_pass1_mapper_cmd(mapper_output))
    t_m1 = time.perf_counter() - t_m1_0

    t_p1_conv0 = time.perf_counter()
    best_p1 = _collect_mapper_candidates(mapper_output, work_dir / "text_models", "pass1_merged")
    if best_p1 is None:
        raise RuntimeError(f"COLMAP did not reconstruct any images from {images_dir}")
    registered_count, best_model_name, largest_model, best_model_binary_dir = best_p1
    _rec_sub("pass1_model_merge_convert_s", time.perf_counter() - t_p1_conv0)

    with sqlite3.connect(database) as conn:
        try:
            db_images = {row[1]: row[0] for row in conn.execute("SELECT image_id, name FROM images")}
        except sqlite3.OperationalError:
            db_images = {}

    largest_cc = _largest_verified_component_size(database, min_rows=15)
    collapse_thresh = max(10, int(len(db_images) * 0.45))
    if len(db_images) >= 12 and registered_count < collapse_thresh and largest_cc >= max(registered_count * 2, 12):
        print(
            f"[step_colmap] Pass 1 collapsed: {registered_count}/{len(db_images)} vs verified component {largest_cc}. "
            f"Retrying with multi-model recovery..."
        )
        if frame_rotations:
            from colmap_recovery import find_orientation_outlier_frames, purge_outlier_db_edges
            orient_collapsed = find_orientation_outlier_frames(
                largest_model, frame_rotations, frame_chunk_ids=frame_chunk_ids,
            )
            if orient_collapsed:
                purged_c = purge_outlier_db_edges(
                    database, set(orient_collapsed.keys()),
                    frame_rotations=frame_rotations, camera_params=camera_params,
                )
                if purged_c:
                    print(f"[step_colmap] Purged {purged_c} conflicting verified edges on collapsed Pass 1 outliers.")

        for attempt_idx, (r_tag, r_init_angle, r_two_view, r_seed, r_min_sz) in enumerate((
            ("retry1", "16", tri_ignore_two_view, "42", "10"),
            ("retry2", "8", "0", "1337", "5"),
        ), start=1):
            retry_out = work_dir / f"mapper_models_{r_tag}"
            retry_out.mkdir(parents=True, exist_ok=True)
            t_retry0 = time.perf_counter()
            _run_colmap(_build_pass1_mapper_cmd(
                retry_out,
                multi_models="1",
                init_tri_angle=r_init_angle,
                ignore_two_view=r_two_view,
                seed=r_seed,
                min_model_size=r_min_sz,
            ))
            t_m1 += time.perf_counter() - t_retry0
            retry_best = _collect_mapper_candidates(retry_out, work_dir / f"text_models_{r_tag}", f"pass1_{r_tag}_merged")
            if retry_best is not None and retry_best[0] > registered_count:
                registered_count, best_model_name, largest_model, best_model_binary_dir = retry_best
                print(f"[step_colmap] Pass 1 {r_tag} recovered {registered_count}/{len(db_images)} registered frames.")
            if registered_count >= collapse_thresh:
                break

    _rec_sub("pass1_mapper_run_s", t_m1)
    if stage_timings is not None:
        stage_timings["pass1_mapper_s"] = round(t_m1, 2)

    # Prune gravity-flipped & yaw-folded Pass 1 frames before Pass 2 so they re-enter rescue cleanly
    t_p1_ori0 = time.perf_counter()
    max_grav_err = float(os.environ.get("COLMAP_MAX_GRAVITY_ERROR_DEG", "25.0"))
    max_yaw_fold = float(os.environ.get("COLMAP_MAX_YAW_FOLD_DEG", "35.0"))
    if frame_rotations:
        from colmap_recovery import find_orientation_outlier_frames, purge_outlier_db_edges
        orient_p1 = find_orientation_outlier_frames(
            largest_model,
            frame_rotations,
            frame_chunk_ids=frame_chunk_ids,
            max_gravity_error_deg=max_grav_err,
            max_yaw_fold_deg=max_yaw_fold,
        )
        if orient_p1 and len(orient_p1) < max(1, int(registered_count * 0.35)):
            print(
                f"[step_colmap] Pass 1 detected {len(orient_p1)} orientation outlier(s) "
                f"(grav > {max_grav_err:.0f}d or yaw_fold > {max_yaw_fold:.0f}d): "
                f"{sorted(orient_p1.items())[:8]}. Pruning before Pass 2 rescue."
            )
            outlier_set = set(orient_p1.keys())
            prune_model(largest_model, outlier_set)
            purged_edges = purge_outlier_db_edges(
                database,
                outlier_set,
                frame_rotations=frame_rotations,
                camera_params=camera_params,
            )
            if purged_edges:
                print(f"[step_colmap] Purged {purged_edges} conflicting verified edges on Pass 1 orientation outliers.")
            pass1_clean_bin = work_dir / "pass1_clean_bin"
            pass1_clean_bin.mkdir(parents=True, exist_ok=True)
            _run_colmap([
                "colmap", "model_converter",
                "--input_path", str(largest_model),
                "--output_path", str(pass1_clean_bin),
                "--output_type", "BIN",
            ])
            best_model_binary_dir = pass1_clean_bin
            registered_count = len(parse_images_txt(largest_model / "images.txt"))
    _rec_sub("pass1_orientation_prune_s", time.perf_counter() - t_p1_ori0)

    # Pass 2: Bounded O(|U|) Difficult-Frame Recovery (DSP-SIFT augmentation + Multi-Region DINOv2 + 2-hop)
    with sqlite3.connect(database) as conn:
        try:
            db_images = {row[1]: row[0] for row in conn.execute("SELECT image_id, name FROM images")}
        except sqlite3.OperationalError:
            db_images = {}

    pass1_parsed_imgs = parse_images_txt(largest_model / "images.txt")
    registered_basenames = {Path(name).name for name in pass1_parsed_imgs}
    unregistered_ids = [img_id for name, img_id in db_images.items() if Path(name).name not in registered_basenames]

    enable_rescue = os.environ.get("COLMAP_ENABLE_RESCUE", "1") == "1"
    default_max_rescue = max(60, int(len(db_images) * 0.30))
    max_rescue_frames = int(os.environ.get("COLMAP_MAX_RESCUE_FRAMES", str(default_max_rescue)))

    if enable_rescue and len(unregistered_ids) > 0 and torch.cuda.is_available():
        from colmap_recovery import augment_difficult_frames_sift, recover_unregistered_submodels
        from pytorch_lightglue_matcher import (
            _natural_sort_key,
            find_two_hop_expansion_pairs,
            generate_dinov2_candidate_pairs,
            pair_id_to_image_ids,
            run_pytorch_lightglue_matcher,
        )

        print(f"[step_colmap] Pass 1 registered {registered_count}/{len(db_images)} images ({len(unregistered_ids)} unregistered).")
        sorted_db = sorted(db_images.items(), key=lambda kv: _natural_sort_key(kv[0]))
        id_to_name_map = {img_id: Path(name).name for name, img_id in sorted_db}
        id_to_seq_idx = {img_id: idx for idx, (_, img_id) in enumerate(sorted_db)}

        if len(unregistered_ids) > max_rescue_frames:
            reg_id_set = {
                img_id for name, img_id in db_images.items()
                if Path(name).name in registered_basenames
            }
            bridge_weight: dict[int, int] = {uid: 0 for uid in unregistered_ids}
            unreg_id_set = set(unregistered_ids)
            with sqlite3.connect(database) as conn:
                for pid, rows in conn.execute("SELECT pair_id, rows FROM two_view_geometries WHERE rows > 0").fetchall():
                    i1, i2 = pair_id_to_image_ids(pid)
                    if i1 in unreg_id_set and i2 in reg_id_set:
                        bridge_weight[i1] += int(rows)
                    elif i2 in unreg_id_set and i1 in reg_id_set:
                        bridge_weight[i2] += int(rows)
            rescue_target_ids = sorted(
                unregistered_ids, key=lambda uid: (-bridge_weight[uid], uid)
            )[:max_rescue_frames]
            print(
                f"[step_colmap] [Pass 2: O(N) Difficult-Frame Recovery] Bounding Pass 2 matching to top "
                f"{len(rescue_target_ids)}/{len(unregistered_ids)} unregistered frames (full set enters Stage 4B/4C/4D)..."
            )
        else:
            rescue_target_ids = list(unregistered_ids)
            print(f"[step_colmap] [Pass 2: O(N) Difficult-Frame Recovery] Targeting {len(rescue_target_ids)} unregistered frames...")

        unreg_names = [id_to_name_map[u] for u in rescue_target_ids if u in id_to_name_map]

        n_aug = 0
        t_aug0 = time.perf_counter()
        try:
            n_aug = augment_difficult_frames_sift(
                database, images_dir, unreg_names, camera_params=camera_params
            )
            if n_aug > 0:
                print(f"[step_colmap] Pass 2 DSP-SIFT augmented {n_aug}/{len(unreg_names)} difficult frame(s).")
        except Exception as exc:
            print(f"[step_colmap] Warning: DSP-SIFT augmentation skipped ({exc}).", file=sys.stderr)
        _rec_sub("pass2_dsp_sift_augment_s", time.perf_counter() - t_aug0)

        t_p2_disc0 = time.perf_counter()
        max_vio_deg_rescue = float(os.environ.get("COLMAP_DINO_MAX_VIO_ANGLE_DEG", "65.0"))
        min_cos_rescue = np.cos(np.radians(max_vio_deg_rescue))
        max_pitch_rad_rescue = float(np.radians(max_vio_deg_rescue))
        temp_window = int(os.environ.get("COLMAP_PASS2_TEMPORAL_WINDOW", "10"))

        rescue_pair_set: set[tuple[int, int]] = set()
        # 1. Temporal window |seq_u - seq_o| <= temp_window (O(|U|))
        for u in rescue_target_ids:
            seq_u = id_to_seq_idx.get(u)
            if seq_u is None:
                continue
            lo = max(0, seq_u - temp_window)
            hi = min(len(sorted_db), seq_u + temp_window + 1)
            for idx_o in range(lo, hi):
                other = sorted_db[idx_o][1]
                if other != u:
                    rescue_pair_set.add((min(u, other), max(u, other)))

        # 2. Multi-region DINOv2 2D-stratified peers (O(|U|) top-25 per difficult frame)
        panoptic_dir = images_dir.parent / "segmentation" / "panoptic_data"
        reg_emb_file = panoptic_dir / "dinov2_region_embeddings.npy"
        reg_stems_file = panoptic_dir / "dinov2_region_stems.json"
        emb_file = reg_emb_file if reg_emb_file.is_file() else (panoptic_dir / "dinov2_image_embeddings.npy")
        stems_file = reg_stems_file if reg_stems_file.is_file() else (panoptic_dir / "dinov2_image_stems.json")
        if emb_file.is_file() and stems_file.is_file():
            try:
                from dinov2_retrieval import compute_multiregion_similarity
                from pytorch_lightglue_matcher import select_stratified_neighbors

                emb = np.load(emb_file)
                emb_stems = json.loads(stems_file.read_text(encoding="utf-8"))
                stem_to_emb_idx = {s: idx for idx, s in enumerate(emb_stems)}
                sim_mat = compute_multiregion_similarity(emb)
                n_db = len(sorted_db)
                rem_span = max(1, (n_db - 1) - temp_window)
                near_max = temp_window + max(10, int(round(0.25 * rem_span)))
                mid_max = temp_window + max(20, int(round(0.60 * rem_span)))
                seq_ids = [oid for _, oid in sorted_db]
                for u in rescue_target_ids:
                    seq_u = id_to_seq_idx.get(u)
                    u_name = id_to_name_map.get(u, "")
                    u_stem = Path(u_name).stem
                    if seq_u is None or u_stem not in stem_to_emb_idx:
                        continue
                    ui = stem_to_emb_idx[u_stem]
                    u_rot = frame_rotations.get(u_name) if frame_rotations else None
                    pitch_u = float(np.arcsin(np.clip(-u_rot[1, 2], -1.0, 1.0))) if u_rot is not None else None
                    chunk_u = frame_chunk_ids.get(u_stem) if frame_chunk_ids else None
                    sim_row = np.full(n_db, -1.0, dtype=np.float32)
                    cand_js: list[int] = []
                    for seq_o, oid in enumerate(seq_ids):
                        if abs(seq_u - seq_o) <= temp_window:
                            continue
                        o_name = id_to_name_map[oid]
                        o_stem = Path(o_name).stem
                        if o_stem not in stem_to_emb_idx:
                            continue
                        if u_rot is not None and frame_rotations and o_name in frame_rotations:
                            o_rot = frame_rotations[o_name]
                            chunk_o = frame_chunk_ids.get(o_stem) if frame_chunk_ids else None
                            same_chunk = (chunk_u is None or chunk_o is None or chunk_u == chunk_o)
                            if same_chunk:
                                if float(np.dot(u_rot[:3, 2], o_rot[:3, 2])) < min_cos_rescue:
                                    continue
                            elif pitch_u is not None:
                                pitch_o = float(np.arcsin(np.clip(-o_rot[1, 2], -1.0, 1.0)))
                                if abs(pitch_u - pitch_o) > max_pitch_rad_rescue:
                                    continue
                        sim_row[seq_o] = float(sim_mat[ui, stem_to_emb_idx[o_stem]])
                        cand_js.append(seq_o)
                    for seq_o in select_stratified_neighbors(
                        sims=sim_row,
                        query_idx=seq_u,
                        candidate_js=cand_js,
                        near_max=near_max,
                        mid_max=mid_max,
                        target_max_images=25,
                        min_threshold=0.36,
                        min_temporal_sep=2,
                    ):
                        oid = seq_ids[seq_o]
                        rescue_pair_set.add((min(u, oid), max(u, oid)))
                del sim_mat, emb
                gc.collect()
            except Exception as exc:
                print(f"[step_colmap] Pass 2 DINOv2 peer lookup skipped ({exc}).", file=sys.stderr)

        # 3. 2-hop transitive expansion on verified graph for unregistered nodes
        two_hop = find_two_hop_expansion_pairs(
            database, target_ids=rescue_target_ids, min_bridge_inliers=20, max_per_node=8, min_common_neighbors=1
        )
        rescue_pair_set.update(two_hop)

        min_skip_inliers = 20 if n_aug > 0 else 12
        with sqlite3.connect(database) as conn:
            existing_verified = {
                pair_id_to_image_ids(row[0])
                for row in conn.execute("SELECT pair_id FROM two_view_geometries WHERE rows >= ?", (min_skip_inliers,))
            }
        rescue_pairs = sorted([p for p in rescue_pair_set if p not in existing_verified])
        _rec_sub("pass2_pair_discovery_s", time.perf_counter() - t_p2_disc0)

        pass1_poses_c2w = {Path(k).name: v["R_c2w"] for k, v in pass1_parsed_imgs.items()}
        rescue_max_kpts = int(os.environ.get("COLMAP_LIGHTGLUE_RESCUE_MAX_KEYPOINTS", "4096"))
        print(f"[step_colmap] Pass 2 Rescue: Matching {len(rescue_pairs)} bounded O(N) candidate pairs with LightGlue on GPU...")
        t_res0 = time.perf_counter()
        p2_lg_timings: dict[str, float] = {}
        if rescue_pairs:
            run_pytorch_lightglue_matcher(
                database,
                pairs=rescue_pairs,
                min_matches=10,
                device="cuda",
                max_keypoints=rescue_max_kpts,
                num_threads=num_threads,
                frame_rotations=frame_rotations,
                camera_params=camera_params,
                frame_chunk_ids=frame_chunk_ids,
                registered_poses=pass1_poses_c2w,
                timings_out=p2_lg_timings,
            )
        t_res = time.perf_counter() - t_res0
        _rec_sub("pass2_lg_db_load_s", p2_lg_timings.get("db_load_s", 0.0))
        _rec_sub("pass2_lg_inference_s", p2_lg_timings.get("gpu_prestage_s", 0.0) + p2_lg_timings.get("lightglue_inference_s", 0.0))
        _rec_sub("pass2_lg_geom_verifier_s", p2_lg_timings.get("geometric_verifier_s", 0.0))
        _rec_sub("pass2_lg_vio_cycle_filter_s", p2_lg_timings.get("vio_rot_filter_s", 0.0) + p2_lg_timings.get("cycle_chunk_filter_s", 0.0))
        if stage_timings is not None:
            stage_timings["pass2_rescue_matching_s"] = round(t_res, 2)
        print(f"[step_colmap] Pass 2 Rescue: LightGlue matching and geometric verification completed in {t_res:.2f}s.")

        pass1_model_dir = best_model_binary_dir
        mapper_output_pass2 = work_dir / "mapper_models_pass2"
        mapper_output_pass2.mkdir(parents=True, exist_ok=True)
        text_models_pass2 = work_dir / "text_models_pass2"
        pass2_min_inliers = os.environ.get("COLMAP_PASS2_MIN_INLIERS", "12")
        pass2_min_ratio = os.environ.get("COLMAP_PASS2_MIN_INLIER_RATIO", "0.20")
        pass2_tri_min_angle = os.environ.get("COLMAP_PASS2_TRI_MIN_ANGLE", "1.5")
        pass2_filter_min_tri_angle = os.environ.get("COLMAP_PASS2_FILTER_MIN_TRI_ANGLE", "1.5")
        pass2_tri_ignore_two_view = os.environ.get("COLMAP_PASS2_TRI_IGNORE_TWO_VIEW_TRACKS", "0")
        pass2_max_trials = os.environ.get("COLMAP_PASS2_MAX_TRIALS", "15")
        mapper_cmd_p2 = [
            "colmap", "mapper", "--database_path", str(database),
            "--image_path", str(images_dir),
            "--input_path", str(pass1_model_dir),
            "--output_path", str(mapper_output_pass2),
            "--Mapper.multiple_models", "0",
            "--Mapper.abs_pose_min_num_inliers", pass2_min_inliers,
            "--Mapper.abs_pose_min_inlier_ratio", pass2_min_ratio,
            "--Mapper.init_min_tri_angle", "8",
            "--Mapper.tri_ignore_two_view_tracks", pass2_tri_ignore_two_view,
            "--Mapper.tri_min_angle", pass2_tri_min_angle,
            "--Mapper.filter_min_tri_angle", pass2_filter_min_tri_angle,
            "--Mapper.structure_less_registration_fallback", structure_less_fallback,
            "--Mapper.max_reg_trials", pass2_max_trials,
            "--Mapper.ba_global_frames_ratio", ba_frames_ratio,
            "--Mapper.ba_global_points_ratio", ba_points_ratio,
            "--Mapper.ba_global_max_refinements", ba_max_refinements,
            "--Mapper.random_seed", mapper_random_seed,
        ]
        if num_threads is not None and num_threads > 0:
            mapper_cmd_p2.extend(["--Mapper.num_threads", str(num_threads)])
        t_m2_0 = time.perf_counter()
        _run_colmap(mapper_cmd_p2)
        t_m2 = time.perf_counter() - t_m2_0
        _rec_sub("pass2_mapper_run_s", t_m2)
        if stage_timings is not None:
            stage_timings["pass2_mapper_s"] = round(t_m2, 2)

        model_dirs_p2 = (sorted(path for path in mapper_output_pass2.iterdir() if path.is_dir())
                         if mapper_output_pass2.is_dir() else [])
        if len(model_dirs_p2) > 1:
            merged_dir_p2 = merge_colmap_models(model_dirs_p2, work_dir / "pass2_merged")
            if merged_dir_p2 is not None and merged_dir_p2 not in model_dirs_p2:
                model_dirs_p2 = [merged_dir_p2] + model_dirs_p2

        candidates_p2 = []
        if (mapper_output_pass2 / "cameras.bin").exists() or (mapper_output_pass2 / "cameras.txt").exists():
            text_model_p2 = text_models_pass2 / "0"
            write_model_text(mapper_output_pass2, text_model_p2)
            reg_cnt = len(parse_images_txt(text_model_p2 / "images.txt"))
            if reg_cnt:
                candidates_p2.append((reg_cnt, "0", text_model_p2, mapper_output_pass2))
        for model_dir in model_dirs_p2:
            text_model = text_models_pass2 / model_dir.name
            write_model_text(model_dir, text_model)
            reg_cnt = len(parse_images_txt(text_model / "images.txt"))
            if reg_cnt:
                candidates_p2.append((reg_cnt, model_dir.name, text_model, model_dir))

        if candidates_p2:
            reg_cnt_p2, _, largest_model_p2, best_bin_p2 = max(candidates_p2, key=lambda item: (item[0], item[1]))
            print(f"[step_colmap] Pass 2 Mapper registered {reg_cnt_p2}/{len(db_images)} images (Pass 1 had {registered_count}).")
            if reg_cnt_p2 > registered_count and best_bin_p2 is not None:
                print(f"[step_colmap] Running Global Bundle Adjustment after Pass 2 rescue ({registered_count} -> {reg_cnt_p2} frames)...")
                t_p2_ba0 = time.perf_counter()
                _run_colmap([
                    "colmap", "bundle_adjuster",
                    "--input_path", str(best_bin_p2),
                    "--output_path", str(best_bin_p2),
                ])
                write_model_text(best_bin_p2, largest_model_p2)
                reg_cnt_p2 = len(parse_images_txt(largest_model_p2 / "images.txt"))
                _rec_sub("pass2_post_ba_s", time.perf_counter() - t_p2_ba0)
            if reg_cnt_p2 >= registered_count:
                registered_count = reg_cnt_p2
                largest_model = largest_model_p2
                best_model_binary_dir = best_bin_p2

        # Prune gravity-flipped & yaw-folded Pass 2 frames BEFORE Stage 4B so bad bridges cannot poison sub-models
        t_p2_ori0 = time.perf_counter()
        if frame_rotations:
            from colmap_recovery import find_orientation_outlier_frames, purge_outlier_db_edges
            orient_p2 = find_orientation_outlier_frames(
                largest_model,
                frame_rotations,
                frame_chunk_ids=frame_chunk_ids,
                max_gravity_error_deg=max_grav_err,
                max_yaw_fold_deg=max_yaw_fold,
            )
            if orient_p2 and len(orient_p2) < max(1, int(registered_count * 0.35)):
                print(
                    f"[step_colmap] Pass 2 detected {len(orient_p2)} orientation outlier(s) "
                    f"(grav > {max_grav_err:.0f}d or yaw_fold > {max_yaw_fold:.0f}d): "
                    f"{sorted(orient_p2.items())[:8]}. Pruning before Stage 4B sub-model recovery."
                )
                outlier_p2_set = set(orient_p2.keys())
                prune_model(largest_model, outlier_p2_set)
                purged_p2 = purge_outlier_db_edges(
                    database,
                    outlier_p2_set,
                    frame_rotations=frame_rotations,
                    camera_params=camera_params,
                )
                if purged_p2:
                    print(f"[step_colmap] Purged {purged_p2} conflicting verified edges on Pass 2 orientation outliers.")
                pass2_clean_bin = work_dir / "pass2_clean_bin"
                pass2_clean_bin.mkdir(parents=True, exist_ok=True)
                for old_bin in pass2_clean_bin.glob("*.bin"):
                    old_bin.unlink()
                for aux in ("frames.txt", "rigs.txt"):
                    (largest_model / aux).unlink(missing_ok=True)
                _run_colmap([
                    "colmap", "model_converter",
                    "--input_path", str(largest_model),
                    "--output_path", str(pass2_clean_bin),
                    "--output_type", "BIN",
                ])
                best_model_binary_dir = pass2_clean_bin
                registered_count = len(parse_images_txt(largest_model / "images.txt"))
        _rec_sub("pass2_orientation_prune_s", time.perf_counter() - t_p2_ori0)

        # Stage 4B + 4C + 4D: Overlap-included sub-model stitching + guided image_registrator + guarded PnP
        if os.environ.get("COLMAP_ENABLE_SUBMODEL_RECOVERY", "1") == "1" and registered_count < len(db_images):
            all_db_names = [Path(name).name for name, _ in sorted_db]
            t_rec0 = time.perf_counter()
            rec_timings: dict[str, float] = {}
            rec_bin, rec_txt = recover_unregistered_submodels(
                database_path=database,
                images_dir=images_dir,
                main_bin_dir=best_model_binary_dir,
                work_dir=work_dir,
                all_image_names=all_db_names,
                frame_rotations=frame_rotations,
                frame_positions=frame_positions,
                frame_chunk_ids=frame_chunk_ids,
                num_threads=num_threads,
                camera_params=camera_params,
                min_feature_prune=MIN_FEATURE_PRUNE,
                timings_out=rec_timings,
            )
            rec_cnt = len(parse_images_txt(rec_txt / "images.txt"))
            if stage_timings is not None:
                stage_timings["pass2_mapper_s"] = round(stage_timings.get("pass2_mapper_s", 0.0) + (time.perf_counter() - t_rec0), 2)
            for rk, rv in rec_timings.items():
                _rec_sub(rk, rv)
            if rec_cnt > registered_count:
                registered_count = rec_cnt
                largest_model = rec_txt
                best_model_binary_dir = rec_bin

    return largest_model, low_sift


def write_model_text(model_path: Path, output_path: Path) -> None:
    output_path.mkdir(parents=True, exist_ok=True)
    _run_colmap(["colmap", "model_converter", "--input_path", str(model_path),
                 "--output_path", str(output_path), "--output_type", "TXT"])


def merge_colmap_models(model_dirs: list[Path], work_dir: Path, min_common_images: int = 3) -> Path | None:
    """Iteratively merges COLMAP sub-models sharing >= min_common_images using colmap model_merger and bundle_adjuster.

    Returns the directory of the maximally merged model, or None if no valid models exist.
    """
    valid_models = [d for d in model_dirs if (d / "cameras.bin").exists() or (d / "cameras.txt").exists()]
    if not valid_models:
        return None
    if len(valid_models) == 1:
        return valid_models[0]

    temp_txt_dir = work_dir / "inspect_text"
    temp_txt_dir.mkdir(parents=True, exist_ok=True)
    model_infos = []
    for idx, m_dir in enumerate(valid_models):
        txt_d = temp_txt_dir / f"model_{idx}"
        write_model_text(m_dir, txt_d)
        imgs = parse_images_txt(txt_d / "images.txt")
        if imgs:
            model_infos.append({
                "dir": m_dir,
                "images": imgs,
                "count": len(imgs)
            })

    if not model_infos:
        return None

    # Sort descending by registered image count so the largest model acts as the base
    model_infos.sort(key=lambda x: x["count"], reverse=True)
    current_model_dir = model_infos[0]["dir"]
    current_images = set(model_infos[0]["images"].keys())
    merged_output_base = work_dir / "merged_steps"
    merged_output_base.mkdir(parents=True, exist_ok=True)

    merge_step = 0
    for cand in model_infos[1:]:
        cand_dir = cand["dir"]
        cand_images = set(cand["images"].keys())
        common = current_images & cand_images
        if len(common) < min_common_images:
            print(f"[step_colmap] Sub-model {cand_dir.name} shares {len(common)} images with base model (< {min_common_images}), skipping merge.")
            continue

        print(f"[step_colmap] Attempting model merge: Base model ({len(current_images)} images) + {cand_dir.name} ({len(cand_images)} images) sharing {len(common)} common images...")
        merge_step += 1
        step_out = merged_output_base / f"step_{merge_step}"
        step_out.mkdir(parents=True, exist_ok=True)

        env = subprocess_env()
        env["QT_QPA_PLATFORM"] = "xcb"
        cmd = [
            "colmap", "model_merger",
            "--input_path1", str(current_model_dir),
            "--input_path2", str(cand_dir),
            "--output_path", str(step_out),
            "--max_reproj_error", "64",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, env=env)
        combined_output = (res.stdout or "") + (res.stderr or "")

        if "=> Merge succeeded" in combined_output or "Merge succeeded" in combined_output:
            print(f"[step_colmap] Sub-model merge succeeded! Running global bundle adjuster on merged model...")
            ba_cmd = [
                "colmap", "bundle_adjuster",
                "--input_path", str(step_out),
                "--output_path", str(step_out),
            ]
            subprocess.run(ba_cmd, capture_output=True, text=True, env=env)

            txt_d = temp_txt_dir / f"merged_{merge_step}"
            write_model_text(step_out, txt_d)
            merged_imgs = parse_images_txt(txt_d / "images.txt")
            current_model_dir = step_out
            current_images = set(merged_imgs.keys())
            print(f"[step_colmap] Merged model now contains {len(current_images)} registered images.")
        else:
            err_line = combined_output.strip().splitlines()[-1] if combined_output.strip() else "unknown error"
            print(f"[step_colmap] Warning: colmap model_merger did not merge {cand_dir.name}: {err_line}")

    return current_model_dir


def prune_model(sparse_dir: Path, names: set[str]) -> None:
    if names:
        prune_model_colmap(str(sparse_dir), names)


def compute_pruned_frames_cascade(sparse_dir: Path, keep: set[str], min_obs: int = MIN_FEATURE_PRUNE) -> set[str]:
    """Simulate COLMAP track pruning in memory to find all frames dropping below min_obs."""
    images_txt = sparse_dir / "images.txt"
    if not images_txt.exists():
        return set()

    lines = [line for line in images_txt.read_text(encoding="utf-8").splitlines()
             if not line.startswith("#")]
    img_points: dict[str, list[int]] = {}
    all_registered: set[str] = set()
    i = 0
    while i < len(lines):
        parts = lines[i].split(maxsplit=9)
        i += 1
        if len(parts) != 10:
            continue
        name = Path(parts[9]).name
        all_registered.add(name)
        obs = lines[i].split() if i < len(lines) else []
        i += 1
        img_points[name] = [int(obs[k]) for k in range(2, len(obs), 3) if int(obs[k]) != -1]

    point_to_images: dict[int, set[str]] = defaultdict(set)
    for img, pts in img_points.items():
        for pt in pts:
            point_to_images[pt].add(img)

    counts = {img: sum(1 for pt in pts if len(point_to_images[pt]) >= 2)
              for img, pts in img_points.items()}

    # Any image not in keep or with feature count < min_obs must be pruned
    dropped = {img for img in all_registered if img not in keep or counts.get(img, 0) < min_obs}
    queue = list(dropped)

    while queue:
        img = queue.pop()
        for pt in img_points.get(img, []):
            peers = point_to_images.get(pt)
            if not peers:
                continue
            if img in peers:
                peers.remove(img)
                if len(peers) == 1:
                    survivor = next(iter(peers))
                    counts[survivor] -= 1
                    if counts[survivor] < min_obs and survivor not in dropped:
                        dropped.add(survivor)
                        queue.append(survivor)
                elif len(peers) == 0:
                    del point_to_images[pt]

    return dropped


def prune_low_feature_frames(sparse_dir: Path, keep: set[str]) -> set[str]:
    """Drop frames that fall below the observation threshold as tracks are pruned."""
    dropped = compute_pruned_frames_cascade(sparse_dir, keep, MIN_FEATURE_PRUNE)
    if dropped:
        prune_model(sparse_dir, dropped)
        keep.difference_update(dropped)
    while True:
        counts = count_registered_features(sparse_dir)
        low = {name for name in keep if counts.get(Path(name).name, 0) < MIN_FEATURE_PRUNE}
        if not low:
            return dropped
        prune_model(sparse_dir, low)
        keep.difference_update(low)
        dropped.update(low)


def _is_refined_result(result_path: Path) -> bool:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    return (result.get("poses_format") == "colmap"
            and result.get("colmap_model_path") == "sparse/0")


def _phase1_input_signature(scene_dir: Path, result_path: Path, matcher: str,
                            *, images_dir: Path | None = None,
                            direct_model_dir: Path | None = None) -> str:
    """Identify the inputs that determine this scan's published COLMAP result."""
    result, resolved_images_dir, transforms_path = load_ingestion_result(result_path)
    images_dir = images_dir or resolved_images_dir
    image_files = _image_files(images_dir)
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(image_files)))) as pool:
        image_hashes = list(pool.map(_sha256_file, image_files))

    source_format = result["source_format"]
    payload = {
        "stage_version": COLMAP_STAGE_VERSION,
        "source_format": source_format,
        "matcher": matcher,
        "feature_matching_args": _feature_matching_args(),
        "min_sift_features": MIN_SIFT_FEATURES,
        "min_feature_prune": MIN_FEATURE_PRUNE,
        "tri_min_angle": os.environ.get("COLMAP_TRI_MIN_ANGLE", "2.0"),
        "filter_min_tri_angle": os.environ.get("COLMAP_FILTER_MIN_TRI_ANGLE", "1.5"),
        "tri_ignore_two_view_tracks": os.environ.get("COLMAP_TRI_IGNORE_TWO_VIEW_TRACKS", "1"),
        "structure_less_fallback": os.environ.get("COLMAP_STRUCTURE_LESS_FALLBACK", "0"),
        "multiple_models": os.environ.get("COLMAP_MULTIPLE_MODELS", "0"),
        "pass1_min_inliers": os.environ.get("COLMAP_PASS1_MIN_INLIERS", "18"),
        "pass2_min_inliers": os.environ.get("COLMAP_PASS2_MIN_INLIERS", "12"),
        "pass2_min_inlier_ratio": os.environ.get("COLMAP_PASS2_MIN_INLIER_RATIO", "0.20"),
        "pass2_tri_min_angle": os.environ.get("COLMAP_PASS2_TRI_MIN_ANGLE", "1.5"),
        "pass2_filter_min_tri_angle": os.environ.get("COLMAP_PASS2_FILTER_MIN_TRI_ANGLE", "1.5"),
        "pass2_tri_ignore_two_view_tracks": os.environ.get("COLMAP_PASS2_TRI_IGNORE_TWO_VIEW_TRACKS", "0"),
        "max_gravity_error_deg": os.environ.get("COLMAP_MAX_GRAVITY_ERROR_DEG", "25.0"),
        "max_yaw_fold_deg": os.environ.get("COLMAP_MAX_YAW_FOLD_DEG", "35.0"),
        "lightglue_max_keypoints": os.environ.get("COLMAP_LIGHTGLUE_MAX_KEYPOINTS", "2048"),
        "image_names": [path.name for path in image_files],
        "image_sha256": image_hashes,
    }
    if source_format in {"arcore", "arcore_app_certified"}:
        source_transforms = scene_dir / "source_transforms.json"
        if not source_transforms.is_file():
            source_transforms = transforms_path
        if source_transforms is None or not source_transforms.is_file():
            raise FileNotFoundError(f"ARCore source transforms missing in {scene_dir}")
        payload["source_transforms_sha256"] = _sha256_file(source_transforms)
    else:
        model_dir = direct_model_dir or result["_model_path"]
        model_files = sorted(path for path in model_dir.iterdir()
                             if path.is_file() and path.suffix in {".txt", ".bin"}
                             and path.stem in {"cameras", "images", "points3D"})
        if not model_files:
            raise FileNotFoundError(f"COLMAP model files missing in {model_dir}")
        payload["colmap_model"] = {
            path.name: _sha256_file(path) for path in model_files
        }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    try:
        stat = path.stat()
        cache_key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
        cached = _FILE_HASH_CACHE.get(cache_key)
        if cached is not None:
            return cached
    except OSError:
        cache_key = None

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    val = digest.hexdigest()
    if cache_key is not None:
        _FILE_HASH_CACHE[cache_key] = val
    return val


def _scene_outputs_current(scene_dir: Path, result_path: Path, matcher: str = "exhaustive") -> bool:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    transforms = result.get("transforms_path")
    if transforms:
        transform_path = (scene_dir / transforms).resolve()
        if not transform_path.is_relative_to(scene_dir.resolve()):
            raise ValueError(f"transforms_path escapes its scan folder: {transforms}")
        if not transform_path.is_file():
            return False
    try:
        metric_scale = json.loads((scene_dir / "metric_scale.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(metric_scale, dict):
        return False
    available = metric_scale.get("available")
    applied = metric_scale.get("scale_applied_to_colmap_geometry")
    expected_units = "meters" if available else "COLMAP units"
    if (not isinstance(available, bool) or applied is not available
            or metric_scale.get("output_coordinate_units") != expected_units):
        return False
    try:
        stage = json.loads((scene_dir / COLMAP_STAGE_MANIFEST).read_text(encoding="utf-8"))
        image_names = {path.name for path in _image_files(scene_dir / "images")}
        registered_folder_names = {
            path.name for path in _image_files(scene_dir / "registered_frames")
        }
        unregistered_folder_names = {
            path.name for path in _image_files(scene_dir / "unregistered_frames")
        }
        match_index = json.loads((scene_dir / FRAME_MATCHES_DIRNAME / "index.json").read_text(encoding="utf-8"))
        match_frames = match_index.get("frames") if isinstance(match_index, dict) else None
        if not isinstance(match_frames, dict):
            return False
        match_metadata_current = all(
            isinstance(record, dict)
            and isinstance(record.get("metadata"), str)
            and record["metadata"] == (Path("frames") / f"{Path(name).stem}.json").as_posix()
            and (scene_dir / FRAME_MATCHES_DIRNAME / record["metadata"]).is_file()
            for name, record in match_frames.items()
        )
        database_name = match_index.get("database")
        expected_database = (
            "colmap_matches.db"
            if result.get("source_format") in {"arcore", "arcore_app_certified"}
            else None
        )
        match_database_current = (
            database_name == expected_database
            and (database_name is None
                 or (scene_dir / FRAME_MATCHES_DIRNAME / database_name).is_file())
        )
        registered_names = {Path(name).name for name in
                            parse_images_txt(scene_dir / "sparse" / "0" / "images.txt")}
        expected_signature = _phase1_input_signature(scene_dir, result_path, matcher)
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False
    if not isinstance(stage, dict):
        return False
    stage_lists = [stage.get("image_names"), stage.get("registered_image_names"),
                   stage.get("unregistered_image_names")]
    if any(not isinstance(items, list) or not all(isinstance(item, str) for item in items)
           for items in stage_lists):
        return False
    if any(len(items) != len(set(items)) for items in stage_lists):
        return False
    expected_names, manifest_registered, manifest_unregistered = map(set, stage_lists)
    if (stage.get("stage_version") != COLMAP_STAGE_VERSION
            or stage.get("pair_search_method") != matcher
            or stage.get("preserves_unregistered_images") is not True
            or match_index.get("schema_version") != 1
            or match_index.get("source_format") != result.get("source_format")
            or stage.get("input_signature") != expected_signature
            or image_names != expected_names
            or not registered_names.issubset(expected_names)
            or registered_names != manifest_registered
            or expected_names - registered_names != manifest_unregistered
            or registered_folder_names != manifest_registered
            or unregistered_folder_names != manifest_unregistered
            or set(match_frames) != expected_names
            or not match_metadata_current
            or not match_database_current):
        return False
    if result.get("source_format") in {"arcore", "arcore_app_certified"}:
        try:
            transforms_data = json.loads(transform_path.read_text(encoding="utf-8"))
            transform_names = {Path(frame["file_path"]).name for frame in transforms_data["frames"]}
        except (OSError, KeyError, TypeError, json.JSONDecodeError):
            return False
        if transform_names != registered_names:
            return False
    return (_is_refined_result(result_path)
            and not any((scene_dir / name).exists() for name in LEGACY_OUTPUTS)
            and (scene_dir / "images").is_dir()
            and (scene_dir / "registered_frames").is_dir()
            and (scene_dir / "unregistered_frames").is_dir()
            and (scene_dir / FRAME_MATCHES_DIRNAME / "index.json").is_file()
            and (scene_dir / "sparse" / "0" / "images.txt").is_file()
            and (scene_dir / "sparse" / "0" / "points3D.ply").is_file()
            and (scene_dir / COLMAP_STAGE_MANIFEST).is_file()
            and (scene_dir / "metric_scale.json").is_file())


def _invalidate_downstream_stats(workspace: Path, scene_dirs: list[Path]) -> None:
    stale_steps = {
        "depth", "depth_pose_validation", "da3_depth_inference",
        "guided_depth_filtering", "surface_normal_polishing",
        "tsdf_volumetric_fusion", "surfel_cloud_initialization",
        "plane_regularization_and_lattice_infill", "train", "mesh",
    }
    stats_paths = {workspace / "pipeline_stats.json"}
    stats_paths.update(scene / "pipeline_stats.json" for scene in scene_dirs)
    for stats_path in stats_paths:
        if not stats_path.is_file():
            continue
        try:
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        changed = any(step in stats for step in stale_steps)
        if changed:
            for step in stale_steps:
                stats.pop(step, None)
            stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")


def clean_point_cloud(sparse_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Write the cleaned PLY initialization cloud and return its points/colors."""
    points = parse_points3D_txt(sparse_dir / "points3D.txt")
    if not points:
        raise RuntimeError(f"{sparse_dir / 'points3D.txt'} has no points")
    xyz = np.asarray([point["xyz"] for point in points.values()], dtype=np.float64)
    rgb = np.asarray([point["rgb"] for point in points.values()], dtype=np.float64)
    zeros = np.zeros_like(xyz)
    xyz, rgb, zeros = voxel_dedup(xyz, rgb, zeros, VOXEL_SIZE)
    xyz, rgb, _ = remove_outliers(xyz, rgb, zeros, OUTLIER_NEIGHBOURS, OUTLIER_STD_RATIO)
    if not len(xyz):
        raise RuntimeError(f"Point-cloud cleanup removed every point from {sparse_dir}")
    storePly(str(sparse_dir / "points3D.ply"), xyz, rgb)
    return xyz, rgb


def _rotation_to_up(up: np.ndarray) -> np.ndarray:
    up = np.asarray(up, dtype=np.float64)
    up /= np.linalg.norm(up)
    target = np.array([0.0, 1.0, 0.0])
    cross = np.cross(up, target)
    cosine = float(np.clip(np.dot(up, target), -1.0, 1.0))
    if cosine < -0.999999:
        return np.diag([1.0, -1.0, -1.0])
    skew = np.array([[0.0, -cross[2], cross[1]],
                     [cross[2], 0.0, -cross[0]],
                     [-cross[1], cross[0], 0.0]])
    return np.eye(3) + skew + skew @ skew / (1.0 + cosine)


def _alignment_transform(xyz: np.ndarray, sparse_dir: Path) -> tuple[np.ndarray, np.ndarray, float]:
    images = parse_images_txt(sparse_dir / "images.txt")
    ups = np.asarray([image["R_c2w"] @ [0.0, -1.0, 0.0]
                      for image in images.values()])
    mean_up = ups.mean(axis=0)
    agreement = np.linalg.norm(mean_up)
    if not np.isfinite(agreement) or agreement < 0.5:
        raise ValueError(f"COLMAP camera poses do not provide a consistent up direction in {sparse_dir}")
    up_rotation = _rotation_to_up(mean_up)
    xyz_up = xyz @ up_rotation.T
    angle_deg = horizontal_align_deg(xyz_up, up_axis=1)
    angle = np.radians(angle_deg)
    c, s = np.cos(angle), np.sin(angle)
    yaw_rotation = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    rotation = yaw_rotation @ up_rotation
    translation = np.array([0.0, -float((xyz @ rotation.T)[:, 1].min()), 0.0])
    return rotation, translation, angle_deg


def transform_colmap_model(sparse_dir: Path, rotation: np.ndarray,
                           translation: np.ndarray, clean_xyz: np.ndarray,
                           clean_rgb: np.ndarray) -> None:
    """Apply a world rigid transform to all COLMAP points and camera poses."""
    points_path = sparse_dir / "points3D.txt"
    transformed = []
    for line in points_path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            transformed.append(line)
            continue
        fields = line.split()
        xyz = rotation @ np.asarray(fields[1:4], dtype=np.float64) + translation
        fields[1:4] = [f"{value:.12g}" for value in xyz]
        transformed.append(" ".join(fields))
    points_path.write_text("\n".join(transformed) + "\n", encoding="utf-8")

    image_path = sparse_dir / "images.txt"
    lines = image_path.read_text(encoding="utf-8").splitlines()
    transformed, i = [], 0
    while i < len(lines):
        line = lines[i]
        if not line or line.startswith("#"):
            transformed.append(line)
            i += 1
            continue
        fields = line.split(maxsplit=9)
        if len(fields) != 10 or i + 1 >= len(lines):
            raise ValueError(f"Malformed COLMAP images.txt record: {line}")
        old_rotation = qvec2rotmat(np.asarray(fields[1:5], dtype=np.float64))
        new_rotation = old_rotation @ rotation.T
        new_translation = np.asarray(fields[5:8], dtype=np.float64) - new_rotation @ translation
        new_qvec = rotmat2qvec(new_rotation)
        fields[1:8] = [f"{value:.12g}" for value in (*new_qvec, *new_translation)]
        transformed.extend((" ".join(fields), lines[i + 1]))
        i += 2
    image_path.write_text("\n".join(transformed) + "\n", encoding="utf-8")

    storePly(str(sparse_dir / "points3D.ply"),
             clean_xyz @ rotation.T + translation, clean_rgb)
    for binary in sparse_dir.glob("*.bin"):
        binary.unlink()
    # COLMAP frame poses override images.txt; infer fresh per-image frames after text edits.
    for name in ("frames.txt", "rigs.txt"):
        (sparse_dir / name).unlink(missing_ok=True)
    _run_colmap(["colmap", "model_converter", "--input_path", str(sparse_dir),
                 "--output_path", str(sparse_dir), "--output_type", "BIN"])


def write_colmap_transforms(sparse_dir: Path, source_transforms_path: Path,
                            kept_names: set[str], output_dir: Path) -> Path:
    """Write schema-compatible camera metadata from the final COLMAP model."""
    source = json.loads(source_transforms_path.read_text(encoding="utf-8"))
    source_frames = {Path(frame["file_path"]).name: frame for frame in source["frames"]}
    if len(source_frames) != len(source["frames"]):
        raise ValueError("ARCore transforms contain duplicate image basenames")
    parsed_images = parse_images_txt(sparse_dir / "images.txt")
    images = {Path(name).name: image for name, image in parsed_images.items()}
    registered_names = {Path(name).name for name in kept_names}
    missing_metadata = registered_names - source_frames.keys()
    if missing_metadata:
        raise ValueError(
            f"{len(missing_metadata)} registered COLMAP image(s) have no source frame metadata, "
            f"e.g. {sorted(missing_metadata)[:5]}"
        )
    cameras = parse_cameras_txt(sparse_dir / "cameras.txt")
    camera_ids = {images[name]["camera_id"] for name in kept_names if name in images}
    if len(camera_ids) != 1:
        raise ValueError(f"Expected one shared COLMAP camera, found {len(camera_ids)}")
    camera = cameras[camera_ids.pop()]
    params = camera["params"]
    if camera["model"] == "SIMPLE_PINHOLE":
        fx = fy = params[0]
        cx, cy = params[1:3]
    elif camera["model"] == "PINHOLE":
        fx, fy, cx, cy = params[:4]
    else:
        raise ValueError(f"Unsupported output camera model {camera['model']}; expected a pinhole model")

    flip = np.diag([1.0, -1.0, -1.0])
    frames = []
    for name in source_frames:
        if name not in images or name not in kept_names:
            continue
        image = images[name]
        c2w = np.eye(4)
        c2w[:3, :3] = image["R_c2w"] @ flip
        c2w[:3, 3] = image["t_c2w"]

        source_frame = source_frames[name]
        frame = {
            "file_path": source_frame["file_path"],
            "timestamp_ns": source_frame["timestamp_ns"],
            "fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy,
            "transform_matrix": c2w.tolist(),
        }
        if "compass_heading_deg" in source_frame:
            frame["compass_heading_deg"] = source_frame["compass_heading_deg"]
        frames.append(frame)
    if {Path(frame["file_path"]).name for frame in frames} != registered_names:
        raise RuntimeError("Could not create COLMAP transforms for every registered image")
    width, height = camera["width"], camera["height"]
    output = {
        "schema_version": "1.0.0", "camera_model": "OPENCV",
        "fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy,
        "w": width, "h": height,
        "camera_angle_x": 2.0 * float(np.arctan(width / (2.0 * fx))),
        "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
        "frames": frames,
    }
    jsonschema.validate(instance=output,
                        schema=json.loads(TRANSFORMS_SCHEMA.read_text(encoding="utf-8")))
    transforms_out = output_dir / "transforms.json"
    temp_out = output_dir / "transforms.tmp.json"
    temp_out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    temp_out.replace(transforms_out)
    return transforms_out


def calibrate_metric_scale(scene_dir: Path, source_format: str, sparse_dir: Path,
                           transforms_path: Path | None, work_dir: Path) -> dict:
    if source_format not in {"arcore", "arcore_app_certified"}:
        return {"available": False,
                "reason": "metric calibration requires an ARCore-origin scan",
                "source_format": source_format}
    if transforms_path is None:
        return {"available": False, "reason": "missing ARCore frame metadata",
                "source_format": source_format}
    registered_names = {Path(name).name for name in parse_images_txt(sparse_dir / "images.txt")}
    work_dir.mkdir(parents=True, exist_ok=True)
    transforms = write_colmap_transforms(sparse_dir, transforms_path, registered_names, work_dir)
    return estimate_metric_scale(scene_dir, transforms)


def _image_files(images_dir: Path) -> list[Path]:
    extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
    files = sorted(path for path in images_dir.rglob("*")
                   if path.is_file() and path.suffix.casefold() in extensions)
    basenames = [path.name for path in files]
    if len(set(basenames)) != len(basenames):
        raise ValueError(f"Images in {images_dir} must have unique basenames for the COLMAP model")
    stems = [path.stem for path in files]
    if len(set(stems)) != len(stems):
        raise ValueError(f"Images in {images_dir} must have unique filename stems for per-frame outputs")
    return files


def _stage_images(images_dir: Path, files: list[Path], target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    if not files:
        return
    parents = {target / source.relative_to(images_dir).parent for source in files}
    for parent in parents:
        parent.mkdir(parents=True, exist_ok=True)

    def _link_or_copy(source: Path) -> None:
        destination = target / source.relative_to(images_dir)
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)

    workers = min(16, len(files))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(_link_or_copy, files))


def _stage_frame_matches(database: Path | None, target: Path, *, all_names: set[str],
                         registered_names: set[str], low_sift: set[str],
                         pruned: set[str],
                         source_format: str) -> None:
    """Publish recovery match evidence without duplicating correspondence blobs.

    The copied COLMAP database is the authoritative source for keypoints and the
    verified feature-index pairs.  Per-frame JSON makes its relevant verified-pair
    inventory available without copying potentially large correspondence arrays.
    """
    target.mkdir(parents=True)
    frame_dir = target / "frames"
    frame_dir.mkdir()
    peers: dict[str, list[dict[str, int | str]]] = {name: [] for name in all_names}
    raw_peers: dict[str, list[dict[str, int | str]]] = {name: [] for name in all_names}
    if database is not None and database.is_file():
        shutil.copy2(database, target / "colmap_matches.db")
        with sqlite3.connect(database) as conn:
            ids = {int(image_id): Path(name).name for image_id, name in
                   conn.execute("SELECT image_id, name FROM images")}
            for pair_id, rows in conn.execute("SELECT pair_id, rows FROM matches WHERE rows > 0"):
                first, second = divmod(int(pair_id), _COLMAP_MAX_IMAGE_ID)
                first_name, second_name = ids.get(first), ids.get(second)
                if first_name not in raw_peers or second_name not in raw_peers:
                    continue
                match_count = int(rows)
                raw_peers[first_name].append({"image": second_name, "matches": match_count})
                raw_peers[second_name].append({"image": first_name, "matches": match_count})
            for pair_id, rows in conn.execute(
                    "SELECT pair_id, rows FROM two_view_geometries WHERE rows > 0"):
                first, second = divmod(int(pair_id), _COLMAP_MAX_IMAGE_ID)
                first_name, second_name = ids.get(first), ids.get(second)
                if first_name not in peers or second_name not in peers:
                    continue
                record_count = int(rows)
                peers[first_name].append({"image": second_name, "verified_matches": record_count})
                peers[second_name].append({"image": first_name, "verified_matches": record_count})
        database_name: str | None = "colmap_matches.db"
    else:
        database_name = None

    frames = {}
    for name in sorted(all_names):
        reason = None
        if database_name is None:
            reason = "provided_colmap_model_has_no_feature_database"
        elif name in low_sift:
            reason = "sift_prefilter_fewer_than_200_keypoints"
        elif name in pruned:
            reason = f"fewer_than_{MIN_FEATURE_PRUNE}_triangulated_observations"
        elif not peers[name]:
            reason = "no_geometrically_verified_match"
        record = {
            "image": name,
            "registration": "registered" if name in registered_names else "unregistered",
            "raw_pair_count": len(raw_peers[name]),
            "raw_match_count": sum(int(item["matches"]) for item in raw_peers[name]),
            "raw_pairs": sorted(raw_peers[name], key=lambda item: str(item["image"])),
            "verified_pair_count": len(peers[name]),
            "verified_match_count": sum(int(item["verified_matches"]) for item in peers[name]),
            "pairs": sorted(peers[name], key=lambda item: str(item["image"])),
            "reason": reason,
        }
        metadata_path = frame_dir / f"{Path(name).stem}.json"
        metadata_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        frames[name] = {
            "metadata": str(metadata_path.relative_to(target)),
            "registration": record["registration"],
            "reason": reason,
        }
    (target / "index.json").write_text(json.dumps({
        "schema_version": 1,
        "source_format": source_format,
        "database": database_name,
        "correspondence_encoding": "COLMAP matches and two_view_geometries feature-index pairs",
        "frames": frames,
    }, indent=2), encoding="utf-8")


def _commit_scene(scene_dir: Path, images_dir: Path, staged_images: Path,
                  staged_registered_frames: Path, staged_unregistered_frames: Path,
                  staged_frame_matches: Path,
                  staged_sparse: Path, transforms_path: Path | None,
                  staged_transforms: Path | None, result_path: Path,
                  staged_result: Path, staged_metric_scale: Path,
                  staged_stage_manifest: Path,
                  scratch: Path) -> None:
    """Swap staged outputs into place and restore originals if publication fails."""
    backup = scratch / "backup"
    backup.mkdir(exist_ok=True)
    targets = [(images_dir, staged_images, backup / "images"),
               (scene_dir / "registered_frames", staged_registered_frames,
                backup / "registered_frames"),
               (scene_dir / "unregistered_frames", staged_unregistered_frames,
                backup / "unregistered_frames"),
               (scene_dir / FRAME_MATCHES_DIRNAME, staged_frame_matches,
                backup / FRAME_MATCHES_DIRNAME),
               (scene_dir / "sparse", staged_sparse, backup / "sparse")]
    if transforms_path is not None and staged_transforms is not None:
        targets.append((transforms_path, staged_transforms, backup / "transforms.json"))
    targets.append((result_path, staged_result, backup / "ingestion_results.json"))
    targets.append((scene_dir / "metric_scale.json", staged_metric_scale,
                    backup / "metric_scale.json"))
    targets.append((scene_dir / COLMAP_STAGE_MANIFEST, staged_stage_manifest,
                    backup / COLMAP_STAGE_MANIFEST))
    moved_old, installed = [], []
    try:
        for target, _, saved in targets:
            if target.exists():
                target.rename(saved)
                moved_old.append((saved, target))
        for target, staged, _ in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            staged.rename(target)
            installed.append(target)
    except Exception:
        for target in reversed(installed):
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
            else:
                target.unlink(missing_ok=True)
        for saved, target in reversed(moved_old):
            if saved.exists():
                saved.rename(target)
        raise


def _remove_legacy_outputs(scene_dir: Path) -> None:
    for name in LEGACY_OUTPUTS:
        path = scene_dir / name
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


class _BufferedNotes:
    """Collect worker messages until the owning StepContext can write them safely."""

    def __init__(self) -> None:
        self.notes: list[str] = []

    def note(self, text: str = "") -> None:
        self.notes.append(text)


def _prepare_scene(scene_dir: Path, result_path: Path, scratch_root: Path,
                   matcher: str, ctx: StepContext | _BufferedNotes,
                   num_threads: int | None = None) -> dict:
    """Run the serial COLMAP work and leave CPU-only publication for another worker."""
    if num_threads is None or num_threads <= 0:
        num_threads = min(os.cpu_count() or 16, 16)
    t_scan_start = time.perf_counter()
    stage_timings: dict[str, float] = {
        "feature_extraction_s": 0.0,
        "sequential_matching_s": 0.0,
        "dinov2_pairing_s": 0.0,
        "lightglue_matching_s": 0.0,
        "pass1_mapper_s": 0.0,
        "pass2_rescue_matching_s": 0.0,
        "pass2_mapper_s": 0.0,
    }
    substep_timings: dict[str, float] = {}
    result, images_dir, transforms_path = load_ingestion_result(result_path)
    source_format = result["source_format"]
    is_arcore = source_format in {"arcore", "arcore_app_certified"}
    all_files = _image_files(images_dir)
    if not all_files:
        raise RuntimeError(f"No images found in {images_dir}")
    # `files` is the subset safe to send to COLMAP. `all_files` is the immutable
    # image inventory staged back to the scan for post-Phase-2 recovery.
    files = list(all_files)
    input_image_count = len(all_files)
    source_tf_backup = scene_dir / "source_transforms.json"
    source_transforms_path = (
        source_tf_backup if is_arcore and source_tf_backup.is_file() else transforms_path
    )

    scratch = Path(tempfile.mkdtemp(prefix=f"{scene_dir.name}-", dir=scratch_root))
    try:
        work = scratch / "work"
        work.mkdir()
        if is_arcore:
            if source_transforms_path is None:
                raise ValueError(f"ARCore input has no frame metadata in {scene_dir}")
            transform_data = json.loads(source_transforms_path.read_text(encoding="utf-8"))
            source_frames = transform_data["frames"]
            existing_names = {path.name for path in files}
            all_names = {Path(frame["file_path"]).name for frame in source_frames}
            if all_names != existing_names:
                missing = all_names - existing_names
                extra = existing_names - all_names
                if missing:
                    ctx.note(f"{scene_dir.name}: Notice: {len(missing)} frame(s) in transforms.json not found in images directory; pruning metadata to match.")
                    source_frames = [f for f in source_frames if Path(f["file_path"]).name in existing_names]
                if extra:
                    ctx.note(f"{scene_dir.name}: Notice: {len(extra)} image(s) not in transforms.json; filtering to aligned subset.")
                    files = [p for p in files if p.name in all_names]
                all_names = {Path(frame["file_path"]).name for frame in source_frames}
            frame_positions = {
                Path(fr["file_path"]).name: np.array(fr["transform_matrix"], dtype=float)[:3, 3]
                for fr in source_frames if "transform_matrix" in fr
            }
            frame_rotations = {
                Path(fr["file_path"]).name: np.array(fr["transform_matrix"], dtype=float)[:3, :3]
                for fr in source_frames if "transform_matrix" in fr
            }
            frame_timestamps = {
                Path(fr["file_path"]).name: fr.get("timestamp_ns", 0)
                for fr in source_frames
            }
            from pytorch_lightglue_matcher import compute_frame_chunks
            frame_chunk_ids = compute_frame_chunks(
                list(frame_positions.keys()),
                frame_timestamps=frame_timestamps,
                frame_positions=frame_positions,
                frame_rotations=frame_rotations,
            )
            fx, fy, cx, cy = (float(transform_data[k]) for k in ("fl_x", "fl_y", "cx", "cy"))
            width, height = transform_data["w"], transform_data["h"]
            if not (np.isfinite([fx, fy, cx, cy]).all() and fx > 0 and fy > 0
                    and 0 <= cx < width and 0 <= cy < height):
                raise ValueError(f"Invalid camera intrinsics in {transforms_path}")
            source_sparse, low_sift = run_image_only_colmap(
                images_dir, files, work, matcher, frame_positions=frame_positions,
                frame_rotations=frame_rotations,
                camera_params=((fx + fy) / 2, cx, cy), num_threads=num_threads,
                stage_timings=stage_timings,
                frame_chunk_ids=frame_chunk_ids,
                substep_timings=substep_timings)
            files = [path for path in files if path.name not in low_sift]
        else:
            source_sparse = result["_model_path"]
            low_sift = set()
            frame_rotations = {}
            frame_positions = {}
            frame_chunk_ids = {}

        return {
            "scene_dir": scene_dir,
            "result_path": result_path,
            "result": result,
            "images_dir": images_dir,
            "transforms_path": transforms_path,
            "source_format": source_format,
            "is_arcore": is_arcore,
            "all_files": all_files,
            "files": files,
            "input_image_count": input_image_count,
            "source_tf_backup": source_tf_backup,
            "source_transforms_path": source_transforms_path,
            "source_sparse": source_sparse,
            "low_sift": low_sift,
            "frame_rotations": frame_rotations,
            "frame_positions": frame_positions,
            "frame_chunk_ids": frame_chunk_ids,
            "scratch": scratch,
            "stage_timings": stage_timings,
            "substep_timings": substep_timings,
            "t_scan_start": t_scan_start,
        }
    except Exception:
        shutil.rmtree(scratch, ignore_errors=True)
        raise


def _finalize_scene(prepared: dict, matcher: str, ctx: StepContext | _BufferedNotes) -> dict:
    """Apply calibration, sparse cleanup, and atomic publication after mapping."""
    t_clean0 = time.perf_counter()
    scene_dir: Path = prepared["scene_dir"]
    result_path: Path = prepared["result_path"]
    result: dict = prepared["result"]
    images_dir: Path = prepared["images_dir"]
    transforms_path: Path | None = prepared["transforms_path"]
    source_format: str = prepared["source_format"]
    is_arcore: bool = prepared["is_arcore"]
    all_files: list[Path] = prepared["all_files"]
    files: list[Path] = prepared["files"]
    input_image_count: int = prepared["input_image_count"]
    source_tf_backup: Path = prepared["source_tf_backup"]
    source_transforms_path: Path | None = prepared["source_transforms_path"]
    source_sparse: Path = prepared["source_sparse"]
    low_sift: set[str] = prepared["low_sift"]
    source_frame_rotations: dict[str, np.ndarray] = prepared.get("frame_rotations", {})
    source_frame_positions: dict[str, np.ndarray] = prepared.get("frame_positions", {})
    source_frame_chunk_ids: dict[str, int] = prepared.get("frame_chunk_ids", {})
    scratch: Path = prepared["scratch"]
    stage_timings: dict[str, float] = dict(prepared.get("stage_timings", {}))
    substep_timings: dict[str, float] = dict(prepared.get("substep_timings", {}))
    t_scan_start: float | None = prepared.get("t_scan_start")
    try:
        work = scratch / "work"

        t_prune0 = time.perf_counter()
        final_sparse = work / "final_sparse" / "0"
        write_model_text(source_sparse, final_sparse)
        image_names = {path.name for path in files}
        model_names = set(parse_images_txt(final_sparse / "images.txt"))
        model_basenames = {Path(name).name for name in model_names}
        registered_in_mapper = len(model_names)
        dropped_from_model = compute_pruned_frames_cascade(final_sparse, image_names, MIN_FEATURE_PRUNE)
        keep = (image_names & model_basenames) - dropped_from_model
        if not keep:
            raise RuntimeError(f"Feature filtering removed every image in {scene_dir}")
        if dropped_from_model:
            prune_model(final_sparse, dropped_from_model)
            extra_pruned = prune_low_feature_frames(final_sparse, keep)
            dropped_from_model.update(extra_pruned)

        max_grav_err = float(os.environ.get("COLMAP_MAX_GRAVITY_ERROR_DEG", "25.0"))
        max_yaw_fold = float(os.environ.get("COLMAP_MAX_YAW_FOLD_DEG", "35.0"))
        if is_arcore and source_frame_rotations:
            from colmap_recovery import find_orientation_outlier_frames
            pre_orient_bad = find_orientation_outlier_frames(
                final_sparse,
                source_frame_rotations,
                frame_chunk_ids=source_frame_chunk_ids,
                max_gravity_error_deg=max_grav_err,
                max_yaw_fold_deg=max_yaw_fold,
            )
            if pre_orient_bad and len(pre_orient_bad) < max(1, len(keep) - 4):
                flipped_names = set(pre_orient_bad.keys())
                ctx.note(
                    f"{scene_dir.name}: Pre-calibration pruned {len(flipped_names)} orientation outlier(s): "
                    f"{sorted(pre_orient_bad.items())[:8]}"
                )
                keep.difference_update(flipped_names)
                prune_model(final_sparse, flipped_names)
                extra_pruned = prune_low_feature_frames(final_sparse, keep)
                dropped_from_model.update(flipped_names)
                dropped_from_model.update(extra_pruned)

        dropped = low_sift | (image_names - model_basenames) | dropped_from_model

        if not keep:
            raise RuntimeError(f"No usable images remain in {scene_dir}")
        substep_timings["calib_prune_s"] = round(time.perf_counter() - t_prune0, 3)

        t_ms0 = time.perf_counter()
        metric_scale = calibrate_metric_scale(
            scene_dir, source_format, final_sparse, source_transforms_path,
            work / "metric_calibration")
        metric_scale["scale_applied_to_colmap_geometry"] = bool(metric_scale["available"])
        metric_scale["output_coordinate_units"] = "meters" if metric_scale["available"] else "COLMAP units"
        if metric_scale["available"]:
            scale_colmap_model(final_sparse, metric_scale["meters_per_colmap_unit"])
        staged_metric_scale = work / "metric_scale.json"
        staged_metric_scale.write_text(json.dumps(metric_scale, indent=2), encoding="utf-8")
        substep_timings["calib_metric_scale_s"] = round(time.perf_counter() - t_ms0, 3)
        if metric_scale["available"]:
            ctx.note(f"{scene_dir.name}: metric scale {metric_scale['meters_per_colmap_unit']:.5f} m/COLMAP unit; "
                     f"applied to sparse points and poses; "
                     f"{len(metric_scale['steps_rejected'])} inconsistent early transition(s)")
        else:
            ctx.note(f"{scene_dir.name}: metric scale unavailable: {metric_scale['reason']}")

        t_align0 = time.perf_counter()
        xyz, rgb = clean_point_cloud(final_sparse)
        rotation, translation, angle_deg = _alignment_transform(xyz, final_sparse)
        transform_colmap_model(final_sparse, rotation, translation, xyz, rgb)
        substep_timings["cloud_clean_align_s"] = round(time.perf_counter() - t_align0, 3)

        registered_in_colmap = set(parse_images_txt(final_sparse / "images.txt"))
        registered_names = {Path(name).name for name in registered_in_colmap}
        input_names = {path.name for path in all_files}
        unknown_registered = registered_names - input_names
        if unknown_registered:
            raise RuntimeError(
                f"COLMAP model references {len(unknown_registered)} image(s) absent from the source image set, "
                f"e.g. {sorted(unknown_registered)[:5]}"
            )
        unregistered = sorted(input_names - registered_names)
        if unregistered:
            ctx.note(f"{scene_dir.name}: COLMAP registered {len(registered_in_colmap)}/{input_image_count} frames; "
                     f"{len(unregistered)} unregistered frame(s) retained for post-Phase-2 recovery.")

        # Backup source transforms before writing anything
        if not source_tf_backup.is_file() and transforms_path is not None and transforms_path.is_file():
            shutil.copy2(transforms_path, source_tf_backup)

        staged_transforms = None
        retained_count = len(registered_names)
        t_tf_out0 = time.perf_counter()
        if is_arcore:
            staged_transforms = write_colmap_transforms(
                final_sparse, source_transforms_path, registered_names, work)
            if staged_transforms and staged_transforms.is_file():
                try:
                    tf_data = json.loads(staged_transforms.read_text(encoding="utf-8"))
                    frame_entries = tf_data.get("frames", [])
                    if frame_entries:
                        c2ws = np.array([f["transform_matrix"] for f in frame_entries])
                        translations = c2ws[:, :3, 3]
                        med = np.median(translations, axis=0)
                        dists = np.linalg.norm(translations - med, axis=1)
                        max_radius = float(os.environ.get("COLMAP_MAX_TRAJECTORY_RADIUS", "15.0"))
                        max_step = float(os.environ.get("COLMAP_MAX_CONSECUTIVE_STEP", "2.0"))
                        radius_outliers = set(np.where(dists > max_radius)[0])
                        detached_outliers: set[int] = set()
                        hairpin_outliers: set[int] = set()
                        gravity_outliers: set[int] = set()
                        vjump_outliers: set[int] = set()
                        jump_boundaries = [
                            k for k in range(len(frame_entries) - 1)
                            if np.linalg.norm(translations[k + 1] - translations[k]) > max_step
                        ]
                        if jump_boundaries:
                            seg_starts = [0] + [k + 1 for k in jump_boundaries]
                            seg_ends = [k + 1 for k in jump_boundaries] + [len(frame_entries)]
                            segments = [list(range(s, e)) for s, e in zip(seg_starts, seg_ends)]
                            largest_seg = max(segments, key=len)
                            main_pts = translations[largest_seg]
                            for seg in segments:
                                if seg == largest_seg:
                                    continue
                                seg_pts = translations[seg]
                                min_dist_to_main = float(np.min(np.linalg.norm(seg_pts[:, None, :] - main_pts[None, :, :], axis=2)))
                                if len(seg) <= 2:
                                    # Isolated 1-2 frame spikes/glitches detached from main trajectory
                                    if min_dist_to_main > max_step:
                                        detached_outliers.update(seg)
                                else:
                                    # Multi-frame cluster: only prune if truly detached floating island
                                    if min_dist_to_main > max_step * 2.5:
                                        detached_outliers.update(seg)

                        # Hairpin detour spike detection (e.g. isolated frame jumping into empty space and immediately returning)
                        for k in range(1, len(frame_entries) - 1):
                            d_prev = float(np.linalg.norm(translations[k] - translations[k - 1]))
                            d_next = float(np.linalg.norm(translations[k + 1] - translations[k]))
                            chord = float(np.linalg.norm(translations[k + 1] - translations[k - 1]))
                            mid = (translations[k - 1] + translations[k + 1]) / 2.0
                            spike_h = float(np.linalg.norm(translations[k] - mid))

                            if spike_h > 0.40 and d_prev > 0.35 and d_next > 0.35 and chord < 0.25 and (d_prev + d_next) > 0.70:
                                is_hairpin = True
                                if source_frame_positions:
                                    n_prev = Path(frame_entries[k - 1]["file_path"]).name
                                    n_cur = Path(frame_entries[k]["file_path"]).name
                                    n_next = Path(frame_entries[k + 1]["file_path"]).name
                                    c_prev = source_frame_chunk_ids.get(Path(n_prev).stem) if source_frame_chunk_ids else None
                                    c_cur = source_frame_chunk_ids.get(Path(n_cur).stem) if source_frame_chunk_ids else None
                                    c_next = source_frame_chunk_ids.get(Path(n_next).stem) if source_frame_chunk_ids else None
                                    if (
                                        (c_prev is None or c_cur is None or c_prev == c_cur)
                                        and (c_next is None or c_cur is None or c_next == c_cur)
                                        and n_prev in source_frame_positions
                                        and n_cur in source_frame_positions
                                        and n_next in source_frame_positions
                                    ):
                                        arc_mid = (source_frame_positions[n_prev] + source_frame_positions[n_next]) / 2.0
                                        arc_spike_h = float(np.linalg.norm(source_frame_positions[n_cur] - arc_mid))
                                        is_hairpin = (spike_h - arc_spike_h) > 0.35
                                if is_hairpin:
                                    hairpin_outliers.add(k)

                        # Orientation check against VIO pitch/roll + intra-chunk yaw fold
                        if source_frame_rotations:
                            from colmap_recovery import find_orientation_outlier_frames
                            orient_bad = find_orientation_outlier_frames(
                                final_sparse,
                                source_frame_rotations,
                                frame_chunk_ids=source_frame_chunk_ids,
                                max_gravity_error_deg=max_grav_err,
                                max_yaw_fold_deg=max_yaw_fold,
                            )
                            if orient_bad:
                                name_to_entry_idx = {
                                    Path(fr["file_path"]).name: idx for idx, fr in enumerate(frame_entries)
                                }
                                for fname in orient_bad:
                                    if fname in name_to_entry_idx:
                                        gravity_outliers.add(name_to_entry_idx[fname])

                        # Same-chunk sudden vertical jump check (camera cannot teleport > 0.85m vertically in one step)
                        if source_frame_positions:
                            for k in range(1, len(frame_entries)):
                                n_prev = Path(frame_entries[k - 1]["file_path"]).name
                                n_cur = Path(frame_entries[k]["file_path"]).name
                                c_prev = source_frame_chunk_ids.get(Path(n_prev).stem) if source_frame_chunk_ids else None
                                c_cur = source_frame_chunk_ids.get(Path(n_cur).stem) if source_frame_chunk_ids else None
                                same_chunk = (c_prev is None or c_cur is None or c_prev == c_cur)
                                if same_chunk and n_prev in source_frame_positions and n_cur in source_frame_positions:
                                    dy_col = abs(float(translations[k][1] - translations[k - 1][1]))
                                    dy_arc = abs(float(source_frame_positions[n_cur][1] - source_frame_positions[n_prev][1]))
                                    if dy_col > 0.85 and dy_arc < 0.25:
                                        lo = max(0, k - 2)
                                        hi = min(len(translations), k + 3)
                                        med_y = float(np.median(translations[lo:hi, 1]))
                                        err_prev = abs(float(translations[k - 1][1]) - med_y)
                                        err_cur = abs(float(translations[k][1]) - med_y)
                                        vjump_outliers.add(k if err_cur >= err_prev else (k - 1))

                        outlier_indices = (
                            radius_outliers | detached_outliers | hairpin_outliers | gravity_outliers | vjump_outliers
                        )
                        if outlier_indices and len(outlier_indices) < len(frame_entries) - 4:
                            outlier_names = {Path(frame_entries[k]["file_path"]).name for k in outlier_indices}
                            outliers = sorted(outlier_names)
                            reasons = ", ".join(
                                f"{lbl}={len(idx_set)}"
                                for lbl, idx_set in (
                                    ("radius", radius_outliers),
                                    ("detached", detached_outliers),
                                    ("hairpin", hairpin_outliers),
                                    ("gravity", gravity_outliers),
                                    ("vjump", vjump_outliers),
                                )
                                if idx_set
                            )
                            ctx.note(f"{scene_dir.name}: Pruned {len(outliers)} trajectory outlier/glitch frame(s) ({reasons}): {outliers[:8]}")
                            registered_names = registered_names - outlier_names
                            prune_model(final_sparse, outlier_names)
                            prune_low_feature_frames(final_sparse, registered_names)
                            registered_names = {Path(n).name for n in parse_images_txt(final_sparse / "images.txt")}
                            unregistered = sorted(input_names - registered_names)
                            xyz, rgb = clean_point_cloud(final_sparse)
                            rotation2, translation2, angle_deg = _alignment_transform(xyz, final_sparse)
                            transform_colmap_model(final_sparse, rotation2, translation2, xyz, rgb)
                            staged_transforms = write_colmap_transforms(
                                final_sparse, source_transforms_path, registered_names, work
                            )
                            tf_data = json.loads(staged_transforms.read_text(encoding="utf-8"))
                        retained_count = len(tf_data.get("frames", []))
                except Exception:
                    pass
        substep_timings["transforms_and_outlier_prune_s"] = round(time.perf_counter() - t_tf_out0, 3)
        t_pub0 = time.perf_counter()
        staged_result = work / "ingestion_results.json"
        output_result = {key: value for key, value in result.items() if not key.startswith("_")}
        output_result.update({"poses_format": "colmap", "colmap_model_path": "sparse/0"})
        if is_arcore:
            output_result["transforms_path"] = str(transforms_path.resolve().relative_to(scene_dir.resolve()))
            warning = "Image-only COLMAP poses; ARCore poses and priors were not used."
            if warning not in output_result["warnings"]:
                output_result["warnings"].append(warning)
        else:
            output_result["metadata_path"] = "sparse/0"
        jsonschema.validate(instance=output_result,
                            schema=json.loads(RESULT_SCHEMA.read_text(encoding="utf-8")))
        staged_result.write_text(json.dumps(output_result, indent=2), encoding="utf-8")
        staged_stage_manifest = work / COLMAP_STAGE_MANIFEST
        staged_stage_manifest.write_text(json.dumps({
            "stage_version": COLMAP_STAGE_VERSION,
            "input_signature": _phase1_input_signature(
                scene_dir, result_path, matcher,
                images_dir=images_dir, direct_model_dir=final_sparse),
            "source_format": source_format,
            "pose_method": "image_only_colmap" if is_arcore else "provided_colmap",
            "pair_search_method": matcher,
            "feature_matching_args": _feature_matching_args(),
            "image_names": sorted(input_names),
            "registered_image_names": sorted(registered_names),
            "unregistered_image_names": unregistered,
            "preserves_unregistered_images": True,
        }, indent=2), encoding="utf-8")
        staged_images = work / "images"
        # Keep every input for downstream compatibility and publish status-specific
        # hard-linked folders for direct inspection.
        _stage_images(images_dir, all_files, staged_images)
        registered_files = [path for path in all_files if path.name in registered_names]
        unregistered_files = [path for path in all_files if path.name not in registered_names]
        staged_registered_frames = work / "registered_frames"
        staged_unregistered_frames = work / "unregistered_frames"
        _stage_images(images_dir, registered_files, staged_registered_frames)
        _stage_images(images_dir, unregistered_files, staged_unregistered_frames)
        staged_frame_matches = work / FRAME_MATCHES_DIRNAME
        _stage_frame_matches(
            work / "colmap_database.db" if is_arcore else None,
            staged_frame_matches,
            all_names=input_names,
            registered_names=registered_names,
            low_sift=low_sift,
            pruned=dropped,
            source_format=source_format,
        )
        staged_registered_names = {
            path.name for path in _image_files(staged_registered_frames)
        }
        staged_unregistered_names = {
            path.name for path in _image_files(staged_unregistered_frames)
        }
        if staged_registered_names != registered_names or staged_unregistered_names != set(unregistered):
            raise RuntimeError(f"Published frame folders do not match the COLMAP model in {scene_dir}")
        staged_sparse = work / "published_sparse"
        final_sparse.parent.rename(staged_sparse)
        _commit_scene(scene_dir, images_dir, staged_images,
                      staged_registered_frames, staged_unregistered_frames, staged_frame_matches,
                      staged_sparse,
                      transforms_path if is_arcore else None, staged_transforms,
                      result_path, staged_result, staged_metric_scale,
                      staged_stage_manifest, scratch)

        _remove_legacy_outputs(scene_dir)
        substep_timings["publish_staging_s"] = round(time.perf_counter() - t_pub0, 3)
        t_clean = time.perf_counter() - t_clean0
        stage_timings["calibration_cleanup_s"] = round(t_clean, 2)
        scan_total_time = round(time.perf_counter() - t_scan_start, 2) if t_scan_start else round(sum(stage_timings.values()), 2)
        stage_timings["total_scan_s"] = scan_total_time

        registered_ratio_str = f"{registered_in_mapper}/{input_image_count} ({registered_in_mapper / max(1, input_image_count) * 100:.1f}%)"
        retained_ratio_str = f"{retained_count}/{registered_in_mapper} ({retained_count / max(1, registered_in_mapper) * 100:.1f}%)"

        if low_sift:
            ctx.note(f"{scene_dir.name}: SIFT prefilter discarded {len(low_sift)} image(s) "
                     f"with fewer than {MIN_SIFT_FEATURES} keypoints")
        ctx.note(f"{scene_dir.name}: {'image-only COLMAP' if is_arcore else 'provided COLMAP'}; "
                 f"kept {retained_count}/{input_image_count} images; "
                 f"coordinates in {metric_scale['output_coordinate_units']}; "
                 f"wall alignment {angle_deg:.2f} deg; minimum cloud height shifted to zero")

        ctx.note("")
        ctx.note(f"[{scene_dir.name}] Frame Metrics:")
        ctx.note(f"  Input Frames (Total):          {input_image_count}")
        ctx.note(f"  Registered in COLMAP:          {registered_ratio_str} [registered / total]")
        ctx.note(f"  Retained in Transforms:        {retained_ratio_str} [retained / registered]")
        ctx.note(f"[{scene_dir.name}] Elapsed Time: {scan_total_time:.2f}s ({scan_total_time/60:.2f} min)")
        ctx.note(f"[{scene_dir.name}] Stage Timings Breakdown:")
        ctx.note(f"  - SIFT Feature Extraction:     {stage_timings.get('feature_extraction_s', 0.0):>8.2f}s")
        ctx.note(f"  - Sequential Matching:         {stage_timings.get('sequential_matching_s', 0.0):>8.2f}s")
        ctx.note(f"  - DINOv2 Candidate Pairing:    {stage_timings.get('dinov2_pairing_s', 0.0):>8.2f}s")
        ctx.note(f"  - LightGlue GPU Matching:      {stage_timings.get('lightglue_matching_s', 0.0):>8.2f}s")
        ctx.note(f"  - Pass 1 COLMAP Mapping:       {stage_timings.get('pass1_mapper_s', 0.0):>8.2f}s")
        if stage_timings.get('pass2_rescue_matching_s', 0.0) > 0 or stage_timings.get('pass2_mapper_s', 0.0) > 0:
            ctx.note(f"  - Pass 2 Rescue Matching:      {stage_timings.get('pass2_rescue_matching_s', 0.0):>8.2f}s")
            ctx.note(f"  - Pass 2 COLMAP Mapping:       {stage_timings.get('pass2_mapper_s', 0.0):>8.2f}s")
        ctx.note(f"  - Calibration & Cleanup:       {stage_timings.get('calibration_cleanup_s', 0.0):>8.2f}s")
        if substep_timings:
            ctx.note(f"[{scene_dir.name}] Atomic Substeps Breakdown:")
            ordered_subkeys = [
                ("sift_extraction_s", "SIFT Feature Extractor"),
                ("sift_low_prefilter_s", "SIFT Low-Keypoint Prefilter"),
                ("tier1_sequential_s", "Tier-1 Sequential Matcher"),
                ("dinov2_embedding_s", "DINOv2 Multi-Region Embeds"),
                ("dinov2_candidate_pairing_s", "DINOv2 2D-Stratified Pairing"),
                ("seq_gap_and_boundary_pairing_s", "Seq Gap & Boundary Pairing"),
                ("tier2_lg_db_load_s", "Tier-2 LightGlue DB Load"),
                ("tier2_lg_prestage_s", "Tier-2 VRAM Pre-stage"),
                ("tier2_lg_inference_s", "Tier-2 LightGlue Inference"),
                ("tier2_lg_geom_verifier_s", "Tier-2 Geometric Verifier"),
                ("tier2_vio_rot_filter_s", "Tier-2 VIO Rotation Filter"),
                ("tier2_cycle_chunk_filter_s", "Tier-2 SO(2)/SO(3) Filter"),
                ("pass1_mapper_run_s", "Pass 1 Mapper"),
                ("pass1_model_merge_convert_s", "Pass 1 Merge/Convert"),
                ("pass1_orientation_prune_s", "Pass 1 Orientation Prune"),
                ("pass2_dsp_sift_augment_s", "Pass 2 DSP-SIFT Augment"),
                ("pass2_pair_discovery_s", "Pass 2 O(|U|) Pair Discovery"),
                ("pass2_lg_db_load_s", "Pass 2 LightGlue DB Load"),
                ("pass2_lg_inference_s", "Pass 2 LightGlue Inference"),
                ("pass2_lg_geom_verifier_s", "Pass 2 Geometric Verifier"),
                ("pass2_lg_vio_cycle_filter_s", "Pass 2 VIO/Cycle Filter"),
                ("pass2_mapper_run_s", "Pass 2 Mapper"),
                ("pass2_post_ba_s", "Pass 2 Post-Mapper BA"),
                ("pass2_orientation_prune_s", "Pass 2 Orientation Prune"),
                ("stage4b_intra_lightglue_s", "Stage 4B Intra LightGlue"),
                ("stage4b_submodel_mapping_s", "Stage 4B Submodel Stitch"),
                ("stage4b_global_ba_s", "Stage 4B Post-Merge BA"),
                ("stage4c_low_obs_recycle_s", "Stage 4C Low-Obs Recycle"),
                ("stage4c_neighbor_boost_s", "Stage 4C Neighbor Boost"),
                ("stage4c_pre_triangulation_s", "Stage 4C Pre-Triangulation"),
                ("stage4c_registrator_s", "Stage 4C Image Registrator"),
                ("stage4d_guided_pnp_s", "Stage 4D Guarded PnP"),
                ("calib_prune_s", "Final Obs & Ori Prune"),
                ("calib_metric_scale_s", "ARCore Metric Calibration"),
                ("cloud_clean_align_s", "Cloud Clean & Wall Align"),
                ("transforms_and_outlier_prune_s", "Transforms & Step Prune"),
                ("publish_staging_s", "Stage & Atomic Commit"),
            ]
            for sk, slabel in ordered_subkeys:
                if substep_timings.get(sk, 0.0) > 0.0:
                    ctx.note(f"  - {slabel:<30}: {substep_timings[sk]:>7.2f}s")
        ctx.note("")

        # Save machine-readable stats directly into scan's pipeline_stats.json
        scan_stats_extra = {
            "registered_frames": registered_in_mapper,
            "retained_frames": retained_count,
            "registered_over_total": registered_ratio_str,
            "retained_over_registered": retained_ratio_str,
            "stage_timings": stage_timings,
            "substep_timings": substep_timings,
        }
        try:
            update_pipeline_stats(
                scene_dir,
                "colmap",
                scan_total_time,
                input_image_count,
                extra_metrics=scan_stats_extra,
            )
        except Exception as exc:
            ctx.note(f"Warning: Failed to update {scene_dir.name}/pipeline_stats.json: {exc}")

        return {"scene": scene_dir.name, "source_format": source_format,
                "poses_format": "colmap", "pose_method": "image_only_colmap" if is_arcore else "provided_colmap",
                "input_images": input_image_count, "registered_in_colmap": registered_in_mapper,
                "retained_images": retained_count, "unregistered_images": len(unregistered),
                "preserved_images": input_image_count,
                "registered_over_total": registered_ratio_str,
                "retained_over_registered": retained_ratio_str,
                "scan_total_time_s": scan_total_time,
                "stage_timings": stage_timings,
                "substep_timings": substep_timings,
                "coordinate_units": metric_scale["output_coordinate_units"],
                "discarded_images": len(dropped), "alignment_deg": angle_deg,
                "vertical_shift": float(translation[1])}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _process_scene_worker(scene_dir: Path, result_path: Path, scratch_root: Path,
                          matcher: str, mapper_threads: int | None = None) -> tuple[dict, list[str]]:
    notes = _BufferedNotes()
    prepared = _prepare_scene(scene_dir, result_path, scratch_root, matcher, notes, num_threads=mapper_threads)
    summary = _finalize_scene(prepared, matcher, notes)
    return summary, notes.notes


_process_scene_worker.__module__ = "step_colmap"


def _finalize_scene_buffered(prepared: dict, matcher: str) -> tuple[dict, list[str]]:
    notes = _BufferedNotes()
    return _finalize_scene(prepared, matcher, notes), notes.notes


def _ensure_upfront_panoptic2d(workspace: Path, scene_dirs: list[Path]) -> None:
    """Ensure all scans have precomputed DINOv2 embeddings using batched multi-scan passes.
    
    Pass 1 loads SAM 2.1 once across all scans needing proposals.
    Pass 2 loads DINOv2 once across all scans to compute and save global visual embeddings.
    """
    missing = []
    for s in scene_dirs:
        emb_file = s / "segmentation" / "panoptic_data" / "dinov2_image_embeddings.npy"
        stems_file = s / "segmentation" / "panoptic_data" / "dinov2_image_stems.json"
        if not (emb_file.is_file() and stems_file.is_file()):
            missing.append(s)
    if not missing:
        return
    print(f"\n[step_colmap] Upfront check: {len(missing)} scan(s) need 2D Panoptic/DINOv2 embeddings: {[s.name for s in missing]}")
    print(f"[step_colmap] Running batched multi-scan Panoptic2D pipeline (SAM 2.1 Pass 1 -> DINOv2 Pass 2)...")
    try:
        from step_panoptic2d import run_panoptic2d_step
    except ImportError:
        import importlib.util
        panoptic_path = _backend_dir / "05_semantic_segmentation" / "step_panoptic2d.py"
        spec = importlib.util.spec_from_file_location("step_panoptic2d", panoptic_path)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            run_panoptic2d_step = mod.run_panoptic2d_step
        else:
            print("[step_colmap] Warning: Could not import step_panoptic2d.py", file=sys.stderr)
            return
    try:
        run_panoptic2d_step(workspace)
    except Exception as exc:
        print(f"[step_colmap] Warning: Upfront batched 2D panoptic execution failed ({exc}).", file=sys.stderr)


def process_scene(scene_dir: Path, result_path: Path, scratch_root: Path,
                  matcher: str, ctx: StepContext) -> dict:
    """Compatibility wrapper for callers that process one scan synchronously."""
    return _finalize_scene(_prepare_scene(scene_dir, result_path, scratch_root, matcher, ctx), matcher, ctx)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", default=str(_backend_dir / "current_scene"))
    parser.add_argument("--matcher", choices=["spatial", "exhaustive", "sequential", "dinov2"], default="exhaustive")
    parser.add_argument("--force-exhaustive", action="store_true", default=False,
                        help="Force full exhaustive matching without DINOv2 pair pruning")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-workers", type=int, default=int(os.environ.get("COLMAP_MAX_WORKERS", "1")),
                        help="Concurrent scan workers; 1 keeps one LightGlue model resident and overlaps CPU finalization")
    parser.add_argument("--hybrid-strategy", choices=["gap_rescue", "guaranteed_k3", "guaranteed_k5"],
                        default=os.environ.get("COLMAP_HYBRID_STRATEGY", "gap_rescue"),
                        help="Hybrid strategy: 'gap_rescue' (Option 1) or 'guaranteed_k3'/'guaranteed_k5' (Option 2)")
    parser.add_argument("--scans", nargs="+", default=None,
                        help="Optional list of scan folder names (e.g. scan_1 scan_2 scan_6) to process")
    args = parser.parse_args(argv)
    if args.force_exhaustive:
        os.environ["COLMAP_FORCE_EXHAUSTIVE"] = "1"
    if args.hybrid_strategy:
        os.environ["COLMAP_HYBRID_STRATEGY"] = args.hybrid_strategy

    workspace = Path(args.workspace).resolve()
    scenes = discover_scenes(workspace)
    selected_scan_set: set[str] | None = None
    if args.scans:
        available_names = {scene.name for scene, _ in scenes}
        unknown_scans = [name for name in args.scans if name not in available_names]
        if unknown_scans:
            raise ValueError(f"Unknown scan(s) requested via --scans: {unknown_scans}; available: {sorted(available_names)}")
        selected_scan_set = set(args.scans)

    outputs = []
    for scene, result_path in scenes:
        result = json.loads(result_path.read_text(encoding="utf-8"))
        outputs.extend((result_path, scene / "sparse" / "0" / "images.txt",
                        scene / "sparse" / "0" / "points3D.ply", scene / "images",
                        scene / "registered_frames", scene / "unregistered_frames",
                        scene / FRAME_MATCHES_DIRNAME,
                        scene / "metric_scale.json", scene / COLMAP_STAGE_MANIFEST))
        transforms = result.get("transforms_path")
        if transforms:
            transform_path = (scene / transforms).resolve()
            if not transform_path.is_relative_to(scene.resolve()):
                raise ValueError(f"transforms_path escapes its scan folder: {transforms}")
            outputs.append(transform_path)
    candidate_scenes = [
        (scene, result_path) for scene, result_path in scenes
        if selected_scan_set is None or scene.name in selected_scan_set
    ]
    scenes_to_process = [(scene, result_path) for scene, result_path in candidate_scenes
                         if args.force or not _scene_outputs_current(scene, result_path, args.matcher)]
    if not args.force and not scenes_to_process and (selected_scan_set is not None or is_done(workspace, "colmap", outputs)):
        print("[colmap] already done, skipping (use --force to re-run)")
        return 0

    existing_colmap_stats = read_pipeline_stats(workspace).get("colmap", {})
    existing_scenes_by_name = {
        s.get("scene"): s for s in existing_colmap_stats.get("scenes", [])
        if isinstance(s, dict) and s.get("scene")
    }

    if scenes_to_process:
        _invalidate_downstream_stats(workspace, [scene for scene, _ in scenes_to_process])
        _ensure_upfront_panoptic2d(workspace, [scene for scene, _ in scenes_to_process])

    per_scene = []
    total_images = 0
    with tempfile.TemporaryDirectory(prefix=".colmap-step-", dir=workspace) as scratch_root:
        with StepContext("colmap", workspace, artifacts_dir=Path(scratch_root) / "logs") as ctx:
            if len(scenes_to_process) > 1 and args.max_workers > 1:
                effective_workers = min(args.max_workers, len(scenes_to_process))
                mapper_threads = max(2, min(8, (os.cpu_count() or 16) // effective_workers))
                ctx.note(f"Processing {len(scenes_to_process)} scan(s) concurrently with {effective_workers} worker(s) ({mapper_threads} threads/scan)")
                for scene_dir, result_path in scenes:
                    if (scene_dir, result_path) not in scenes_to_process:
                        ctx.note(f"{scene_dir.name}: outputs already exist or excluded by --scans, skipping")
                mp_ctx = mp.get_context("spawn")
                futures = {}
                with ProcessPoolExecutor(max_workers=effective_workers, mp_context=mp_ctx) as executor:
                    for scene_dir, result_path in scenes_to_process:
                        f = executor.submit(
                            _process_scene_worker,
                            scene_dir, result_path, Path(scratch_root), args.matcher, mapper_threads
                        )
                        futures[f] = scene_dir
                    for f in as_completed(futures):
                        scene_dir = futures[f]
                        summary, notes = f.result()
                        for note in notes:
                            ctx.note(note)
                        per_scene.append(summary)
                per_scene.sort(key=lambda s: s.get("scene", ""))
            else:
                pending = None
                with ThreadPoolExecutor(max_workers=1, thread_name_prefix="colmap-finalize") as finalizer:
                    for scene_dir, result_path in scenes:
                        if (scene_dir, result_path) not in scenes_to_process:
                            ctx.note(f"{scene_dir.name}: outputs already exist or excluded by --scans, skipping")
                            continue
                        prepared = _prepare_scene(
                            scene_dir, result_path, Path(scratch_root), args.matcher, ctx)
                        if pending is not None:
                            summary, notes = pending.result()
                            for note in notes:
                                ctx.note(note)
                            per_scene.append(summary)
                        pending = finalizer.submit(_finalize_scene_buffered, prepared, args.matcher)
                    if pending is not None:
                        summary, notes = pending.result()
                        for note in notes:
                            ctx.note(note)
                        per_scene.append(summary)

            if selected_scan_set is not None and existing_scenes_by_name:
                updated_by_name = {s.get("scene"): s for s in per_scene if s.get("scene")}
                merged_scenes = []
                for scene_dir, _ in scenes:
                    if scene_dir.name in updated_by_name:
                        merged_scenes.append(updated_by_name[scene_dir.name])
                    elif scene_dir.name in existing_scenes_by_name:
                        merged_scenes.append(existing_scenes_by_name[scene_dir.name])
                summary_scenes = merged_scenes if merged_scenes else per_scene
            else:
                summary_scenes = per_scene

            total_images = sum(int(s.get("input_images", 0)) for s in summary_scenes)
            total_scan_time_sum = round(sum(s.get("scan_total_time_s", 0.0) for s in summary_scenes), 2)
            total_stage_timings: dict[str, float] = {
                "feature_extraction_s": round(sum(s.get("stage_timings", {}).get("feature_extraction_s", 0.0) for s in summary_scenes), 2),
                "sequential_matching_s": round(sum(s.get("stage_timings", {}).get("sequential_matching_s", 0.0) for s in summary_scenes), 2),
                "dinov2_pairing_s": round(sum(s.get("stage_timings", {}).get("dinov2_pairing_s", 0.0) for s in summary_scenes), 2),
                "lightglue_matching_s": round(sum(s.get("stage_timings", {}).get("lightglue_matching_s", 0.0) for s in summary_scenes), 2),
                "pass1_mapper_s": round(sum(s.get("stage_timings", {}).get("pass1_mapper_s", 0.0) for s in summary_scenes), 2),
                "pass2_rescue_matching_s": round(sum(s.get("stage_timings", {}).get("pass2_rescue_matching_s", 0.0) for s in summary_scenes), 2),
                "pass2_mapper_s": round(sum(s.get("stage_timings", {}).get("pass2_mapper_s", 0.0) for s in summary_scenes), 2),
                "calibration_cleanup_s": round(sum(s.get("stage_timings", {}).get("calibration_cleanup_s", 0.0) for s in summary_scenes), 2),
            }
            total_stage_timings["total_scans_s"] = total_scan_time_sum
            total_substep_timings: dict[str, float] = {}
            for s in summary_scenes:
                for sk, sv in s.get("substep_timings", {}).items():
                    total_substep_timings[sk] = round(total_substep_timings.get(sk, 0.0) + float(sv), 3)

            ctx.note("=" * 80)
            ctx.note(" PHASE 01 (COLMAP) MULTI-SCAN SUMMARY")
            ctx.note("=" * 80)
            ctx.note(f"Total Scans Processed: {len(summary_scenes)}")
            ctx.note(f"Total Input Frames:    {total_images}")
            ctx.note(f"Total Time All Scans:  {total_scan_time_sum:.2f}s ({total_scan_time_sum/60:.2f} min)")
            ctx.note("")
            ctx.note(f"{'Scan':<10} | {'Input':<7} | {'Registered/Total':<22} | {'Retained/Registered':<24} | {'Scan Time':<12}")
            ctx.note("-" * 80)
            for s in summary_scenes:
                scan_time_val = s.get('scan_total_time_s', 0.0)
                ctx.note(f"{s.get('scene', ''):<10} | {s.get('input_images', 0):<7} | {s.get('registered_over_total', 'N/A'):<22} | {s.get('retained_over_registered', 'N/A'):<24} | {scan_time_val:>7.2f}s ({scan_time_val/60:>5.2f}m)")
            ctx.note("-" * 80)
            ctx.note("Aggregated Stage Timings Across All Scans:")
            for stage, dur in total_stage_timings.items():
                ctx.note(f"  - {stage:<26}: {dur:>8.2f}s ({dur/60:>5.2f} min)")
            ctx.note("=" * 80)

            ctx.metric("scenes", summary_scenes)
            ctx.metric("frames_processed", total_images)
            ctx.metric("total_time_all_scans", total_scan_time_sum)
            ctx.metric("stage_timings_total", total_stage_timings)
            ctx.metric("substep_timings_total", total_substep_timings)
    from pytorch_lightglue_matcher import clear_lightglue_matcher_cache
    clear_lightglue_matcher_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
