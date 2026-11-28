#!/usr/bin/env python3
"""Refine and axis-align every scene described by ingestion results."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
import os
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

from Utilities.pipeline_step import StepContext, is_done, update_pipeline_stats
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
MIN_FEATURE_PRUNE = int(os.environ.get("COLMAP_MIN_FEATURE_PRUNE", "15"))
MIN_SIFT_FEATURES = 200
COLMAP_STAGE_MANIFEST = "colmap_stage_manifest.json"
COLMAP_STAGE_VERSION = 6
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
                          stage_timings: dict[str, float] | None = None) -> tuple[Path, set[str]]:
    """Build image-only COLMAP components using spatial, exhaustive, or sequential matching."""
    if stage_timings is not None:
        stage_timings.setdefault("feature_extraction_s", 0.0)
        stage_timings.setdefault("sequential_matching_s", 0.0)
        stage_timings.setdefault("dinov2_pairing_s", 0.0)
        stage_timings.setdefault("lightglue_matching_s", 0.0)
        stage_timings.setdefault("pass1_mapper_s", 0.0)
        stage_timings.setdefault("pass2_rescue_matching_s", 0.0)
        stage_timings.setdefault("pass2_mapper_s", 0.0)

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
    if stage_timings is not None:
        stage_timings["feature_extraction_s"] = round(t_fe, 2)
    low_sift = discard_low_sift_images(database)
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
            if stage_timings is not None:
                stage_timings["sequential_matching_s"] = round(t_seq, 2)
            print(f"[step_colmap] Scan {scene_dir.name}: Tier-1 Sequential Matcher completed in {t_seq:.2f}s.")

            print(f"[step_colmap] [Hybrid Matcher] Step 2/2: Tier-2 DINOv2 Semantic Loop Closures via PyTorch LightGlue...")
            panoptic_dir = scene_dir / "segmentation" / "panoptic_data"
            emb_file = panoptic_dir / "dinov2_image_embeddings.npy"
            stems_file = panoptic_dir / "dinov2_image_stems.json"

            if not emb_file.is_file() or not stems_file.is_file():
                print(f"[step_colmap] DINOv2 embeddings not found in {panoptic_dir}. Triggering upfront 2D panoptic segmentation for {scene_dir.name}...")
                try:
                    from run_full_scene_pipeline import run_2d_panoptic_for_scan
                    run_2d_panoptic_for_scan(scene_dir)
                except Exception as exc:
                    print(f"[step_colmap] Warning: upfront 2D panoptic segmentation failed ({exc}).", file=sys.stderr)

            hybrid_strategy = os.environ.get("COLMAP_HYBRID_STRATEGY", "gap_rescue")
            candidate_pairs = None
            t_dino0 = time.perf_counter()
            if emb_file.is_file() and stems_file.is_file():
                try:
                    embeddings = np.load(emb_file)
                    stems = json.loads(stems_file.read_text(encoding="utf-8"))
                    from pytorch_lightglue_matcher import generate_dinov2_candidate_pairs, find_sequential_gaps

                    if hybrid_strategy == "guaranteed_k3":
                        candidate_pairs = generate_dinov2_candidate_pairs(
                            database_path=database,
                            stems=stems,
                            embeddings=embeddings,
                            sequential_overlap=3,
                            include_sequential=True,
                            target_min_images=10,
                            target_max_images=25,
                            max_threshold=0.70,
                            min_threshold=0.35,
                            threshold_step=0.05,
                        )
                        print(f"[step_colmap] Scan {scene_dir.name}: Option 2 (Guaranteed k=3) LightGlue candidate pairs: {len(candidate_pairs)}")
                    elif hybrid_strategy == "guaranteed_k5":
                        candidate_pairs = generate_dinov2_candidate_pairs(
                            database_path=database,
                            stems=stems,
                            embeddings=embeddings,
                            sequential_overlap=5,
                            include_sequential=True,
                            target_min_images=10,
                            target_max_images=25,
                            max_threshold=0.70,
                            min_threshold=0.35,
                            threshold_step=0.05,
                        )
                        print(f"[step_colmap] Scan {scene_dir.name}: Option 2 (Guaranteed k=5) LightGlue candidate pairs: {len(candidate_pairs)}")
                    else:  # default "gap_rescue" (Option 1)
                        target_min = int(os.environ.get("COLMAP_DINO_MIN_IMAGES", "10"))
                        target_max = int(os.environ.get("COLMAP_DINO_MAX_IMAGES", "20"))
                        min_thresh = float(os.environ.get("COLMAP_DINO_MIN_THRESHOLD", "0.35"))
                        max_thresh = float(os.environ.get("COLMAP_DINO_MAX_THRESHOLD", "0.70"))
                        gap_dist = int(os.environ.get("COLMAP_GAP_RESCUE_MAX_DISTANCE", "8"))
                        gap_min_inliers = int(os.environ.get("COLMAP_GAP_RESCUE_MIN_INLIERS", "20"))
                        anchor_stride = int(os.environ.get("COLMAP_DINO_ANCHOR_STRIDE", "2"))
                        max_vio_angle = float(os.environ.get("COLMAP_DINO_MAX_VIO_ANGLE_DEG", "65.0"))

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
                        )
                        gap_pairs = find_sequential_gaps(database, max_sequential_distance=gap_dist, min_inliers=gap_min_inliers)
                        candidate_pairs = sorted(list(set(non_local_pairs + gap_pairs)))
                        print(f"[step_colmap] Scan {scene_dir.name}: Option 1 (Gap Rescue, k={gap_dist}, anchor_stride={anchor_stride}) found {len(gap_pairs)} weak sequential pairs (< {gap_min_inliers} inliers). Total LightGlue pairs: {len(candidate_pairs)} (vs {len(non_local_pairs)} non-local)")
                except Exception as exc:
                    print(f"[step_colmap] Warning: Failed to generate DINOv2 candidate pairs ({exc}).", file=sys.stderr)
                    candidate_pairs = None
            t_dino = time.perf_counter() - t_dino0
            if stage_timings is not None:
                stage_timings["dinov2_pairing_s"] = round(t_dino, 2)

            if candidate_pairs:
                matching_type = os.environ.get("COLMAP_FEATURE_MATCHING_TYPE", "SIFT_LIGHTGLUE")
                if matching_type == "SIFT_LIGHTGLUE" and torch.cuda.is_available():
                    try:
                        print(f"[step_colmap] Scan {scene_dir.name}: Matching {len(candidate_pairs)} non-local pairs with LightGlue on GPU...")
                        t_lg0 = time.perf_counter()
                        from pytorch_lightglue_matcher import run_pytorch_lightglue_matcher
                        run_pytorch_lightglue_matcher(
                            database,
                            pairs=candidate_pairs,
                            min_matches=10,
                            device="cuda",
                            num_threads=num_threads,
                            frame_rotations=frame_rotations,
                            camera_params=camera_params,
                        )
                        t_lg = time.perf_counter() - t_lg0
                        if stage_timings is not None:
                            stage_timings["lightglue_matching_s"] = round(t_lg, 2)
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
                    from pytorch_lightglue_matcher import run_pytorch_lightglue_matcher
                    run_pytorch_lightglue_matcher(database, pairs=None, device="cuda", num_threads=num_threads)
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
    mapper_cmd = [
        "colmap", "mapper", "--database_path", str(database),
        "--image_path", str(images_dir), "--output_path", str(mapper_output),
        "--Mapper.multiple_models", "0",
        "--Mapper.abs_pose_min_num_inliers", "20",
        "--Mapper.init_min_tri_angle", "12",
        "--Mapper.tri_ignore_two_view_tracks", "0",
        "--Mapper.max_reg_trials", "5",
        "--Mapper.ba_global_frames_ratio", ba_frames_ratio,
        "--Mapper.ba_global_points_ratio", ba_points_ratio,
        "--Mapper.ba_global_max_refinements", ba_max_refinements,
    ]
    if num_threads is not None and num_threads > 0:
        mapper_cmd.extend(["--Mapper.num_threads", str(num_threads)])
    t_m1_0 = time.perf_counter()
    _run_colmap(mapper_cmd)
    t_m1 = time.perf_counter() - t_m1_0
    if stage_timings is not None:
        stage_timings["pass1_mapper_s"] = round(t_m1, 2)
    text_models = work_dir / "text_models"
    candidates = []
    model_dirs = (sorted(path for path in mapper_output.iterdir() if path.is_dir())
                  if mapper_output.is_dir() else [])
    for model_dir in model_dirs:
        text_model = text_models / model_dir.name
        write_model_text(model_dir, text_model)
        registered_count = len(parse_images_txt(text_model / "images.txt"))
        if registered_count:
            candidates.append((registered_count, model_dir.name, text_model))
    if not candidates:
        raise RuntimeError(f"COLMAP did not reconstruct any images from {images_dir}")
    registered_count, best_model_name, largest_model = max(candidates, key=lambda item: (item[0], item[1]))

    # Pass 2: Targeted Exhaustive Rescue for missing frames
    with sqlite3.connect(database) as conn:
        try:
            db_images = {row[1]: row[0] for row in conn.execute("SELECT image_id, name FROM images")}
        except sqlite3.OperationalError:
            db_images = {}

    registered_basenames = {Path(name).name for name in parse_images_txt(largest_model / "images.txt")}
    unregistered_ids = [img_id for name, img_id in db_images.items() if Path(name).name not in registered_basenames]

    enable_rescue = os.environ.get("COLMAP_ENABLE_RESCUE", "1") == "1"
    default_max_rescue = max(50, int(len(db_images) * 0.20))
    max_rescue_frames = int(os.environ.get("COLMAP_MAX_RESCUE_FRAMES", str(default_max_rescue)))

    if enable_rescue and 0 < len(unregistered_ids) <= max_rescue_frames and torch.cuda.is_available():
        print(f"[step_colmap] Pass 1 registered {registered_count}/{len(db_images)} images ({len(unregistered_ids)} unregistered).")
        print(f"[step_colmap] [Pass 2: Targeted Exhaustive Rescue] Initiating rescue for {len(unregistered_ids)} unregistered frames...")
        all_ids = list(db_images.values())
        rescue_pairs = []
        for u in unregistered_ids:
            for other in all_ids:
                if u != other:
                    rescue_pairs.append((min(u, other), max(u, other)))
        rescue_pairs = sorted(list(set(rescue_pairs)))

        with sqlite3.connect(database) as conn:
            from pytorch_lightglue_matcher import pair_id_to_image_ids, run_pytorch_lightglue_matcher
            existing_verified = {pair_id_to_image_ids(row[0]) for row in conn.execute("SELECT pair_id FROM two_view_geometries WHERE rows >= 15")}
        rescue_pairs = [p for p in rescue_pairs if p not in existing_verified]

        print(f"[step_colmap] Pass 2 Rescue: Matching {len(rescue_pairs)} candidate pairs with LightGlue on GPU...")
        t_res0 = time.perf_counter()
        run_pytorch_lightglue_matcher(
            database,
            pairs=rescue_pairs,
            min_matches=10,
            device="cuda",
            max_keypoints=None,
            num_threads=num_threads,
            frame_rotations=frame_rotations,
            camera_params=camera_params,
        )
        t_res = time.perf_counter() - t_res0
        if stage_timings is not None:
            stage_timings["pass2_rescue_matching_s"] = round(t_res, 2)
        print(f"[step_colmap] Pass 2 Rescue: LightGlue matching and geometric verification completed in {t_res:.2f}s.")

        pass1_model_dir = mapper_output / best_model_name
        # Re-run mapper with enriched two-view geometry graph extending Pass 1 model
        mapper_output_pass2 = work_dir / "mapper_models_pass2"
        mapper_output_pass2.mkdir(parents=True, exist_ok=True)
        text_models_pass2 = work_dir / "text_models_pass2"
        mapper_cmd_p2 = [
            "colmap", "mapper", "--database_path", str(database),
            "--image_path", str(images_dir),
            "--input_path", str(pass1_model_dir),
            "--output_path", str(mapper_output_pass2),
            "--Mapper.abs_pose_min_num_inliers", "15",
            "--Mapper.init_min_tri_angle", "12",
            "--Mapper.tri_ignore_two_view_tracks", "0",
            "--Mapper.max_reg_trials", "5",
            "--Mapper.ba_global_frames_ratio", ba_frames_ratio,
            "--Mapper.ba_global_points_ratio", ba_points_ratio,
            "--Mapper.ba_global_max_refinements", ba_max_refinements,
        ]
        if num_threads is not None and num_threads > 0:
            mapper_cmd_p2.extend(["--Mapper.num_threads", str(num_threads)])
        t_m2_0 = time.perf_counter()
        _run_colmap(mapper_cmd_p2)
        t_m2 = time.perf_counter() - t_m2_0
        if stage_timings is not None:
            stage_timings["pass2_mapper_s"] = round(t_m2, 2)

        candidates_p2 = []
        if (mapper_output_pass2 / "cameras.bin").exists() or (mapper_output_pass2 / "cameras.txt").exists():
            text_model_p2 = text_models_pass2 / "0"
            write_model_text(mapper_output_pass2, text_model_p2)
            reg_cnt = len(parse_images_txt(text_model_p2 / "images.txt"))
            if reg_cnt:
                candidates_p2.append((reg_cnt, "0", text_model_p2))
        else:
            model_dirs_p2 = (sorted(path for path in mapper_output_pass2.iterdir() if path.is_dir())
                             if mapper_output_pass2.is_dir() else [])
            for model_dir in model_dirs_p2:
                text_model = text_models_pass2 / model_dir.name
                write_model_text(model_dir, text_model)
                reg_cnt = len(parse_images_txt(text_model / "images.txt"))
                if reg_cnt:
                    candidates_p2.append((reg_cnt, model_dir.name, text_model))

        if candidates_p2:
            reg_cnt_p2, _, largest_model_p2 = max(candidates_p2, key=lambda item: (item[0], item[1]))
            print(f"[step_colmap] Pass 2 Mapper registered {reg_cnt_p2}/{len(db_images)} images (Pass 1 had {registered_count}).")
            if reg_cnt_p2 >= registered_count:
                registered_count = reg_cnt_p2
                largest_model = largest_model_p2

    return largest_model, low_sift


def write_model_text(model_path: Path, output_path: Path) -> None:
    output_path.mkdir(parents=True, exist_ok=True)
    _run_colmap(["colmap", "model_converter", "--input_path", str(model_path),
                 "--output_path", str(output_path), "--output_type", "TXT"])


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
            reason = "fewer_than_30_triangulated_observations"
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
            fx, fy, cx, cy = (float(transform_data[k]) for k in ("fl_x", "fl_y", "cx", "cy"))
            width, height = transform_data["w"], transform_data["h"]
            if not (np.isfinite([fx, fy, cx, cy]).all() and fx > 0 and fy > 0
                    and 0 <= cx < width and 0 <= cy < height):
                raise ValueError(f"Invalid camera intrinsics in {transforms_path}")
            source_sparse, low_sift = run_image_only_colmap(
                images_dir, files, work, matcher, frame_positions=frame_positions,
                frame_rotations=frame_rotations,
                camera_params=((fx + fy) / 2, cx, cy), num_threads=num_threads,
                stage_timings=stage_timings)
            files = [path for path in files if path.name not in low_sift]
        else:
            source_sparse = result["_model_path"]
            low_sift = set()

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
            "scratch": scratch,
            "stage_timings": stage_timings,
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
    scratch: Path = prepared["scratch"]
    stage_timings: dict[str, float] = dict(prepared.get("stage_timings", {}))
    t_scan_start: float | None = prepared.get("t_scan_start")
    try:
        work = scratch / "work"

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
        dropped = low_sift | (image_names - model_basenames) | dropped_from_model

        if not keep:
            raise RuntimeError(f"No usable images remain in {scene_dir}")

        metric_scale = calibrate_metric_scale(
            scene_dir, source_format, final_sparse, source_transforms_path,
            work / "metric_calibration")
        metric_scale["scale_applied_to_colmap_geometry"] = bool(metric_scale["available"])
        metric_scale["output_coordinate_units"] = "meters" if metric_scale["available"] else "COLMAP units"
        if metric_scale["available"]:
            scale_colmap_model(final_sparse, metric_scale["meters_per_colmap_unit"])
        staged_metric_scale = work / "metric_scale.json"
        staged_metric_scale.write_text(json.dumps(metric_scale, indent=2), encoding="utf-8")
        if metric_scale["available"]:
            ctx.note(f"{scene_dir.name}: metric scale {metric_scale['meters_per_colmap_unit']:.5f} m/COLMAP unit; "
                     f"applied to sparse points and poses; "
                     f"{len(metric_scale['steps_rejected'])} inconsistent early transition(s)")
        else:
            ctx.note(f"{scene_dir.name}: metric scale unavailable: {metric_scale['reason']}")

        xyz, rgb = clean_point_cloud(final_sparse)
        rotation, translation, angle_deg = _alignment_transform(xyz, final_sparse)
        transform_colmap_model(final_sparse, rotation, translation, xyz, rgb)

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
                        max_step = float(os.environ.get("COLMAP_MAX_CONSECUTIVE_STEP", "5.0"))
                        outlier_indices = set(np.where(dists > max_radius)[0])
                        for k in range(len(frame_entries) - 1):
                            if np.linalg.norm(translations[k + 1] - translations[k]) > max_step:
                                if dists[k] > dists[k + 1]:
                                    outlier_indices.add(k)
                                else:
                                    outlier_indices.add(k + 1)
                        if outlier_indices:
                            outliers = [frame_entries[k]["file_path"] for k in sorted(outlier_indices)]
                            ctx.note(f"{scene_dir.name}: Pruned {len(outliers)} trajectory outlier/glitch frame(s): {outliers[:3]}")
                            filtered_entries = [f for k, f in enumerate(frame_entries) if k not in outlier_indices]
                            tf_data["frames"] = filtered_entries
                            staged_transforms.write_text(json.dumps(tf_data, indent=2), encoding="utf-8")
                        retained_count = len(tf_data.get("frames", []))
                except Exception:
                    pass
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
        ctx.note("")

        # Save machine-readable stats directly into scan's pipeline_stats.json
        scan_stats_extra = {
            "registered_frames": registered_in_mapper,
            "retained_frames": retained_count,
            "registered_over_total": registered_ratio_str,
            "retained_over_registered": retained_ratio_str,
            "stage_timings": stage_timings,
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
    args = parser.parse_args(argv)
    if args.force_exhaustive:
        os.environ["COLMAP_FORCE_EXHAUSTIVE"] = "1"
    if args.hybrid_strategy:
        os.environ["COLMAP_HYBRID_STRATEGY"] = args.hybrid_strategy

    workspace = Path(args.workspace).resolve()
    scenes = discover_scenes(workspace)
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
    scenes_to_process = [(scene, result_path) for scene, result_path in scenes
                         if args.force or not _scene_outputs_current(scene, result_path, args.matcher)]
    if not args.force and not scenes_to_process and is_done(workspace, "colmap", outputs):
        print("[colmap] already done, skipping (use --force to re-run)")
        return 0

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
                    if not args.force and (scene_dir, result_path) not in scenes_to_process:
                        ctx.note(f"{scene_dir.name}: outputs already exist, skipping")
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
                        total_images += summary.get("input_images", 0)
                per_scene.sort(key=lambda s: s.get("scene", ""))
            else:
                pending = None
                with ThreadPoolExecutor(max_workers=1, thread_name_prefix="colmap-finalize") as finalizer:
                    for scene_dir, result_path in scenes:
                        if not args.force and (scene_dir, result_path) not in scenes_to_process:
                            ctx.note(f"{scene_dir.name}: outputs already exist, skipping")
                            continue
                        prepared = _prepare_scene(
                            scene_dir, result_path, Path(scratch_root), args.matcher, ctx)
                        if pending is not None:
                            summary, notes = pending.result()
                            for note in notes:
                                ctx.note(note)
                            per_scene.append(summary)
                            total_images += summary.get("input_images", 0)
                        pending = finalizer.submit(_finalize_scene_buffered, prepared, args.matcher)
                    if pending is not None:
                        summary, notes = pending.result()
                        for note in notes:
                            ctx.note(note)
                        per_scene.append(summary)
                        total_images += summary.get("input_images", 0)

            total_scan_time_sum = round(sum(s.get("scan_total_time_s", 0.0) for s in per_scene), 2)
            total_stage_timings: dict[str, float] = {
                "feature_extraction_s": round(sum(s.get("stage_timings", {}).get("feature_extraction_s", 0.0) for s in per_scene), 2),
                "sequential_matching_s": round(sum(s.get("stage_timings", {}).get("sequential_matching_s", 0.0) for s in per_scene), 2),
                "dinov2_pairing_s": round(sum(s.get("stage_timings", {}).get("dinov2_pairing_s", 0.0) for s in per_scene), 2),
                "lightglue_matching_s": round(sum(s.get("stage_timings", {}).get("lightglue_matching_s", 0.0) for s in per_scene), 2),
                "pass1_mapper_s": round(sum(s.get("stage_timings", {}).get("pass1_mapper_s", 0.0) for s in per_scene), 2),
                "pass2_rescue_matching_s": round(sum(s.get("stage_timings", {}).get("pass2_rescue_matching_s", 0.0) for s in per_scene), 2),
                "pass2_mapper_s": round(sum(s.get("stage_timings", {}).get("pass2_mapper_s", 0.0) for s in per_scene), 2),
                "calibration_cleanup_s": round(sum(s.get("stage_timings", {}).get("calibration_cleanup_s", 0.0) for s in per_scene), 2),
            }
            total_stage_timings["total_scans_s"] = total_scan_time_sum

            ctx.note("=" * 80)
            ctx.note(" PHASE 01 (COLMAP) MULTI-SCAN SUMMARY")
            ctx.note("=" * 80)
            ctx.note(f"Total Scans Processed: {len(per_scene)}")
            ctx.note(f"Total Input Frames:    {total_images}")
            ctx.note(f"Total Time All Scans:  {total_scan_time_sum:.2f}s ({total_scan_time_sum/60:.2f} min)")
            ctx.note("")
            ctx.note(f"{'Scan':<10} | {'Input':<7} | {'Registered/Total':<22} | {'Retained/Registered':<24} | {'Scan Time':<12}")
            ctx.note("-" * 80)
            for s in per_scene:
                scan_time_val = s.get('scan_total_time_s', 0.0)
                ctx.note(f"{s.get('scene', ''):<10} | {s.get('input_images', 0):<7} | {s.get('registered_over_total', 'N/A'):<22} | {s.get('retained_over_registered', 'N/A'):<24} | {scan_time_val:>7.2f}s ({scan_time_val/60:>5.2f}m)")
            ctx.note("-" * 80)
            ctx.note("Aggregated Stage Timings Across All Scans:")
            for stage, dur in total_stage_timings.items():
                ctx.note(f"  - {stage:<26}: {dur:>8.2f}s ({dur/60:>5.2f} min)")
            ctx.note("=" * 80)

            ctx.metric("scenes", per_scene)
            ctx.metric("frames_processed", total_images)
            ctx.metric("total_time_all_scans", total_scan_time_sum)
            ctx.metric("stage_timings_total", total_stage_timings)
    from pytorch_lightglue_matcher import clear_lightglue_matcher_cache
    clear_lightglue_matcher_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
