#!/usr/bin/env python3
"""Isolated LightGlue+DISK 2D--3D PnP recovery for COLMAP-missing frames.

This diagnostic runner reads a target-free anchor COLMAP model and query image
pixels. It never reads the frozen target poses or writes into a pipeline workspace.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree

BACKEND_DIR = Path(__file__).resolve().parents[1]
REFINEMENT_DIR = BACKEND_DIR / "01_poses_refinment"
for _path in (str(BACKEND_DIR), str(REFINEMENT_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from colmap_diagnostics import parse_cameras_txt, parse_images_txt, parse_points3D_txt  # noqa: E402


LIGHTGLUE_COMMIT = "5a650c444718caffc2669dc0094cde908f42dd73"
DISK_COMMIT = "8dc6d4d65b47210f629e21ad1fbfb56944b11696"
DISK_CHECKPOINT_SHA256 = "9c2ee4ded238892dfa51569941372601e35e4a74aa6f84ea80053d2ab1c07abe"
LIGHTGLUE_CHECKPOINT_SHA256 = "b5b21d47ea24f2c5e501aec9c91b9716e4c8c3429a4dc1e615c133c4c9378335"
LIGHTGLUE_WEIGHT_TAG = "v0.1_arxiv"
FEATURE_RESIZE = 1024
FEATURE_LIMIT = 2048


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def apply_similarity_c2w(pose: np.ndarray, similarity: dict[str, Any]) -> np.ndarray:
    rotation = np.asarray(similarity["rotation"], dtype=np.float64)
    translation = np.asarray(similarity["translation"], dtype=np.float64)
    scale = float(similarity["scale"])
    source = np.asarray(pose, dtype=np.float64)
    target = np.eye(4, dtype=np.float64)
    target[:3, :3] = rotation @ source[:3, :3]
    target[:3, 3] = scale * rotation @ source[:3, 3] + translation
    return target


def camera_matrix_and_distortion(camera: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Convert the supported COLMAP camera model to OpenCV K and distortion."""
    model = camera["model"]
    params = np.asarray(camera["params"], dtype=np.float64)
    if model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"}:
        f, cx, cy = params[:3]
        matrix = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64)
        distortion = params[3:]
        if model == "SIMPLE_RADIAL":
            distortion = np.pad(distortion, (0, 3))
        elif model == "RADIAL":
            distortion = np.pad(distortion, (0, 2))
    elif model in {"PINHOLE", "OPENCV", "FULL_OPENCV"}:
        fx, fy, cx, cy = params[:4]
        matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        distortion = params[4:]
        if model == "OPENCV" and len(distortion) > 4:
            distortion = distortion[:4]
        if model == "FULL_OPENCV" and len(distortion) > 8:
            raise ValueError("OpenCV PnP does not support this FULL_OPENCV distortion vector")
    else:
        raise ValueError(f"Unsupported COLMAP camera model for PnP: {model}")
    return matrix, np.asarray(distortion, dtype=np.float64)


@dataclass(frozen=True)
class TrackObservationIndex:
    points_xy: np.ndarray
    point_ids: np.ndarray
    tree: cKDTree


def build_track_observation_index(
    image: dict[str, Any],
    point_ids: set[int],
) -> TrackObservationIndex:
    xy = np.asarray(image["obs_xy"], dtype=np.float64)
    ids = np.asarray(image["p3d_ids"], dtype=np.int64)
    valid = (ids >= 0) & np.isfinite(xy).all(axis=1)
    valid_indices = np.flatnonzero(valid)
    valid_indices = np.asarray([i for i in valid_indices if int(ids[i]) in point_ids], dtype=np.int64)
    if not len(valid_indices):
        return TrackObservationIndex(np.empty((0, 2)), np.empty((0,), dtype=np.int64), cKDTree(np.zeros((1, 2))))
    points_xy = xy[valid_indices]
    valid_ids = ids[valid_indices]
    return TrackObservationIndex(points_xy, valid_ids, cKDTree(points_xy))


def matched_2d3d_candidates(
    query_keypoints: np.ndarray,
    anchor_keypoints: np.ndarray,
    match_indices: np.ndarray,
    match_scores: np.ndarray,
    observation_index: TrackObservationIndex,
    points3d: dict[int, dict[str, Any]],
    anchor_name: str,
    association_radius_px: float,
) -> list[dict[str, Any]]:
    if not len(observation_index.points_xy) or not len(match_indices):
        return []
    anchor_xy = np.asarray(anchor_keypoints, dtype=np.float64)[match_indices[:, 1]]
    distances, obs_indices = observation_index.tree.query(
        anchor_xy, k=1, distance_upper_bound=association_radius_px)
    candidates = []
    for row, score, distance, observation_index_value in zip(
        match_indices, match_scores, distances, obs_indices):
        if not np.isfinite(distance) or observation_index_value >= len(observation_index.point_ids):
            continue
        point_id = int(observation_index.point_ids[observation_index_value])
        point = points3d.get(point_id)
        if point is None:
            continue
        candidates.append({
            "query_index": int(row[0]),
            "point_id": point_id,
            "xyz": np.asarray(point["xyz"], dtype=np.float64),
            "score": float(score),
            "association_distance_px": float(distance),
            "anchor_name": anchor_name,
            "track_len": int(point["track_len"]),
        })
    return candidates


def select_unique_correspondences(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Greedily retain the strongest one-to-one query-feature/3D-track links."""
    ordered = sorted(
        candidates,
        key=lambda item: (-item["score"], item["association_distance_px"], item["point_id"]),
    )
    selected: list[dict[str, Any]] = []
    used_queries: set[int] = set()
    used_points: set[int] = set()
    for item in ordered:
        if item["query_index"] in used_queries or item["point_id"] in used_points:
            continue
        selected.append(item)
        used_queries.add(item["query_index"])
        used_points.add(item["point_id"])
    return selected


def solve_pnp_candidate(
    correspondences: list[dict[str, Any]],
    query_keypoints: np.ndarray,
    image_size_wh: tuple[int, int],
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    *,
    ransac_reprojection_px: float = 3.0,
    min_correspondences: int = 8,
) -> dict[str, Any]:
    if len(correspondences) < min_correspondences:
        return {
            "status": "UNRESOLVED",
            "reason": f"only {len(correspondences)} unique 2D-3D links",
            "num_2d3d": len(correspondences),
        }

    xyz = np.asarray([item["xyz"] for item in correspondences], dtype=np.float64)
    xy = np.asarray([query_keypoints[item["query_index"]] for item in correspondences], dtype=np.float64)
    flags = cv2.SOLVEPNP_EPNP
    success, rvec, tvec, inlier_indices = cv2.solvePnPRansac(
        xyz,
        xy,
        camera_matrix,
        distortion if len(distortion) else None,
        iterationsCount=1500,
        reprojectionError=ransac_reprojection_px,
        confidence=0.999,
        flags=flags,
    )
    if not success or inlier_indices is None or len(inlier_indices) < 4:
        return {
            "status": "UNRESOLVED",
            "reason": "PnP RANSAC found fewer than four inliers",
            "num_2d3d": len(correspondences),
            "num_ransac_inliers": 0 if inlier_indices is None else int(len(inlier_indices)),
        }

    inliers = inlier_indices[:, 0]
    try:
        rvec, tvec = cv2.solvePnPRefineLM(
            xyz[inliers], xy[inliers], camera_matrix,
            distortion if len(distortion) else None, rvec, tvec,
        )
    except cv2.error:
        # The robust RANSAC pose remains useful diagnostic evidence if LM is
        # singular for a nearly planar or otherwise weakly conditioned support.
        pass

    rotation_w2c, _ = cv2.Rodrigues(rvec)
    rotation_c2w = rotation_w2c.T
    center = -rotation_c2w @ tvec.reshape(3)
    camera_points = (xyz[inliers] - center) @ rotation_w2c.T
    projected, _ = cv2.projectPoints(
        xyz[inliers], rvec, tvec, camera_matrix,
        distortion if len(distortion) else None,
    )
    errors = np.linalg.norm(projected.reshape(-1, 2) - xy[inliers], axis=1)
    width, height = image_size_wh
    cells_x = np.clip((xy[inliers, 0] / width * 4).astype(int), 0, 3)
    cells_y = np.clip((xy[inliers, 1] / height * 4).astype(int), 0, 3)
    occupied_cells = len(set(zip(cells_x.tolist(), cells_y.tolist())))
    centered_xyz = xyz[inliers] - xyz[inliers].mean(axis=0)
    singular = np.linalg.svd(centered_xyz, compute_uv=False)
    condition_ratio = float((singular[-1] / singular[0]) ** 2) if singular[0] > 0 else 0.0

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = rotation_c2w
    c2w[:3, 3] = center
    inlier_rows = [correspondences[int(index)] for index in inliers]
    return {
        "status": "POSE_CANDIDATE",
        "reason": None,
        "num_2d3d": len(correspondences),
        "num_ransac_inliers": int(len(inliers)),
        "inlier_ratio": float(len(inliers) / len(correspondences)),
        "median_reprojection_error_px": float(np.median(errors)),
        "p95_reprojection_error_px": float(np.percentile(errors, 95)),
        "positive_depth_fraction": float(np.mean(camera_points[:, 2] > 0)),
        "occupied_4x4_image_cells": occupied_cells,
        "inlier_image_bbox_fraction": float(
            np.prod(np.ptp(xy[inliers], axis=0)) / max(1.0, width * height)
        ),
        "inlier_3d_condition_ratio": condition_ratio,
        "inlier_anchor_support": len({item["anchor_name"] for item in inlier_rows}),
        "median_colmap_track_length": float(np.median([item["track_len"] for item in inlier_rows])),
        "fit_inlier_query_indices": [int(correspondences[int(index)]["query_index"]) for index in inliers],
        "fit_inlier_point_ids": [int(correspondences[int(index)]["point_id"]) for index in inliers],
        "camera_to_world_anchor": c2w.tolist(),
    }


def validate_pose_on_correspondences(
    candidate: dict[str, Any],
    correspondences: list[dict[str, Any]],
    query_keypoints: np.ndarray,
    image_size_wh: tuple[int, int],
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    *,
    reprojection_threshold_px: float = 3.0,
) -> dict[str, Any]:
    """Score a PnP pose on disjoint anchors, query features, and 3D tracks."""
    pose_value = candidate.get("camera_to_world_anchor")
    if pose_value is None:
        return {"validation_link_count": 0, "validation_inlier_count": 0}
    train_queries = set(candidate.get("fit_inlier_query_indices", []))
    train_points = set(candidate.get("fit_inlier_point_ids", []))
    independent = [
        item for item in correspondences
        if item["query_index"] not in train_queries and item["point_id"] not in train_points
    ]
    if not independent:
        return {
            "validation_link_count": 0,
            "validation_inlier_count": 0,
            "validation_anchor_support": 0,
            "validation_median_reprojection_error_px": None,
            "validation_p95_reprojection_error_px": None,
        }

    pose = np.asarray(pose_value, dtype=np.float64)
    rotation_w2c = pose[:3, :3].T
    tvec = -rotation_w2c @ pose[:3, 3]
    rvec, _ = cv2.Rodrigues(rotation_w2c)
    xyz = np.asarray([item["xyz"] for item in independent], dtype=np.float64)
    xy = np.asarray([query_keypoints[item["query_index"]] for item in independent], dtype=np.float64)
    projected, _ = cv2.projectPoints(
        xyz, rvec, tvec, camera_matrix, distortion if len(distortion) else None)
    errors = np.linalg.norm(projected.reshape(-1, 2) - xy, axis=1)
    inliers = errors <= reprojection_threshold_px
    inlier_rows = [item for item, keep in zip(independent, inliers) if keep]
    width, height = image_size_wh
    inlier_xy = xy[inliers]
    if len(inlier_xy):
        cell_x = np.clip((inlier_xy[:, 0] / width * 4).astype(int), 0, 3)
        cell_y = np.clip((inlier_xy[:, 1] / height * 4).astype(int), 0, 3)
        occupied_cells = len(set(zip(cell_x.tolist(), cell_y.tolist())))
        bbox_fraction = float(np.prod(np.ptp(inlier_xy, axis=0)) / max(1.0, width * height))
    else:
        occupied_cells = 0
        bbox_fraction = 0.0
    return {
        "validation_link_count": len(independent),
        "validation_inlier_count": int(inliers.sum()),
        "validation_inlier_ratio": float(inliers.mean()),
        "validation_anchor_support": len({item["anchor_name"] for item in inlier_rows}),
        "validation_occupied_4x4_image_cells": occupied_cells,
        "validation_inlier_image_bbox_fraction": bbox_fraction,
        "validation_median_reprojection_error_px": float(np.median(errors[inliers])) if inliers.any() else None,
        "validation_p95_reprojection_error_px": float(np.percentile(errors[inliers], 95)) if inliers.any() else None,
        "validation_median_all_link_error_px": float(np.median(errors)),
        "validation_is_disjoint_from_fit_inliers": True,
    }


class PinnedDiskRunner:
    """Feature extraction, cache, and matching using pinned Apache-2.0 weights."""

    def __init__(self, cache_root: Path, feature_cache: Path, max_keypoints: int = FEATURE_LIMIT):
        try:
            import torch
            import kornia
            from lightglue import LightGlue
            from lightglue.utils import Extractor, load_image
        except ImportError as error:
            raise RuntimeError(
                "Recovery requires the optional LightGlue pin plus the existing "
                "backend PyTorch/Kornia environment. Install backend/requirements-recovery.txt "
                "with pip --no-deps."
            ) from error

        self.torch = torch
        self.load_image = load_image
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.cache_root = cache_root.expanduser().resolve()
        checkpoint_dir = self.cache_root / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        torch.hub.set_dir(str(self.cache_root))

        disk_path = checkpoint_dir / f"disk_depth_{DISK_COMMIT[:12]}.pth"
        if not disk_path.is_file():
            torch.hub.load_state_dict_from_url(
                f"https://raw.githubusercontent.com/cvlab-epfl/disk/{DISK_COMMIT}/depth-save.pth",
                model_dir=str(checkpoint_dir),
                file_name=disk_path.name,
                map_location="cpu",
            )
        disk_hash = sha256_file(disk_path)
        if disk_hash != DISK_CHECKPOINT_SHA256:
            raise ValueError(f"Pinned DISK checkpoint hash mismatch: {disk_hash}")

        lightglue_path = checkpoint_dir / f"disk_lightglue_{LIGHTGLUE_WEIGHT_TAG.replace('.', '-').replace('_', '-')}.pth"
        if not lightglue_path.is_file():
            # LightGlue uses its own canonical file name for this tagged release.
            lightglue_path = checkpoint_dir / "disk_lightglue_v0-1_arxiv.pth"
        if not lightglue_path.is_file():
            torch.hub.load_state_dict_from_url(
                "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/disk_lightglue.pth",
                file_name="disk_lightglue_v0-1_arxiv.pth",
                map_location="cpu",
            )
            lightglue_path = checkpoint_dir / "disk_lightglue_v0-1_arxiv.pth"
        lightglue_hash = sha256_file(lightglue_path)
        if lightglue_hash != LIGHTGLUE_CHECKPOINT_SHA256:
            raise ValueError(f"Pinned LightGlue checkpoint hash mismatch: {lightglue_hash}")

        disk_model = kornia.feature.DISK().eval()
        disk_state = torch.load(disk_path, map_location="cpu", weights_only=True)
        disk_model.load_state_dict(disk_state["extractor"])
        disk_model.to(self.device)

        class DiskExtractor(Extractor):
            default_conf = {
                "max_num_keypoints": max_keypoints,
                "nms_window_size": 5,
                "detection_threshold": 0.0,
                "pad_if_not_divisible": True,
            }
            preprocess_conf = {"resize": FEATURE_RESIZE, "grayscale": False}

            def forward(self, data: dict[str, Any]) -> dict[str, Any]:
                image = data["image"]
                features = disk_model(
                    image,
                    n=self.conf.max_num_keypoints,
                    window_size=self.conf.nms_window_size,
                    score_threshold=self.conf.detection_threshold,
                    pad_if_not_divisible=self.conf.pad_if_not_divisible,
                )
                return {
                    "keypoints": torch.stack([item.keypoints for item in features], 0).to(image).contiguous()
                    + self.coords_offset,
                    "keypoint_scores": torch.stack([item.detection_scores for item in features], 0).to(image).contiguous(),
                    "descriptors": torch.stack([item.descriptors for item in features], 0).to(image).contiguous(),
                }

        self.extractor = DiskExtractor().eval().to(self.device)
        self.matcher = LightGlue(features="disk", flash=False).eval().to(self.device)
        self.cache_dir = feature_cache.resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model_hashes = {
            "lightglue_code_commit": LIGHTGLUE_COMMIT,
            "lightglue_weights_tag": LIGHTGLUE_WEIGHT_TAG,
            "lightglue_checkpoint_sha256": lightglue_hash,
            "disk_code_commit": DISK_COMMIT,
            "disk_checkpoint_sha256": disk_hash,
            "kornia_version": kornia.__version__,
            "feature_resize_long_edge": FEATURE_RESIZE,
            "max_keypoints": max_keypoints,
        }

    def _cache_path(self, image_path: Path) -> tuple[Path, str]:
        identity = {
            "image_sha256": sha256_file(image_path),
            **self.model_hashes,
        }
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        return self.cache_dir / f"{image_path.stem}-{key[:20]}.npz", key

    def features(self, image_path: Path) -> dict[str, Any]:
        cache_path, cache_key = self._cache_path(image_path)
        if cache_path.is_file():
            try:
                with np.load(cache_path, allow_pickle=False) as cached:
                    if str(cached["cache_key"].item()) == cache_key:
                        return {
                            "keypoints": self.torch.from_numpy(cached["keypoints"][None]).to(self.device),
                            "keypoint_scores": self.torch.from_numpy(cached["keypoint_scores"][None]).to(self.device),
                            "descriptors": self.torch.from_numpy(cached["descriptors"][None]).to(self.device),
                            "image_size": self.torch.from_numpy(cached["image_size"][None]).to(self.device),
                        }
            except (OSError, ValueError, KeyError):
                cache_path.unlink(missing_ok=True)

        image = self.load_image(image_path).to(self.device)
        with self.torch.inference_mode():
            features = self.extractor.extract(image)
        cached_arrays = {
            key: value[0].detach().cpu().numpy()
            for key, value in features.items()
        }
        tmp_path = cache_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp_path, cache_key=np.asarray(cache_key), **cached_arrays)
        tmp_path.replace(cache_path)
        return features

    def match(self, query: dict[str, Any], anchor: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        with self.torch.inference_mode():
            output = self.matcher({"image0": query, "image1": anchor})
        return output["matches"][0].detach().cpu().numpy(), output["scores"][0].detach().cpu().numpy()


def _capture_number(name: str) -> int | None:
    match = re.search(r"(\d+)", Path(name).stem)
    return int(match.group(1)) if match else None


def _ordered_neighbors(query_name: str, anchor_names: list[str], count: int) -> list[str]:
    query_number = _capture_number(query_name)
    if query_number is None:
        return sorted(anchor_names, key=lambda name: (abs(ord(name[0]) - ord(query_name[0])), name))[:count]
    before = sorted(
        (name for name in anchor_names if (_capture_number(name) or 0) < query_number),
        key=lambda name: query_number - (_capture_number(name) or 0),
    )
    after = sorted(
        (name for name in anchor_names if (_capture_number(name) or 0) > query_number),
        key=lambda name: (_capture_number(name) or 0) - query_number,
    )
    half = count // 2
    selected = before[:half] + after[:half]
    if len(selected) < count:
        selected_set = set(selected)
        remaining = sorted(
            (name for name in anchor_names if name not in selected_set),
            key=lambda name: abs((_capture_number(name) or 0) - query_number),
        )
        selected.extend(remaining[:count - len(selected)])
    return selected


def _collect_for_anchors(
    query_path: Path,
    query_name: str,
    anchor_names: list[str],
    observations: dict[str, TrackObservationIndex],
    points3d: dict[int, dict[str, Any]],
    runner: PinnedDiskRunner,
    radius: float,
) -> tuple[list[dict[str, Any]], int, np.ndarray, tuple[int, int]]:
    query_features = runner.features(query_path)
    query_keypoints = query_features["keypoints"][0].detach().cpu().numpy()
    image_size = tuple(int(value) for value in query_features["image_size"][0].detach().cpu().tolist())
    candidates: list[dict[str, Any]] = []
    total_matches = 0
    for anchor_name in anchor_names:
        anchor_path = runner.anchor_image_dir / anchor_name
        if not anchor_path.is_file():
            continue
        anchor_features = runner.features(anchor_path)
        match_indices, scores = runner.match(query_features, anchor_features)
        total_matches += len(match_indices)
        candidates.extend(matched_2d3d_candidates(
            query_keypoints,
            anchor_features["keypoints"][0].detach().cpu().numpy(),
            match_indices,
            scores,
            observations[anchor_name],
            points3d,
            anchor_name,
            radius,
        ))
    return select_unique_correspondences(candidates), total_matches, query_keypoints, image_size


def recover_queries(
    anchor_workspace: Path,
    query_image_dir: Path,
    query_names: list[str],
    output_dir: Path,
    *,
    initial_neighbors: int = 8,
    max_neighbors: int = 16,
    expand_below_inliers: int = 30,
    association_radius_px: float = 2.5,
    ransac_reprojection_px: float = 3.0,
    max_keypoints: int = FEATURE_LIMIT,
    alignment_file: Path | None = None,
    alignment_scan: str | None = None,
    model_cache_dir: Path,
    device_cache_dir: Path | None = None,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite recovery output: {output_dir}")
    if initial_neighbors < 4 or max_neighbors < initial_neighbors:
        raise ValueError("Require initial_neighbors >= 4 and max_neighbors >= initial_neighbors")
    anchor_workspace = anchor_workspace.resolve()
    query_image_dir = query_image_dir.resolve()
    normalized_queries = [Path(name).name for name in query_names]
    if normalized_queries != query_names or len(normalized_queries) != len(set(normalized_queries)):
        raise ValueError("Query names must be unique image basenames")

    sparse_dir = anchor_workspace / "sparse" / "0"
    image_records = parse_images_txt(sparse_dir / "images.txt")
    points3d = parse_points3D_txt(sparse_dir / "points3D.txt")
    cameras = parse_cameras_txt(sparse_dir / "cameras.txt")
    if not image_records or not points3d or not cameras:
        raise ValueError(f"Anchor workspace has no complete COLMAP model: {sparse_dir}")
    anchor_manifest_path = anchor_workspace / "holdout_anchor_manifest.json"
    anchor_manifest = json.loads(anchor_manifest_path.read_text(encoding="utf-8"))
    anchor_names = [Path(name).name for name in anchor_manifest["anchor_names"]]
    if set(normalized_queries) & set(anchor_names):
        raise ValueError("Query images overlap the training anchor image set")
    registered_names = {Path(name).name for name in image_records}
    if len(anchor_names) != len(set(anchor_names)):
        raise ValueError("Anchor manifest contains duplicate image names")
    if not registered_names <= set(anchor_names):
        raise ValueError("Anchor COLMAP model contains images outside the target-free anchor set")
    image_records = {Path(name).name: image for name, image in image_records.items()}
    camera_ids = {item["camera_id"] for item in image_records.values()}
    if len(camera_ids) != 1:
        raise ValueError("This isolated runner currently requires one shared COLMAP camera model")
    reference_similarity = None
    alignment_hash = None
    if alignment_file is not None:
        if not alignment_scan:
            raise ValueError("alignment_scan is required when alignment_file is supplied")
        alignment_file = alignment_file.resolve()
        alignment_hash = sha256_file(alignment_file)
        alignment_data = json.loads(alignment_file.read_text(encoding="utf-8"))
        reference_similarity = alignment_data["scans"][alignment_scan][
            "source_world_to_reference_world_similarity"]
    camera = cameras[next(iter(camera_ids))]
    K, distortion = camera_matrix_and_distortion(camera)
    observations = {
        name: build_track_observation_index(image, set(points3d))
        for name, image in image_records.items()
    }

    feature_cache = device_cache_dir or model_cache_dir.expanduser().resolve() / "features"
    runner = PinnedDiskRunner(
        model_cache_dir,
        feature_cache,
        max_keypoints=max_keypoints,
    )
    runner.anchor_image_dir = anchor_workspace / "images"
    results = []
    started = time.monotonic()
    for query_name in query_names:
        query_name = Path(query_name).name
        query_path = query_image_dir / query_name
        if not query_path.is_file():
            raise FileNotFoundError(f"Query image missing: {query_path}")
        row: dict[str, Any] = {"image": query_name}
        eligible_names = [n for n in anchor_names if n in registered_names]
        support_sizes = [min(initial_neighbors, max(4, max_neighbors // 2))]
        expanded_support = min(max_neighbors // 2, support_sizes[0] * 2)
        if expanded_support > support_sizes[0]:
            support_sizes.append(expanded_support)

        best_candidate: dict[str, Any] = {"status": "UNRESOLVED", "reason": "no anchor pairs evaluated"}
        best_rank = (-1, -1, -1, float("-inf"))
        for stage_index, support_size in enumerate(support_sizes):
            stage_names = _ordered_neighbors(query_name, eligible_names, support_size)
            pool_names = _ordered_neighbors(
                query_name, eligible_names, min(max_neighbors, support_size * 2))
            validation_names = [name for name in pool_names if name not in set(stage_names)]
            correspondences, match_count, query_keypoints, image_size = _collect_for_anchors(
                query_path,
                query_name,
                stage_names,
                observations,
                points3d,
                runner,
                association_radius_px,
            )
            validation_correspondences, validation_match_count, _, _ = _collect_for_anchors(
                query_path,
                query_name,
                validation_names,
                observations,
                points3d,
                runner,
                association_radius_px,
            )
            cv2.setRNGSeed(int(hashlib.sha256(query_name.encode()).hexdigest()[:8], 16) & 0x7FFFFFFF)
            candidate = solve_pnp_candidate(
                correspondences,
                query_keypoints,
                image_size,
                K,
                distortion,
                ransac_reprojection_px=ransac_reprojection_px,
            )
            if reference_similarity and candidate.get("camera_to_world_anchor") is not None:
                candidate["camera_to_world_reference"] = apply_similarity_c2w(
                    candidate["camera_to_world_anchor"], reference_similarity).tolist()
            candidate.update(validate_pose_on_correspondences(
                candidate,
                validation_correspondences,
                query_keypoints,
                image_size,
                K,
                distortion,
                reprojection_threshold_px=ransac_reprojection_px,
            ))
            verification_rows = []
            for group_name, group in (("fit", correspondences), ("validation", validation_correspondences)):
                for item in group:
                    verification_rows.append({
                        "query_index": item["query_index"],
                        "query_xy": query_keypoints[item["query_index"]].astype(float).tolist(),
                        "point_id": item["point_id"],
                        "xyz": item["xyz"].astype(float).tolist(),
                        "anchor_name": item["anchor_name"],
                        "score": item["score"],
                        "split": group_name,
                    })
            candidate["lightglue_2d3d_verification"] = verification_rows
            candidate.update({
                "fit_anchor_count": len(stage_names),
                "fit_anchor_names": stage_names,
                "validation_anchor_names": validation_names,
                "lightglue_mutual_matches_fit": match_count,
                "lightglue_mutual_matches_validation": validation_match_count,
                "association_radius_px": association_radius_px,
                "ransac_reprojection_threshold_px": ransac_reprojection_px,
                "expanded_search": bool(stage_index),
            })
            rank = (
                int(candidate.get("validation_inlier_count", 0)),
                int(candidate.get("num_ransac_inliers", 0)),
                int(candidate.get("num_2d3d", 0)),
                -float(candidate.get("validation_median_all_link_error_px", float("inf"))),
            )
            if rank > best_rank:
                best_candidate = candidate
                best_rank = rank
            if (candidate.get("num_ransac_inliers", 0) >= expand_below_inliers
                    and candidate.get("validation_inlier_count", 0) >= 8):
                break
            if stage_index == len(support_sizes) - 1:
                break

        row.update(best_candidate)
        row["runtime_s"] = round(time.monotonic() - started, 3)
        results.append(row)

    manifest = {
        "schema_version": 1,
        "stage": "isolated_lightglue_disk_2d3d_pnp",
        "anchor_workspace": str(anchor_workspace),
        "anchor_manifest_sha256": sha256_file(anchor_manifest_path),
        "anchor_sparse_file_sha256": {
            name: sha256_file(sparse_dir / name)
            for name in ("cameras.txt", "images.txt", "points3D.txt")
        },
        "reference_alignment_file_sha256": alignment_hash,
        "reference_alignment_scan": alignment_scan,
        "anchor_registered_names": sorted(registered_names),
        "query_image_dir": str(query_image_dir),
        "query_images": query_names,
        "query_image_sha256": {name: sha256_file(query_image_dir / name) for name in query_names},
        "camera_model": camera,
        "camera_matrix": K.tolist(),
        "distortion": distortion.tolist(),
        "weights_and_extractor": runner.model_hashes,
        "inference_settings": {
            "initial_neighbors": initial_neighbors,
            "max_neighbors": max_neighbors,
            "expand_below_inliers": expand_below_inliers,
            "association_radius_px": association_radius_px,
            "ransac_reprojection_px": ransac_reprojection_px,
            "max_keypoints": max_keypoints,
            "device": runner.device,
        },
        "target_poses_read": False,
        "outputs_are_diagnostic_only": True,
        "elapsed_s": round(time.monotonic() - started, 3),
        "candidate_status_counts": {
            status: sum(row.get("status") == status for row in results)
            for status in ("POSE_CANDIDATE", "UNRESOLVED")
        },
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = output_dir.with_name(output_dir.name + ".tmp")
    if staging_dir.exists():
        raise FileExistsError(f"Refusing to overwrite incomplete staging directory: {staging_dir}")
    staging_dir.mkdir()
    _write_json(staging_dir / "candidates.json", {"schema_version": 1, "candidates": results})
    _write_json(staging_dir / "run_manifest.json", manifest)
    staging_dir.replace(output_dir)
    return manifest


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor-workspace", type=Path, required=True)
    parser.add_argument("--query-image-dir", type=Path, required=True)
    parser.add_argument("--query-names-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-cache-dir", type=Path, default=Path.home() / ".cache" / "glome-recovery")
    parser.add_argument("--feature-cache-dir", type=Path)
    parser.add_argument("--initial-neighbors", type=int, default=8)
    parser.add_argument("--max-neighbors", type=int, default=16)
    parser.add_argument("--expand-below-inliers", type=int, default=30)
    parser.add_argument("--association-radius-px", type=float, default=2.5)
    parser.add_argument("--ransac-reprojection-px", type=float, default=3.0)
    parser.add_argument("--max-keypoints", type=int, default=FEATURE_LIMIT)
    parser.add_argument("--alignment-file", type=Path)
    parser.add_argument("--alignment-scan", choices=["scan_5", "scan_0"])
    args = parser.parse_args()
    names = json.loads(args.query_names_json.read_text(encoding="utf-8"))
    if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
        parser.error("query-names-json must contain a nonempty JSON array of image names")
    manifest = recover_queries(
        args.anchor_workspace,
        args.query_image_dir,
        names,
        args.output_dir,
        initial_neighbors=args.initial_neighbors,
        max_neighbors=args.max_neighbors,
        expand_below_inliers=args.expand_below_inliers,
        association_radius_px=args.association_radius_px,
        ransac_reprojection_px=args.ransac_reprojection_px,
        max_keypoints=args.max_keypoints,
        alignment_file=args.alignment_file,
        alignment_scan=args.alignment_scan,
        model_cache_dir=args.model_cache_dir,
        device_cache_dir=args.feature_cache_dir,
    )
    print(json.dumps({
        "output_dir": str(args.output_dir.resolve()),
        "elapsed_s": manifest["elapsed_s"],
        "candidate_status_counts": manifest["candidate_status_counts"],
        "weights_and_extractor": manifest["weights_and_extractor"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
