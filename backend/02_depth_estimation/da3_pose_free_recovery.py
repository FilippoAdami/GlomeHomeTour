#!/usr/bin/env python3
"""Run pose-free DA3 windows and align them using target-free COLMAP anchors."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import cv2

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("MIOPEN_USER_DB_PATH", "/tmp/miopen")

BACKEND_DIR = Path(__file__).resolve().parents[1]
REFINEMENT_DIR = BACKEND_DIR / "01_poses_refinment"
DA3_SOURCE = BACKEND_DIR / "Utilities" / "third_party" / "depth_anything_3" / "src"
for _path in (str(BACKEND_DIR), str(REFINEMENT_DIR), str(DA3_SOURCE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from colmap_diagnostics import parse_images_txt  # noqa: E402
from frame_recovery_geometry import fit_similarity  # noqa: E402
from lightglue_frame_recovery import apply_similarity_c2w, sha256_file  # noqa: E402

DA3_REPO = "depth-anything/DA3-BASE"
DA3_REVISION = "f4a6c9b3c95e41c82048423d3493a81ec3fa810e"
DA3_WEIGHTS_SHA256 = "e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5"


def _capture_index(name: str) -> int | None:
    match = re.search(r"(\d+)", Path(name).stem)
    return int(match.group(1)) if match else None


def _order_key(name: str) -> tuple[int, str]:
    index = _capture_index(name)
    return (index if index is not None else 2**63, name)


def build_pose_free_windows(
    ordered_names: list[str],
    query_names: set[str],
    anchor_names: set[str],
    *,
    window_size: int = 6,
    stride: int = 3,
    minimum_anchors: int = 4,
    center_queries: bool = False,
) -> list[dict[str, Any]]:
    """Build fixed-size sliding windows, adding nearby train anchors when needed."""
    if window_size < 4 or stride < 1 or minimum_anchors < 4:
        raise ValueError("Require window_size >= 4, stride >= 1, and at least 4 anchors")
    if len(ordered_names) != len(set(ordered_names)):
        raise ValueError("Source image names must be unique")
    position = {name: index for index, name in enumerate(ordered_names)}
    if not query_names <= set(position):
        raise ValueError(f"Query images missing from source sequence: {sorted(query_names - set(position))[:5]}")
    eligible_anchors = anchor_names & set(position)
    windows = []
    if center_queries:
        maximum_start = max(0, len(ordered_names) - window_size)
        starts = sorted({
            max(0, min(position[name] - window_size // 2, maximum_start))
            for name in query_names
        })
    else:
        starts = list(range(0, len(ordered_names), stride))
    for start in starts:
        core = ordered_names[start:start + window_size]
        if center_queries:
            end = start + len(core)
            queries = [name for name in query_names if start <= position[name] < end]
        else:
            queries = [name for name in core if name in query_names]
        if not queries:
            continue
        selected = set(core)
        local_anchors = selected & eligible_anchors
        if len(local_anchors) < minimum_anchors:
            nearest = sorted(
                eligible_anchors - selected,
                key=lambda name: (abs(position[name] - (start + len(core) / 2)), name),
            )
            for name in nearest:
                selected.add(name)
                local_anchors.add(name)
                if len(local_anchors) >= minimum_anchors:
                    break
        windows.append({
            "window_id": f"window_{start:05d}",
            "core_names": core,
            "image_names": sorted(selected, key=position.__getitem__),
            "query_names": queries,
            "anchor_names": sorted(local_anchors, key=position.__getitem__),
            "anchor_context_added": len(selected) - len(core),
        })
    covered = {name for window in windows for name in window["query_names"]}
    if covered != query_names:
        raise RuntimeError(f"Window builder omitted queries: {sorted(query_names - covered)[:5]}")
    return windows


def extrinsics_to_c2w(extrinsics: np.ndarray) -> np.ndarray:
    values = np.asarray(extrinsics, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] not in {(3, 4), (4, 4)}:
        raise ValueError(f"Expected DA3 extrinsics shaped (N,3,4) or (N,4,4), got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("DA3 returned non-finite pose-free extrinsics")
    w2c = np.repeat(np.eye(4, dtype=np.float64)[None], len(values), axis=0)
    w2c[:, :3, :4] = values[:, :3, :4]
    return np.linalg.inv(w2c)


def _pose_fit_metrics(fit) -> dict[str, Any]:
    centers = fit.center_residuals[fit.inliers]
    orientations = fit.orientation_residuals_deg[fit.inliers]
    return {
        "inlier_count": int(fit.inliers.sum()),
        "center_residual_median_anchor_units": float(np.median(centers)),
        "center_residual_p95_anchor_units": float(np.percentile(centers, 95)),
        "orientation_residual_median_deg": float(np.median(orientations)),
        "orientation_residual_p95_deg": float(np.percentile(orientations, 95)),
        "da3_to_anchor_scale": float(fit.scale),
    }


def _hypothesis_summary(
    hypotheses: list[dict[str, Any]], position_tolerance: float, orientation_tolerance: float
) -> dict[str, Any]:
    aligned = [row for row in hypotheses if row["status"] == "ALIGNED_HYPOTHESIS"]
    if not aligned:
        return {"status": "UNRESOLVED", "hypothesis_count": 0}
    poses = [np.asarray(row["camera_to_world_reference"]) for row in aligned]
    centers, orientations = [], []
    for index, pose in enumerate(poses):
        for other in poses[index + 1:]:
            centers.append(float(np.linalg.norm(pose[:3, 3] - other[:3, 3])))
            cosine = np.clip((np.trace(pose[:3, :3] @ other[:3, :3].T) - 1.0) / 2.0, -1.0, 1.0)
            orientations.append(float(np.degrees(np.arccos(cosine))))
    if not centers:
        status = "SINGLE_HYPOTHESIS"
    elif max(centers) <= position_tolerance and max(orientations) <= orientation_tolerance:
        status = "CONSISTENT_HYPOTHESES"
    else:
        status = "AMBIGUOUS"
    return {
        "status": status,
        "hypothesis_count": len(aligned),
        "maximum_pairwise_center_difference_m": max(centers) if centers else None,
        "maximum_pairwise_orientation_difference_deg": max(orientations) if orientations else None,
        "window_ids": [row["window_id"] for row in aligned],
    }


def run_pose_free_windows(
    anchor_workspace: Path | None,
    image_dir: Path,
    query_names: list[str],
    alignment_file: Path | None,
    scan_name: str | None,
    output_dir: Path,
    *,
    process_res: int = 756,
    window_size: int = 6,
    stride: int = 3,
    minimum_anchor_spread_fraction: float = 0.015,
    position_consistency: float = 0.05,
    orientation_consistency_deg: float = 3.0,
    device: str | None = None,
    model: Any | None = None,
    anchor_records: dict[str, dict[str, Any]] | None = None,
    reference_similarity: dict[str, Any] | None = None,
    source_intrinsics: np.ndarray | None = None,
    image_sizes: dict[str, tuple[int, int]] | None = None,
    source_names: list[str] | None = None,
    center_queries: bool = False,
    inference_lock: Any | None = None,
    write_depth_files: bool = True,
) -> dict[str, Any]:
    """Infer pose-free windows, optionally reusing Phase 02's loaded DA3 model.

    ``anchor_records`` must contain only frames with accepted original pose and
    depth. Injected anchors and similarity let the production pipeline avoid
    reading the holdout-only files used by the standalone evaluation CLI.
    ``image_sizes`` is width/height metadata for lightweight CPU tests; normal
    runs read dimensions from the source images.
    """
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite DA3 recovery output: {output_dir}")
    anchor_workspace = anchor_workspace.resolve() if anchor_workspace is not None else None
    image_dir = image_dir.resolve()
    alignment_file = alignment_file.resolve() if alignment_file is not None else None
    query_names = [Path(name).name for name in query_names]
    if len(query_names) != len(set(query_names)):
        raise ValueError("Query image names must be unique")

    anchor_manifest_path = None
    anchor_input_names: set[str]
    if anchor_records is None:
        if anchor_workspace is None:
            raise ValueError("Provide anchor_records or a target-free anchor_workspace")
        anchor_manifest_path = anchor_workspace / "holdout_anchor_manifest.json"
        anchor_manifest = json.loads(anchor_manifest_path.read_text(encoding="utf-8"))
        anchor_input_names = {Path(name).name for name in anchor_manifest["anchor_names"]}
        anchor_records = parse_images_txt(anchor_workspace / "sparse" / "0" / "images.txt")
    else:
        anchor_records = {Path(name).name: row for name, row in anchor_records.items()}
        anchor_input_names = set(anchor_records)
    if anchor_input_names & set(query_names):
        raise ValueError("Queries overlap the target-free anchor input set")
    anchor_records = {Path(name).name: row for name, row in anchor_records.items()}
    if not anchor_records or not set(anchor_records) <= anchor_input_names:
        raise ValueError("Anchor records are empty or contain a non-anchor image")
    for name, row in anchor_records.items():
        if not {"t_c2w", "R_c2w"} <= set(row):
            raise ValueError(f"Anchor {name} lacks camera-center or rotation metadata")
        center = np.asarray(row["t_c2w"], dtype=np.float64)
        rotation = np.asarray(row["R_c2w"], dtype=np.float64)
        if center.shape != (3,) or rotation.shape != (3, 3):
            raise ValueError(f"Anchor {name} has invalid pose shapes")
        if not np.isfinite(center).all() or not np.isfinite(rotation).all():
            raise ValueError(f"Anchor {name} contains non-finite pose values")
    anchor_centers = np.asarray([row["t_c2w"] for row in anchor_records.values()], dtype=np.float64)
    anchor_rotations = np.asarray([row["R_c2w"] for row in anchor_records.values()], dtype=np.float64)
    global_extent = float(np.linalg.norm(np.ptp(anchor_centers, axis=0)))

    alignment_hash = None
    if reference_similarity is None:
        if alignment_file is None or scan_name is None:
            raise ValueError("Provide reference_similarity or both alignment_file and scan_name")
        alignment_hash = sha256_file(alignment_file)
        alignment_data = json.loads(alignment_file.read_text(encoding="utf-8"))
        reference_similarity = alignment_data["scans"][scan_name]["source_world_to_reference_world_similarity"]
    similarity_scale = float(reference_similarity["scale"])
    similarity_rotation = np.asarray(reference_similarity["rotation"], dtype=np.float64)
    similarity_translation = np.asarray(reference_similarity["translation"], dtype=np.float64)
    if (not np.isfinite(similarity_scale) or similarity_scale <= 0
            or similarity_rotation.shape != (3, 3) or similarity_translation.shape != (3,)
            or not np.isfinite(similarity_rotation).all()
            or not np.isfinite(similarity_translation).all()):
        raise ValueError("Reference similarity contains invalid scale, rotation, or translation")

    valid_extensions = {".jpg", ".jpeg", ".png", ".webp"}
    if source_names is None:
        files = [p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in valid_extensions]
        files.sort(key=lambda p: _order_key(p.name))
        image_names = [p.name for p in files]
    else:
        image_names = [Path(name).name for name in source_names]
        if len(image_names) != len(set(image_names)):
            raise ValueError("source_names contains duplicate basenames")
        image_names.sort(key=_order_key)
    if not set(query_names) <= set(image_names):
        raise FileNotFoundError(f"Queries absent from image directory: {sorted(set(query_names) - set(image_names))[:5]}")
    if source_intrinsics is not None:
        source_intrinsics = np.asarray(source_intrinsics, dtype=np.float64)
        if source_intrinsics.shape != (3, 3) or not np.isfinite(source_intrinsics).all():
            raise ValueError("source_intrinsics must be one finite 3x3 matrix")
        if source_intrinsics[0, 0] <= 0 or source_intrinsics[1, 1] <= 0:
            raise ValueError("source_intrinsics focal lengths must be positive")
    windows = build_pose_free_windows(
        image_names, set(query_names), set(anchor_records),
        window_size=window_size, stride=stride, minimum_anchors=4,
        center_queries=center_queries,
    )

    weights_sha256 = None
    model_reused = model is not None
    if model is None:
        os.environ.setdefault("MPLCONFIGDIR", "/tmp")
        import torch
        from depth_anything_3.api import DepthAnything3
        from huggingface_hub import hf_hub_download

        target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = DepthAnything3.from_pretrained(DA3_REPO, revision=DA3_REVISION).to(device=target_device).eval()
        weights_path = Path(hf_hub_download(DA3_REPO, "model.safetensors", revision=DA3_REVISION))
        weights_sha256 = sha256_file(weights_path)
        if weights_sha256 != DA3_WEIGHTS_SHA256:
            raise ValueError(f"Pinned DA3-BASE weight hash mismatch: {weights_sha256}")
    else:
        target_device = device or str(getattr(model, "device", "inherited"))
    model_revision = (getattr(model, "_commit_hash", None)
                      or getattr(model, "model_revision", None)
                      or (DA3_REVISION if not model_reused else None))

    output_dir.mkdir(parents=True)
    start_time = time.monotonic()
    window_results = []
    hypotheses_by_query = {name: [] for name in query_names}
    depth_files = []
    in_memory_predictions: dict[str, dict[str, Any]] = {}
    inference_elapsed_s = 0.0
    for window in windows:
        paths = [image_dir / name for name in window["image_names"]]
        missing = [path.name for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Recovery-window images are missing: {missing[:5]}")
        inference_kwargs = {}
        if source_intrinsics is not None:
            # Camera calibration is valid for the entire scan and does not reveal
            # target pose. Supplying it keeps recovered depth and cloud projection
            # in the same pixel geometry as the registered Phase-2 frames.
            inference_kwargs["intrinsics"] = np.repeat(
                source_intrinsics[None], len(paths), axis=0)
        inference_started = time.monotonic()
        with inference_lock if inference_lock is not None else nullcontext():
            prediction = model.inference(
                [str(path) for path in paths],
                process_res=process_res,
                process_res_method="upper_bound_resize",
                export_format="mini_npz",
                **inference_kwargs,
            )
        inference_seconds = time.monotonic() - inference_started
        inference_elapsed_s += inference_seconds
        raw_c2w = extrinsics_to_c2w(prediction.extrinsics)
        if len(raw_c2w) != len(window["image_names"]):
            raise ValueError(f"DA3 changed input view count for {window['window_id']}")
        name_to_index = {name: i for i, name in enumerate(window["image_names"])}
        anchors = [name for name in window["anchor_names"] if name in anchor_records]
        anchor_indices = np.asarray([name_to_index[name] for name in anchors], dtype=np.int64)
        source_c2w = raw_c2w[anchor_indices]
        target_c2w = np.repeat(np.eye(4, dtype=np.float64)[None], len(anchors), axis=0)
        for i, name in enumerate(anchors):
            target_c2w[i, :3, :3] = anchor_records[name]["R_c2w"]
            target_c2w[i, :3, 3] = anchor_records[name]["t_c2w"]
        local_extent = float(np.linalg.norm(np.ptp(target_c2w[:, :3, 3], axis=0)))
        spread_fraction = local_extent / global_extent if global_extent else 0.0
        fit = None
        alignment_reason = None
        if len(anchors) < 4:
            alignment_reason = f"only {len(anchors)} registered anchors"
        elif spread_fraction < minimum_anchor_spread_fraction:
            alignment_reason = f"anchor spread fraction {spread_fraction:.4f} is too small"
        else:
            try:
                fit = fit_similarity(
                    source_c2w[:, :3, 3], target_c2w[:, :3, 3],
                    source_c2w[:, :3, :3], target_c2w[:, :3, :3],
                    min_anchors=4,
                )
            except ValueError as error:
                alignment_reason = str(error)

        window_record = {
            "window_id": window["window_id"],
            "core_names": window["core_names"],
            "image_names": window["image_names"],
            "query_names": window["query_names"],
            "anchor_names": anchors,
            "anchor_context_added": window["anchor_context_added"],
            "anchor_spread_fraction": spread_fraction,
            "model_inference_elapsed_s": round(inference_seconds, 6),
            "status": "ALIGNED" if fit is not None else "UNALIGNED",
            "alignment_reason": alignment_reason,
        }
        if fit is not None:
            fit_metrics = _pose_fit_metrics(fit)
            window_record["alignment_metrics"] = fit_metrics
            query_indices = [name_to_index[name] for name in window["query_names"]]
            prediction_depth = np.asarray(prediction.depth, dtype=np.float32)
            if prediction_depth.ndim != 3 or len(prediction_depth) != len(window["image_names"]):
                raise ValueError(f"DA3 returned invalid depth array for {window['window_id']}")
            prediction_conf = getattr(prediction, "conf", None)
            prediction_conf = (np.asarray(prediction_conf, dtype=np.float32)
                               if prediction_conf is not None else None)
            prediction_intrinsics = getattr(prediction, "intrinsics", None)
            prediction_intrinsics = (np.asarray(prediction_intrinsics, dtype=np.float32)
                                     if prediction_intrinsics is not None else None)
            if prediction_conf is not None and prediction_conf.shape != prediction_depth.shape:
                raise ValueError(f"DA3 returned invalid confidence array for {window['window_id']}")
            if prediction_intrinsics is not None and prediction_intrinsics.shape != (
                    len(window["image_names"]), 3, 3):
                raise ValueError(f"DA3 returned invalid intrinsics array for {window['window_id']}")
            if prediction_intrinsics is not None and not np.isfinite(prediction_intrinsics).all():
                raise ValueError(f"DA3 returned non-finite intrinsics for {window['window_id']}")
            raw_depth = prediction_depth[query_indices]
            confidence = prediction_conf[query_indices] if prediction_conf is not None else None
            intrinsics = (prediction_intrinsics[query_indices]
                          if prediction_intrinsics is not None else None)
            restored_depth, restored_confidence, restored_intrinsics = [], [], []
            for query_offset, query_name in enumerate(window["query_names"]):
                if image_sizes and query_name in image_sizes:
                    original_width, original_height = image_sizes[query_name]
                else:
                    from PIL import Image
                    with Image.open(image_dir / query_name) as source_image:
                        original_width, original_height = source_image.size
                if original_width < 1 or original_height < 1:
                    raise ValueError(f"Invalid source image size for {query_name}")
                source_height, source_width = raw_depth[query_offset].shape
                depth_map = raw_depth[query_offset]
                confidence_map = confidence[query_offset] if confidence is not None else None
                intrinsic = intrinsics[query_offset].copy() if intrinsics is not None else None
                if source_width != original_width or source_height != original_height:
                    depth_map = cv2.resize(
                        depth_map, (original_width, original_height),
                        interpolation=cv2.INTER_LINEAR,
                    )
                    if confidence_map is not None:
                        confidence_map = cv2.resize(
                            confidence_map, (original_width, original_height),
                            interpolation=cv2.INTER_LINEAR,
                        )
                    if intrinsic is not None:
                        intrinsic[0, :] *= original_width / source_width
                        intrinsic[1, :] *= original_height / source_height
                restored_depth.append(depth_map)
                if confidence is not None:
                    restored_confidence.append(confidence_map)
                if intrinsics is not None:
                    restored_intrinsics.append(intrinsic)
            try:
                raw_depth = np.stack(restored_depth)
                confidence = np.stack(restored_confidence) if confidence is not None else None
                intrinsics = np.stack(restored_intrinsics) if intrinsics is not None else None
            except ValueError as error:
                raise ValueError(
                    f"Source images in {window['window_id']} have different restored sizes"
                ) from error
            depth_scale = fit.scale * similarity_scale
            if confidence is None:
                saved_confidence = np.empty((0,), dtype=np.float16)
            else:
                if confidence.shape != raw_depth.shape:
                    raise ValueError(f"DA3 confidence shape mismatch for {window['window_id']}")
                saved_confidence = confidence.astype(np.float16)
            if intrinsics is not None and (
                    intrinsics.shape != (len(query_indices), 3, 3)
                    or not np.isfinite(intrinsics).all()):
                raise ValueError(f"DA3 returned invalid intrinsics for {window['window_id']}")
            relative_depth_path = f"depth/{window['window_id']}_queries.npz"
            if write_depth_files:
                (output_dir / "depth").mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    output_dir / relative_depth_path,
                    names=np.asarray(window["query_names"]),
                    depth_da3=raw_depth.astype(np.float16),
                    depth_reference_units=(raw_depth * depth_scale).astype(np.float16),
                    confidence=saved_confidence,
                    confidence_available=np.asarray(confidence is not None),
                    intrinsics=(intrinsics if intrinsics is not None
                                else np.empty((0, 3, 3), dtype=np.float32)),
                )
                depth_files.append({"path": relative_depth_path, "query_names": window["query_names"], "depth_scale": depth_scale})
            for q_idx, name in enumerate(window["query_names"]):
                index = name_to_index[name]
                pose_in_anchor = fit.transform_c2w(raw_c2w[index])
                pose_in_reference = apply_similarity_c2w(pose_in_anchor, reference_similarity)
                if not write_depth_files:
                    in_memory_predictions[f"{window['window_id']}::{name}"] = {
                        "depth": (raw_depth[q_idx] * depth_scale).astype(np.float32),
                        "intrinsics": (np.asarray(intrinsics[q_idx], dtype=np.float64)
                                       if intrinsics is not None else None),
                        "confidence": (np.asarray(confidence[q_idx], dtype=np.float32)
                                       if confidence is not None else None),
                    }
                hypotheses_by_query[name].append({
                    "window_id": window["window_id"],
                    "status": "ALIGNED_HYPOTHESIS",
                    "camera_to_world_anchor": pose_in_anchor.tolist(),
                    "camera_to_world_reference": pose_in_reference.tolist(),
                    "intrinsics_da3": (np.asarray(prediction.intrinsics[index]).tolist()
                                       if prediction.intrinsics is not None else None),
                    "anchor_count": len(anchors),
                    "anchor_names": anchors,
                    "anchor_spread_fraction": spread_fraction,
                    "alignment_metrics": fit_metrics,
                    "depth_file": relative_depth_path,
                })
            window_record["depth_file"] = relative_depth_path
            window_record["da3_to_reference_depth_scale"] = depth_scale
        window_results.append(window_record)

    query_results = []
    for name in query_names:
        hypotheses = hypotheses_by_query[name]
        summary = _hypothesis_summary(hypotheses, position_consistency, orientation_consistency_deg)
        query_results.append({"image": name, **summary, "hypotheses": hypotheses})

    manifest = {
        "schema_version": 1,
        "stage": "isolated_pose_free_da3_windows",
        "model": DA3_REPO,
        "model_revision": model_revision,
        "model_weights_sha256": weights_sha256,
        "model_reused_from_phase2": model_reused,
        "license": "Apache-2.0",
        "anchor_workspace": str(anchor_workspace) if anchor_workspace else None,
        "anchor_manifest_sha256": sha256_file(anchor_manifest_path) if anchor_manifest_path else None,
        "anchor_sparse_file_sha256": ({
            name: sha256_file(anchor_workspace / "sparse" / "0" / name)
            for name in ("cameras.txt", "images.txt", "points3D.txt")
        } if anchor_workspace else {}),
        "alignment_file_sha256": alignment_hash,
        "alignment_scan": scan_name,
        "reference_similarity": reference_similarity,
        "source_image_sha256": {
            name: sha256_file(image_dir / name)
            for name in sorted({n for window in windows for n in window["image_names"]}, key=_order_key)
        },
        "query_names": query_names,
        "query_poses_read": False,
        "model_inference_extrinsics": None,
        "model_inference_intrinsics": None,
        "settings": {
            "window_size": window_size,
            "stride": stride,
            "minimum_anchors": 4,
            "minimum_anchor_spread_fraction": minimum_anchor_spread_fraction,
            "process_res": process_res,
            "device": target_device,
            "model_reused_from_phase2": model_reused,
            "source_intrinsics_supplied": source_intrinsics is not None,
            "position_consistency": position_consistency,
            "orientation_consistency_deg": orientation_consistency_deg,
            "center_queries": center_queries,
        },
        "windows": window_results,
        "depth_files": depth_files,
        "queries": query_results,
        "outputs_are_diagnostic_only": True,
        "elapsed_s": round(time.monotonic() - start_time, 3),
        "summary": {
            "windows": len(windows),
            "inference_calls": len(windows),
            "model_inference_elapsed_s": round(inference_elapsed_s, 6),
            "aligned_windows": sum(row["status"] == "ALIGNED" for row in window_results),
            "queries": len(query_names),
            "queries_with_hypothesis": sum(row["hypothesis_count"] > 0 for row in query_results),
            "consistent_multiwindow_queries": sum(row["status"] == "CONSISTENT_HYPOTHESES" for row in query_results),
            "ambiguous_multiwindow_queries": sum(row["status"] == "AMBIGUOUS" for row in query_results),
            "single_window_queries": sum(row["status"] == "SINGLE_HYPOTHESIS" for row in query_results),
        },
    }
    if write_depth_files:
        (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        manifest["_in_memory_predictions"] = in_memory_predictions
    return manifest


def run_posed_recovery_window(
    image_dir: Path,
    target_name: str,
    target_c2w_cv: np.ndarray,
    anchor_names: list[str],
    anchor_c2w_cv: dict[str, np.ndarray],
    anchor_depth_maps: dict[str, np.ndarray],
    source_intrinsics: np.ndarray,
    model: Any,
    *,
    process_res: int = 756,
    image_sizes: dict[str, tuple[int, int]] | None = None,
    inference_lock: Any | None = None,
) -> dict[str, Any]:
    """Run pose-conditioned 5-view DA3 inference for a target with a known/estimated pose."""
    ordered_names = [target_name, *anchor_names]
    paths = [image_dir / name for name in ordered_names]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Posed recovery images are missing: {missing[:5]}")

    c2w_batch = [np.asarray(target_c2w_cv, dtype=np.float64)] + [
        np.asarray(anchor_c2w_cv[name], dtype=np.float64) for name in anchor_names
    ]
    w2c_batch = np.stack([np.linalg.inv(p) for p in c2w_batch]).astype(np.float32)
    K_src = np.asarray(source_intrinsics, dtype=np.float32)
    K_batch = np.repeat(K_src[None], len(ordered_names), axis=0)

    inference_started = time.monotonic()
    with inference_lock if inference_lock is not None else nullcontext():
        prediction = model.inference(
            [str(path) for path in paths],
            extrinsics=w2c_batch,
            intrinsics=K_batch,
            align_to_input_ext_scale=True,
            process_res=process_res,
            process_res_method="upper_bound_resize",
            export_format="mini_npz",
        )
    inference_seconds = time.monotonic() - inference_started

    pred_depths = np.asarray(prediction.depth, dtype=np.float32)
    if pred_depths.ndim != 3 or len(pred_depths) != len(ordered_names):
        raise ValueError("DA3 posed recovery returned invalid depth shape")
    pred_confs = getattr(prediction, "conf", None)
    pred_confs = np.asarray(pred_confs, dtype=np.float32) if pred_confs is not None else None

    def _orig_size(name: str) -> tuple[int, int]:
        if image_sizes and name in image_sizes:
            return image_sizes[name]
        from PIL import Image
        with Image.open(image_dir / name) as im:
            return im.size

    # Fit shared batch scale directly against the 4 anchor accepted depth maps
    scale_ratios: list[np.ndarray] = []
    for idx_offset, a_name in enumerate(anchor_names, start=1):
        ref_d = anchor_depth_maps.get(a_name)
        if ref_d is None:
            continue
        ref_d = np.asarray(ref_d, dtype=np.float32)
        pred_a = pred_depths[idx_offset]
        if pred_a.shape != ref_d.shape:
            pred_a = cv2.resize(pred_a, (ref_d.shape[1], ref_d.shape[0]), interpolation=cv2.INTER_LINEAR)
        stride = 8 if min(ref_d.shape[:2]) >= 256 else max(1, min(ref_d.shape[:2]) // 16)
        min_valid = 64 if stride == 8 else 16
        min_keep = 32 if stride == 8 else 16
        sub_ref = ref_d[::stride, ::stride]
        sub_pred = pred_a[::stride, ::stride]
        valid = np.isfinite(sub_ref) & np.isfinite(sub_pred) & (sub_ref > 0.2) & (sub_pred > 0.1)
        if int(np.sum(valid)) >= min_valid:
            r = sub_ref[valid] / sub_pred[valid]
            r = r[(r > 0.2) & (r < 5.0)]
            if r.size >= min_keep:
                scale_ratios.append(r.astype(np.float64))

    batch_scale = 1.0
    anchor_scale_residual = None
    if scale_ratios:
        all_r = np.concatenate(scale_ratios)
        med = float(np.median(all_r))
        mad = float(np.median(np.abs(all_r - med)))
        inliers = all_r[np.abs(all_r - med) <= max(0.05, 3.0 * 1.4826 * mad)]
        batch_scale = float(np.median(inliers)) if inliers.size else med
        anchor_scale_residual = float(np.median(np.abs(all_r / max(batch_scale, 1e-6) - 1.0)))

    tgt_w, tgt_h = _orig_size(target_name)
    tgt_d = pred_depths[0]
    if tgt_d.shape != (tgt_h, tgt_w):
        tgt_d = cv2.resize(tgt_d, (tgt_w, tgt_h), interpolation=cv2.INTER_LINEAR)
    tgt_d = np.clip(tgt_d * batch_scale, 0.05, 50.0).astype(np.float32)

    tgt_c = pred_confs[0] if pred_confs is not None else None
    if tgt_c is not None and tgt_c.shape != (tgt_h, tgt_w):
        tgt_c = cv2.resize(tgt_c, (tgt_w, tgt_h), interpolation=cv2.INTER_LINEAR)

    return {
        "depth": tgt_d,
        "confidence": tgt_c.astype(np.float32) if tgt_c is not None else None,
        "intrinsics": np.asarray(source_intrinsics, dtype=np.float64),
        "batch_scale": batch_scale,
        "anchor_scale_residual": anchor_scale_residual,
        "model_inference_elapsed_s": inference_seconds,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor-workspace", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--query-names-json", type=Path, required=True)
    parser.add_argument("--alignment-file", type=Path, required=True)
    parser.add_argument("--scan", choices=["scan_5", "scan_0"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--process-res", type=int, default=756)
    parser.add_argument("--window-size", type=int, default=6)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--minimum-anchor-spread-fraction", type=float, default=0.015)
    args = parser.parse_args()
    names = json.loads(args.query_names_json.read_text(encoding="utf-8"))
    if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
        parser.error("query-names-json must contain a nonempty JSON array of image names")
    result = run_pose_free_windows(
        args.anchor_workspace, args.image_dir, names, args.alignment_file,
        args.scan, args.output_dir, process_res=args.process_res,
        window_size=args.window_size, stride=args.stride,
        minimum_anchor_spread_fraction=args.minimum_anchor_spread_fraction,
    )
    print(json.dumps({"output_dir": str(args.output_dir.resolve()), **result["summary"], "elapsed_s": result["elapsed_s"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
