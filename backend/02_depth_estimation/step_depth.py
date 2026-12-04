#!/usr/bin/env python3
"""Step 2 -- metric depth, normals, cleanup, and per-scan surfel initialization.

Input: one scene or independent ``scan_N/`` folders, each with ``images/`` and
``sparse/0/``; ARCore scenes also have ``transforms.json``. Output: each scene gets
``depth/`` alongside its inputs, containing depth/normal maps, validated poses,
alignment state, and ``points3D_depth.ply``. Visual inspection artifacts are
opt-in with ``--debug-output``.

Two coordinate conventions meet here, in opposite directions, and both are
load-bearing:

* **DA3 wants OpenCV world-to-camera** -- which is exactly how COLMAP stores
  poses, so they go through untouched (see ``colmap_poses_to_da3.py``).
* **SurfelCloudInitializer & TSDF want OpenGL/ARCore camera-to-world** -- unprojects
  OpenGL camera-local rays against ``kf.transform_matrix`` (c2w_gl = inv(w2c) @ flip_yz).

CLI Usage:
    # Full end-to-end pipeline:
    python 02_depth_estimation/step_depth.py [--workspace DIR]

    # Modular substeps:
    python 02_depth_estimation/step_depth.py --substep depth
    python 02_depth_estimation/step_depth.py --substep tsdf
    python 02_depth_estimation/step_depth.py --substep surfels
"""

from __future__ import annotations

import argparse
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import contextlib
from contextlib import contextmanager
import dataclasses
import gc
import hashlib
import importlib.metadata
import json
import os
import shutil
import sys
import threading
import time
from collections.abc import Sequence as SequenceABC
from pathlib import Path
from typing import Any

# PyTorch caches this flag at the first attention call, before the normals pass.
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import cv2
import numpy as np
import torch
from PIL import Image

_backend_dir = Path(__file__).resolve().parents[1]
if str(_backend_dir) not in sys.path:
    sys.path.insert(0, str(_backend_dir))
from Utilities.pipeline_paths import bootstrap

bootstrap()

from Utilities.pipeline_step import StepContext, is_done, update_pipeline_stats
from Utilities.scene_io import Scene, load_scene
from step_colmap import _image_files, discover_scenes
from colmap_diagnostics import parse_images_txt, parse_points3D_txt, parse_cameras_txt
from colmap_poses_to_da3 import build_da3_poses, validate_poses
from depth_priors import (
    ChunkTrackAligner,
    compute_surface_normals,
    cross_view_scale_outliers,
    DepthEstimationError,
    DepthPriorEstimator,
    GlobalDepthGraphOptimizer,
    anchor_depths_to_sparse_points,
    guided_filter_depth,
    extract_and_polish_normals,
    colorize_normals,
)
from local_depth_alignment import align_window_predictions
from frame_recovery_order import (
    dense_cloud_exclusion_reasons,
    natural_image_key,
    order_recovery_frames,
)
from initialization import SurfelCloudInitializer, filter_multiview_consistency
from clean_depth_maps import clean_all_depth_maps, clean_recovered_depth_maps
from regularize_planes import planes_of, diagnose_planes_quads
from tsdf_fusion import TSDFVolume

DEFAULT_WORKSPACE = _backend_dir / "current_scene"
MANIFEST_DIRNAME = "00_ingestion"

# interior walls the whole frame sits low. 0.5 throws away most of a bedroom;
# 0.01 keeps everything but unwritten pixels and lets downstream filters do the real culling.
MIN_CONF = 0.01
CHUNK_SIZE, OVERLAP = 6, 3
PROCESS_RES = 756  # High-quality DA3 test-time resolution (756x420, 2.25x token density)

# Surfel extraction configuration
VOXEL_DOWNSAMPLE_M = 0.015  # 1.5 cm voxels
TARGET_SURFELS = MAX_SURFELS = 450_000

# Boundary-floater filters (tuned hole-safe thresholds)
MAX_DEPTH_GRADIENT = 0.15
MAX_GRAZING_ANGLE_DEG = 85.0  # Hole-safe threshold: eliminates degenerate grazing rays (85 deg)


# A window prediction still off by more than this after its scale/shift fit to the COLMAP
# tracks is not a scale error but a wrong surface, and gets dropped instead of blended.
MAX_ALIGN_RESIDUAL_M = 0.08
# A frame may fit its COLMAP tracks and still be out of scale with every frame that
# overlaps it -- tracks are few and clustered, dense co-visible pixels are not. Healthy
# frames here sit inside +/-4%; the ghost-planting ones run 8-28% out.
MAX_CROSS_VIEW_SCALE_DEV = 0.08
ALIGNMENT_FILENAME = "depth_alignment.json"
PHASE2_MANIFEST_FILENAME = "phase2_manifest.json"
FRAME_RECOVERY_ORDER_FILENAME = "frame_recovery_order.json"
PHASE2_CACHE_SCHEMA = 1
PHASE2_ALGORITHM_VERSION = 5
DEPTH_MODEL_ID = "depth-anything/DA3-BASE"
MAX_RECOVERY_SCAN_WORKERS = 2
RECOVERY_PREVIEW_MAX_POINTS = 50_000
RECOVERY_PREVIEW_ALGORITHM_VERSION = 1
DA3_SOURCE_DIR = _backend_dir / "Utilities" / "third_party" / "depth_anything_3" / "src" / "depth_anything_3"

_FLIP_YZ = np.diag([1.0, -1.0, -1.0, 1.0])
PHASE2_TIMING_JSON = "phase2_timing_summary.json"
PHASE2_TIMING_MARKDOWN = "phase2_timing_summary.md"
PHASE2_SCAN_TIMING_JSON = "phase2_timing.json"
_PHASE2_TIMING_STAGES = (
    "scan_preparation",
    "cache_validation",
    "registered_depth",
    "window_alignment",
    "depth_cleaning_preview",
    "recovery_preview",
    "frame_recovery",
    "final_cloud_assembly",
    "normal_estimation",
    "scene_metadata",
)


def _write_phase2_timing_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


class _Phase2TimingRecorder:
    """Collect actual wall times and StepContext substep timers for one Phase-2 run."""

    def __init__(self, workspace: Path, substep: str, scenes: list[Path]):
        self.workspace = workspace
        self.substep = substep
        self.started = time.perf_counter()
        self.lock = threading.Lock()
        self.scan_started: dict[str, float] = {}
        self.scene_paths = {scene.name: scene for scene in scenes}
        self.records = {
            scene.name: {
                "scan": scene.name,
                "status": "pending",
                "stage_status": {stage: "not_run" for stage in _PHASE2_TIMING_STAGES},
                "stage_elapsed_s": {stage: 0.0 for stage in _PHASE2_TIMING_STAGES},
                "substep_elapsed_s": {},
                "frame_counts": {
                    "registered_input_frames": None,
                    "recovered_frames": None,
                    "final_ply_accepted_frames": None,
                },
            }
            for scene in scenes
        }

    def start_scan(self, scene: Path) -> None:
        with self.lock:
            self.scan_started.setdefault(scene.name, time.perf_counter())

    def record_context(self, scene: Path, stage: str, elapsed: float,
                       timers: dict[str, float], *, status: str = "complete") -> None:
        self.start_scan(scene)
        with self.lock:
            record = self.records[scene.name]
            record["_activity_finished_at"] = time.perf_counter()
            record["stage_elapsed_s"][stage] = round(
                record["stage_elapsed_s"].get(stage, 0.0) + elapsed, 4)
            record["stage_status"][stage] = status
            for name, duration in timers.items():
                key = f"{stage}.{name}"
                record["substep_elapsed_s"][key] = round(
                    record["substep_elapsed_s"].get(key, 0.0) + float(duration), 4)
                if name == "scene_size_and_floor_count":
                    record["stage_elapsed_s"]["scene_metadata"] = round(
                        record["stage_elapsed_s"]["scene_metadata"] + float(duration), 4)
                    record["stage_status"]["scene_metadata"] = "complete"

    def record_elapsed(self, scene: Path, stage: str, elapsed: float,
                       *, status: str = "complete") -> None:
        self.start_scan(scene)
        with self.lock:
            record = self.records[scene.name]
            record["_activity_finished_at"] = time.perf_counter()
            record["stage_elapsed_s"][stage] = round(
                record["stage_elapsed_s"].get(stage, 0.0) + elapsed, 4)
            record["stage_status"][stage] = status

    def record_detail(self, scene: Path, name: str, elapsed: float) -> None:
        with self.lock:
            record = self.records[scene.name]
            record["_activity_finished_at"] = time.perf_counter()
            record["substep_elapsed_s"][name] = round(
                record["substep_elapsed_s"].get(name, 0.0) + elapsed, 4)

    def set_stage_status(self, scene: Path, stage: str, status: str) -> None:
        with self.lock:
            record = self.records[scene.name]
            record["_activity_finished_at"] = time.perf_counter()
            record["stage_status"][stage] = status

    def set_frame_counts(self, scene: Path, *, registered_input_frames: int,
                         recovered_frames: int | None = None,
                         final_ply_accepted_frames: int | None = None) -> None:
        with self.lock:
            self.records[scene.name]["frame_counts"] = {
                "registered_input_frames": int(registered_input_frames),
                "recovered_frames": (None if recovered_frames is None else int(recovered_frames)),
                "final_ply_accepted_frames": (
                    None if final_ply_accepted_frames is None
                    else int(final_ply_accepted_frames)),
            }

    def finish_scan(self, scene: Path, status: str, frames: int = 0) -> None:
        self.start_scan(scene)
        with self.lock:
            record = self.records[scene.name]
            record["status"] = status
            record["frames"] = int(frames)
            if "wall_elapsed_s" not in record:
                ended = record.pop("_activity_finished_at", time.perf_counter())
                record["wall_elapsed_s"] = round(
                    ended - self.scan_started[scene.name], 4)

    def mark_cached(self, scene: Path) -> None:
        with self.lock:
            for stage in _PHASE2_TIMING_STAGES:
                if self.records[scene.name]["stage_status"][stage] == "not_run":
                    self.records[scene.name]["stage_status"][stage] = "cached"

    def write(self, *, status: str) -> dict[str, Any]:
        scene_elapsed = time.perf_counter() - self.started
        with self.lock:
            records = {name: dict(record) for name, record in self.records.items()}
        for name, record in records.items():
            activity_end = record.pop("_activity_finished_at", None)
            if "wall_elapsed_s" not in record:
                ended = activity_end if activity_end is not None else time.perf_counter()
                record["wall_elapsed_s"] = round(
                    ended - self.scan_started.get(name, self.started), 4)
        report = {
            "schema_version": 1,
            "stage": "phase2_depth_estimation",
            "requested_substep": self.substep,
            "status": status,
            "scene_elapsed_s": round(scene_elapsed, 4),
            "scan_wall_times_can_overlap": True,
            "scan_wall_elapsed_sum_s": round(sum(
                float(record["wall_elapsed_s"]) for record in records.values()), 4),
            "per_scan": records,
        }
        self.workspace.mkdir(parents=True, exist_ok=True)
        _write_phase2_timing_json(self.workspace / PHASE2_TIMING_JSON, report)
        for scene_name in self.records:
            scan_path = self.scene_paths[scene_name] / "depth" / PHASE2_SCAN_TIMING_JSON
            scan_path.parent.mkdir(parents=True, exist_ok=True)
            _write_phase2_timing_json(scan_path, {
                "schema_version": 1,
                "stage": "phase2_depth_estimation",
                "requested_substep": self.substep,
                "scene_elapsed_s": report["scene_elapsed_s"],
                **records[scene_name],
            })

        stage_columns = list(_PHASE2_TIMING_STAGES)
        lines = [
            "# Phase 02 timing summary", "",
            f"- Requested substep: `{self.substep}`",
            f"- Status: `{status}`",
            f"- Entire scene wall time: {report['scene_elapsed_s']:.3f}s",
            f"- Sum of scan wall times: {report['scan_wall_elapsed_sum_s']:.3f}s", "",
            "Scan wall times can overlap because Phase 2 overlaps inference and CPU work.", "",
        ]
        for name, record in records.items():
            lines.extend([
                f"## {name}", "",
                f"- Status: `{record['status']}`; scan wall time: "
                f"{record['wall_elapsed_s']:.3f}s; frames: {record.get('frames', 0)}",
                f"- Frame counts: {record['frame_counts']['registered_input_frames']} registered input, "
                f"{record['frame_counts']['recovered_frames']} recovered, "
                f"{record['frame_counts']['final_ply_accepted_frames']} accepted for final PLY",
                "", "| Substep | Elapsed | Status |", "|---|---:|---|",
            ])
            for stage in stage_columns:
                lines.append(
                    f"| `{stage}` | {record['stage_elapsed_s'].get(stage, 0.0):.3f}s "
                    f"| {record['stage_status'].get(stage, 'not_run')} |"
                )
            details = record.get("substep_elapsed_s", {})
            if details:
                lines.extend(["", "Detailed timers:", ""])
                lines.extend(f"- `{key}`: {value:.3f}s" for key, value in sorted(details.items()))
            lines.append("")
        (self.workspace / PHASE2_TIMING_MARKDOWN).write_text(
            "\n".join(lines), encoding="utf-8")

        print(f"\nPhase 02 timing summary ({self.substep}):")
        for name, record in records.items():
            print(f"  {name}: {record['status']}, total {record['wall_elapsed_s']:.3f}s")
            counts = record["frame_counts"]
            print("    Frames: "
                  f"{counts['registered_input_frames']} registered input, "
                  f"{counts['recovered_frames']} recovered, "
                  f"{counts['final_ply_accepted_frames']} accepted for final PLY")
            for stage in stage_columns:
                print(f"    {stage}: {record['stage_elapsed_s'].get(stage, 0.0):.3f}s "
                      f"({record['stage_status'].get(stage, 'not_run')})")
            for key, value in sorted(record.get("substep_elapsed_s", {}).items()):
                print(f"      {key}: {value:.3f}s")
        print(f"  Entire scene: {report['scene_elapsed_s']:.3f}s")
        return report


@contextmanager
def _phase2_scan_context(recorder: _Phase2TimingRecorder | None, scene: Path, stage: str):
    started = time.perf_counter()
    ctx = StepContext("depth", scene, write_artifacts=False)
    if recorder is not None:
        recorder.start_scan(scene)
    try:
        with ctx:
            yield ctx
    except Exception:
        if recorder is not None:
            recorder.record_context(
                scene, stage, time.perf_counter() - started, ctx.timings, status="failed")
        raise
    finally:
        if recorder is not None and sys.exc_info()[0] is None:
            recorder.record_context(scene, stage, time.perf_counter() - started, ctx.timings)


def _colorize_depth(dmap: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Depth in meters -> RGB, fixed (vmin, vmax) so color is comparable across frames."""
    norm = np.clip((dmap - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    gray_u8 = (norm * 255.0).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(gray_u8, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)


def _read_image_rgb(p: Path) -> np.ndarray:
    bgr = cv2.imread(str(p))
    if bgr is not None:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"))


class _LazyImages(SequenceABC):
    """Images decoded on access with an LRU cache and background prefetching for GPU pipelines."""

    def __init__(self, paths: list[Path], cache_size: int = 64):
        self._paths = paths
        self._cache_size = cache_size
        self._cache: dict[int, np.ndarray] = {}
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._paths)

    def prefetch(self, indices: SequenceABC[int]) -> None:
        """Preload and decode a list of image indices in background threads."""
        with self._lock:
            missing = [i for i in indices if 0 <= i < len(self._paths) and i not in self._cache]
        if not missing:
            return
        for i in missing:
            arr = _read_image_rgb(self._paths[i])
            with self._lock:
                if len(self._cache) >= self._cache_size:
                    oldest = next(iter(self._cache))
                    del self._cache[oldest]
                self._cache[i] = arr

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]
        with self._lock:
            if idx in self._cache:
                return self._cache[idx]
        arr = _read_image_rgb(self._paths[idx])
        with self._lock:
            if len(self._cache) >= self._cache_size:
                oldest = next(iter(self._cache))
                del self._cache[oldest]
            self._cache[idx] = arr
        return arr


class _DiskNormalCache(SequenceABC):
    """Thread-safe bounded LRU cache over persisted per-frame surface normal .npy files."""

    is_lazy_cache = True

    def __init__(self, cache_dir: Path, pose_names: SequenceABC[str], cache_size: int = 64):
        self._paths = [cache_dir / f"{Path(name).stem}.npy" for name in pose_names]
        self._cache_size = max(1, int(cache_size))
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._paths)

    def has_frame(self, idx: int) -> bool:
        return 0 <= idx < len(self._paths) and self._paths[idx].is_file()

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]
        if not (0 <= idx < len(self._paths)):
            raise IndexError(idx)
        with self._lock:
            cached = self._cache.get(idx)
            if cached is not None:
                self._cache.move_to_end(idx)
                return cached
        path = self._paths[idx]
        if not path.is_file():
            return None
        arr = np.load(path, allow_pickle=False)
        with self._lock:
            existing = self._cache.get(idx)
            if existing is not None:
                self._cache.move_to_end(idx)
                return existing
            while len(self._cache) >= self._cache_size:
                self._cache.popitem(last=False)
            self._cache[idx] = arr
        return arr

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


def _get_vram_info() -> dict[str, float]:
    import torch
    if torch.cuda.is_available():
        alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
        res_gb = torch.cuda.memory_reserved() / (1024 ** 3)
        max_alloc_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        return {
            "alloc_gb": round(alloc_gb, 3),
            "reserved_gb": round(res_gb, 3),
            "peak_gb": round(max_alloc_gb, 3),
        }
    return {}


def _scene_manifest(workspace: Path):
    """Load scene metadata or derive it from a compatible direct-COLMAP model."""
    if (workspace / "transforms.json").is_file():
        return load_scene(workspace, images_root=workspace)
    transforms_path = workspace / MANIFEST_DIRNAME / "transforms.json"
    if transforms_path.is_file():
        return load_scene(workspace / MANIFEST_DIRNAME, images_root=workspace)

    result_path = workspace / "ingestion_results.json"
    if result_path.is_file():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("source_format") == "colmap":
            return _scene_from_colmap(workspace)
    return load_scene(workspace / MANIFEST_DIRNAME, images_root=workspace)


def _scene_from_colmap(workspace: Path) -> Scene:
    """Build the shared pinhole scene view Phase 2 needs for direct-COLMAP input."""
    sparse_dir = workspace / "sparse" / "0"
    camera_records = parse_cameras_txt(sparse_dir / "cameras.txt")
    image_records = parse_images_txt(sparse_dir / "images.txt")
    by_name = {}
    for image in image_records.values():
        name = Path(image["name"]).name
        if name in by_name:
            raise ValueError(f"COLMAP model contains duplicate image basename: {name}")
        by_name[name] = image
    if not by_name:
        raise ValueError(f"COLMAP model contains no registered images: {sparse_dir / 'images.txt'}")

    calibrations = []
    for image in by_name.values():
        camera_id = image["camera_id"]
        camera = camera_records.get(camera_id)
        if camera is None:
            raise ValueError(f"COLMAP image references missing camera {camera_id}")
        model = camera["model"]
        params = np.asarray(camera["params"], dtype=np.float64)
        if model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"}:
            if len(params) < 3:
                raise ValueError(f"Invalid {model} camera parameters in {sparse_dir / 'cameras.txt'}")
            fx = fy = float(params[0])
            cx, cy = map(float, params[1:3])
            distortion = params[3:]
        elif model in {"PINHOLE", "OPENCV", "FULL_OPENCV"}:
            if len(params) < 4:
                raise ValueError(f"Invalid {model} camera parameters in {sparse_dir / 'cameras.txt'}")
            fx, fy, cx, cy = map(float, params[:4])
            distortion = params[4:]
        else:
            raise ValueError(
                f"Phase 2 direct-COLMAP input requires an undistorted pinhole camera; "
                f"unsupported {model} camera in {sparse_dir / 'cameras.txt'}"
            )
        if (not np.isfinite(params).all() or fx <= 0 or fy <= 0
                or not np.allclose(distortion, 0.0, atol=1e-8, rtol=0.0)):
            raise ValueError(
                f"Phase 2 direct-COLMAP input requires finite, zero-distortion pinhole "
                f"calibration; camera {camera_id} is incompatible"
            )
        calibrations.append((camera["width"], camera["height"], fx, fy, cx, cy))

    reference = np.asarray(calibrations[0], dtype=np.float64)
    if any(not np.allclose(reference, np.asarray(value), rtol=1e-7, atol=1e-7)
           for value in calibrations[1:]):
        raise ValueError(
            "Phase 2 direct-COLMAP input requires one shared camera calibration; "
            "the model contains cameras with different image sizes or intrinsics"
        )
    width, height, fx, fy, cx, cy = reference
    names = sorted(by_name, key=natural_image_key)
    frames = []
    for index, name in enumerate(names):
        image = by_name[name]
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = image["R_c2w"] @ _FLIP_YZ[:3, :3]
        c2w[:3, 3] = image["t_c2w"]
        frames.append({
            "file_path": f"images/{name}", "timestamp_ns": index,
            "fl_x": float(fx), "fl_y": float(fy),
            "cx": float(cx), "cy": float(cy),
            "transform_matrix": c2w.tolist(),
        })
    header = {
        "schema_version": "1.0.0", "camera_model": "OPENCV",
        "fl_x": float(fx), "fl_y": float(fy), "cx": float(cx), "cy": float(cy),
        "w": int(width), "h": int(height),
        "camera_angle_x": 2.0 * float(np.arctan(width / (2.0 * fx))),
        "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
    }
    return Scene(directory=workspace, header=header, frames=frames, images_root=workspace)


def _registered_image_paths(workspace: Path, pose_names: list[str]) -> list[Path]:
    image_paths = {path.name: path for path in _image_files(workspace / "images")}
    missing = [name for name in pose_names if name not in image_paths]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} registered image file(s) are missing, e.g. {missing[:5]}"
        )
    return [image_paths[name] for name in pose_names]


def _recovered_frame_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Return accepted recovery additions, excluding already-registered frames."""
    return [
        row for row in report.get("frames", [])
        if row.get("recovery_status") == "recovered" and row.get("dense_cloud_eligible")
    ]


def _load_recovered_frame_sidecars(
    workspace: Path,
    recovery_manifest: Path | None,
    *,
    expected_intrinsics: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Load only pose and depth pairs explicitly accepted for dense fusion."""
    if recovery_manifest is None or not recovery_manifest.is_file():
        return []
    report = json.loads(recovery_manifest.read_text(encoding="utf-8"))
    if report.get("complete") is not True:
        raise ValueError(f"Recovery manifest is incomplete: {recovery_manifest}")
    depth_dir = (workspace / "depth").resolve()
    recovered = []
    names = set()
    for row in _recovered_frame_rows(report):
        name = Path(row["image_name"]).name
        if name in names:
            raise ValueError(f"Recovery manifest contains duplicate frame {name}")
        names.add(name)
        sidecar_path = (depth_dir / row["recovered_data"]).resolve()
        if not sidecar_path.is_relative_to(depth_dir):
            raise ValueError(f"Recovered sidecar path escapes depth directory: {sidecar_path}")
        with np.load(sidecar_path, allow_pickle=False) as data:
            stored_name = str(data["image_name"].item())
            c2w_cv = np.asarray(data["camera_to_world_cv"], dtype=np.float64)
            K = np.asarray(data["intrinsics"], dtype=np.float64)
            depth = np.asarray(data["depth"], dtype=np.float32)
            cleaned_flag = bool(data["cleaned"].item()) if "cleaned" in data.files else False
            available = bool(data["confidence_available"].item())
            confidence = (np.asarray(data["confidence"], dtype=np.float32)
                          if available else None)
        if stored_name != name:
            raise ValueError(f"Recovered sidecar name mismatch: {sidecar_path}")
        if c2w_cv.shape != (4, 4) or not np.isfinite(c2w_cv).all():
            raise ValueError(f"Recovered frame {name} has invalid camera pose")
        if (not np.allclose(c2w_cv[3], [0, 0, 0, 1], atol=1e-6)
                or not np.allclose(c2w_cv[:3, :3].T @ c2w_cv[:3, :3], np.eye(3), atol=1e-3)
                or np.linalg.det(c2w_cv[:3, :3]) <= 0):
            raise ValueError(f"Recovered frame {name} pose is not rigid")
        if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
            raise ValueError(f"Recovered frame {name} has invalid intrinsics")
        if expected_intrinsics is not None and not np.allclose(K, expected_intrinsics, rtol=0.01, atol=1.0):
            raise ValueError(f"Recovered frame {name} intrinsics differ from scan calibration")
        if depth.ndim != 2 or not np.isfinite(depth).all() or np.any(depth < 0) or (
            not cleaned_flag and np.any(depth <= 0)
        ) or not np.any(depth > 0):
            raise ValueError(f"Recovered frame {name} has invalid depth")
        if confidence is not None and (confidence.shape != depth.shape or not np.isfinite(confidence).all()):
            raise ValueError(f"Recovered frame {name} has invalid confidence")
        image_path = workspace / "images" / name
        if not image_path.is_file():
            raise FileNotFoundError(f"Recovered frame source image missing: {image_path}")
        recovered.append({"name": name, "path": sidecar_path, "image_path": image_path,
                          "camera_to_world_cv": c2w_cv, "intrinsics": K,
                          "depth": depth, "confidence": confidence})
    return recovered


def _recovered_keyframe(name: str, image_path: Path, c2w_gl: np.ndarray, K: np.ndarray):
    from package_loader import Keyframe

    return Keyframe(
        file_path=f"images/{name}",
        fl_x=float(K[0, 0]), fl_y=float(K[1, 1]),
        cx=float(K[0, 2]), cy=float(K[1, 2]),
        transform_matrix=np.asarray(c2w_gl, dtype=np.float64),
        image_loader=lambda path=image_path: Image.open(path).convert("RGB"),
    )


def _load_registered_pose_inputs(workspace: Path):
    """Return scene, registered image names, COLMAP W2C poses, and intrinsics.

    The image manifest may also list unregistered source frames. They stay available
    for recovery, but only images present in the Phase-1 COLMAP model enter Phase 2.
    Every registered model image must have metadata and an image file.
    """
    scene = _scene_manifest(workspace)
    sparse_dir = workspace / "sparse" / "0"
    image_model = sparse_dir / "images.txt"
    if not image_model.is_file():
        raise FileNotFoundError(f"COLMAP image model missing: {image_model}")
    model_names = {Path(name).name for name in parse_images_txt(image_model)}
    if not model_names:
        raise ValueError(f"COLMAP model contains no registered images: {image_model}")

    manifest_names = [Path(frame["file_path"]).name for frame in scene.frames]
    if len(manifest_names) != len(set(manifest_names)):
        raise ValueError("Phase-2 frame manifest contains duplicate image basenames")
    if len({Path(name).stem for name in manifest_names}) != len(manifest_names):
        raise ValueError("Phase-2 image basenames must have unique stems for per-frame map files")
    manifest_set = set(manifest_names)
    image_names = {path.name for path in _image_files(workspace / "images")}
    missing_metadata = sorted(model_names - manifest_set)
    if missing_metadata:
        raise ValueError(
            f"{len(missing_metadata)} COLMAP-registered image(s) have no frame metadata, "
            f"e.g. {missing_metadata[:5]}"
        )
    pose_names = [name for name in manifest_names if name in model_names]
    if not pose_names:
        raise ValueError("No COLMAP-registered image has a matching Phase-2 frame record")
    missing_images = sorted(model_names - image_names)
    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} COLMAP-registered image file(s) are missing, e.g. {missing_images[:5]}"
        )
    _registered_image_paths(workspace, pose_names)

    by_name = {Path(frame["file_path"]).name: np.asarray(frame["transform_matrix"])
               for frame in scene.frames}
    w2c, k_mats, built_names = build_da3_poses(sparse_dir, pose_names)
    if built_names != pose_names:
        raise RuntimeError("COLMAP pose builder changed the registered image ordering")
    centres = np.asarray([by_name[name][:3, 3] for name in pose_names], dtype=np.float64)
    stats = validate_poses(w2c, centres)
    if not np.isfinite(k_mats).all() or np.any(k_mats[:, 0, 0] <= 0) or np.any(k_mats[:, 1, 1] <= 0):
        raise ValueError("COLMAP produced non-finite or non-positive camera intrinsics")
    return scene, pose_names, w2c, k_mats, stats, sorted(image_names - model_names)


def _validate_depth_outputs(depth_maps: list[np.ndarray], images: _LazyImages,
                            pose_names: list[str], *, allow_zero: bool = False) -> list[np.ndarray]:
    if len(depth_maps) != len(pose_names):
        raise DepthEstimationError(
            f"DA3 returned {len(depth_maps)} depth maps for {len(pose_names)} registered images"
        )
    validated = []
    for index, (name, depth) in enumerate(zip(pose_names, depth_maps)):
        depth = np.asarray(depth, dtype=np.float32)
        expected_shape = images[index].shape[:2]
        if depth.shape != expected_shape:
            raise DepthEstimationError(
                f"DA3 returned {depth.shape} depth for {name}; expected {expected_shape}"
            )
        invalid_sign = np.any(depth < 0) if allow_zero else np.any(depth <= 0)
        if not np.isfinite(depth).all() or invalid_sign:
            raise DepthEstimationError(
                f"Depth processing returned non-finite or invalid-sign values for {name} "
                f"(finite={np.isfinite(depth).all()}, allows_zero={allow_zero})"
            )
        validated.append(depth)
    return validated


def _validate_normal_outputs(normal_maps: list[np.ndarray], images: _LazyImages,
                              pose_names: list[str]) -> list[np.ndarray]:
    if len(normal_maps) != len(pose_names):
        raise RuntimeError(
            f"Normal estimator returned {len(normal_maps)} maps for {len(pose_names)} registered images"
        )
    validated = []
    for index, (name, normal) in enumerate(zip(pose_names, normal_maps)):
        normal = np.asarray(normal, dtype=np.float32)
        expected_shape = (*images[index].shape[:2], 3)
        if normal.shape != expected_shape or not np.isfinite(normal).all():
            raise RuntimeError(
                f"Normal estimator returned invalid map for {name}: "
                f"shape={normal.shape}, expected={expected_shape}, finite={np.isfinite(normal).all()}"
            )
        validated.append(normal)
    return validated


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _cached_da3_revision(model_id: str = DEPTH_MODEL_ID) -> str | None:
    """Return the exact Hugging Face snapshot selected by the cached `main` ref."""
    return _cached_hf_revision(model_id)


def _cached_hf_revision(model_id: str) -> str | None:
    if "/" not in model_id:
        return None
    if os.environ.get("HF_HUB_CACHE"):
        cache_root = Path(os.environ["HF_HUB_CACHE"])
    elif os.environ.get("HF_HOME"):
        cache_root = Path(os.environ["HF_HOME"]) / "hub"
    else:
        xdg = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        cache_root = xdg / "huggingface" / "hub"
    repo_dir = cache_root / f"models--{model_id.replace('/', '--')}"
    try:
        revision = (repo_dir / "refs" / "main").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return revision or None


def _cached_stablenormal_revision() -> str:
    # StableNormal_turbo loads only this YOSO checkpoint. The diffusion
    # checkpoint is used by the full StableNormal pipeline, not the Turbo
    # inference path used here. Its Python loader is hashed separately below.
    return _cached_hf_revision("Stable-X/yoso-normal-v0-3") or "unresolved"


def _phase2_code_identity() -> dict[str, str]:
    source_files = [
        Path(__file__),
        Path(__file__).with_name("depth_priors.py"),
        Path(__file__).with_name("clean_depth_maps.py"),
        Path(__file__).with_name("initialization.py"),
        Path(__file__).with_name("regularize_planes.py"),
        Path(__file__).with_name("tsdf_fusion.py"),
        Path(__file__).with_name("stable_normal.py"),
        Path(__file__).with_name("local_depth_alignment.py"),
        _backend_dir / "01_poses_refinment" / "step_colmap.py",
        _backend_dir / "02_depth_estimation" / "colmap_poses_to_da3.py",
    ]
    source_hashes = {path.name: _sha256_file(path) for path in source_files if path.is_file()}
    if DA3_SOURCE_DIR.is_dir():
        digest = hashlib.sha256()
        for path in sorted(DA3_SOURCE_DIR.rglob("*.py")):
            digest.update(path.relative_to(DA3_SOURCE_DIR).as_posix().encode())
            digest.update(_sha256_file(path).encode())
        source_hashes["vendored_da3"] = digest.hexdigest()
    stable_normal_repo = Path(torch.hub.get_dir()) / "Stable-X_StableNormal_main"
    if stable_normal_repo.is_dir():
        digest = hashlib.sha256()
        for path in sorted(stable_normal_repo.rglob("*.py")):
            digest.update(path.relative_to(stable_normal_repo).as_posix().encode())
            digest.update(_sha256_file(path).encode())
        source_hashes["stable_normal_hub"] = digest.hexdigest()
    return source_hashes


def _phase2_run_signature(
    workspace: Path,
    pose_names: list[str],
    w2c: np.ndarray,
    k_mats: np.ndarray,
    settings: dict[str, Any],
    model_revision: str | None = None,
) -> str:
    """Hash all inputs that can change registered-frame depth and cloud outputs."""
    image_paths = _registered_image_paths(workspace, pose_names)
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(image_paths)))) as pool:
        image_hashes = list(pool.map(_sha256_file, image_paths))
    sparse_dir = workspace / "sparse" / "0"
    sparse_hashes = {}
    for name in ("cameras.txt", "images.txt", "points3D.txt"):
        path = sparse_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Required COLMAP model text is missing: {path}")
        sparse_hashes[name] = _sha256_file(path)
    try:
        da3_package_version = importlib.metadata.version("depth-anything-3")
    except importlib.metadata.PackageNotFoundError:
        da3_package_version = "vendored"
    model_revision = model_revision or _cached_da3_revision()
    payload = {
        "cache_schema": PHASE2_CACHE_SCHEMA,
        "algorithm_version": PHASE2_ALGORITHM_VERSION,
        "model_id": DEPTH_MODEL_ID,
        "model_revision": model_revision or "unresolved",
        "normal_model_revision": (
            _cached_stablenormal_revision()
            if settings.get("normal_model", "stablenormal") == "stablenormal"
            else "not-used"
        ),
        "model_package_version": da3_package_version,
        "runtime_versions": {
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
        },
        "pipeline_code": _phase2_code_identity(),
        "settings": settings,
        "image_names": pose_names,
        "image_sha256": image_hashes,
        "sparse_sha256": sparse_hashes,
        "w2c_sha256": hashlib.sha256(np.ascontiguousarray(w2c).tobytes()).hexdigest(),
        "intrinsics_sha256": hashlib.sha256(np.ascontiguousarray(k_mats).tobytes()).hexdigest(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _read_phase2_manifest(depth_dir: Path) -> dict[str, Any]:
    try:
        value = json.loads((depth_dir / PHASE2_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _update_phase2_manifest(depth_dir: Path, signature: str, **fields: Any) -> None:
    depth_dir.mkdir(parents=True, exist_ok=True)
    manifest = _read_phase2_manifest(depth_dir)
    if (manifest.get("cache_schema") != PHASE2_CACHE_SCHEMA
            or manifest.get("run_signature") != signature):
        manifest = {"cache_schema": PHASE2_CACHE_SCHEMA, "run_signature": signature}
    manifest.update(fields)
    target = depth_dir / PHASE2_MANIFEST_FILENAME
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(target)


def _has_frame_maps(directory: Path, pose_names: list[str], expected_ndim: int = 2) -> bool:
    if not directory.is_dir():
        return False
    for name in pose_names:
        path = directory / f"{Path(name).stem}.npy"
        try:
            array = np.load(path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError):
            return False
        if array.ndim != expected_ndim or array.size == 0:
            return False
        if expected_ndim == 3 and array.shape[-1] != 3:
            return False
    return True


def _phase2_cache_state(workspace: Path, pose_names: list[str], signature: str) -> dict[str, bool]:
    depth_dir = workspace / "depth"
    manifest = _read_phase2_manifest(depth_dir)
    rejected_names = manifest.get("depth_rejected_image_names")
    rejected_dir = workspace / "depth_rejected_frames"
    rejected_files_current = (
        manifest.get("local_alignment_complete") is True
        and isinstance(rejected_names, list)
        and all(isinstance(name, str) for name in rejected_names)
        and len(rejected_names) == len(set(rejected_names))
        and set(rejected_names).issubset(pose_names)
        and {path.name for path in _image_files(rejected_dir)} == set(rejected_names)
    ) if rejected_dir.is_dir() else False
    same_inputs = (manifest.get("cache_schema") == PHASE2_CACHE_SCHEMA
                   and manifest.get("run_signature") == signature
                   and isinstance(manifest.get("model_revision"), str)
                   and manifest.get("model_revision") not in {"", "unresolved"}
                   and isinstance(manifest.get("normal_model_revision"), str)
                   and manifest.get("normal_model_revision") not in {"", "unresolved"}
                   and manifest.get("image_names") == pose_names
                   and rejected_files_current)
    return {
        "raw": bool(same_inputs and manifest.get("raw_complete") is True
                    and (depth_dir / ALIGNMENT_FILENAME).is_file()
                    and _has_frame_maps(depth_dir / "_raw_depth_maps", pose_names)),
        "clean": bool(same_inputs and manifest.get("clean_complete") is True
                      and _has_frame_maps(depth_dir / "depth_maps", pose_names)),
        "normals": bool(same_inputs and manifest.get("normal_complete") is True
                        and _has_frame_maps(depth_dir / "normal_maps", pose_names, expected_ndim=3)),
        "cloud": bool(same_inputs and manifest.get("cloud_complete") is True
                      and (depth_dir / "points3D_depth.ply").is_file()),
    }


def _discover_scene_workspaces(workspace: Path) -> list[Path]:
    """Return ingestion scans, or one legacy scene workspace."""
    try:
        return [scene_dir for scene_dir, _ in discover_scenes(workspace)]
    except FileNotFoundError:
        if ((workspace / "transforms.json").is_file()
                or (workspace / MANIFEST_DIRNAME / "transforms.json").is_file()):
            return [workspace]
        raise


def _scene_outputs(scene: Path, substep: str) -> list[Path]:
    depth_dir = scene / "depth"
    if substep == "depth":
        return [depth_dir / PHASE2_SCAN_TIMING_JSON,
                depth_dir / "poses_da3.npz", depth_dir / "_raw_depth_maps",
                depth_dir / ALIGNMENT_FILENAME, depth_dir / PHASE2_MANIFEST_FILENAME,
                scene / "depth_rejected_frames"]
    outputs = [depth_dir / PHASE2_SCAN_TIMING_JSON,
               depth_dir / "poses_da3.npz", depth_dir / "depth_maps",
               depth_dir / PHASE2_MANIFEST_FILENAME, scene / "depth_rejected_frames"]
    if substep == "all":
        outputs.append(depth_dir / "normal_maps")
    if substep in ("all", "surfels", "tsdf"):
        outputs.append(depth_dir / "points3D_depth.ply")
    return outputs


def _scan_frame_recovery_order(scene: Path, *, enable_tsdf: bool = False) -> dict:
    """Build one scan's metadata-only recovery priority list."""
    image_names = [path.name for path in _image_files(scene / "images")]
    image_model = scene / "sparse" / "0" / "images.txt"
    if not image_model.is_file():
        raise FileNotFoundError(f"COLMAP image model missing: {image_model}")
    registered_names = {Path(name).name for name in parse_images_txt(image_model)}

    alignment_path = scene / "depth" / ALIGNMENT_FILENAME
    if not alignment_path.is_file():
        raise FileNotFoundError(f"Depth alignment report missing: {alignment_path}")
    alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
    depth_rejected = alignment.get("depth_rejected", [])
    if not isinstance(depth_rejected, list) or any(not isinstance(name, str) for name in depth_rejected):
        raise ValueError(f"Invalid depth_rejected list in {alignment_path}")
    if len(depth_rejected) != len(set(depth_rejected)):
        raise ValueError(f"Duplicate depth_rejected frame in {alignment_path}")

    unreliable = alignment.get("unreliable", [])
    if not isinstance(unreliable, list) or any(not isinstance(name, str) for name in unreliable):
        raise ValueError(f"Invalid unreliable frame list in {alignment_path}")
    if len(unreliable) != len(set(unreliable)):
        raise ValueError(f"Duplicate unreliable frame in {alignment_path}")
    if not set(unreliable).issubset(registered_names):
        raise ValueError(f"Alignment report contains unknown unreliable frames: {alignment_path}")

    scale_outliers = set(alignment.get("scale_outliers", []))
    unalignable = (
        set(alignment.get("unalignable", []))
        if "unalignable" in alignment
        else (set(unreliable) - scale_outliers)
    )
    upward_candidates = unalignable - scale_outliers
    upward_frames = set()
    # Match the cloud path: surfels exclude scale outliers unconditionally and
    # only exempt genuinely steep upward views (>40 deg) lacking COLMAP tracks.
    if not enable_tsdf and upward_candidates:
        poses_path = scene / "depth" / "poses_da3.npz"
        with np.load(poses_path, allow_pickle=True) as pose_data:
            pose_names = [str(name) for name in pose_data["names"]]
            w2c = np.asarray(pose_data["w2c"], dtype=np.float64)
        if len(pose_names) != len(set(pose_names)) or set(pose_names) != registered_names:
            raise ValueError(f"DA3 poses do not match registered COLMAP images: {poses_path}")
        c2w_gl = np.linalg.inv(w2c) @ _FLIP_YZ
        upward_frames = {
            name for index, name in enumerate(pose_names)
            if name in upward_candidates and -c2w_gl[index, 1, 2] > np.sin(np.radians(40.0))
        }

    exclusion_reasons = dense_cloud_exclusion_reasons(
        registered_names, depth_rejected, unreliable, upward_frames,
        enable_tsdf=enable_tsdf,
    )
    cloud_rejected = set(exclusion_reasons)
    ordered = order_recovery_frames(image_names, registered_names, cloud_rejected)
    for frame in ordered:
        if frame["status"] == "depth_rejected":
            frame["exclusion_reason"] = exclusion_reasons[frame["image_name"]]
    return {
        "scan": scene.name,
        "source_image_count": len(image_names),
        "registered_frame_count": len(registered_names),
        "depth_accepted_frame_count": len(registered_names) - len(cloud_rejected),
        "depth_rejected_frame_count": len(cloud_rejected),
        "local_alignment_rejected_frame_count": len(set(depth_rejected)),
        "surfel_unreliable_excluded_frame_count": len(cloud_rejected - set(depth_rejected)),
        "colmap_unregistered_frame_count": len(set(image_names) - registered_names),
        "candidate_frame_count": len(ordered),
        "ordered_frames": ordered,
    }


def _phase2_frame_counts(scene: Path, registered_input_frames: int,
                         *, enable_tsdf: bool = False) -> dict[str, int | None]:
    """Summarize registered, recovered, and final-cloud-eligible frames for a scan."""
    try:
        order = _scan_frame_recovery_order(scene, enable_tsdf=enable_tsdf)
    except (OSError, ValueError, KeyError, TypeError):
        return {
            "registered_input_frames": registered_input_frames,
            "recovered_frames": None,
            "final_ply_accepted_frames": None,
        }

    recovery_report = None
    active_path = scene / "depth" / "frame_recovery_active.json"
    if active_path.is_file():
        try:
            active = json.loads(active_path.read_text(encoding="utf-8"))
            report_path = (scene / "depth" / active["manifest"]).resolve()
            if report_path.is_relative_to((scene / "depth").resolve()) and report_path.is_file():
                recovery_report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, KeyError, TypeError):
            recovery_report = None

    recovery_statuses = (recovery_report or {}).get("recovery_status_counts", {})
    recovered = int(recovery_statuses.get("recovered", 0))
    cloud = (recovery_report or {}).get("cloud_assembly", {})
    recovered_in_cloud = (int(cloud.get("recovered_frame_count", 0))
                          if cloud.get("complete") is True else 0)
    return {
        "registered_input_frames": registered_input_frames,
        "recovered_frames": recovered,
        "final_ply_accepted_frames": (
            int(order.get("depth_accepted_frame_count", 0)) + recovered_in_cloud),
    }


def _recovery_candidate_count(frame_order: dict[str, Any]) -> int:
    """Read the internal and serialized names used for the candidate total."""
    return int(frame_order.get("candidate_frame_count", frame_order.get("candidate_count", 0)))


def _write_frame_recovery_order(
    workspace: Path,
    scenes: list[Path],
    *,
    enable_tsdf: bool = False,
    scan_records: dict[Path, dict] | None = None,
) -> Path:
    """Write the ordered unregistered and dense-cloud-excluded frames."""
    records = scan_records or {}
    ordered_scans = [
        records[scene] if scene in records else _scan_frame_recovery_order(
            scene, enable_tsdf=enable_tsdf)
        for scene in sorted(scenes, key=lambda path: natural_image_key(path.name))
    ]

    document = {
        "schema_version": 1,
        "policy": {
            "sequence_order": "natural filename order within each scan",
            "neighbor_distances": [1, 2, 3],
            "neighbor_priority": ["depth_accepted", "depth_rejected", "colmap_unregistered"],
            "comparison": (
                "compare each distance in order; maximize accepted then rejected neighbor counts, "
                "then minimize unregistered-neighbor count"
            ),
            "sequence_edges": "missing neighbors are ignored",
            "tie_break": "lowest final numeric group in the filename stem, then natural filename order",
            "dense_cloud_exclusion": (
                "TSDF omits local depth rejections; surfels also omit non-upward unreliable frames"
            ),
        },
        "scans": ordered_scans,
    }
    target = workspace / FRAME_RECOVERY_ORDER_FILENAME
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(target)
    return target


def _recovery_cache_current(
    scene: Path, model_revision: str | None, *, enable_tsdf: bool = False,
) -> bool:
    """Check whether excluded-frame recovery and its optional cloud rebuild are current."""
    frame_order = _scan_frame_recovery_order(scene, enable_tsdf=enable_tsdf)
    if not _recovery_candidate_count(frame_order):
        active_path = scene / "depth" / "frame_recovery_active.json"
        if active_path.is_file():
            try:
                active = json.loads(active_path.read_text(encoding="utf-8"))
                manifest_path = (scene / "depth" / active["manifest"]).resolve()
                if not manifest_path.is_relative_to((scene / "depth").resolve()):
                    return False
                report = json.loads(manifest_path.read_text(encoding="utf-8"))
                if any(row.get("recovery_status") not in {None, "original_accepted"}
                       for row in report.get("frames", [])):
                    return False
            except (OSError, ValueError, KeyError, TypeError):
                return False
        return True
    depth_dir = scene / "depth"
    active_path = depth_dir / "frame_recovery_active.json"
    if not active_path.is_file():
        return False
    try:
        active = json.loads(active_path.read_text(encoding="utf-8"))
        manifest_path = (depth_dir / active["manifest"]).resolve()
        if not manifest_path.is_relative_to(depth_dir.resolve()) or not manifest_path.is_file():
            return False
        report = json.loads(manifest_path.read_text(encoding="utf-8"))
        if report.get("complete") is not True:
            return False
        if active.get("input_signature") != report.get("input_signature"):
            return False
        from types import SimpleNamespace
        from phase2_frame_recovery import RecoveryConfig, _recovery_signature

        phase2_signature = _read_phase2_manifest(depth_dir).get("run_signature")
        if not isinstance(phase2_signature, str):
            return False
        view_cloud_path = _build_recovery_view_cloud(
            scene, {"signature": phase2_signature})
        expected_signature = _recovery_signature(
            scene, frame_order, scene / "images", RecoveryConfig(),
            SimpleNamespace(_commit_hash=model_revision),
            view_cloud_path=view_cloud_path,
        )
        return (report.get("input_signature") == expected_signature
                and view_cloud_path.is_file()
                and report.get("cloud_assembly", {}).get("complete") is True)
    except Exception:
        return False


def _active_recovery_cloud_contains_recovered_frames(scene: Path) -> bool:
    """Tell whether the published Phase-2 cloud includes an earlier recovery result."""
    depth_dir = scene / "depth"
    active_path = depth_dir / "frame_recovery_active.json"
    if not active_path.is_file():
        return False
    try:
        active = json.loads(active_path.read_text(encoding="utf-8"))
        report_path = (depth_dir / active["manifest"]).resolve()
        if not report_path.is_relative_to(depth_dir.resolve()) or not report_path.is_file():
            return False
        report = json.loads(report_path.read_text(encoding="utf-8"))
        cloud = report.get("cloud_assembly", {})
        return (cloud.get("complete") is True and cloud.get("rebuilt") is True
                and int(cloud.get("recovered_frame_count", 0)) > 0
                and bool(_recovered_frame_rows(report)))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _attach_recovery_results_to_order(
    workspace: Path,
    recovery_reports: dict[Path, dict[str, Any]],
) -> None:
    """Keep the initial priority list and attach final recovery state by frame."""
    path = workspace / FRAME_RECOVERY_ORDER_FILENAME
    if not path.is_file():
        return
    document = json.loads(path.read_text(encoding="utf-8"))
    by_scan = {row["scan"]: row for row in document.get("scans", [])}
    aggregate_counts = {key: 0 for key in (
        "candidates", "attempts", "recovered", "pose_only", "permanently_rejected",
        "da3_inference_calls", "pose_valid", "depth_valid", "color_training_eligible",
        "dense_cloud_eligible",
    )}
    total_elapsed = 0.0
    scan_metrics = {}
    for scene, report in recovery_reports.items():
        scan = by_scan.get(scene.name)
        if scan is None:
            continue
        scan["recovery"] = {
            "manifest": str((scene / "depth" / "frame_recovery_active.json").relative_to(workspace)),
            "recovered_count": report.get("recovery_status_counts", {}).get("recovered", 0),
            "pose_only_count": report.get("recovery_status_counts", {}).get(
                "pose_valid_depth_rejected", 0),
            "permanently_rejected_count": report.get("recovery_status_counts", {}).get(
                "permanently_rejected", 0),
            "attempt_count": report.get("attempt_count", 0),
            "metrics": report.get("metrics", {}),
            "summary": report.get("summary_path"),
        }
        counts = report.get("recovery_status_counts", {})
        metrics = report.get("metrics", {})
        eligibility = metrics.get("frame_eligibility", {})
        aggregate_counts["candidates"] += int(metrics.get("candidate_count", 0))
        aggregate_counts["attempts"] += int(report.get("attempt_count", 0))
        aggregate_counts["recovered"] += int(counts.get("recovered", 0))
        aggregate_counts["pose_only"] += int(counts.get("pose_valid_depth_rejected", 0))
        aggregate_counts["permanently_rejected"] += int(counts.get("permanently_rejected", 0))
        aggregate_counts["da3_inference_calls"] += int(metrics.get("da3_inference_calls", 0))
        for key in ("pose_valid", "depth_valid", "color_training_eligible", "dense_cloud_eligible"):
            aggregate_counts[key] += int(eligibility.get(key, 0))
        runtime = metrics.get("runtime", {})
        total_elapsed += float(runtime.get("wall_elapsed_s", report.get("elapsed_s", 0.0)))
        scan_metrics[scene.name] = {
            "wall_elapsed_s": runtime.get("wall_elapsed_s", report.get("elapsed_s")),
            "attempt_wall_s": runtime.get("attempt_wall_s", {}),
            "stage_total_s": runtime.get("stage_total_s", {}),
        }
        states = {row["image_name"]: row for row in report.get("frames", [])}
        for candidate in scan.get("ordered_frames", []):
            state = states.get(candidate["image_name"])
            if state is not None:
                candidate["recovery_status"] = state.get("recovery_status")
                candidate["recovery_attempts"] = state.get("attempt_count", 0)
    candidate_count = aggregate_counts["candidates"]
    document["recovery_summary"] = {
        "scan_count": len(recovery_reports),
        "counts": aggregate_counts,
        "full_depth_recovery_rate": aggregate_counts["recovered"] / candidate_count
        if candidate_count else None,
        "pose_valid_rate": (aggregate_counts["recovered"] + aggregate_counts["pose_only"])
        / candidate_count if candidate_count else None,
        "sum_scan_wall_elapsed_s": round(total_elapsed, 6),
        "per_scan_runtime": scan_metrics,
    }
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    lines = [
        "# Phase 02 frame recovery summary",
        "",
        f"- Scans: {len(recovery_reports)}",
        f"- Candidates / attempts: {candidate_count} / {aggregate_counts['attempts']}",
        f"- Recovered with pose and depth: {aggregate_counts['recovered']}",
        f"- Pose only: {aggregate_counts['pose_only']}",
        f"- Permanently rejected: {aggregate_counts['permanently_rejected']}",
        f"- DA3 recovery calls: {aggregate_counts['da3_inference_calls']}",
        f"- Sum of scan wall times: {total_elapsed:.3f}s",
        "",
        "Per-scan timing and frame decisions are recorded in `frame_recovery_order.json` and each scan's recovery manifest.",
        "",
    ]
    summary_path = workspace / "frame_recovery_summary.md"
    summary_temporary = summary_path.with_suffix(".tmp")
    summary_temporary.write_text("\n".join(lines), encoding="utf-8")
    summary_temporary.replace(summary_path)


def _write_scene_metric_metadata(scene: Path) -> dict | None:
    depth_dir = scene / "depth"
    if not (depth_dir / "points3D_depth.ply").is_file() or not (depth_dir / "poses_da3.npz").is_file():
        return None
    from scene_extent import write_scene_extent_outputs

    return write_scene_extent_outputs(scene)


def _clean_debug_outputs(depth_dir: Path) -> None:
    """Remove only known inspection artifacts from this stage's output folder."""
    import shutil

    for name in ("depth_images", "normal_images", "preview"):
        shutil.rmtree(depth_dir / name, ignore_errors=True)
    for name in (
        "depth_inference_summary.md", "surfel_init_summary.md", "tsdf_summary.md",
        "points3D_depth_planes_colored.ply", "points3D_depth_planes_quads.ply",
        "points3D_tsdf.ply",
        "planes_legend.md", "points3D_depth_legend.md", "roof_data.json",
        "planes_quad_inspection.md", "points3D_depth_report.json",
    ):
        (depth_dir / name).unlink(missing_ok=True)
    stage_dir = depth_dir.parent
    (stage_dir / "planes_quad_inspection.md").unlink(missing_ok=True)
    for path in stage_dir.glob("plane_*_quad.png"):
        path.unlink(missing_ok=True)


def _clear_inference_cache(depth_dir: Path) -> None:
    """Drop temporary model intermediates after the requested stage succeeds."""
    import shutil

    shutil.rmtree(depth_dir / "da3_cache", ignore_errors=True)


def _publish_depth_rejected_frames(workspace: Path, names: list[str]) -> None:
    """Atomically publish hard links for registered images whose every map failed alignment."""
    import shutil
    import tempfile

    depth_dir = workspace / "depth"
    source_dir = workspace / "images"
    target = workspace / "depth_rejected_frames"
    target.parent.mkdir(parents=True, exist_ok=True)
    by_name = {path.name: path for path in _image_files(source_dir)}
    missing = sorted(set(names) - by_name.keys())
    if missing:
        raise FileNotFoundError(f"Rejected depth frame images are missing: {missing[:5]}")
    temporary = Path(tempfile.mkdtemp(prefix=".depth-rejected-", dir=workspace))
    backup = target.with_name(f".{target.name}.previous")
    try:
        for name in sorted(set(names)):
            source, destination = by_name[name], temporary / name
            try:
                os.link(source, destination)
            except OSError:
                shutil.copy2(source, destination)
        shutil.rmtree(backup, ignore_errors=True)
        if target.exists():
            target.replace(backup)
        try:
            temporary.replace(target)
        except Exception:
            if backup.exists() and not target.exists():
                backup.replace(target)
            raise
        shutil.rmtree(backup, ignore_errors=True)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    shutil.rmtree(depth_dir / "_raw_depth_maps", ignore_errors=True)


def _has_spatial_depth_tilt(
    idx: int,
    dmap: np.ndarray,
    aligner: Any,
    *,
    min_tracks: int = 25,
    min_slope: float = 0.25,
    min_p75_rel_before: float = 0.10,
    max_residual_ratio: float = 0.55,
) -> bool:
    """Detect depth maps with a strong linear tilt across the image despite low median error."""
    tracks = getattr(aligner, "_tracks", None)
    if not isinstance(tracks, dict) or idx not in tracks:
        return False
    uv, z_gt = tracks[idx]
    if len(z_gt) < min_tracks:
        return False
    dh, dw = dmap.shape[:2]
    img_size = getattr(aligner, "image_size", None)
    if img_size is not None and img_size[0] > 0 and img_size[1] > 0:
        sx, sy = dw / float(img_size[0]), dh / float(img_size[1])
    else:
        sx = sy = 1.0
    u = np.clip(np.round(uv[:, 0] * sx).astype(int), 0, dw - 1)
    v = np.clip(np.round(uv[:, 1] * sy).astype(int), 0, dh - 1)
    ds = dmap[v, u].astype(np.float64)
    ok = np.isfinite(ds) & (ds > 0.15) & np.isfinite(z_gt) & (z_gt > 0.15)
    if int(np.sum(ok)) < min_tracks:
        return False
    d_ok = ds[ok]
    z_ok = z_gt[ok].astype(np.float64)
    med_z = float(np.median(z_ok))
    p75_abs = float(np.percentile(np.abs(d_ok - z_ok), 75))
    if p75_abs <= max(0.15, 0.08 * med_z):
        return False
    rel_signed = (d_ok - z_ok) / np.maximum(z_ok, 0.3)
    inliers = np.abs(rel_signed) < 0.25
    if int(np.sum(inliers)) < 20:
        return False
    un = (u[ok][inliers] / max(float(dw), 1.0)) - 0.5
    vn = (v[ok][inliers] / max(float(dh), 1.0)) - 0.5
    A = np.column_stack([np.ones(len(un)), un, vn])
    coef, _, _, _ = np.linalg.lstsq(A, rel_signed[inliers], rcond=None)
    slope = float(np.hypot(coef[1], coef[2]))
    res_before = float(np.percentile(np.abs(rel_signed[inliers]), 75))
    res_after = float(np.percentile(np.abs(rel_signed[inliers] - A @ coef), 75))
    return (
        slope > min_slope
        and res_before > min_p75_rel_before
        and res_after < max_residual_ratio * res_before
    )


def _colmap_track_consistency_outliers(
    depth_maps: Sequence[np.ndarray],
    pose_names: Sequence[str],
    aligner: Any,
    *,
    max_abs_err_m: float = MAX_ALIGN_RESIDUAL_M,
    max_rel_dev: float = MAX_CROSS_VIEW_SCALE_DEV,
    min_tracks: int = 15,
) -> tuple[dict[str, float], list[str]]:
    """Verify final fused depth maps directly against verified COLMAP tracks."""
    sample_fn = getattr(aligner, "_sample", None)
    if not callable(sample_fn):
        return {}, []
    err_by_name: dict[str, float] = {}
    outliers: list[str] = []
    for idx, (name, dmap) in enumerate(zip(pose_names, depth_maps)):
        if dmap is None or not np.any(dmap > 0):
            continue
        sample = sample_fn(idx, dmap)
        if sample is None:
            continue
        d_ok, z_gt = sample
        if len(d_ok) < min_tracks:
            continue
        med_z = float(np.median(z_gt))
        med_abs = float(np.median(np.abs(d_ok - z_gt)))
        med_ratio = float(np.median(d_ok / np.maximum(z_gt, 1e-6)))
        err_by_name[str(name)] = round(med_abs, 4)
        if (
            med_abs > max(max_abs_err_m, 0.04 * med_z)
            or abs(med_ratio - 1.0) > max_rel_dev
            or _has_spatial_depth_tilt(idx, dmap, aligner)
        ):
            outliers.append(str(name))
    return err_by_name, sorted(outliers)


def _nonlocal_freespace_clique_outliers(
    depth_maps: Sequence[np.ndarray],
    w2c: np.ndarray,
    k_mats: np.ndarray,
    pose_names: Sequence[str],
    *,
    aligner: Any | None = None,
    nonlocal_gap: int = 6,
    max_observers: int = 12,
    stride: int = 16,
    min_observed: int = 300,
    max_agreement_frac: float = 0.05,
    min_severe_violation_frac: float = 0.50,
    max_camera_dist_m: float = 4.0,
) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Detect self-consistent out-of-scale cliques via non-local/anchored free-space checks."""
    n_frames = len(depth_maps)
    if n_frames == 0:
        return {}, []
    w2c_arr = np.asarray(w2c, dtype=np.float64)
    c2w_arr = np.linalg.inv(w2c_arr)
    K_arr = np.asarray(k_mats, dtype=np.float64)
    if K_arr.ndim == 2:
        K_arr = np.broadcast_to(K_arr, (n_frames, 3, 3))

    centres = c2w_arr[:, :3, 3]
    optical_axes = c2w_arr[:, :3, 2]  # OpenCV camera looks along +Z

    valid_depths = []
    has_depth = np.zeros(n_frames, dtype=bool)
    for idx, dmap in enumerate(depth_maps):
        if dmap is None or dmap.size == 0:
            continue
        sub = np.asarray(dmap[::max(1, stride), ::max(1, stride)], dtype=np.float32)
        ok = sub[np.isfinite(sub) & (sub > 0.2)]
        if ok.size > 0:
            has_depth[idx] = True
            valid_depths.append(ok[::max(1, ok.size // 256)])
    med_depth = float(np.median(np.concatenate(valid_depths))) if valid_depths else 2.0
    eff_max_dist = max(max_camera_dist_m, 1.4 * med_depth)

    # Do not flag frames already verified against >= 20 COLMAP tracks; prefer them as observers.
    anchored: set[int] = set()
    sample_fn = getattr(aligner, "_sample", None) if aligner is not None else None
    if callable(sample_fn):
        for idx, dmap in enumerate(depth_maps):
            if not has_depth[idx]:
                continue
            sample = sample_fn(idx, dmap)
            if sample is None or len(sample[0]) < 20:
                continue
            d_ok, z_gt = sample
            med_z = float(np.median(z_gt))
            med_abs = float(np.median(np.abs(d_ok - z_gt)))
            if med_abs <= max(MAX_ALIGN_RESIDUAL_M, 0.04 * med_z):
                anchored.add(idx)

    stats: dict[str, dict[str, float]] = {}
    outliers: list[str] = []
    step = max(1, int(stride))

    for i in range(n_frames):
        if not has_depth[i] or i in anchored:
            continue
        d_i = np.asarray(depth_maps[i], dtype=np.float32)
        h_i, w_i = d_i.shape[:2]
        K_i = K_arr[i]
        fx_i, fy_i, cx_i, cy_i = float(K_i[0, 0]), float(K_i[1, 1]), float(K_i[0, 2]), float(K_i[1, 2])
        if fx_i <= 0 or fy_i <= 0:
            continue

        dist = np.linalg.norm(centres - centres[i], axis=1)
        cos_sim = optical_axes @ optical_axes[i]
        cand = []
        for j in range(n_frames):
            if not has_depth[j] or abs(j - i) <= nonlocal_gap:
                continue
            if 0.05 < dist[j] < eff_max_dist and cos_sim[j] >= 0.05:
                is_anch = 0 if j in anchored else 1
                score = float(dist[j] / max(cos_sim[j], 0.25))
                cand.append((is_anch, score, j))
        if len(cand) < 2:
            continue
        cand.sort()
        anchored_cand = [c for c in cand if c[0] == 0]
        if len(anchored_cand) >= 2:
            observers = [j for _, _, j in anchored_cand[:max_observers]]
        else:
            observers = [j for _, _, j in cand[:max_observers]]

        v_g, u_g = np.mgrid[0:h_i:step, 0:w_i:step]
        d_sub = d_i[0:h_i:step, 0:w_i:step].ravel().astype(np.float64)
        u_flat = u_g.ravel().astype(np.float64)
        v_flat = v_g.ravel().astype(np.float64)
        ok_i = np.isfinite(d_sub) & (d_sub > 0.2)
        if int(np.sum(ok_i)) < min_observed:
            continue
        u_ok, v_ok, z_ok = u_flat[ok_i], v_flat[ok_i], d_sub[ok_i]
        pc_i = np.stack([(u_ok - cx_i) * z_ok / fx_i, (v_ok - cy_i) * z_ok / fy_i, z_ok], axis=-1)
        pts_w = pc_i @ c2w_arr[i, :3, :3].T + c2w_arr[i, :3, 3]

        m_pts = len(pts_w)
        in_frust_any = np.zeros(m_pts, dtype=bool)
        agreed_any = np.zeros(m_pts, dtype=bool)
        severe_viol_any = np.zeros(m_pts, dtype=bool)

        for j in observers:
            d_j = np.asarray(depth_maps[j], dtype=np.float32)
            h_j, w_j = d_j.shape[:2]
            K_j = K_arr[j]
            fx_j, fy_j, cx_j, cy_j = float(K_j[0, 0]), float(K_j[1, 1]), float(K_j[0, 2]), float(K_j[1, 2])
            if fx_j <= 0 or fy_j <= 0:
                continue
            pc_j = pts_w @ w2c_arr[j, :3, :3].T + w2c_arr[j, :3, 3]
            pz = pc_j[:, 2]
            in_front = pz > 0.2
            if not np.any(in_front):
                continue
            denom = np.maximum(pz, 1e-6)
            pu = fx_j * (pc_j[:, 0] / denom) + cx_j
            pv = fy_j * (pc_j[:, 1] / denom) + cy_j
            inb = in_front & (pu >= 2) & (pu < w_j - 2) & (pv >= 2) & (pv < h_j - 2)
            if not np.any(inb):
                continue
            ui = np.round(pu[inb]).astype(int)
            vi = np.round(pv[inb]).astype(int)
            obs_d = d_j[vi, ui].astype(np.float64)
            ok_obs = np.isfinite(obs_d) & (obs_d > 0.2)
            if not np.any(ok_obs):
                continue
            idx_ok = np.where(inb)[0][ok_obs]
            pz_k = pz[idx_ok]
            ob_k = obs_d[ok_obs]
            in_frust_any[idx_ok] = True
            agreed_any[idx_ok] |= np.abs(ob_k - pz_k) <= (MAX_ALIGN_RESIDUAL_M + 0.04 * pz_k)
            severe_margin = np.maximum(0.25, 0.20 * pz_k)
            severe_viol_any[idx_ok] |= ob_k > (pz_k + severe_margin)

        n_obs = int(np.sum(in_frust_any))
        if n_obs < min_observed:
            continue
        agree_frac = float(np.sum(agreed_any[in_frust_any])) / n_obs
        severe_viol_frac = float(np.sum(severe_viol_any[in_frust_any])) / n_obs
        flagged = (agree_frac < max_agreement_frac) and (severe_viol_frac >= min_severe_violation_frac)
        if flagged or severe_viol_frac >= 0.25:
            stats[str(pose_names[i])] = {
                "observed_pixels": n_obs,
                "agreement_frac": round(agree_frac, 4),
                "severe_violation_frac": round(severe_viol_frac, 4),
                "flagged": bool(flagged),
            }
        if flagged:
            outliers.append(str(pose_names[i]))

    return stats, sorted(outliers)


def run_scan_depth_estimation(
    workspace: Path,
    ctx: StepContext,
    estimator: DepthPriorEstimator | None,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
    process_res: int = PROCESS_RES,
    enable_guided_filter: bool = False,
    enable_sparse_anchor: bool = False,
    enable_global_depth_graph: bool = False,
    cache_signature: str | None = None,
    force: bool = False,
    model_revision: str | None = None,
    normal_model_revision: str | None = None,
    defer_window_alignment: bool = False,
    precomputed_predictions: dict[str, Any] | None = None,
    write_raw_maps: bool = True,
    gpu_lock: Any | None = None,
) -> tuple[list[np.ndarray], list[str], np.ndarray, np.ndarray, dict[str, dict[str, float]]] | dict[str, Any]:
    """Execute DA3 sliding window metric depth estimation for a single scan."""
    sparse_dir = workspace / "sparse" / "0"
    depth_dir = workspace / "depth"
    depth_dir.mkdir(parents=True, exist_ok=True)
    maps_dir = depth_dir / "depth_maps"
    maps_dir.mkdir(exist_ok=True)

    device = getattr(estimator, "device", "cuda" if torch.cuda.is_available() else "cpu")
    active_device = "cpu" if precomputed_predictions is not None else str(device)
    ctx.metric("device", active_device)
    ctx.metric("process_res", process_res)

    # --- poses: COLMAP -> DA3, unconverted and strictly checked -------------
    with ctx.timer("build_poses"):
        scene, pose_names, w2c, k_mats, stats, unregistered_names = _load_registered_pose_inputs(workspace)
        settings = {
            "chunk_size": chunk_size,
            "overlap": overlap,
            "process_res": process_res,
            "enable_guided_filter": enable_guided_filter,
            "enable_sparse_anchor": enable_sparse_anchor,
            "enable_global_depth_graph": enable_global_depth_graph,
        }
        model_revision = (model_revision
                          or getattr(getattr(estimator, "da3_model", None), "_commit_hash", None)
                          or _cached_da3_revision())
        if cache_signature is None:
            cache_signature = _phase2_run_signature(
                workspace, pose_names, w2c, k_mats, settings, model_revision)
        temporary_poses = depth_dir / "poses_da3.tmp.npz"
        np.savez(temporary_poses, w2c=w2c, K=k_mats, names=np.array(pose_names))
        temporary_poses.replace(depth_dir / "poses_da3.npz")
    ctx.metric("pose_validation", {k: round(v, 6) for k, v in stats.items()})
    ctx.note(f"Poses: {len(pose_names)} world-to-camera, orthonormality err "
             f"{stats['max_ortho_err']:.2e}, median camera-centre mismatch "
             f"{stats['centre_offset_median_m']:.6g} scene units against transforms.json")
    if unregistered_names:
        ctx.note(f"Phase 2 excludes {len(unregistered_names)} COLMAP-unregistered image(s); "
                 "their source files remain available for post-Phase-2 recovery.")

    images = _LazyImages(_registered_image_paths(workspace, pose_names))
    vram_substeps: dict[str, dict[str, float]] = {}

    raw_dir = depth_dir / "_raw_depth_maps"
    cache_state = _phase2_cache_state(workspace, pose_names, cache_signature)
    if not force and cache_state["clean"]:
        ctx.note(f"Found current cleaned depth maps for all {len(pose_names)} registered frames.")
        depth_maps = _validate_depth_outputs(
            [np.load(maps_dir / f"{Path(n).stem}.npy").astype(np.float32) for n in pose_names],
            images, pose_names, allow_zero=True,
        )
        return depth_maps, pose_names, w2c, k_mats, vram_substeps
    if not force and cache_state["raw"]:
        ctx.note(f"Found current raw depth maps for all {len(pose_names)} registered frames.")
        depth_maps = _validate_depth_outputs(
            [np.load(raw_dir / f"{Path(n).stem}.npy").astype(np.float32) for n in pose_names],
            images, pose_names, allow_zero=True,
        )
        return depth_maps, pose_names, w2c, k_mats, vram_substeps

    _update_phase2_manifest(
        depth_dir, cache_signature, image_names=pose_names,
        model_revision=model_revision or "unresolved",
        normal_model_revision=normal_model_revision or _cached_stablenormal_revision(),
        raw_complete=False, clean_complete=False, normal_complete=False,
        cloud_complete=False, local_alignment_complete=False,
    )
    if estimator is None and precomputed_predictions is None:
        raise RuntimeError(
            "No complete current Phase-2 depth cache exists and no DA3 estimator was loaded"
        )

    if defer_window_alignment and precomputed_predictions is None:
        colmap_images, points, aligner = {}, {}, None
        colmap_cameras = None
    else:
        colmap_images = parse_images_txt(sparse_dir / "images.txt")
        colmap_cameras = (parse_cameras_txt(sparse_dir / "cameras.txt")
                          if (sparse_dir / "cameras.txt").exists() else None)
        points = parse_points3D_txt(sparse_dir / "points3D.txt")
        aligner = ChunkTrackAligner(
            pose_names, colmap_images, points,
            colmap_cameras=colmap_cameras,
            max_residual_m=MAX_ALIGN_RESIDUAL_M,
        ) if (colmap_images and points) else None
    if aligner is None and not defer_window_alignment:
        ctx.note("No COLMAP tracks available -- sliding windows will be fused unaligned, "
                 "expect duplicated surfaces where window scales disagree")

    action = "Aligning cached DA3 windows" if precomputed_predictions is not None else "Running DA3"
    ctx.note(f"{action} for {len(images)} frames (device={active_device}, "
             f"chunk={chunk_size}, overlap={overlap}, process_res={process_res})")

    local_alignment_report: dict[str, Any] = {}

    def _align_window_predictions(windows, chunks):
        aligned, report = align_window_predictions(
            windows,
            chunks,
            pose_names,
            w2c,
            k_mats,
            colmap_tracks=getattr(aligner, "_tracks", None),
            track_image_size=getattr(aligner, "image_size", None),
            device="cpu",
            output_dtype=np.float16,
            consume_inputs=(precomputed_predictions is not None),
        )
        local_alignment_report.update(report)
        return aligned

    gpu_guard = gpu_lock if gpu_lock is not None else contextlib.nullcontext()
    if precomputed_predictions is not None:
        vram_substeps.update(precomputed_predictions.get("vram_substeps", {}))
        with ctx.timer("local_window_alignment"):
            depth_maps, _conf_maps, _uncertainties = estimator.fuse_depth_windows(
                precomputed_predictions["windows"],
                precomputed_predictions["depths"],
                precomputed_predictions["confidences"],
                len(pose_names),
                align_fn=aligner,
                window_align_fn=_align_window_predictions,
                return_conf=False,
                return_uncertainty=False,
                consume_inputs=True,
                working_dtype=np.float16,
            )
    else:
        with ctx.timer("da3_inference"), gpu_guard:
            predictions = estimator.estimate_depth_sliding_window(
                images=images,
                extrinsics=w2c,
                intrinsics=k_mats,
                chunk_size=chunk_size,
                overlap=overlap,
                cache_dir=depth_dir / "da3_cache",
                cache_identity=cache_signature,
                process_res=process_res,
                align_fn=None if defer_window_alignment else aligner,
                window_align_fn=None if defer_window_alignment else _align_window_predictions,
                defer_fusion=defer_window_alignment,
            )
            if defer_window_alignment and torch.cuda.is_available():
                torch.cuda.empty_cache()
        if defer_window_alignment:
            windows, raw_depths, raw_confidences = predictions
            vram_substeps["da3_inference"] = _get_vram_info() if active_device == "cuda" else {}
            if "da3_inference" in ctx.timings:
                update_pipeline_stats(
                    workspace, "da3_depth_inference", ctx.timings["da3_inference"], len(pose_names))
            return {
                "windows": windows,
                "depths": raw_depths,
                "confidences": raw_confidences,
                "vram_substeps": vram_substeps,
            }
        depth_maps, conf_maps, uncertainties = predictions
    depth_maps = _validate_depth_outputs(depth_maps, images, pose_names, allow_zero=True)
    if precomputed_predictions is None:
        vram_substeps["da3_inference"] = _get_vram_info() if active_device == "cuda" else {}

    unreliable: list[str] = []
    align_stats: dict = {}
    if aligner is not None:
        unreliable = aligner.unreliable_frames()
        align_stats = aligner.stats()
        ctx.metric("chunk_alignment", align_stats)
        ctx.note(f"Window alignment vs COLMAP tracks: residual median "
                 f"{align_stats['residual_median_m'] * 100:.1f} cm, p95 "
                 f"{align_stats['residual_p95_m'] * 100:.1f} cm; "
                 f"{len(unreliable)} frame(s) unalignable and flagged for exclusion"
                 + (f": {unreliable}" if unreliable else ""))

    # Cross-view scale consensus gate
    with ctx.timer("cross_view_scale"), (gpu_lock if gpu_lock is not None else contextlib.nullcontext()):
        scale_ratios, scale_outliers = cross_view_scale_outliers(
            depth_maps, w2c, k_mats, pose_names, tol=MAX_CROSS_VIEW_SCALE_DEV)
    dev = np.array([abs(r - 1.0) for r in scale_ratios.values()]) if scale_ratios else np.zeros(1)
    ctx.metric("cross_view_scale", {
        "frames_scored": len(scale_ratios),
        "median_dev": round(float(np.median(dev)), 4),
        "p95_dev": round(float(np.percentile(dev, 95)), 4),
        "outliers": len(scale_outliers),
    })
    ctx.note(f"Cross-view scale consensus: median deviation {float(np.median(dev)) * 100:.1f}%, "
             f"p95 {float(np.percentile(dev, 95)) * 100:.1f}%; "
             f"{len(scale_outliers)} frame(s) out of scale with their overlaps"
             + (f": {scale_outliers}" if scale_outliers else ""))
    unreliable = sorted(set(unreliable) | set(scale_outliers))
    post_fusion_track_outliers: list[str] = []
    post_fusion_track_err_m: dict[str, float] = {}
    if aligner is not None:
        post_fusion_track_err_m, post_fusion_track_outliers = _colmap_track_consistency_outliers(
            depth_maps, pose_names, aligner,
            max_abs_err_m=MAX_ALIGN_RESIDUAL_M,
            max_rel_dev=MAX_CROSS_VIEW_SCALE_DEV,
        )
        if post_fusion_track_outliers:
            ctx.note(
                f"Post-fusion COLMAP track consistency rejected {len(post_fusion_track_outliers)} "
                f"corrupted frame(s) missed by neighbor scale voting: {post_fusion_track_outliers}"
            )
    nonlocal_freespace_stats, nonlocal_freespace_outliers = _nonlocal_freespace_clique_outliers(
        depth_maps, w2c, k_mats, pose_names, aligner=aligner,
    )
    if nonlocal_freespace_outliers:
        ctx.note(
            f"Non-local free-space clique detector rejected {len(nonlocal_freespace_outliers)} "
            f"out-of-scale frame(s) contradicted by distant views: {nonlocal_freespace_outliers}"
        )
    depth_rejected = sorted(
        set(local_alignment_report.get("depth_rejected", []))
        | set(post_fusion_track_outliers)
        | set(nonlocal_freespace_outliers)
    )
    if depth_rejected:
        ctx.note(f"Local fixed-pose scale/shift search rejected depth for {len(depth_rejected)} "
                 f"registered frame(s); their COLMAP poses remain valid: {depth_rejected}")

    (depth_dir / ALIGNMENT_FILENAME).write_text(json.dumps({
        "max_residual_m": MAX_ALIGN_RESIDUAL_M,
        "max_cross_view_scale_dev": MAX_CROSS_VIEW_SCALE_DEV,
        "unreliable": unreliable,
        "unalignable": aligner.unreliable_frames() if aligner is not None else [],
        "scale_outliers": scale_outliers,
        "post_fusion_track_outliers": post_fusion_track_outliers,
        "post_fusion_track_err_m": post_fusion_track_err_m,
        "nonlocal_freespace_outliers": nonlocal_freespace_outliers,
        "nonlocal_freespace_stats": nonlocal_freespace_stats,
        "scale_ratio": {n: round(v, 4) for n, v in scale_ratios.items()},
        "residual_m": {n: round(v, 4) for n, v in aligner.frame_residual_m.items()} if aligner else {},
        "predictions_kept": aligner.frame_kept if aligner is not None else {},
        "local_window_alignment": local_alignment_report,
        "depth_rejected": depth_rejected,
    }, indent=2), encoding="utf-8")
    _publish_depth_rejected_frames(workspace, depth_rejected)

    # --- depth post-processing: RGB-guided filtering -------------------------
    if enable_guided_filter:
        with ctx.timer("guided_filter"):
            depth_maps = [guided_filter_depth(dmap, images[i]) for i, dmap in enumerate(depth_maps)]
        vram_substeps["guided_filter"] = _get_vram_info() if active_device == "cuda" else {}
        ctx.note("Applied RGB-guided depth filtering for boundary edge snapping and plane smoothing")

    # --- surfel keyframe setup for anchor ------------------------------------
    c2w_gl = np.stack([np.linalg.inv(p.astype(np.float64)) @ _FLIP_YZ for p in w2c])
    kf_by_name = {Path(k.file_path).name: k for k in scene.keyframes()}
    keyframes = [dataclasses.replace(kf_by_name[n], transform_matrix=c2w_gl[i])
                 for i, n in enumerate(pose_names)]

    sparse_xyz = np.array([p["xyz"] for p in points.values()]) if points else None

    # --- depth post-processing: sparse landmark scale anchoring --------------
    if enable_sparse_anchor and ((colmap_images and points) or (sparse_xyz is not None and len(sparse_xyz) >= 8)):
        with ctx.timer("sparse_anchor"):
            depth_maps, anchor_stats = anchor_depths_to_sparse_points(
                depth_maps=depth_maps,
                keyframes=keyframes,
                intrinsics=scene.intrinsics,
                sparse_points_3d=sparse_xyz,
                colmap_images=colmap_images,
                points_3d=points,
                sparse_dir=sparse_dir,
            )
            ctx.metric("sparse_anchor_stats", anchor_stats)
            ctx.note(f"Anchored depth maps against COLMAP verified tracks: "
                     f"{anchor_stats['anchored_frames']}/{anchor_stats['total_frames']} frames "
                     f"(median scale={anchor_stats['median_scale']}, shift={anchor_stats['median_shift_m']}m, "
                     f"mean inlier ratio={anchor_stats.get('mean_inlier_ratio', 0)*100:.1f}%, "
                     f"mean inlier RMSE={anchor_stats.get('mean_rmse_m', 0)*100:.2f}cm)")
        vram_substeps["sparse_anchor"] = _get_vram_info() if active_device == "cuda" else {}

    # --- depth post-processing: global multi-view depth graph optimization ----
    if enable_global_depth_graph and len(keyframes) > 2:
        with ctx.timer("global_depth_graph"):
            graph_opt = GlobalDepthGraphOptimizer(
                min_depth=0.2,
                max_depth=15.0,
                max_loop_dist_m=1.8,
                min_loop_separation=12,
                min_cos_angle=0.4,
                max_loop_candidates_per_frame=4,
                anchor_weight=100.0,
                reg_scale_weight=1.5,
                reg_shift_weight=1.5,
                smooth_weight=5.0,
                unverified_weight=20.0,
            )
            unverified_indices = [
                i for i, name in enumerate(pose_names)
                if local_alignment_report.get("frames", {}).get(name, {}).get("status") == "unverified"
            ]
            graph_res = graph_opt.optimize(
                keyframes=keyframes,
                raw_depth_maps=depth_maps,
                intrinsics=scene.intrinsics,
                unverified_indices=unverified_indices,
            )
            depth_maps = graph_res.aligned_depth_maps
            ctx.metric("depth_graph_rmse_before_m", graph_res.rmse_before_m)
            ctx.metric("depth_graph_rmse_after_m", graph_res.rmse_after_m)
            ctx.metric("depth_graph_constraints", graph_res.num_constraints)
            ctx.note(f"Global Depth Graph: {graph_res.num_temporal_edges} temporal, "
                     f"{graph_res.num_loop_edges} loop closure edges ({graph_res.num_constraints:,} constraints). "
                     f"RMSE {graph_res.rmse_before_m*100:.1f}cm -> {graph_res.rmse_after_m*100:.1f}cm")
        vram_substeps["global_depth_graph"] = _get_vram_info() if active_device == "cuda" else {}

    # A rejected map is represented by a zero sentinel so downstream color training can
    # retain the COLMAP camera while depth loss and dense-cloud fusion skip that view.
    rejected_set = set(depth_rejected)
    for index, name in enumerate(pose_names):
        if name in rejected_set:
            depth_maps[index].fill(0.0)

    if write_raw_maps:
        # Persist intermediate raw depth maps so subsequent passes can release RAM
        raw_dir = depth_dir / "_raw_depth_maps"
        raw_dir.mkdir(parents=True, exist_ok=True)
        def _save_raw(item):
            name, dmap = item
            np.save(raw_dir / f"{Path(name).stem}.npy", dmap.astype(np.float16))

        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(_save_raw, zip(pose_names, depth_maps)))

    _update_phase2_manifest(
        depth_dir, cache_signature,
        image_names=pose_names,
        model_revision=model_revision or "unresolved",
        normal_model_revision=normal_model_revision or _cached_stablenormal_revision(),
        raw_complete=write_raw_maps,
        clean_complete=False,
        normal_complete=False,
        cloud_complete=False,
        local_alignment_complete=True,
        depth_rejected_image_names=depth_rejected,
    )

    return depth_maps, pose_names, w2c, k_mats, vram_substeps


def _run_stablenormal_loop(estimator, pose_names, images, depth_maps, save_fn):
    pending_saves: deque[Any] = deque()
    with ThreadPoolExecutor(max_workers=4) as save_pool:
        next_rgb = images[0] if len(pose_names) > 0 else None
        for i, name in enumerate(pose_names):
            dmap = depth_maps[i] if depth_maps is not None else None
            cur_rgb = next_rgb
            if i + 1 < len(pose_names):
                future_next = save_pool.submit(lambda idx: images[idx], i + 1)

            norm_map = estimator.estimate_normal(cur_rgb)
            stem = Path(name).stem
            pending_saves.append(save_pool.submit(save_fn, i, stem, norm_map, cur_rgb, dmap))
            if len(pending_saves) >= 8:
                pending_saves.popleft().result()

            if i + 1 < len(pose_names):
                next_rgb = future_next.result()
        while pending_saves:
            pending_saves.popleft().result()


def _missing_recovered_normal_rows(workspace: Path) -> list[dict[str, Any]]:
    """Return color-eligible recovered frames missing a saved normal map."""
    depth_dir = (workspace / "depth").resolve()
    active_path = depth_dir / "frame_recovery_active.json"
    if not active_path.is_file():
        return []
    try:
        active = json.loads(active_path.read_text(encoding="utf-8"))
        rel_manifest = active.get("manifest")
        if not isinstance(rel_manifest, str):
            return []
        manifest_path = (depth_dir / rel_manifest).resolve()
        if not manifest_path.is_relative_to(depth_dir) or not manifest_path.is_file():
            return []
        report = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return []

    normals_dir = depth_dir / "normal_maps"
    images_dir = workspace / "images"
    missing: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in report.get("frames", []):
        if not (row.get("pose_valid") and row.get("color_training_eligible")):
            continue
        name = Path(row["image_name"]).name
        if name in seen:
            continue
        seen.add(name)
        if (normals_dir / f"{Path(name).stem}.npy").is_file():
            continue
        image_path = images_dir / name
        if not image_path.is_file():
            continue
        missing.append({
            "name": name,
            "image_path": image_path,
            "recovered_data": row.get("recovered_data"),
        })
    return missing


def _estimate_missing_recovered_normals(
    workspace: Path,
    *,
    normal_estimator: Any | None,
    normal_model: str,
    normal_res: int,
    intrinsics: Any,
    ctx: StepContext,
) -> int:
    """Estimate and persist normal maps for accepted recovered frames."""
    missing = _missing_recovered_normal_rows(workspace)
    if not missing:
        return 0
    depth_dir = (workspace / "depth").resolve()
    normals_dir = depth_dir / "normal_maps"
    normals_dir.mkdir(exist_ok=True)
    rec_names = [row["name"] for row in missing]
    rec_images = _LazyImages([row["image_path"] for row in missing])

    def _save_rec_normal(_idx: int, stem: str, norm_map: np.ndarray, orig_rgb: np.ndarray, _dmap: Any):
        arr = np.asarray(norm_map, dtype=np.float32)
        if arr.shape != (*orig_rgb.shape[:2], 3) or not np.isfinite(arr).all():
            raise RuntimeError(f"Recovered normal estimator returned invalid map for {stem}")
        np.save(normals_dir / f"{stem}.npy", arr.astype(np.float16))

    if normal_model == "stablenormal":
        if normal_estimator is None:
            from stable_normal import StableNormalEstimator
            device = "cuda" if torch.cuda.is_available() else "cpu"
            with StableNormalEstimator(device=device, resolution=normal_res) as local_est:
                _run_stablenormal_loop(local_est, rec_names, rec_images, None, _save_rec_normal)
        else:
            _run_stablenormal_loop(normal_estimator, rec_names, rec_images, None, _save_rec_normal)
    else:
        for idx, row in enumerate(missing):
            rel_data = row.get("recovered_data")
            if not isinstance(rel_data, str):
                continue
            sidecar_path = (depth_dir / rel_data).resolve()
            if not sidecar_path.is_relative_to(depth_dir) or not sidecar_path.is_file():
                continue
            with np.load(sidecar_path, allow_pickle=False) as data:
                dmap = np.asarray(data["depth"], dtype=np.float32)
            orig_rgb = rec_images[idx]
            norm_map = extract_and_polish_normals(dmap, intrinsics, rgb_guide=orig_rgb)
            _save_rec_normal(idx, Path(row["name"]).stem, norm_map, orig_rgb, dmap)

    ctx.note(f"Estimated surface normals for {len(missing)} recovered frame(s)")
    return len(missing)


def run_scan_normal_estimation(
    workspace: Path,
    ctx: StepContext,
    normal_estimator: Any | None = None,
    normal_model: str = "stablenormal",
    normal_res: int = 768,
    debug_output: bool = False,
    depth_maps: list[np.ndarray] | None = None,
    vram_substeps: dict[str, dict[str, float]] | None = None,
    cache_signature: str | None = None,
    normal_model_revision: str | None = None,
    return_maps: bool = True,
) -> tuple[list[np.ndarray], dict[str, dict[str, float]]]:
    """Execute surface normal inference for a single scan."""
    if vram_substeps is None:
        vram_substeps = {}

    scene = _scene_manifest(workspace)
    depth_dir = workspace / "depth"
    poses_path = depth_dir / "poses_da3.npz"
    if not poses_path.exists():
        raise FileNotFoundError(f"Poses file {poses_path} missing. Run depth pass first.")
    poses_data = np.load(poses_path, allow_pickle=True)
    pose_names = [str(n) for n in poses_data["names"]]
    if cache_signature is None:
        cache_signature = _read_phase2_manifest(depth_dir).get("run_signature")
    if normal_model_revision is None:
        normal_model_revision = (
            _cached_stablenormal_revision() if normal_model == "stablenormal" else "not-used")

    images = _LazyImages(_registered_image_paths(workspace, pose_names))
    normals_dir = depth_dir / "normal_maps"
    normals_dir.mkdir(exist_ok=True)
    normal_images_dir = depth_dir / "normal_images"
    if debug_output:
        normal_images_dir.mkdir(exist_ok=True)

    all_normals_cached = (
        isinstance(cache_signature, str)
        and _phase2_cache_state(workspace, pose_names, cache_signature)["normals"]
    )
    if all_normals_cached:
        if return_maps:
            ctx.note(f"Found cached surface normal maps for all {len(pose_names)} frames; loading from disk.")
            normal_maps = _validate_normal_outputs(
                [np.load(normals_dir / f"{Path(n).stem}.npy").astype(np.float32) for n in pose_names],
                images, pose_names,
            )
        else:
            ctx.note(f"Found cached surface normal maps for all {len(pose_names)} frames.")
            normal_maps = []
        _estimate_missing_recovered_normals(
            workspace,
            normal_estimator=normal_estimator,
            normal_model=normal_model,
            normal_res=normal_res,
            intrinsics=scene.intrinsics,
            ctx=ctx,
        )
        return normal_maps, vram_substeps

    normal_maps: list[np.ndarray] = [None] * len(pose_names) if return_maps else []

    # Load depth maps only if needed for debug visualization or depth_gradient backend
    if depth_maps is None and (debug_output or normal_model != "stablenormal"):
        raw_dir = depth_dir / "_raw_depth_maps"
        if raw_dir.is_dir():
            depth_maps = [
                np.load(raw_dir / f"{Path(n).stem}.npy").astype(np.float32)
                for n in pose_names
            ]
        elif (depth_dir / "depth_maps").is_dir():
            depth_maps = [
                np.load(depth_dir / "depth_maps" / f"{Path(n).stem}.npy").astype(np.float32)
                for n in pose_names
            ]

    with ctx.timer("extract_and_polish_normals"):
        def _save_normal_disk(idx: int, stem: str, norm_map: np.ndarray, orig_rgb: np.ndarray, dmap: np.ndarray | None):
            norm_map = np.asarray(norm_map, dtype=np.float32)
            expected_shape = (*orig_rgb.shape[:2], 3)
            if norm_map.shape != expected_shape or not np.isfinite(norm_map).all():
                raise RuntimeError(f"Normal estimator returned invalid map for {pose_names[idx]}")
            if return_maps:
                normal_maps[idx] = norm_map
            np.save(normals_dir / f"{stem}.npy", norm_map.astype(np.float16))
            if debug_output:
                valid_mask = (dmap > 0.2) if dmap is not None else None
                norm_rgb = colorize_normals(norm_map, valid_mask=valid_mask)
                if norm_rgb.shape[:2] != orig_rgb.shape[:2]:
                    norm_rgb = cv2.resize(norm_rgb, (orig_rgb.shape[1], orig_rgb.shape[0]),
                                          interpolation=cv2.INTER_NEAREST)
                composite_norm = np.hstack([orig_rgb, norm_rgb])
                comp_bgr = cv2.cvtColor(composite_norm, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(normal_images_dir / f"{stem}.jpg"), comp_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])

        if normal_model == "stablenormal":
            ctx.note(f"Running StableNormal Turbo model inference for surface normals (res={normal_res})")
            if normal_estimator is None:
                from stable_normal import StableNormalEstimator
                device = "cuda" if torch.cuda.is_available() else "cpu"
                with StableNormalEstimator(device=device, resolution=normal_res) as local_est:
                    _run_stablenormal_loop(local_est, pose_names, images, depth_maps, _save_normal_disk)
            else:
                _run_stablenormal_loop(normal_estimator, pose_names, images, depth_maps, _save_normal_disk)
        else:
            if depth_maps is None:
                raise ValueError("depth_maps required for depth_gradient normal estimation")
            pending_saves: deque[Any] = deque()
            with ThreadPoolExecutor(max_workers=4) as save_pool:
                for i, (name, dmap) in enumerate(zip(pose_names, depth_maps)):
                    orig_rgb = images[i]
                    norm_map = extract_and_polish_normals(dmap, scene.intrinsics, rgb_guide=orig_rgb)
                    stem = Path(name).stem
                    pending_saves.append(save_pool.submit(_save_normal_disk, i, stem, norm_map, orig_rgb, dmap))
                    if len(pending_saves) >= 8:
                        pending_saves.popleft().result()
                while pending_saves:
                    pending_saves.popleft().result()

    if return_maps:
        normal_maps = _validate_normal_outputs(normal_maps, images, pose_names)
    _estimate_missing_recovered_normals(
        workspace,
        normal_estimator=normal_estimator,
        normal_model=normal_model,
        normal_res=normal_res,
        intrinsics=scene.intrinsics,
        ctx=ctx,
    )
    vram_substeps["extract_and_polish_normals"] = _get_vram_info()
    if isinstance(cache_signature, str):
        _update_phase2_manifest(
            depth_dir, cache_signature, image_names=pose_names,
            normal_model_revision=normal_model_revision,
            normal_complete=True,
        )
    ctx.note(f"Estimated surface normals using {normal_model}")
    return normal_maps, vram_substeps


def run_scan_depth_cleaning(
    workspace: Path,
    ctx: StepContext,
    depth_maps: list[np.ndarray] | None = None,
    normal_maps: list[np.ndarray] | None = None,
    debug_output: bool = False,
    vram_substeps: dict[str, dict[str, float]] | None = None,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
    process_res: int = PROCESS_RES,
    cache_signature: str | None = None,
    device: str | None = None,
    gpu_lock: Any | None = None,
    out_geom_normals: dict[str, np.ndarray] | None = None,
    geom_normals_dir: Path | None = None,
) -> list[np.ndarray]:
    """Execute depth map cleaning, filtering, and final disk persistence for a single scan."""
    import shutil

    if vram_substeps is None:
        vram_substeps = {}

    scene = _scene_manifest(workspace)
    depth_dir = workspace / "depth"
    maps_dir = depth_dir / "depth_maps"
    maps_dir.mkdir(exist_ok=True)
    normals_dir = depth_dir / "normal_maps"

    poses_path = depth_dir / "poses_da3.npz"
    if not poses_path.exists():
        raise FileNotFoundError(f"Poses file {poses_path} missing. Run depth pass first.")
    poses_data = np.load(poses_path, allow_pickle=True)
    pose_names = [str(n) for n in poses_data["names"]]
    w2c = poses_data["w2c"]
    if cache_signature is None:
        cache_signature = _read_phase2_manifest(depth_dir).get("run_signature")
    images = _LazyImages(_registered_image_paths(workspace, pose_names))
    if isinstance(cache_signature, str) and _phase2_cache_state(
            workspace, pose_names, cache_signature)["clean"]:
        ctx.note(f"Using current cleaned depth maps for all {len(pose_names)} registered frames.")
        return _validate_depth_outputs(
            [np.load(maps_dir / f"{Path(n).stem}.npy").astype(np.float32) for n in pose_names],
            images, pose_names, allow_zero=True,
        )
    c2w_gl = np.stack([np.linalg.inv(p.astype(np.float64)) @ _FLIP_YZ for p in w2c])

    raw_dir = depth_dir / "_raw_depth_maps"

    if depth_maps is None:
        if _has_frame_maps(raw_dir, pose_names):
            depth_maps = [
                np.load(raw_dir / f"{Path(n).stem}.npy").astype(np.float32)
                for n in pose_names
            ]
        elif not isinstance(cache_signature, str) and _has_frame_maps(maps_dir, pose_names):
            depth_maps = [
                np.load(maps_dir / f"{Path(n).stem}.npy").astype(np.float32)
                for n in pose_names
            ]
        else:
            raise FileNotFoundError(
                f"No complete current raw depth maps found for {len(pose_names)} registered frames in {depth_dir}"
            )

    if normal_maps is None:
        normal_maps = [
            np.load(normals_dir / f"{Path(n).stem}.npy").astype(np.float32)
            if (normals_dir / f"{Path(n).stem}.npy").is_file() else None
            for n in pose_names
        ]

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    clean_gpu_guard = (
        gpu_lock if (gpu_lock is not None and str(device).startswith("cuda"))
        else contextlib.nullcontext()
    )
    with ctx.timer("clean_depth_maps"), clean_gpu_guard:
        if geom_normals_dir is not None and (normal_maps is None or all(n is None for n in normal_maps)):
            geom_normals_dir.mkdir(parents=True, exist_ok=True)
            save_pending: deque[Any] = deque()

            def _save_geom_normal(path: Path, arr_f16: np.ndarray) -> None:
                tmp = path.with_name(f".{path.name}.tmp.npy")
                np.save(tmp, arr_f16)
                tmp.replace(path)

            with ThreadPoolExecutor(max_workers=4) as normal_save_pool:
                for idx_n, (name, dmap) in enumerate(zip(pose_names, depth_maps)):
                    n_f16 = compute_surface_normals(dmap, scene.intrinsics, device=device).astype(np.float16)
                    out_path = geom_normals_dir / f"{Path(name).stem}.npy"
                    save_pending.append(normal_save_pool.submit(_save_geom_normal, out_path, n_f16))
                    if len(save_pending) >= 8:
                        save_pending.popleft().result()
                    if (idx_n + 1) % 100 == 0 and str(device).startswith("cuda") and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                while save_pending:
                    save_pending.popleft().result()
            if str(device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            normal_maps = _DiskNormalCache(geom_normals_dir, pose_names)
        elif out_geom_normals is not None and (normal_maps is None or all(n is None for n in normal_maps)):
            computed_normals: list[np.ndarray] = []
            for idx_n, (name, dmap) in enumerate(zip(pose_names, depth_maps)):
                n_f16 = compute_surface_normals(dmap, scene.intrinsics, device=device).astype(np.float16)
                out_geom_normals[name] = n_f16
                computed_normals.append(n_f16)
                if (idx_n + 1) % 100 == 0 and str(device).startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if str(device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            normal_maps = computed_normals
        cleaned_maps, clean_stats = clean_all_depth_maps(
            depth_maps=depth_maps,
            images=images,
            c2w_mats=c2w_gl,
            intrinsics=scene.intrinsics,
            normal_maps=normal_maps,
            max_depth_gradient=MAX_DEPTH_GRADIENT,
            enable_saturation_mask=True,
            enable_depth_ceiling=True,
            max_grazing_angle_deg=MAX_GRAZING_ANGLE_DEG,
            enable_discontinuity_cleaning=True,
            discontinuity_gradient_threshold=0.045,
            enable_freespace_filter=True,
            freespace_margin_m=0.08,
            max_freespace_violations=0,
            enable_depth_alignment=True,
            alignment_margin_m=0.08,
            min_consensus_views=0,
            device=device,
            in_place=True,
        )
        if hasattr(normal_maps, "clear"):
            normal_maps.clear()
        depth_maps = _validate_depth_outputs(
            cleaned_maps, images, pose_names, allow_zero=True)
        ctx.note(
            f"Cleaned & aligned depth maps on {device}: cleared {int(clean_stats['saturation']):,} bloom, "
            f"{int(clean_stats['ceiling']):,} ceiling, {int(clean_stats['gradient']):,} edge-gradient, "
            f"{int(clean_stats['discontinuity']):,} discontinuity ramps, {int(clean_stats['grazing']):,} grazing, "
            f"{int(clean_stats['freespace']):,} free-space phantoms, {int(clean_stats['uncorroborated']):,} uncorroborated floaters, "
            f"and aligned {int(clean_stats['aligned_pixels']):,} multi-view pixels (mean adj: {clean_stats['mean_adjustment_m']*100:.2f} cm)"
        )
    vram_substeps["clean_depth_maps"] = _get_vram_info() if device == "cuda" else {}

    with ctx.timer("write_depth_maps"):
        def _save_dmap(item):
            name, dmap = item
            np.save(maps_dir / f"{Path(name).stem}.npy", dmap.astype(np.float16))

        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(_save_dmap, zip(pose_names, depth_maps)))
    vram_substeps["write_depth_maps"] = _get_vram_info() if device == "cuda" else {}

    # Drop temporary raw depth maps after cleaning succeeded
    shutil.rmtree(raw_dir, ignore_errors=True)
    if isinstance(cache_signature, str):
        _update_phase2_manifest(
            depth_dir, cache_signature,
            image_names=pose_names,
            raw_complete=False,
            clean_complete=True,
            normal_complete=_phase2_cache_state(workspace, pose_names, cache_signature)["normals"],
            cloud_complete=False,
        )

    finite = np.concatenate([d[np.isfinite(d)].ravel()[::97] for d in depth_maps])
    depth_p05, depth_p95 = float(np.percentile(finite, 5)), float(np.percentile(finite, 95))
    ctx.metric("depth_m", {
        "median": round(float(np.median(finite)), 3),
        "p05": round(depth_p05, 3),
        "p95": round(depth_p95, 3),
    })

    if debug_output:
        depth_images_dir = depth_dir / "depth_images"
        depth_images_dir.mkdir(exist_ok=True)

        with ctx.timer("write_depth_images"):
            def _save_depth_image(i):
                name = pose_names[i]
                dmap = depth_maps[i]
                orig_rgb = images[i]
                depth_rgb = _colorize_depth(dmap, depth_p05, depth_p95)
                if depth_rgb.shape[:2] != orig_rgb.shape[:2]:
                    depth_rgb = cv2.resize(depth_rgb, (orig_rgb.shape[1], orig_rgb.shape[0]),
                                            interpolation=cv2.INTER_NEAREST)
                composite = np.hstack([orig_rgb, depth_rgb])
                Image.fromarray(composite).save(depth_images_dir / f"{Path(name).stem}.jpg", quality=90)

            with ThreadPoolExecutor(max_workers=8) as executor:
                list(executor.map(_save_depth_image, range(len(pose_names))))
        vram_substeps["write_depth_images"] = _get_vram_info() if device == "cuda" else {}

    n_frames = len(pose_names)
    ctx.metric("frames_processed", n_frames)
    if "build_poses" in ctx.timings:
        update_pipeline_stats(workspace, "depth_pose_validation", ctx.timings["build_poses"], n_frames)
    if "da3_inference" in ctx.timings:
        update_pipeline_stats(workspace, "da3_depth_inference", ctx.timings["da3_inference"], n_frames)
    if "guided_filter" in ctx.timings:
        update_pipeline_stats(workspace, "guided_depth_filtering", ctx.timings["guided_filter"], n_frames)
    if "extract_and_polish_normals" in ctx.timings:
        update_pipeline_stats(workspace, "surface_normal_polishing", ctx.timings["extract_and_polish_normals"], n_frames)

    if debug_output:
        normal_images_dir = depth_dir / "normal_images"
        summary_md = [
            "# Multi-View Depth & Surface Normal Estimation Summary (Step 2)",
            "",
            f"**Workspace:** `{workspace}`  ",
            f"**Model:** `DA3-Base` (Test Resolution: `{process_res}px`, Window: `N={chunk_size}, K={overlap}`)  ",
            f"**Device:** `{device}`  ",
            f"**Total Frames Processed:** `{len(pose_names)}`  ",
            "",
            "## Depth Distribution",
            "",
            f"- **Median Depth:** `{np.median(finite):.2f} m`",
            f"- **5th Percentile (p05):** `{depth_p05:.2f} m`",
            f"- **95th Percentile (p95):** `{depth_p95:.2f} m`",
            "",
            "## Diagnostic Artifacts",
            "",
            f"- **Side-by-Side RGB | Depth Images:** [`{depth_images_dir}`](file://{depth_images_dir})",
            f"- **Side-by-Side RGB | Normal Images:** [`{normal_images_dir}`](file://{normal_images_dir})",
            f"- **Dense Float32 Metric Depth Maps:** [`{maps_dir}`](file://{maps_dir})",
            f"- **Dense Float32 Unit Normal Maps:** [`{normals_dir}`](file://{normals_dir})",
            f"- **Camera Extrinsics & Intrinsics:** [`{depth_dir / 'poses_da3.npz'}`](file://{depth_dir / 'poses_da3.npz'})",
            "",
            "## Execution Time & VRAM Profile",
            "",
            "| Substep | Time (s) | VRAM Alloc (GB) | VRAM Reserved (GB) | VRAM Peak (GB) |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
        for step_name, t_val in ctx.timings.items():
            vr = vram_substeps.get(step_name, {})
            alloc = f"{vr.get('alloc_gb', 0.0):.2f}" if vr else "-"
            res = f"{vr.get('reserved_gb', 0.0):.2f}" if vr else "-"
            peak = f"{vr.get('peak_gb', 0.0):.2f}" if vr else "-"
            summary_md.append(f"| `{step_name}` | **{t_val:.1f}s** | {alloc} | {res} | {peak} |")

        summary_md_path = depth_dir / "depth_inference_summary.md"
        summary_md_path.write_text("\n".join(summary_md), encoding="utf-8")

    return depth_maps


def run_depth_estimation_substep(
    workspace: Path,
    ctx: StepContext,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
    process_res: int = PROCESS_RES,
    enable_guided_filter: bool = False,
    enable_sparse_anchor: bool = False,
    enable_global_depth_graph: bool = False,
    normal_model: str = "stablenormal",
    normal_res: int = 768,
    debug_output: bool = False,
    estimator: DepthPriorEstimator | None = None,
    normal_estimator: Any | None = None,
) -> tuple[list[np.ndarray], list[str], np.ndarray, np.ndarray]:
    """Substep 1/2: Multi-View DA3 sliding window depth estimation & guided filtering."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    own_estimator = estimator is None
    if own_estimator:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.backends.cudnn.benchmark = True
            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("high")
        estimator = DepthPriorEstimator(device=device, process_res=process_res)

    try:
        depth_maps, pose_names, w2c, k_mats, vram_substeps = run_scan_depth_estimation(
            workspace=workspace,
            ctx=ctx,
            estimator=estimator,
            chunk_size=chunk_size,
            overlap=overlap,
            process_res=process_res,
            enable_guided_filter=enable_guided_filter,
            enable_sparse_anchor=enable_sparse_anchor,
            enable_global_depth_graph=enable_global_depth_graph,
        )
    finally:
        if own_estimator:
            del estimator
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    normal_maps, vram_norm = run_scan_normal_estimation(
        workspace=workspace,
        ctx=ctx,
        normal_estimator=normal_estimator,
        normal_model=normal_model,
        normal_res=normal_res,
        debug_output=debug_output,
        depth_maps=depth_maps,
        vram_substeps=vram_substeps,
    )
    vram_substeps.update(vram_norm)

    cleaned_maps = run_scan_depth_cleaning(
        workspace=workspace,
        ctx=ctx,
        depth_maps=depth_maps,
        normal_maps=normal_maps,
        debug_output=debug_output,
        vram_substeps=vram_substeps,
        chunk_size=chunk_size,
        overlap=overlap,
        process_res=process_res,
    )

    return cleaned_maps, pose_names, w2c, k_mats



def run_tsdf_substep(
    workspace: Path,
    ctx: StepContext,
    voxel_size: float = VOXEL_DOWNSAMPLE_M,
    min_weight: float = 2.0,
    max_surfels: int = 500_000,
    debug_output: bool = False,
    device: str | None = None,
    recovery_manifest: Path | None = None,
    cloud_output_path: Path | None = None,
) -> None:
    """Substep 4d: Volumetric TSDF Fusion & Multi-Scale Zero-Crossing Surfel Extraction."""
    scene = _scene_manifest(workspace)
    sparse_dir = workspace / "sparse" / "0"
    depth_dir = workspace / "depth"
    maps_dir = depth_dir / "depth_maps"
    poses_path = depth_dir / "poses_da3.npz"

    if not poses_path.exists():
        raise FileNotFoundError(f"Poses file {poses_path} missing. Run --substep depth first.")

    poses_data = np.load(poses_path, allow_pickle=True)
    pose_names = [str(n) for n in poses_data["names"]]
    w2c = poses_data["w2c"]

    align_path = depth_dir / ALIGNMENT_FILENAME
    if align_path.is_file():
        depth_rejected = set(json.loads(align_path.read_text()).get("depth_rejected", []))
        keep = [i for i, name in enumerate(pose_names) if name not in depth_rejected]
        pose_names = [pose_names[i] for i in keep]
        w2c = w2c[keep]
    if not pose_names:
        raise RuntimeError("No depth-accepted frames are available for TSDF fusion")

    c2w_gl = np.stack([np.linalg.inv(p.astype(np.float64)) @ _FLIP_YZ for p in w2c])
    kf_by_name = {Path(k.file_path).name: k for k in scene.keyframes()}
    keyframes = [dataclasses.replace(kf_by_name[n], transform_matrix=c2w_gl[i])
                 for i, n in enumerate(pose_names)]

    depth_maps = [np.load(maps_dir / f"{Path(n).stem}.npy").astype(np.float32) for n in pose_names]
    expected_K = np.asarray([[scene.intrinsics.fl_x, 0, scene.intrinsics.cx],
                             [0, scene.intrinsics.fl_y, scene.intrinsics.cy],
                             [0, 0, 1]], dtype=np.float64)
    recovered = _load_recovered_frame_sidecars(
        workspace, recovery_manifest, expected_intrinsics=expected_K)
    recovered_names = {row["name"] for row in recovered}
    if recovered_names & set(pose_names):
        raise ValueError("Recovered frames duplicate registered TSDF keyframes")
    for row in recovered:
        keyframes.append(_recovered_keyframe(
            row["name"], row["image_path"],
            row["camera_to_world_cv"] @ _FLIP_YZ, row["intrinsics"],
        ))
        depth_maps.append(row["depth"])
        pose_names.append(row["name"])
    image_paths = {path.name: path for path in _image_files(workspace / "images")}
    images = _LazyImages([image_paths[name] for name in pose_names])

    points = parse_points3D_txt(sparse_dir / "points3D.txt")
    sparse_xyz = np.array([p["xyz"] for p in points.values()]) if points else None

    # Compute bounding box
    if sparse_xyz is not None and len(sparse_xyz) >= 10:
        p01 = np.percentile(sparse_xyz, 0.5, axis=0)
        p99 = np.percentile(sparse_xyz, 99.5, axis=0)
        margin = 0.6
        bbox_min = p01 - margin
        bbox_max = p99 + margin
    else:
        cam_pos = np.array([kf.transform_matrix[:3, 3] for kf in keyframes])
        bbox_min = np.min(cam_pos, axis=0) - 2.5
        bbox_max = np.max(cam_pos, axis=0) + 2.5

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ctx.note(f"Initializing TSDF Volume (voxel_size={voxel_size*100:.1f}cm, device={device}, "
             f"bbox=[{bbox_min[0]:.2f}, {bbox_min[1]:.2f}, {bbox_min[2]:.2f}] -> "
             f"[{bbox_max[0]:.2f}, {bbox_max[1]:.2f}, {bbox_max[2]:.2f}])...")

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    volume = TSDFVolume(
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        voxel_size=voxel_size,
        device=device,
    )
    vram_init = _get_vram_info()
    ctx.note(f"Allocated TSDF grid ({volume.nx} × {volume.ny} × {volume.nz} voxels, "
             f"{volume.nx * volume.ny * volume.nz / 1e6:.2f}M cells). VRAM: {vram_init.get('alloc_gb', 0.0):.2f} GB")

    with ctx.timer("tsdf_integration"):
        for i, (name, dmap) in enumerate(zip(pose_names, depth_maps)):
            rgb_img = images[i]
            volume.integrate_frame(
                depth_map=dmap,
                rgb_img=rgb_img,
                c2w=keyframes[i].transform_matrix,
                intrinsics=scene.intrinsics,
            )
            if (i + 1) % 100 == 0 or (i + 1) == len(pose_names):
                ctx.note(f"Integrated {i + 1}/{len(pose_names)} keyframes into TSDF volume...")

    vram_integrated = _get_vram_info()

    with ctx.timer("tsdf_multiscale_extraction"):
        cloud = volume.extract_multiscale_surfels(
            min_weight=min_weight,
            max_surfels=max_surfels,
        )

    vram_extracted = _get_vram_info()
    elapsed_total = time.time() - t0

    # Save output surfels
    ply_path = Path(cloud_output_path) if cloud_output_path is not None else depth_dir / "points3D_depth.ply"
    ply_path.parent.mkdir(parents=True, exist_ok=True)
    cloud.to_ply(ply_path)

    if debug_output:
        pos = cloud.positions
        rgb_u8 = np.clip(cloud.colors_rgb * 255.0, 0, 255).astype(np.uint8)
        min_b, max_b = np.min(pos, axis=0), np.max(pos, axis=0)
        dims = max_b - min_b
        mean_scale = float(np.mean(cloud.scales_2d))
        preview_dir = depth_dir / "preview"
        preview_dir.mkdir(exist_ok=True)
        try:
            from preview_cloud import render as render_preview, intrinsics as colmap_intrinsics
            from scene.colmap_loader import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary
            extr = read_extrinsics_binary(sparse_dir / "images.bin")
            intr = read_intrinsics_binary(sparse_dir / "cameras.bin")
            im_list = sorted(extr.values(), key=lambda im: im.name)
            step = max(1, len(im_list) // 8)
            for im in im_list[::step][:8]:
                cam = intr[im.camera_id]
                fx, fy, cx, cy = colmap_intrinsics(cam)
                prev_img = render_preview(pos.astype(np.float64), rgb_u8,
                                          qvec2rotmat(im.qvec), im.tvec,
                                          fx, fy, cx, cy, cam.width, cam.height)
                prev_img.save(preview_dir / f"{Path(im.name).stem}.png")
            ctx.note(f"Rendered diagnostic camera previews to {preview_dir}")
        except Exception as e:
            ctx.note(f"Preview rendering notice: {e}")

    # Write Markdown Summary Report
    t_tsdf = ctx.timings.get("tsdf_integration", 0.0) + ctx.timings.get("tsdf_multiscale_extraction", 0.0)
    ctx.metric("frames_processed", len(pose_names))
    update_pipeline_stats(workspace, "tsdf_volumetric_fusion", t_tsdf, len(pose_names))

    if debug_output:
        tsdf_summary_md = [
            "# Volumetric TSDF Fusion & Multi-Scale Surfel Extraction (Step 2 - TSDF)",
            "",
            f"**Workspace:** `{workspace}`  ",
            f"**Output PLY:** [`{ply_path}`](file://{ply_path})  ",
            f"**Extracted Surfels:** **`{len(cloud):,}`** (Single-manifold shell, 0 multi-layer slab thickness)  ",
            f"**Bounding Box:** `{dims[0]:.2f}m` (W) × `{dims[1]:.2f}m` (L) × `{dims[2]:.2f}m` (H)  ",
            rf"**Mean Surfel Scale ($\sigma$):** `{mean_scale * 100:.2f} cm`  ",
            f"**Total Execution Time:** `{elapsed_total:.1f}s`  ",
            "",
            "## TSDF Grid & Multi-Scale Parameters",
            "",
            f"- **Base Voxel Resolution:** `{voxel_size * 100:.1f} cm` ({volume.nx} × {volume.ny} × {volume.nz} voxels)",
            f"- **Minimum Integration Weight Floor:** `{min_weight}`",
            "- **Hierarchical Multi-Scale Decimation:**",
            r"  - **Tier 0 (Corners / Edges):** Full 1.5 cm density, $\sigma = 1.1\text{cm}$",
            r"  - **Tier 1 (Curved Geometry):** 3.0 cm stride, $\sigma = 2.2\text{cm}$",
            r"  - **Tier 2 (Planar Walls / Floor):** 6.0 cm stride, $\sigma = 4.5\text{cm}$",
            "",
            "## VRAM & Runtime Breakdown",
            "",
            f"- **Grid Allocation VRAM:** `{vram_init.get('alloc_gb', 0.0):.2f} GB` (Reserved: `{vram_init.get('reserved_gb', 0.0):.2f} GB`)",
            f"- **Peak Integration VRAM:** `{vram_integrated.get('peak_gb', 0.0):.2f} GB`",
            f"- **Post-Extraction VRAM:** `{vram_extracted.get('alloc_gb', 0.0):.2f} GB`",
            "",
            "## Diagnostic Artifacts",
            "",
            f"- **Camera Projections Preview:** [`{preview_dir}`](file://{preview_dir})",
            f"- **Extracted Surfel Cloud:** [`{ply_path}`](file://{ply_path})",
        ]
        summary_file = depth_dir / "tsdf_summary.md"
        summary_file.write_text("\n".join(tsdf_summary_md), encoding="utf-8")
    ctx.note(f"TSDF fusion complete ({len(cloud):,} surfels)")


def run_surfels_substep(
    workspace: Path,
    ctx: StepContext,
    voxel_downsample_m: float = VOXEL_DOWNSAMPLE_M,
    min_consensus: int = 1,
    max_grazing_angle_deg: float = MAX_GRAZING_ANGLE_DEG,
    enable_sor: bool = True,
    sor_k: int = 20,
    sor_std_mul: float = 2.8,
    enable_normal_consensus: bool = True,
    enable_saturation_mask: bool = True,
    enable_freespace_filter: bool = False,
    max_freespace_violations: int = 2,
    freespace_margin_m: float = 0.08,
    enable_tube_collapse: bool = True,
    tube_radius_m: float = 0.01,
    tube_length_m: float = 0.15,
    tube_min_normal_cos: float = 0.75,
    enable_multiscale_pyramid: bool = False,
    enable_hybrid_sampling: bool = True,
    hybrid_energy_threshold: float = 0.08,
    hybrid_coarse_stride: int = 3,
    enable_plane_regularization: bool = True,
    plane_fill_spacing: float = 0.05,
    plane_fill_min_dist: float = 0.03,
    enable_storeys: bool = False,
    enable_plane_diagnostics: bool = False,
    debug_output: bool = False,
    normal_device: str | None = None,
    use_depth_normals: bool = False,
    precomputed_normals: dict[str, np.ndarray] | None = None,
    precomputed_normals_dir: Path | None = None,
    recovery_manifest: Path | None = None,
    cloud_output_path: Path | None = None,
) -> None:
    """Substep 2b: Standard unprojection surfel initializer with geometric filtering."""
    scene = _scene_manifest(workspace)
    sparse_dir = workspace / "sparse" / "0"
    depth_dir = workspace / "depth"
    maps_dir = depth_dir / "depth_maps"
    normals_dir = depth_dir / "normal_maps"
    poses_path = depth_dir / "poses_da3.npz"

    if not poses_path.exists():
        raise FileNotFoundError(f"Poses file {poses_path} missing. Run --substep depth first.")

    poses_data = np.load(poses_path, allow_pickle=True)
    pose_names = [str(n) for n in poses_data["names"]]
    w2c = poses_data["w2c"]

    c2w_gl = np.stack([np.linalg.inv(p.astype(np.float64)) @ _FLIP_YZ for p in w2c])
    by_name_arcore = {Path(f["file_path"]).name: np.array(f["transform_matrix"]) for f in scene.frames}

    unreliable = set()
    scale_outliers = set()
    unalignable = set()
    depth_rejected = set()
    align_path = depth_dir / ALIGNMENT_FILENAME
    if align_path.exists():
        alignment = json.loads(align_path.read_text())
        unreliable = set(alignment.get("unreliable", []))
        scale_outliers = set(alignment.get("scale_outliers", []))
        unalignable = (
            set(alignment.get("unalignable", []))
            if "unalignable" in alignment
            else (unreliable - scale_outliers)
        )
        depth_rejected = set(alignment.get("depth_rejected", []))

    upward_candidates = unalignable - scale_outliers
    # A dense-depth rejection or scale outlier removes this view from fusion,
    # leaving its COLMAP pose intact; only genuinely upward (>40 deg) views
    # lacking COLMAP tracks are exempt.
    clean_indices = []
    dropped_align = []
    for i, n in enumerate(pose_names):
        c2w_c = c2w_gl[i]
        is_upward = (n in upward_candidates) and (-c2w_c[1, 2] > np.sin(np.radians(40.0)))
        if n in depth_rejected or (n in unreliable and not is_upward):
            dropped_align.append(n)
            continue
        clean_indices.append(i)

    if dropped_align:
        ctx.note(f"Surfel init: omitted {len(dropped_align)} depth-unreliable keyframe(s); "
                 f"their COLMAP camera poses remain registered: {dropped_align}")
        pose_names = [pose_names[i] for i in clean_indices]
        c2w_gl = c2w_gl[clean_indices]

    kf_by_name = {Path(k.file_path).name: k for k in scene.keyframes()}
    keyframes = [dataclasses.replace(kf_by_name[n], transform_matrix=c2w_gl[i])
                 for i, n in enumerate(pose_names)]

    depth_maps = [np.load(maps_dir / f"{Path(n).stem}.npy").astype(np.float32) for n in pose_names]
    expected_K = np.asarray([[scene.intrinsics.fl_x, 0, scene.intrinsics.cx],
                             [0, scene.intrinsics.fl_y, scene.intrinsics.cy],
                             [0, 0, 1]], dtype=np.float64)
    recovered = _load_recovered_frame_sidecars(
        workspace, recovery_manifest, expected_intrinsics=expected_K)
    recovered_names = {row["name"] for row in recovered}
    if recovered_names & set(pose_names):
        raise ValueError("Recovered frames duplicate accepted surfel keyframes")
    for row in recovered:
        keyframes.append(_recovered_keyframe(
            row["name"], row["image_path"],
            row["camera_to_world_cv"] @ _FLIP_YZ, row["intrinsics"],
        ))
        pose_names.append(row["name"])
        depth_maps.append(row["depth"])
    normal_maps = None
    if precomputed_normals_dir is not None and precomputed_normals_dir.is_dir() and use_depth_normals:
        normal_maps = _DiskNormalCache(precomputed_normals_dir, pose_names)
    elif precomputed_normals is not None and use_depth_normals:
        normal_maps = [
            precomputed_normals[n] if n in precomputed_normals else None
            for n in pose_names
        ]
    elif normals_dir.is_dir() and not use_depth_normals:
        normal_maps = [
            np.load(normals_dir / f"{Path(n).stem}.npy").astype(np.float32)
            if (normals_dir / f"{Path(n).stem}.npy").exists() else None
            for n in pose_names
        ]

    points = parse_points3D_txt(sparse_dir / "points3D.txt")
    sparse_xyz = np.array([p["xyz"] for p in points.values()]) if points else None

    with ctx.timer("surfel_init"):
        initializer = SurfelCloudInitializer(
            voxel_downsample_m=voxel_downsample_m,
            target_surfels=TARGET_SURFELS,
            max_surfels=MAX_SURFELS,
            min_consensus=min_consensus,
            max_depth_gradient=MAX_DEPTH_GRADIENT,
            max_grazing_angle_deg=max_grazing_angle_deg,
            enable_sor=enable_sor,
            sor_k=sor_k,
            sor_std_mul=sor_std_mul,
            enable_saturation_mask=enable_saturation_mask,
            enable_freespace_filter=enable_freespace_filter,
            max_freespace_violations=max_freespace_violations,
            freespace_margin_m=freespace_margin_m,
            enable_normal_consensus=enable_normal_consensus,
            enable_global_carving=False,
            enable_tube_collapse=enable_tube_collapse,
            tube_radius_m=tube_radius_m,
            tube_length_m=tube_length_m,
            tube_min_normal_cos=tube_min_normal_cos,
            enable_multiscale_pyramid=enable_multiscale_pyramid,
            enable_hybrid_sampling=enable_hybrid_sampling,
            hybrid_energy_threshold=hybrid_energy_threshold,
            hybrid_coarse_stride=hybrid_coarse_stride,
            normal_device=normal_device,
        )
        cloud = initializer.initialize_from_keyframes(
            keyframes=keyframes,
            depth_maps=depth_maps,
            intrinsics=scene.intrinsics,
            sparse_points_3d=None,
            conf_maps=(
                [None] * (len(pose_names) - len(recovered))
                + [row["confidence"] for row in recovered]
                if any(row["confidence"] is not None for row in recovered) else None
            ),
            normal_maps=normal_maps,
            min_conf=MIN_CONF,
        )
        if hasattr(normal_maps, "clear"):
            normal_maps.clear()
        ctx.note(f"Initialized continuous refined surfel cloud: {len(cloud):,} surfels")

    # Export main points3D_depth.ply and diagnostic unregularized cloud
    depth_ply_path = (Path(cloud_output_path) if cloud_output_path is not None
                      else depth_dir / "points3D_depth.ply")
    depth_ply_path.parent.mkdir(parents=True, exist_ok=True)
    cloud.to_ply(depth_ply_path)
    diag_dir = depth_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    cloud.to_ply(diag_dir / "unregularized_pointcloud.ply")

    # Planar Regularization: Snap Manhattan walls and horizontal floors/ceilings,
    # and re-sample planar surfaces into equidistant lattices with harmonized colors
    reg_report = None
    if enable_plane_regularization:
        with ctx.timer("plane_regularization"):
            try:
                from regularize_planes import regularize, default_args
                # Prior-guided detect_up(up=None) keeps planes orthogonal in each scan's own
                # gravity frame rather than shearing tilted rooms toward world [0, 1, 0].
                reg_args = default_args(
                    up=None,
                    dist_thr=0.05,
                    wall_tol=10.0,
                    floor_tol=8.0,
                    max_sloped_deg=60.0,
                    min_bbox_area=5.0,
                    normal_tol=28.0,
                    min_inliers=500,
                    merge_angle=15.0,
                    max_gap=0.25,
                    max_furniture_gap=0.70,
                    fill=plane_fill_spacing,
                    fill_min_dist=plane_fill_min_dist,
                    fill_cell=0.08,
                    fill_close=1,
                    fill_max_hole=1.5,
                    no_storeys=not enable_storeys,
                )
                reg_report = regularize(depth_ply_path, depth_ply_path, reg_args,
                                        write_diagnostics=debug_output)
                ctx.note(
                    f"Plane Regularization applied: {len(reg_report['groups'])} groups, "
                    f"{len(reg_report.get('fill', []))} surfaces regularized into {plane_fill_spacing*100:.1f}cm lattices. "
                    f"Output: {depth_ply_path}"
                )
                if debug_output and "roof_data" in reg_report:
                    rd = reg_report["roof_data"]
                    ctx.note(f"Roof data saved to {reg_report.get('roof_data_file')}: type={rd.get('roof_type')}, formula: {rd.get('equation') or rd.get('height')}")
            except Exception as e:
                ctx.note(f"Plane regularization notice: {e}")

    # Record machine-readable surfel and plane stats into pipeline_stats.json
    n_clean = len(pose_names)
    ctx.metric("frames_processed", n_clean)
    if "surfel_init" in ctx.timings:
        update_pipeline_stats(workspace, "surfel_cloud_initialization", ctx.timings["surfel_init"], n_clean)
    if "plane_regularization" in ctx.timings:
        update_pipeline_stats(workspace, "plane_regularization_and_lattice_infill", ctx.timings["plane_regularization"], n_clean)

    # Read the final regularized point cloud for downstream stats & previews
    from plyfile import PlyData
    ply_final = PlyData.read(str(depth_ply_path))
    v_data = ply_final["vertex"].data
    pos = np.stack([v_data["x"], v_data["y"], v_data["z"]], axis=1).astype(np.float64)
    if "red" in v_data.dtype.names and "green" in v_data.dtype.names and "blue" in v_data.dtype.names:
        rgb_u8 = np.stack([v_data["red"], v_data["green"], v_data["blue"]], axis=1).astype(np.uint8)
    else:
        rgb_u8 = np.clip(cloud.colors_rgb * 255.0, 0, 255).astype(np.uint8)
    n_surfels = len(pos)
    mean_scale = float(np.mean(v_data["scale_u"])) if "scale_u" in v_data.dtype.names else float(np.mean(cloud.scales_2d))

    # Diagnostic 4-vertex non-orthogonal plane enclosure analysis (MEQ)
    plane_report = None
    if enable_plane_diagnostics:
        try:
            from regularize_planes import diagnose_planes_quads

            artifact_dir = ctx.artifacts_dir if (ctx.artifacts_dir and ctx.artifacts_dir.is_dir()) else None
            pre_planes = reg_report.get("planes") if (reg_report and "planes" in reg_report) else None
            plane_report = diagnose_planes_quads(
                depth_ply_path=depth_ply_path,
                output_dir=depth_dir,
                artifact_dir=artifact_dir,
                min_area=2.0,
                pre_extracted_planes=pre_planes,
            )
            ctx.note(
                f"Plane MEQ diagnostic: extracted {len(plane_report['planes'])} planes with 4-vertex enclosures. "
                f"Artifact report: {plane_report['report_path']}"
            )
        except Exception as e:
            ctx.note(f"Plane MEQ diagnostic skipped: {e}")

    # Compute bounding box and geometry stats
    min_b = np.min(pos, axis=0)
    max_b = np.max(pos, axis=0)
    dims = max_b - min_b

    if debug_output:
        preview_dir = depth_dir / "preview"
        preview_dir.mkdir(exist_ok=True)
        try:
            from preview_cloud import render as render_preview, intrinsics as colmap_intrinsics
            from scene.colmap_loader import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary
            extr = read_extrinsics_binary(sparse_dir / "images.bin")
            intr = read_intrinsics_binary(sparse_dir / "cameras.bin")
            im_list = sorted(extr.values(), key=lambda im: im.name)
            step = max(1, len(im_list) // 8)
            for im in im_list[::step][:8]:
                cam = intr[im.camera_id]
                fx, fy, cx, cy = colmap_intrinsics(cam)
                prev_img = render_preview(pos.astype(np.float64), rgb_u8,
                                          qvec2rotmat(im.qvec), im.tvec,
                                          fx, fy, cx, cy, cam.width, cam.height)
                prev_img.save(preview_dir / f"{Path(im.name).stem}.png")
            ctx.note(f"Rendered diagnostic camera previews to {preview_dir}")
        except Exception as e:
            ctx.note(f"Camera preview rendering notice: {e}")

    if debug_output:
        surfel_summary_md = [
            "# Surfel Cloud Initialization Summary (Step 2)",
            "",
            f"**Workspace:** `{workspace}`  ",
            f"**Output PLY:** [`{depth_ply_path}`](file://{depth_ply_path})  ",
            f"**Total Surfels:** **`{n_surfels:,}`**  ",
            f"**Bounding Box:** `{dims[0]:.2f}m` (W) × `{dims[1]:.2f}m` (L) × `{dims[2]:.2f}m` (H)  ",
            rf"**Mean Surfel Scale ($\sigma$):** `{mean_scale * 100:.2f} cm`  ",
            "",
            "## Geometric Filtering & Processing Flags",
            "",
            f"- **Hybrid Dual-Guided Adaptive Sampling:** `{'Enabled' if enable_hybrid_sampling else 'Disabled'}` (threshold={hybrid_energy_threshold}, coarse_stride={hybrid_coarse_stride})",
            f"- **Normal Tube Collapse:** `{'Enabled' if enable_tube_collapse else 'Disabled'}` (radius={tube_radius_m*100:.1f}cm, length={tube_length_m*100:.1f}cm)",
            f"- **Multi-Scale Surfel Pyramids:** `{'Enabled' if enable_multiscale_pyramid else 'Disabled'}`",
            f"- **Voxel Grid Size:** `{voxel_downsample_m * 100:.1f} cm` (applied: `{getattr(cloud, 'applied_voxel_size_m', voxel_downsample_m) * 100:.1f} cm`)",
            f"- **Dynamic Saturation / Bloom Masking:** `{'Enabled' if enable_saturation_mask else 'Disabled'}`",
            f"- **Cross-View Free-Space Carving:** `{'Enabled' if enable_freespace_filter else 'Disabled'}`",
            f"- **Multi-View Normal Consensus Regularization:** `{'Enabled' if enable_normal_consensus else 'Disabled'}`",
            f"- **Depth Discontinuity Gradient Filter:** `max_grad = {MAX_DEPTH_GRADIENT}`",
            f"- **Plane Regularization & Snapping:** `{'Enabled' if reg_report else 'Disabled'}`"
            + (f" ({len(reg_report['groups'])} groups, {len(reg_report.get('fill', []))} lattices resampled at {plane_fill_spacing*100:.1f}cm)" if reg_report else ""),
            f"- **Plane Non-Orthogonal MEQ Diagnostics:** `{'Enabled' if plane_report else 'Disabled'}`"
            + (f" ({len(plane_report['planes'])} planes detected with 4-vertex enclosures)" if plane_report else ""),
            f"- **Grazing Angle Filter:** `max_angle = {MAX_GRAZING_ANGLE_DEG}°`",
            "",
            "## Diagnostic Artifacts",
            "",
            f"- **Camera Projections Preview:** [`{preview_dir}`](file://{preview_dir})",
            f"- **Surfel Binary PLY (snapped & regularized):** [`{depth_ply_path}`](file://{depth_ply_path})",
            f"- **Colored Diagnostic PLY:** [`{depth_dir / 'points3D_depth_planes_colored.ply'}`](file://{depth_dir / 'points3D_depth_planes_colored.ply'})",
            f"- **Planes Legend:** [`{depth_dir / 'planes_legend.md'}`](file://{depth_dir / 'planes_legend.md'})",
        ]
        summary_file = depth_dir / "surfel_init_summary.md"
        summary_file.write_text("\n".join(surfel_summary_md), encoding="utf-8")


def _build_recovery_view_cloud(scene: Path, info: dict[str, Any]) -> Path:
    """Cache a deterministic, registered-depth-only point sample for recovery view scoring."""
    depth_dir = scene / "depth"
    poses_path = depth_dir / "poses_da3.npz"
    alignment_path = depth_dir / ALIGNMENT_FILENAME
    output_path = depth_dir / "recovery_view_cloud.npz"
    with np.load(poses_path, allow_pickle=False) as poses:
        names = [str(name) for name in poses["names"]]
        w2c = np.asarray(poses["w2c"], dtype=np.float64)
        intrinsics = np.asarray(poses["K"], dtype=np.float64)
    if (len(names) != len(set(names)) or w2c.shape != (len(names), 4, 4)
            or intrinsics.shape != (len(names), 3, 3)):
        raise ValueError(f"Invalid Phase-2 poses for recovery preview: {poses_path}")
    alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
    rejected = set(alignment.get("depth_rejected", []))
    image_paths = {path.name: path for path in _image_files(scene / "images")}
    accepted_names = [name for name in names if name not in rejected]
    pose_index = {name: index for index, name in enumerate(names)}
    map_paths = [depth_dir / "depth_maps" / f"{Path(name).stem}.npy"
                 for name in accepted_names]
    if any(not path.is_file() for path in map_paths):
        missing = [str(path) for path in map_paths if not path.is_file()]
        raise FileNotFoundError(f"Recovery preview is missing registered depth maps: {missing[:3]}")

    cache_inputs = {
        "algorithm_version": RECOVERY_PREVIEW_ALGORITHM_VERSION,
        "phase2_signature": info["signature"],
        "depth_rejected": sorted(rejected),
        "poses": {"size": poses_path.stat().st_size, "mtime_ns": poses_path.stat().st_mtime_ns},
        "alignment": {"size": alignment_path.stat().st_size,
                       "mtime_ns": alignment_path.stat().st_mtime_ns},
        "maps": [{"name": name, "size": path.stat().st_size,
                  "mtime_ns": path.stat().st_mtime_ns}
                 for name, path in zip(accepted_names, map_paths)],
    }
    cache_signature = hashlib.sha256(
        json.dumps(cache_inputs, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if output_path.is_file():
        try:
            with np.load(output_path, allow_pickle=False) as cached:
                cached_signature = str(cached["cache_signature"].item())
                cached_points = np.asarray(cached["points_world"], dtype=np.float32)
            if (cached_signature == cache_signature and cached_points.ndim == 2
                    and cached_points.shape[1] == 3 and np.isfinite(cached_points).all()):
                return output_path
        except (OSError, ValueError, KeyError):
            pass

    image_sizes: dict[str, tuple[int, int]] = {}
    map_shapes = []
    total_pixels = 0
    for name, map_path in zip(accepted_names, map_paths):
        if name not in image_paths:
            raise FileNotFoundError(f"Registered image is missing for recovery preview: {name}")
        with Image.open(image_paths[name]) as image:
            image_sizes[name] = image.size
        depth = np.load(map_path, mmap_mode="r", allow_pickle=False)
        if depth.ndim != 2 or depth.size == 0:
            raise ValueError(f"Invalid registered depth map for recovery preview: {map_path}")
        map_shapes.append(depth.shape)
        total_pixels += int(depth.shape[0] * depth.shape[1])
    stride = max(1, int(np.ceil(np.sqrt(total_pixels / RECOVERY_PREVIEW_MAX_POINTS))))
    point_chunks = []
    for name, map_path, shape in zip(accepted_names, map_paths, map_shapes):
        depth = np.asarray(np.load(map_path, mmap_mode="r", allow_pickle=False), dtype=np.float32)
        height, width = shape
        source_width, source_height = image_sizes[name]
        index = pose_index[name]
        K = intrinsics[index].copy()
        K[0, :] *= width / source_width
        K[1, :] *= height / source_height
        rows = np.arange(0, height, stride, dtype=np.int64)
        cols = np.arange(0, width, stride, dtype=np.int64)
        sampled = depth[np.ix_(rows, cols)]
        valid = np.isfinite(sampled) & (sampled > 0)
        if not np.any(valid):
            continue
        v, u = np.meshgrid(rows, cols, indexing="ij")
        z = sampled[valid]
        camera_points = np.column_stack((
            (u[valid] - K[0, 2]) * z / K[0, 0],
            (v[valid] - K[1, 2]) * z / K[1, 1],
            z,
        ))
        c2w = np.linalg.inv(w2c[index])
        world = camera_points @ c2w[:3, :3].T + c2w[:3, 3]
        point_chunks.append(world.astype(np.float32))
    points = (np.concatenate(point_chunks, axis=0) if point_chunks
              else np.empty((0, 3), dtype=np.float32))
    if len(points) > RECOVERY_PREVIEW_MAX_POINTS:
        points = points[np.linspace(0, len(points) - 1, RECOVERY_PREVIEW_MAX_POINTS,
                                    dtype=np.int64)]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, points_world=points,
                            cache_signature=np.asarray(cache_signature))
    temporary.replace(output_path)
    return output_path


def _prepare_registered_scan_cpu(
    scene: Path,
    args: argparse.Namespace,
    info: dict[str, Any],
    timing_recorder: _Phase2TimingRecorder | None = None,
) -> dict:
    """Clean registered maps and prepare the unregularized recovery preview."""
    pose_names = info["pose_names"]
    clean_device = "cuda" if torch.cuda.is_available() else "cpu"
    in_memory_depth_maps = info.pop("in_memory_depth_maps", None)
    geom_normals_dir = scene / "depth" / "_geom_normals_cache"
    shutil.rmtree(geom_normals_dir, ignore_errors=True)
    with _phase2_scan_context(timing_recorder, scene, "depth_cleaning_preview") as scan_ctx:
        run_scan_depth_cleaning(
            workspace=scene,
            ctx=scan_ctx,
            depth_maps=in_memory_depth_maps,
            normal_maps=[None] * len(pose_names),
            debug_output=args.debug_output,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            process_res=args.process_res,
            cache_signature=info["signature"],
            device=clean_device,
            gpu_lock=info.get("gpu_lock"),
            geom_normals_dir=geom_normals_dir,
        )
        del in_memory_depth_maps
        if geom_normals_dir.is_dir():
            info["geom_normals_dir"] = geom_normals_dir
        with scan_ctx.timer("frame_recovery_order"):
            recovery_order = _scan_frame_recovery_order(scene, enable_tsdf=args.enable_tsdf)
        if _recovery_candidate_count(recovery_order):
            preview_started = time.perf_counter()
            try:
                with scan_ctx.timer("recovery_preview_build"):
                    _build_recovery_view_cloud(scene, info)
            except Exception as error:
                scan_ctx.note(f"Recovery preview unavailable; proceeding with registered frames only: "
                              f"{type(error).__name__}: {error}")
                if timing_recorder is not None:
                    timing_recorder.record_elapsed(
                        scene, "recovery_preview", time.perf_counter() - preview_started,
                        status="failed")
            else:
                if timing_recorder is not None:
                    timing_recorder.record_elapsed(
                        scene, "recovery_preview", time.perf_counter() - preview_started)
        elif timing_recorder is not None:
            timing_recorder.set_stage_status(scene, "recovery_preview", "not_needed")
        with scan_ctx.timer("clear_inference_cache"):
            _clear_inference_cache(scene / "depth")
    return recovery_order


def _assemble_registered_scan_cpu(
    scene: Path,
    args: argparse.Namespace,
    info: dict[str, Any],
    timing_recorder: _Phase2TimingRecorder | None = None,
) -> dict | None:
    """Build the final registered-only dense cloud when recovery adds no accepted depth."""
    pose_names = info["pose_names"]
    compute_device = "cuda" if torch.cuda.is_available() else "cpu"
    precomputed_normals = info.get("cached_geom_normals")
    precomputed_normals_dir = info.get("geom_normals_dir")
    try:
        with _phase2_scan_context(timing_recorder, scene, "final_cloud_assembly") as scan_ctx:
            if args.enable_tsdf:
                run_tsdf_substep(scene, scan_ctx, voxel_size=VOXEL_DOWNSAMPLE_M,
                                 debug_output=args.debug_output, device=compute_device)
            else:
                run_surfels_substep(
                    workspace=scene,
                    ctx=scan_ctx,
                    voxel_downsample_m=VOXEL_DOWNSAMPLE_M,
                    min_consensus=args.min_consensus,
                    max_grazing_angle_deg=args.max_grazing_angle,
                    enable_normal_consensus=not args.no_normal_consensus,
                    enable_saturation_mask=not args.no_saturation_mask,
                    enable_freespace_filter=args.enable_freespace_filter and not args.no_freespace_filter,
                    max_freespace_violations=args.max_freespace_violations,
                    enable_tube_collapse=args.enable_tube_collapse,
                    tube_radius_m=args.tube_radius,
                    tube_length_m=args.tube_length,
                    enable_multiscale_pyramid=args.enable_multiscale_pyramid,
                    enable_hybrid_sampling=args.enable_hybrid_sampling,
                    hybrid_energy_threshold=args.hybrid_energy_threshold,
                    hybrid_coarse_stride=args.hybrid_coarse_stride,
                    enable_plane_diagnostics=args.debug_output and not args.no_plane_diagnostics,
                    enable_plane_regularization=args.enable_plane_regularization,
                    plane_fill_spacing=args.plane_fill_spacing,
                    plane_fill_min_dist=args.fill_min_dist,
                    enable_storeys=args.enable_storeys,
                    debug_output=args.debug_output,
                    normal_device=compute_device,
                    use_depth_normals=True,
                    precomputed_normals=precomputed_normals,
                    precomputed_normals_dir=precomputed_normals_dir,
                )
            cloud_path = scene / "depth" / "points3D_depth.ply"
            if not cloud_path.is_file() or cloud_path.stat().st_size == 0:
                raise RuntimeError(f"Phase-2 cloud output missing or empty: {cloud_path}")
            with scan_ctx.timer("scene_size_and_floor_count"):
                extent = _write_scene_metric_metadata(scene)
            if extent is not None:
                dimensions = extent["aligned"]["point_cloud"]["size"]
                scan_ctx.metric("scene_geometry", {
                    "size": dimensions,
                    "units": extent["coordinate_units"],
                    "floor_count": extent.get("floors"),
                })
            _update_phase2_manifest(
                scene / "depth", info["signature"],
                image_names=pose_names, cloud_complete=True,
                model_revision=info["model_revision"] or "unresolved",
            )
            _clear_inference_cache(scene / "depth")
            if not args.debug_output:
                _clean_debug_outputs(scene / "depth")
        return _scan_frame_recovery_order(scene, enable_tsdf=args.enable_tsdf)
    finally:
        info.pop("cached_geom_normals", None)
        geom_dir = info.pop("geom_normals_dir", scene / "depth" / "_geom_normals_cache")
        shutil.rmtree(geom_dir, ignore_errors=True)


def _record_recovery_cloud_assembly(
    report_path: Path,
    *,
    rebuilt: bool,
    recovered_frames: int,
    initial_points: int | None = None,
    final_points: int | None = None,
    error: str | None = None,
) -> None:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["cloud_assembly"] = {
        "complete": error is None,
        "rebuilt": rebuilt,
        "recovered_frame_count": recovered_frames,
        "initial_point_count": initial_points,
        "final_point_count": final_points,
        "error": error,
    }
    temporary = report_path.with_name(report_path.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(report_path)
    summary_path = report_path.with_name("summary.md")
    if summary_path.is_file():
        lines = [line for line in summary_path.read_text(encoding="utf-8").splitlines()
                 if not line.startswith("- Dense cloud points:")]
        lines.append(
            f"- Dense cloud points: {initial_points} → {final_points} "
            f"({'rebuilt' if rebuilt else 'unchanged'}; {recovered_frames} recovered frames)"
        )
        summary_temporary = summary_path.with_name(summary_path.name + ".tmp")
        summary_temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
        summary_temporary.replace(summary_path)


def _synchronize_recovered_transforms(
    workspace: Path, recovery_manifest: Path, ctx: StepContext | None = None
) -> int:
    """Update transforms.json with accepted recovered camera poses."""
    transforms_path = workspace / "transforms.json"
    if not transforms_path.is_file() or not recovery_manifest.is_file():
        return 0
    try:
        report = json.loads(recovery_manifest.read_text(encoding="utf-8"))
        rows = _recovered_frame_rows(report)
        if not rows:
            return 0

        transforms_data = json.loads(transforms_path.read_text(encoding="utf-8"))
        frames_by_name = {Path(f["file_path"]).name: f for f in transforms_data.get("frames", [])}

        source_transforms_path = workspace / "source_transforms.json"
        source_frames = {}
        if source_transforms_path.is_file():
            source_data = json.loads(source_transforms_path.read_text(encoding="utf-8"))
            source_frames = {Path(f["file_path"]).name: f for f in source_data.get("frames", [])}

        depth_dir = workspace / "depth"
        updated_count = 0
        FLIP_YZ = np.diag([1.0, -1.0, -1.0, 1.0])

        for row in rows:
            name = Path(row["image_name"]).name
            sidecar_path = depth_dir / row["recovered_data"]
            if not sidecar_path.is_file():
                continue
            with np.load(sidecar_path, allow_pickle=False) as data:
                c2w_cv = np.asarray(data["camera_to_world_cv"], dtype=np.float64)
                K = np.asarray(data["intrinsics"], dtype=np.float64)
            c2w_gl = c2w_cv @ FLIP_YZ

            src_f = source_frames.get(name, {})
            frame_entry = frames_by_name.get(name)
            if frame_entry is None:
                frame_entry = {
                    "file_path": src_f.get("file_path", f"images/{name}"),
                    "timestamp_ns": src_f.get("timestamp_ns", 0),
                    "fl_x": float(K[0, 0]),
                    "fl_y": float(K[1, 1]),
                    "cx": float(K[0, 2]),
                    "cy": float(K[1, 2]),
                    "transform_matrix": c2w_gl.tolist(),
                }
                if "compass_heading_deg" in src_f:
                    frame_entry["compass_heading_deg"] = src_f["compass_heading_deg"]
                frames_by_name[name] = frame_entry
                updated_count += 1
            else:
                frame_entry["transform_matrix"] = c2w_gl.tolist()
                frame_entry["fl_x"] = float(K[0, 0])
                frame_entry["fl_y"] = float(K[1, 1])
                frame_entry["cx"] = float(K[0, 2])
                frame_entry["cy"] = float(K[1, 2])
                updated_count += 1

        if updated_count > 0:
            colmap_backup = workspace / "transforms.colmap.json"
            if not colmap_backup.is_file():
                shutil.copy2(transforms_path, colmap_backup)

            all_frames = list(frames_by_name.values())
            all_frames.sort(key=lambda f: (f.get("timestamp_ns", 0), f.get("file_path", "")))
            transforms_data["frames"] = all_frames

            temp_path = transforms_path.with_name("transforms.tmp.json")
            temp_path.write_text(json.dumps(transforms_data, indent=2), encoding="utf-8")
            temp_path.replace(transforms_path)
            if ctx is not None:
                ctx.note(f"Synchronized {updated_count} recovered camera pose(s) into transforms.json")
        return updated_count
    except Exception as exc:
        if ctx is not None:
            ctx.note(f"Notice: Failed to synchronize recovered transforms: {exc}")
        return 0


def _ply_vertex_count(path: Path) -> int | None:
    try:
        from plyfile import PlyData
        return len(PlyData.read(str(path))["vertex"])
    except Exception:
        return None


def _clean_accepted_recovered_depth_sidecars(
    scene: Path,
    recovery_report_path: Path,
    *,
    device: str,
) -> int:
    """Clean accepted recovered frame depth maps against registered maps and update sidecars."""
    depth_dir = (scene / "depth").resolve()
    poses_path = depth_dir / "poses_da3.npz"
    maps_dir = depth_dir / "depth_maps"
    if not poses_path.is_file() or not maps_dir.is_dir():
        return 0
    report = json.loads(recovery_report_path.read_text(encoding="utf-8"))
    rows = _recovered_frame_rows(report)
    if not rows:
        return 0

    scene_manifest = _scene_manifest(scene)
    with np.load(poses_path, allow_pickle=True) as pose_data:
        reg_names = [str(n) for n in pose_data["names"]]
        reg_w2c = np.asarray(pose_data["w2c"], dtype=np.float64)

    reg_depths: list[np.ndarray] = []
    reg_c2w_gl: list[np.ndarray] = []
    for idx, name in enumerate(reg_names):
        npy_path = maps_dir / f"{Path(name).stem}.npy"
        if not npy_path.is_file():
            continue
        dmap = np.load(npy_path).astype(np.float16)
        if np.any(dmap > 0):
            reg_depths.append(dmap)
            reg_c2w_gl.append(np.linalg.inv(reg_w2c[idx]) @ _FLIP_YZ)
    if not reg_depths:
        return 0

    sidecar_items: list[tuple[Path, dict[str, Any], np.ndarray]] = []
    rec_depths: list[np.ndarray] = []
    rec_images: list[np.ndarray | None] = []
    rec_c2w_gl: list[np.ndarray] = []
    rec_normals: list[np.ndarray | None] = []
    images_dir = scene / "images"

    for row in rows:
        sidecar_path = (depth_dir / row["recovered_data"]).resolve()
        if not sidecar_path.is_relative_to(depth_dir) or not sidecar_path.is_file():
            continue
        with np.load(sidecar_path, allow_pickle=False) as data:
            if "cleaned" in data.files and bool(data["cleaned"].item()):
                continue
            payload = {k: np.array(data[k], copy=True) for k in data.files}
            dmap = np.asarray(data["depth"], dtype=np.float32)
            c2w_cv = np.asarray(data["camera_to_world_cv"], dtype=np.float64)
            stored_name = str(data["image_name"].item())
        img_path = images_dir / stored_name
        rgb = cv2.imread(str(img_path)) if img_path.is_file() else None
        rgb_img = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB) if rgb is not None else None
        norm = compute_surface_normals(dmap, scene_manifest.intrinsics, device=device)
        sidecar_items.append((sidecar_path, payload, dmap))
        rec_depths.append(dmap)
        rec_images.append(rgb_img)
        rec_c2w_gl.append(c2w_cv @ _FLIP_YZ)
        rec_normals.append(norm)

    if not sidecar_items:
        return 0

    cleaned_rec, _stats = clean_recovered_depth_maps(
        recovered_depth_maps=rec_depths,
        recovered_images=rec_images,
        recovered_c2w_gl=np.stack(rec_c2w_gl, axis=0),
        recovered_normal_maps=rec_normals,
        registered_depth_maps=reg_depths,
        registered_c2w_gl=np.stack(reg_c2w_gl, axis=0),
        intrinsics=scene_manifest.intrinsics,
        max_depth_gradient=MAX_DEPTH_GRADIENT,
        enable_saturation_mask=True,
        max_grazing_angle_deg=MAX_GRAZING_ANGLE_DEG,
        enable_discontinuity_cleaning=True,
        discontinuity_gradient_threshold=0.045,
        enable_freespace_filter=True,
        freespace_margin_m=0.08,
        max_freespace_violations=0,
        enable_depth_alignment=True,
        alignment_margin_m=0.08,
        device=device,
    )

    updated = 0
    for (sidecar_path, payload, orig_d), cleaned_d in zip(sidecar_items, cleaned_rec):
        final_d = cleaned_d if np.any(cleaned_d > 0) else orig_d
        payload["depth"] = np.asarray(final_d, dtype=np.float32)
        payload["cleaned"] = np.asarray(True)
        tmp_path = sidecar_path.with_name(f".{sidecar_path.name}.clean.tmp")
        with tmp_path.open("wb") as stream:
            np.savez(stream, **payload)
        tmp_path.replace(sidecar_path)
        updated += 1
    return updated


def _rebuild_recovered_scan_cpu(
    scene: Path,
    args: argparse.Namespace,
    info: dict[str, Any],
    recovery_report_path: Path,
    timing_recorder: _Phase2TimingRecorder | None = None,
) -> dict[str, Any]:
    """Reassemble from immutable Phase-2 maps plus accepted recovery sidecars."""
    depth_dir = scene / "depth"
    cloud_path = depth_dir / "points3D_depth.ply"
    temporary_cloud = depth_dir / ".points3D_depth.recovery.tmp.ply"
    backup_cloud = depth_dir / ".points3D_depth.recovery.backup.ply"
    report = json.loads(recovery_report_path.read_text(encoding="utf-8"))
    if backup_cloud.exists():
        if report.get("cloud_assembly", {}).get("complete") is True:
            backup_cloud.unlink()
        else:
            cloud_path.unlink(missing_ok=True)
            backup_cloud.replace(cloud_path)
    recovered_count = len(_recovered_frame_rows(report))
    initial_count = _ply_vertex_count(cloud_path)
    if recovered_count == 0:
        _record_recovery_cloud_assembly(
            recovery_report_path, rebuilt=False, recovered_frames=0,
            initial_points=initial_count, final_points=initial_count,
        )
        return {"rebuilt": False, "recovered_frames": 0}

    if temporary_cloud.exists():
        temporary_cloud.unlink()
    metadata_paths = [
        depth_dir / "scene_extent.json",
        depth_dir / "scene_size.txt",
        depth_dir / PHASE2_MANIFEST_FILENAME,
    ]
    if args.debug_output:
        metadata_paths.append(depth_dir / "surfel_init_summary.md")
    metadata_before = {
        path: path.read_bytes() if path.is_file() else None
        for path in metadata_paths
    }
    compute_device = "cuda" if torch.cuda.is_available() else "cpu"
    precomputed_normals = info.get("cached_geom_normals")
    precomputed_normals_dir = info.get("geom_normals_dir")
    had_original_cloud = cloud_path.is_file()
    try:
        with _phase2_scan_context(timing_recorder, scene, "final_cloud_assembly") as scan_ctx:
            try:
                _clean_accepted_recovered_depth_sidecars(
                    scene, recovery_report_path, device=compute_device,
                )
            except Exception as clean_exc:
                scan_ctx.note(
                    f"Recovered depth cleaning skipped ({type(clean_exc).__name__}: {clean_exc})"
                )
            if args.enable_tsdf:
                run_tsdf_substep(
                    scene, scan_ctx, voxel_size=VOXEL_DOWNSAMPLE_M,
                    debug_output=args.debug_output, device=compute_device,
                    recovery_manifest=recovery_report_path,
                    cloud_output_path=temporary_cloud,
                )
            else:
                run_surfels_substep(
                    workspace=scene,
                    ctx=scan_ctx,
                    voxel_downsample_m=VOXEL_DOWNSAMPLE_M,
                    min_consensus=args.min_consensus,
                    max_grazing_angle_deg=args.max_grazing_angle,
                    enable_normal_consensus=not args.no_normal_consensus,
                    enable_saturation_mask=not args.no_saturation_mask,
                    enable_freespace_filter=args.enable_freespace_filter and not args.no_freespace_filter,
                    max_freespace_violations=args.max_freespace_violations,
                    enable_tube_collapse=args.enable_tube_collapse,
                    tube_radius_m=args.tube_radius,
                    tube_length_m=args.tube_length,
                    enable_multiscale_pyramid=args.enable_multiscale_pyramid,
                    enable_hybrid_sampling=args.enable_hybrid_sampling,
                    hybrid_energy_threshold=args.hybrid_energy_threshold,
                    hybrid_coarse_stride=args.hybrid_coarse_stride,
                    enable_plane_diagnostics=args.debug_output and not args.no_plane_diagnostics,
                    enable_plane_regularization=args.enable_plane_regularization,
                    plane_fill_spacing=args.plane_fill_spacing,
                    plane_fill_min_dist=args.fill_min_dist,
                    enable_storeys=args.enable_storeys,
                    debug_output=args.debug_output,
                    normal_device=compute_device,
                    use_depth_normals=True,
                    precomputed_normals=precomputed_normals,
                    precomputed_normals_dir=precomputed_normals_dir,
                    recovery_manifest=recovery_report_path,
                    cloud_output_path=temporary_cloud,
                )
        info.pop("cached_geom_normals", None)
        geom_dir = info.pop("geom_normals_dir", scene / "depth" / "_geom_normals_cache")
        shutil.rmtree(geom_dir, ignore_errors=True)
        if not temporary_cloud.is_file() or temporary_cloud.stat().st_size == 0:
            raise RuntimeError("Recovered dense-cloud assembly produced no point cloud")
        final_count = _ply_vertex_count(temporary_cloud)
        if had_original_cloud:
            os.link(cloud_path, backup_cloud)
        temporary_cloud.replace(cloud_path)
        extent = _write_scene_metric_metadata(scene)
        _update_phase2_manifest(
            depth_dir, info["signature"], image_names=info["pose_names"], cloud_complete=True,
            model_revision=info["model_revision"] or "unresolved",
        )
        if args.debug_output:
            summary_path = depth_dir / "surfel_init_summary.md"
            if summary_path.is_file():
                content = summary_path.read_text(encoding="utf-8")
                summary_path.write_text(content.replace(str(temporary_cloud), str(cloud_path)),
                                        encoding="utf-8")
        _record_recovery_cloud_assembly(
            recovery_report_path, rebuilt=True, recovered_frames=recovered_count,
            initial_points=initial_count, final_points=final_count,
        )
        _synchronize_recovered_transforms(scene, recovery_report_path, ctx=scan_ctx)
        backup_cloud.unlink(missing_ok=True)
        return {"rebuilt": True, "recovered_frames": recovered_count,
                "initial_points": initial_count, "final_points": final_count,
                "scene_extent": extent}
    except Exception as error:
        temporary_cloud.unlink(missing_ok=True)
        if backup_cloud.exists():
            cloud_path.unlink(missing_ok=True)
            backup_cloud.replace(cloud_path)
        elif not had_original_cloud:
            cloud_path.unlink(missing_ok=True)
        for path, contents in metadata_before.items():
            if contents is None:
                path.unlink(missing_ok=True)
            else:
                rollback_path = path.with_name(f".{path.name}.rollback.tmp")
                rollback_path.write_bytes(contents)
                rollback_path.replace(path)
        _record_recovery_cloud_assembly(
            recovery_report_path, rebuilt=False, recovered_frames=recovered_count,
            initial_points=initial_count, final_points=initial_count,
            error=f"{type(error).__name__}: {error}",
        )
        raise


def _finish_registered_scan_cpu(
    scene: Path,
    args: argparse.Namespace,
    info: dict[str, Any],
    estimator: DepthPriorEstimator,
    predictions: dict[str, Any],
    substep: str,
    timing_recorder: _Phase2TimingRecorder | None = None,
) -> dict | None:
    """Align/fuse one scan's windows, then clean and prepare recovery while DA3 runs the next."""
    with _phase2_scan_context(timing_recorder, scene, "window_alignment") as scan_ctx:
        est_result = run_scan_depth_estimation(
            workspace=scene,
            ctx=scan_ctx,
            estimator=estimator,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            process_res=args.process_res,
            enable_guided_filter=args.enable_guided_filter,
            enable_sparse_anchor=args.enable_sparse_anchor,
            enable_global_depth_graph=getattr(args, "enable_global_depth_graph", False),
            cache_signature=info["signature"],
            force=args.force,
            model_revision=info["model_revision"],
            normal_model_revision=info["normal_model_revision"],
            precomputed_predictions=predictions,
            write_raw_maps=(substep != "all"),
            gpu_lock=info.get("gpu_lock"),
        )
    if isinstance(predictions, dict):
        predictions.clear()
    gc.collect()
    if substep == "all":
        if isinstance(est_result, tuple) and len(est_result) >= 1 and est_result[0]:
            info["in_memory_depth_maps"] = est_result[0]
        return _prepare_registered_scan_cpu(scene, args, info, timing_recorder)
    else:
        cache_clear_started = time.perf_counter()
        _clear_inference_cache(scene / "depth")
        if timing_recorder is not None:
            timing_recorder.record_detail(
                scene, "window_alignment.clear_inference_cache",
                time.perf_counter() - cache_clear_started)
        return None


def _run_registered_scan_pipeline(
    scenes: list[Path],
    args: argparse.Namespace,
    cache_context: dict[Path, dict[str, Any]],
    phase2_settings: dict[str, Any],
    ctx: StepContext,
    substep: str,
    all_scenes: list[Path] | None = None,
    timing_recorder: _Phase2TimingRecorder | None = None,
) -> tuple[list[dict[str, Any]], int, list[tuple[str, Exception]]]:
    """Run registered-frame inference, normals, and fusion in model-efficient passes."""
    failures: list[tuple[str, Exception]] = []
    scan_stats: dict[Path, dict[str, Any]] = {}
    recovery_records: dict[Path, dict] = {}
    failed: set[Path] = set()
    depth_ready: list[Path] = []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_lock = threading.Lock()
    for info in cache_context.values():
        info["gpu_lock"] = gpu_lock
    assembly_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="phase2-cloud")

    needs_inference = []
    for scene in scenes:
        info = cache_context[scene]
        state = _phase2_cache_state(scene, info["pose_names"], info["signature"])
        if args.force or not (state["raw"] or state["clean"]):
            needs_inference.append(scene)

    estimator = None
    if needs_inference:
        try:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                torch.backends.cudnn.benchmark = True
                if hasattr(torch, "set_float32_matmul_precision"):
                    torch.set_float32_matmul_precision("high")
            estimator = DepthPriorEstimator(
                device=device,
                process_res=args.process_res,
                model_revision=cache_context[needs_inference[0]]["model_revision"],
            )
            loaded_revision = getattr(
                getattr(estimator, "da3_model", None), "_commit_hash", None)
            if loaded_revision:
                for info in cache_context.values():
                    info["model_revision"] = loaded_revision
                    info["signature"] = _phase2_run_signature(
                        info["workspace"], info["pose_names"], info["w2c"],
                        info["intrinsics"], phase2_settings, loaded_revision,
                    )
        except Exception as exc:
            for scene in needs_inference:
                failed.add(scene)
                failures.append((scene.name, exc))
                scan_stats[scene] = {"scan": scene.name, "status": "failed", "error": str(exc)}
                ctx.note(f"{scene.name}: DA3 model initialization failed: {type(exc).__name__}: {exc}")

    def finish_pending(scene: Path, future: Any) -> None:
        try:
            recovery_record = future.result()
            if recovery_record is not None:
                recovery_records[scene] = recovery_record
            scan_stats[scene] = {
                "scan": scene.name, "status": "complete",
                "frames": len(cache_context[scene]["pose_names"]),
            }
            ctx.note(f"{scene.name}: deferred CPU map alignment and Phase-2 processing complete")
        except Exception as exc:
            failed.add(scene)
            failures.append((scene.name, exc))
            scan_stats[scene] = {"scan": scene.name, "status": "failed", "error": str(exc)}
            ctx.note(f"{scene.name}: CPU map alignment/cleanup/cloud failed: {type(exc).__name__}: {exc}")

    pending_scene: Path | None = None
    pending_future: Any | None = None
    for scene in scenes:
        if scene in failed:
            continue
        info = cache_context[scene]
        try:
            with _phase2_scan_context(timing_recorder, scene, "registered_depth") as scan_ctx:
                ctx.note(f"=== Phase 2 depth: {scene.name} ===")
                result = run_scan_depth_estimation(
                    workspace=scene,
                    ctx=scan_ctx,
                    estimator=estimator,
                    chunk_size=args.chunk_size,
                    overlap=args.overlap,
                    process_res=args.process_res,
                    enable_guided_filter=args.enable_guided_filter,
                    enable_sparse_anchor=args.enable_sparse_anchor,
                    enable_global_depth_graph=getattr(args, "enable_global_depth_graph", False),
                    cache_signature=info["signature"],
                    force=args.force,
                    model_revision=info["model_revision"],
                    normal_model_revision=info["normal_model_revision"],
                    defer_window_alignment=True,
                    gpu_lock=gpu_lock,
                )
            depth_ready.append(scene)
        except Exception as exc:
            failed.add(scene)
            failures.append((scene.name, exc))
            scan_stats[scene] = {"scan": scene.name, "status": "failed", "error": str(exc)}
            ctx.note(f"{scene.name}: registered-frame depth failed: {type(exc).__name__}: {exc}")
            if pending_future is not None and pending_scene is not None:
                finish_pending(pending_scene, pending_future)
                pending_scene, pending_future = None, None
            continue

        # Wait only after this scan's inference, so CPU alignment/assembly for the
        # previous scan overlaps one complete scan's DA3 window pass. Keeping one
        # pending payload bounds host memory when CPU assembly is slower than DA3.
        if pending_future is not None and pending_scene is not None:
            finish_pending(pending_scene, pending_future)
            pending_scene, pending_future = None, None

        if isinstance(result, dict) and "windows" in result:
            pending_scene = scene
            pending_future = assembly_pool.submit(
                _finish_registered_scan_cpu, scene, args, info, estimator, result, substep,
                timing_recorder)
        elif substep == "all":
            pending_scene = scene
            pending_future = assembly_pool.submit(
                _prepare_registered_scan_cpu, scene, args, info, timing_recorder)
        else:
            _clear_inference_cache(scene / "depth")
            scan_stats[scene] = {
                "scan": scene.name, "status": "complete", "frames": len(info["pose_names"]),
            }

    if pending_future is not None and pending_scene is not None:
        finish_pending(pending_scene, pending_future)

    if substep == "all" and all_scenes is not None and not failed:
        active_set = set(scenes)
        active_scans_ready = all(
            scan_stats.get(scene, {}).get("status") == "complete" for scene in active_set
        )
        cached_scans_ready = all(
            _phase2_cache_state(
                scene, cache_context[scene]["pose_names"], cache_context[scene]["signature"]
            )["clean"]
            for scene in all_scenes if scene not in active_set
        )
        if active_scans_ready and cached_scans_ready:
            for scene in all_scenes:
                if scene not in recovery_records:
                    recovery_records[scene] = _scan_frame_recovery_order(
                        scene, enable_tsdf=args.enable_tsdf)
            _write_frame_recovery_order(
                Path(args.workspace).resolve(), all_scenes, enable_tsdf=args.enable_tsdf,
                scan_records=recovery_records,
            )
            ctx.note("All scans finished registered-depth cleaning and recovery-preview preparation; "
                     "wrote frame recovery order before final cloud regularization")

    if substep == "all":
        from phase2_frame_recovery import RecoveryConfig, _publish_active_manifest, run_scan_frame_recovery

        scenes_for_recovery = all_scenes or scenes
        recovery_orders: dict[Path, dict[str, Any]] = {}
        recovery_cache_current: dict[Path, bool] = {}
        stale_recovered_clouds: set[Path] = set()
        needs_recovery_model = False
        for scene in scenes_for_recovery:
            if scene in failed:
                continue
            if not _phase2_cache_state(
                    scene, cache_context[scene]["pose_names"], cache_context[scene]["signature"]
            )["clean"]:
                continue
            frame_order = recovery_records.get(scene)
            if frame_order is None:
                frame_order = _scan_frame_recovery_order(scene, enable_tsdf=args.enable_tsdf)
                recovery_records[scene] = frame_order
            if _recovery_candidate_count(frame_order):
                preview_started = time.perf_counter()
                try:
                    _build_recovery_view_cloud(scene, cache_context[scene])
                except Exception as exc:
                    if timing_recorder is not None:
                        timing_recorder.record_elapsed(
                            scene, "recovery_preview", time.perf_counter() - preview_started,
                            status="failed")
                        timing_recorder.set_stage_status(scene, "frame_recovery", "preview_unavailable")
                    ctx.note(f"{scene.name}: recovery preview failed; using registered-only cloud: "
                             f"{type(exc).__name__}: {exc}")
                    if _active_recovery_cloud_contains_recovered_frames(scene):
                        stale_recovered_clouds.add(scene)
                    (scene / "depth" / "frame_recovery_active.json").unlink(missing_ok=True)
                    continue
                if timing_recorder is not None:
                    timing_recorder.record_elapsed(
                        scene, "recovery_preview", time.perf_counter() - preview_started)
                recovery_orders[scene] = frame_order
                current = _recovery_cache_current(
                    scene, cache_context[scene]["model_revision"],
                    enable_tsdf=args.enable_tsdf)
                recovery_cache_current[scene] = current
                if not current:
                    if _active_recovery_cloud_contains_recovered_frames(scene):
                        stale_recovered_clouds.add(scene)
                    (scene / "depth" / "frame_recovery_active.json").unlink(missing_ok=True)
                    needs_recovery_model = True
            else:
                if timing_recorder is not None:
                    timing_recorder.set_stage_status(scene, "recovery_preview", "not_needed")
                    timing_recorder.set_stage_status(scene, "frame_recovery", "not_needed")
                # A prior recovery may refer to frames that are now registered or
                # otherwise no longer candidates. Do not let Stage 03 consume those
                # stale poses through the active-manifest pointer.
                active_path = scene / "depth" / "frame_recovery_active.json"
                if active_path.is_file():
                    if _active_recovery_cloud_contains_recovered_frames(scene):
                        stale_recovered_clouds.add(scene)
                    active_path.unlink(missing_ok=True)

        if needs_recovery_model and estimator is None:
            try:
                estimator = DepthPriorEstimator(
                    device=device,
                    process_res=args.process_res,
                    model_revision=next(iter(cache_context.values()))["model_revision"],
                )
                ctx.note("Loaded one persistent DA3 instance for cached-scan frame recovery")
            except Exception as exc:
                ctx.note(f"Frame recovery model initialization failed; preserving initial clouds: "
                         f"{type(exc).__name__}: {exc}")

        recovery_reports: dict[Path, dict[str, Any]] = {}
        recovery_jobs = []
        inference_lock = gpu_lock
        for scene, frame_order in recovery_orders.items():
            active_manifest_path = scene / "depth" / "frame_recovery_active.json"
            if recovery_cache_current.get(scene, False):
                active = json.loads(active_manifest_path.read_text(encoding="utf-8"))
                report_path = scene / "depth" / active["manifest"]
                report = json.loads(report_path.read_text(encoding="utf-8"))
                recovery_reports[scene] = report
                if timing_recorder is not None:
                    timing_recorder.set_stage_status(scene, "frame_recovery", "cached")
            elif estimator is None:
                ctx.note(f"{scene.name}: frame recovery unavailable; keeping registered-only cloud")
                if timing_recorder is not None:
                    timing_recorder.set_stage_status(scene, "frame_recovery", "unavailable")
            else:
                recovery_jobs.append((scene, frame_order))

        def run_recovery_timed(scene: Path, frame_order: dict[str, Any]) -> dict[str, Any]:
            started = time.perf_counter()
            try:
                report = run_scan_frame_recovery(
                    scene,
                    frame_order,
                    estimator.da3_model,
                    image_sizes=None,
                    config=RecoveryConfig(max_attempts=3),
                    inference_lock=inference_lock,
                    view_cloud_path=scene / "depth" / "recovery_view_cloud.npz",
                    publish_active=False,
                )
            except Exception:
                if timing_recorder is not None:
                    timing_recorder.record_elapsed(
                        scene, "frame_recovery", time.perf_counter() - started, status="failed")
                raise
            if timing_recorder is not None:
                timing_recorder.record_elapsed(
                    scene, "frame_recovery", time.perf_counter() - started)
                runtime = report.get("metrics", {}).get("runtime", {})
                for name, elapsed in runtime.get("stage_total_s", {}).items():
                    timing_recorder.record_detail(scene, f"frame_recovery.{name}", float(elapsed))
            return report

        if recovery_jobs:
            with ThreadPoolExecutor(
                    max_workers=min(MAX_RECOVERY_SCAN_WORKERS, len(recovery_jobs)),
                    thread_name_prefix="phase2-recovery") as recovery_pool:
                futures = {
                    recovery_pool.submit(
                        run_recovery_timed,
                        scene,
                        frame_order,
                    ): scene
                    for scene, frame_order in recovery_jobs
                }
                for future in as_completed(futures):
                    scene = futures[future]
                    try:
                        report = future.result()
                        report_path = (scene / "depth" / "frame_recovery"
                                       / report["input_signature"][:16] / "manifest.json")
                        recovery_reports[scene] = report
                        ctx.note(
                            f"{scene.name}: frame recovery examined {report.get('attempt_count', 0)} "
                            f"attempts; {report.get('recovery_status_counts', {}).get('recovered', 0)} recovered"
                        )
                    except Exception as exc:
                        ctx.note(f"{scene.name}: recovery failed; preserving registered-only cloud: "
                                 f"{type(exc).__name__}: {exc}")

        # Recovery inference is done; free DA3 VRAM before GPU cloud cleanup & surfel normals.
        if estimator is not None:
            del estimator
            estimator = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Recovery decisions are now final. Build each full cloud once, with
        # accepted recovery sidecars included before tube collapse/regularization.
        cloud_futures: list[tuple[Path, Path | None, bool, Any]] = []
        for scene in scenes_for_recovery:
            if scene in failed:
                continue
            state = _phase2_cache_state(
                scene, cache_context[scene]["pose_names"], cache_context[scene]["signature"])
            report = recovery_reports.get(scene)
            accepted_count = len(_recovered_frame_rows(report or {}))
            if accepted_count:
                report_path = (scene / "depth" / "frame_recovery"
                               / report["input_signature"][:16] / "manifest.json")
                if not report_path.is_file():
                    ctx.note(f"{scene.name}: accepted recovery report is unavailable: {report_path}")
                    accepted_count = 0
                    report_path = None
                if accepted_count and (args.force or not state["cloud"]
                                       or report.get("cloud_assembly", {}).get("complete") is not True):
                    cloud_futures.append((scene, report_path, state["cloud"], assembly_pool.submit(
                        _rebuild_recovered_scan_cpu, scene, args,
                        cache_context[scene], report_path, timing_recorder)))
                    continue
            if args.force or not state["cloud"] or scene in stale_recovered_clouds:
                cloud_futures.append((scene, None, state["cloud"], assembly_pool.submit(
                    _assemble_registered_scan_cpu, scene, args, cache_context[scene],
                    timing_recorder)))
            elif timing_recorder is not None:
                timing_recorder.set_stage_status(scene, "final_cloud_assembly", "cached")

        for scene, report_path, had_current_cloud, future in cloud_futures:
            try:
                result = future.result()
                if report_path is not None:
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                    recovery_reports[scene] = report
                    if _recovered_frame_rows(report):
                        _publish_active_manifest(
                            scene / "depth", report_path, report["input_signature"])
                    ctx.note(f"{scene.name}: accepted-frame cloud assembly "
                             f"({'rebuilt' if result.get('rebuilt') else 'unchanged'})")
                else:
                    ctx.note(f"{scene.name}: registered-only final cloud assembled")
            except Exception as exc:
                ctx.note(f"{scene.name}: final cloud assembly failed: {type(exc).__name__}: {exc}")
                if report_path is not None and not had_current_cloud:
                    (scene / "depth" / "frame_recovery_active.json").unlink(missing_ok=True)
                    # A first recovered assembly can fail before any baseline cloud
                    # exists. Fall back to the ordinary registered-only result.
                    try:
                        _assemble_registered_scan_cpu(
                            scene, args, cache_context[scene], timing_recorder)
                        ctx.note(f"{scene.name}: registered-only fallback cloud assembled")
                    except Exception as fallback_error:
                        failed.add(scene)
                        failures.append((scene.name, fallback_error))
                        scan_stats[scene] = {"scan": scene.name, "status": "failed",
                                             "error": str(fallback_error)}
                        ctx.note(f"{scene.name}: registered-only fallback failed: "
                                 f"{type(fallback_error).__name__}: {fallback_error}")
                elif report_path is None:
                    failed.add(scene)
                    failures.append((scene.name, exc))
                    scan_stats[scene] = {"scan": scene.name, "status": "failed",
                                         "error": str(exc)}
                elif scene in recovery_reports:
                    try:
                        recovery_reports[scene] = json.loads(
                            report_path.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        recovery_reports.pop(scene, None)

        # A zero-acceptance report records that the ordinary output was kept or
        # built unchanged by recovery. This record is operational metadata only.
        for scene, report in list(recovery_reports.items()):
            if _recovered_frame_rows(report):
                continue
            try:
                report_path = (scene / "depth" / "frame_recovery"
                               / report["input_signature"][:16] / "manifest.json")
                if not report_path.is_file():
                    continue
                cloud_path = scene / "depth" / "points3D_depth.ply"
                count = _ply_vertex_count(cloud_path)
                _record_recovery_cloud_assembly(
                    report_path, rebuilt=False, recovered_frames=0,
                    initial_points=count, final_points=count,
                )
                recovery_reports[scene] = json.loads(
                    report_path.read_text(encoding="utf-8"))
                _publish_active_manifest(
                    scene / "depth", report_path, report["input_signature"])
            except (OSError, KeyError, ValueError, TypeError):
                continue
        if recovery_reports and all_scenes is not None:
            _attach_recovery_results_to_order(Path(args.workspace).resolve(), recovery_reports)

    assembly_pool.shutdown(wait=True)

    for scene in cache_context:
        geom_dir = cache_context[scene].pop("geom_normals_dir", scene / "depth" / "_geom_normals_cache")
        shutil.rmtree(geom_dir, ignore_errors=True)
        cache_context[scene].pop("cached_geom_normals", None)
        cache_context[scene].pop("in_memory_depth_maps", None)

    if estimator is not None:
        del estimator
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if substep == "depth":
        return list(scan_stats.values()), sum(
            len(cache_context[scene]["pose_names"]) for scene in depth_ready), failures

    normal_scenes = []
    for scene in depth_ready:
        if scene in failed:
            continue
        info = cache_context[scene]
        state = _phase2_cache_state(scene, info["pose_names"], info["signature"])
        if args.force or not state["normals"] or _missing_recovered_normal_rows(scene):
            normal_scenes.append(scene)
        elif timing_recorder is not None:
            timing_recorder.set_stage_status(scene, "normal_estimation", "cached")

    def estimate_normals(scene: Path, normal_estimator: Any | None) -> None:
        info = cache_context[scene]
        with _phase2_scan_context(
                timing_recorder, scene, "normal_estimation") as scan_ctx:
            run_scan_normal_estimation(
                workspace=scene,
                ctx=scan_ctx,
                normal_estimator=normal_estimator,
                normal_model=args.normal_model,
                normal_res=args.normal_res,
                debug_output=args.debug_output,
                cache_signature=info["signature"],
                normal_model_revision=info["normal_model_revision"],
                return_maps=False,
            )

    if args.normal_model == "stablenormal" and normal_scenes:
        from stable_normal import StableNormalEstimator
        try:
            with StableNormalEstimator(device=device, resolution=args.normal_res) as normal_estimator:
                loaded_normal_revision = _cached_stablenormal_revision()
                for info in cache_context.values():
                    info["normal_model_revision"] = loaded_normal_revision
                    info["signature"] = _phase2_run_signature(
                        info["workspace"], info["pose_names"], info["w2c"],
                        info["intrinsics"], phase2_settings, info["model_revision"],
                    )
                normal_scenes = [
                    scene for scene in depth_ready
                    if scene not in failed and (
                        args.force
                        or not _phase2_cache_state(
                            scene, cache_context[scene]["pose_names"],
                            cache_context[scene]["signature"],
                        )["normals"]
                        or _missing_recovered_normal_rows(scene)
                    )
                ]
                for scene in normal_scenes:
                    try:
                        estimate_normals(scene, normal_estimator)
                    except Exception as exc:
                        failed.add(scene)
                        failures.append((scene.name, exc))
                        scan_stats[scene] = {"scan": scene.name, "status": "failed", "error": str(exc)}
                        ctx.note(f"{scene.name}: normal estimation failed: {type(exc).__name__}: {exc}")
        except Exception as exc:
            for scene in normal_scenes:
                if scene not in failed:
                    failed.add(scene)
                    failures.append((scene.name, exc))
                    scan_stats[scene] = {"scan": scene.name, "status": "failed", "error": str(exc)}
                    ctx.note(f"{scene.name}: StableNormal initialization failed: {type(exc).__name__}: {exc}")
    elif args.normal_model != "stablenormal":
        for scene in normal_scenes:
            try:
                estimate_normals(scene, None)
            except Exception as exc:
                failed.add(scene)
                failures.append((scene.name, exc))
                scan_stats[scene] = {"scan": scene.name, "status": "failed", "error": str(exc)}
                ctx.note(f"{scene.name}: normal estimation failed: {type(exc).__name__}: {exc}")

    total_frames = sum(
        stat["frames"] for stat in scan_stats.values() if stat["status"] == "complete")
    return list(scan_stats.values()), total_frames, failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workspace", default=str(DEFAULT_WORKSPACE))
    parser.add_argument("--substep", choices=["all", "depth", "surfels", "tsdf", "enclosure", "diagnostics"],
                        default="all", help="Substep to run (default 'all')")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=OVERLAP)
    parser.add_argument("--process-res", type=int, default=PROCESS_RES,
                        help=f"DA3 processing resolution (default {PROCESS_RES}; e.g. 504, 756, 1008)")
    parser.add_argument("--enable-tsdf", action="store_true", default=False,
                        help="Use experimental Volumetric TSDF Fusion instead of SurfelCloudInitializer")
    parser.add_argument("--no-tsdf", action="store_false", dest="enable_tsdf",
                        help="Use classic backprojection unprojection instead of TSDF")
    parser.add_argument("--normal-model", choices=["stablenormal", "depth_gradient"], default="stablenormal",
                        help="Surface normal estimation backend (default: stablenormal)")
    parser.add_argument("--normal-res", type=int, default=768,
                        help="StableNormal processing resolution (default: 768, upscaled to full resolution)")
    parser.add_argument("--enable-sparse-anchor", action="store_true", dest="enable_sparse_anchor", default=False,
                        help="Re-enable the post-hoc per-frame COLMAP anchoring (default: False -- "
                             "superseded by per-window alignment inside the sliding window)")
    parser.add_argument("--no-sparse-anchor", action="store_false", dest="enable_sparse_anchor",
                        help="Disable sparse COLMAP landmark scale/shift anchoring")
    parser.add_argument("--enable-guided-filter", action="store_true", default=False,
                        help="Enable depth guided edge filter (default: False)")
    parser.add_argument("--no-guided-filter", action="store_false", dest="enable_guided_filter",
                        help="Disable depth guided edge filter")
    parser.add_argument("--no-normal-consensus", action="store_true",
                        help="Disable cross-view surface normal consensus regularization")
    parser.add_argument("--no-saturation-mask", action="store_true",
                        help="Disable dynamic saturation/bloom masking before unprojection")
    parser.add_argument("--no-plane-diagnostics", action="store_true",
                        help="Skip MEQ plane diagnostics even with --debug-output")
    parser.add_argument("--debug-output", action="store_true",
                        help="Write depth/normal previews, summaries, and colored plane diagnostics")
    parser.add_argument("--no-tube-collapse", action="store_false", dest="enable_tube_collapse",
                        help="Disable normal tube collapse projection")
    parser.add_argument("--enable-tube-collapse", action="store_true", dest="enable_tube_collapse", default=True,
                        help="Enable normal tube collapse projection (default: True)")
    parser.add_argument("--tube-radius", type=float, default=0.01,
                        help="Normal tube tangent-plane radius in meters (default 0.01 = 1cm)")
    parser.add_argument("--tube-length", type=float, default=0.15,
                        help="Normal tube cylinder search length in meters (default 0.15 = 15cm)")
    parser.add_argument("--min-consensus", type=int, default=1,
                        help="Min consensus views required for surfel corroboration (default 1; multi-view requires consensus, single-view is trusted)")
    parser.add_argument("--max-grazing-angle", type=float, default=MAX_GRAZING_ANGLE_DEG,
                        help=f"Max grazing angle in degrees before culling (default {MAX_GRAZING_ANGLE_DEG}; hole-safe)")
    parser.add_argument("--enable-multiscale-pyramid", action="store_true", default=False,
                        help="Enable multi-scale surfel decimation for planar regions")
    parser.add_argument("--no-multiscale-pyramid", action="store_false", dest="enable_multiscale_pyramid",
                        help="Disable multi-scale surfel decimation")
    parser.add_argument("--enable-hybrid-sampling", action="store_true", dest="enable_hybrid_sampling", default=True,
                        help="Enable 2D hybrid photometric and geometric adaptive sampling (default: True)")
    parser.add_argument("--no-hybrid-sampling", action="store_false", dest="enable_hybrid_sampling",
                        help="Disable hybrid adaptive sampling and use uniform stride unprojection")
    parser.add_argument("--hybrid-energy-threshold", type=float, default=0.08,
                        help="Energy threshold for fine-stride edge/texture sampling (default 0.08)")
    parser.add_argument("--hybrid-coarse-stride", type=int, default=3,
                        help="Pixel stride for uniform background flat regions (default 3 = ~4.5cm)")
    parser.add_argument("--no-freespace-filter", action="store_true",
                        help="Disable cross-view epipolar/reprojection free-space filter")
    parser.add_argument("--enable-freespace-filter", action="store_true", dest="enable_freespace_filter", default=True,
                        help="Enable cross-view epipolar/reprojection free-space filter (default: True)")
    parser.add_argument("--max-freespace-violations", type=int, default=2,
                        help="Max allowed free-space violations before culling (default 2)")
    parser.add_argument("--no-plane-regularization", action="store_false",
                        dest="enable_plane_regularization", default=True,
                        help="Disable planar snapping, lattice infill and color harmonization")
    parser.add_argument("--enable-plane-regularization", action="store_true",
                        dest="enable_plane_regularization", default=True,
                        help="Enable planar snapping, lattice infill and color harmonization (default: True)")
    parser.add_argument("--plane-fill-spacing", type=float, default=0.05,
                        help="Equidistant point lattice spacing for regularized planar surfaces in meters (default: 0.05 = 5cm)")
    parser.add_argument("--fill-min-dist", type=float, default=0.03,
                        help="Minimum distance in meters from existing inlier points to allow infill (default: 0.03 = 3cm)")
    parser.add_argument("--enable-storeys", action="store_true", default=False,
                        help="Enable multi-storey storey alignment split")
    # Legacy flags for compatibility
    parser.add_argument("--only-depth", action="store_true",
                        help="Alias for --substep depth")
    parser.add_argument("--only-surfels", action="store_true",
                        help="Alias for --substep surfels")
    parser.add_argument("--force", action="store_true", help="Re-run even if already complete")
    args = parser.parse_args(argv)

    workspace = Path(args.workspace).resolve()
    substep = args.substep
    if args.only_depth:
        substep = "depth"
    elif args.only_surfels:
        substep = "surfels"

    scene_workspaces = _discover_scene_workspaces(workspace)
    timing_recorder = _Phase2TimingRecorder(workspace, substep, scene_workspaces)
    cache_context: dict[Path, dict[str, Any]] = {}
    phase2_settings: dict[str, Any] = {}
    if substep in {"all", "depth", "surfels", "tsdf"}:
        excluded = {"workspace", "substep", "force", "debug_output", "only_depth", "only_surfels"}
        settings = {key: value for key, value in vars(args).items() if key not in excluded}
        phase2_settings = settings
        for scene_workspace in scene_workspaces:
            timing_recorder.start_scan(scene_workspace)
            preparation_started = time.perf_counter()
            _, pose_names, w2c, k_mats, _, _ = _load_registered_pose_inputs(scene_workspace)
            model_revision = _cached_da3_revision()
            cache_context[scene_workspace] = {
                "workspace": scene_workspace,
                "pose_names": pose_names,
                "w2c": w2c,
                "intrinsics": k_mats,
                "model_revision": model_revision,
                "normal_model_revision": (
                    _cached_stablenormal_revision()
                    if settings.get("normal_model", "stablenormal") == "stablenormal"
                    else "not-used"
                ),
                "signature": _phase2_run_signature(
                    scene_workspace, pose_names, w2c, k_mats, settings, model_revision),
            }
            timing_recorder.set_frame_counts(
                scene_workspace, registered_input_frames=len(pose_names))
            timing_recorder.record_elapsed(
                scene_workspace, "scan_preparation",
                time.perf_counter() - preparation_started)
    if not args.debug_output:
        for scene_workspace in scene_workspaces:
            _clean_debug_outputs(scene_workspace / "depth")

    outputs = [output for scene in scene_workspaces for output in _scene_outputs(scene, substep)]
    outputs.extend((workspace / PHASE2_TIMING_JSON, workspace / PHASE2_TIMING_MARKDOWN))
    if substep == "all":
        outputs.append(workspace / FRAME_RECOVERY_ORDER_FILENAME)
    all_cache_current = substep == "all"
    if substep == "all":
        for scene_workspace in scene_workspaces:
            cache_started = time.perf_counter()
            state = _phase2_cache_state(
                scene_workspace, cache_context[scene_workspace]["pose_names"],
                cache_context[scene_workspace]["signature"])
            depth_cache_current = all(state[key] for key in ("clean", "normals", "cloud"))
            recovery_current = (depth_cache_current and _recovery_cache_current(
                scene_workspace, cache_context[scene_workspace]["model_revision"],
                enable_tsdf=args.enable_tsdf))
            timing_recorder.record_elapsed(
                scene_workspace, "cache_validation", time.perf_counter() - cache_started)
            all_cache_current &= depth_cache_current
            all_cache_current &= recovery_current
    if all_cache_current and not args.force:
        _write_frame_recovery_order(workspace, scene_workspaces, enable_tsdf=args.enable_tsdf)
    if (not args.force and substep == "all" and all_cache_current
            and is_done(workspace, "depth", outputs)):
        for scene_workspace in scene_workspaces:
            timing_recorder.mark_cached(scene_workspace)
            frame_counts = _phase2_frame_counts(
                scene_workspace, len(cache_context[scene_workspace]["pose_names"]),
                enable_tsdf=args.enable_tsdf)
            timing_recorder.set_frame_counts(scene_workspace, **frame_counts)
            metadata_started = time.perf_counter()
            _write_scene_metric_metadata(scene_workspace)
            timing_recorder.record_elapsed(
                scene_workspace, "scene_metadata",
                time.perf_counter() - metadata_started)
            frames = len(_scene_manifest(scene_workspace).names)
            timing_recorder.finish_scan(scene_workspace, "skipped_cached", frames)
        print("[depth] already done, skipping (use --force to re-run)")
        timing_recorder.write(status="cached")
        return 0

    failures = []
    scan_stats = []
    total_frames = 0
    with StepContext("depth", workspace, write_artifacts=False) as ctx:
        active_scenes = []
        for scene_workspace in scene_workspaces:
            timing_recorder.start_scan(scene_workspace)
            scene_outputs = _scene_outputs(scene_workspace, substep)
            cache_started = time.perf_counter()
            scene_cache_current = (substep == "all" and all(
                _phase2_cache_state(scene_workspace, cache_context[scene_workspace]["pose_names"],
                                    cache_context[scene_workspace]["signature"])[key]
                for key in ("clean", "normals", "cloud")
            ) and _recovery_cache_current(
                scene_workspace, cache_context[scene_workspace]["model_revision"],
                enable_tsdf=args.enable_tsdf,
            ))
            if substep == "all":
                timing_recorder.record_elapsed(
                    scene_workspace, "cache_validation", time.perf_counter() - cache_started)
            if (not args.force and substep == "all" and scene_cache_current
                    and is_done(scene_workspace, "depth", scene_outputs)):
                metadata_started = time.perf_counter()
                _write_scene_metric_metadata(scene_workspace)
                timing_recorder.record_elapsed(
                    scene_workspace, "scene_metadata",
                    time.perf_counter() - metadata_started)
                ctx.note(f"{scene_workspace.name}: depth outputs already exist, skipping")
                frames = len(_scene_manifest(scene_workspace).names)
                total_frames += frames
                scan_stats.append({"scan": scene_workspace.name, "status": "skipped", "frames": frames})
                timing_recorder.mark_cached(scene_workspace)
                timing_recorder.finish_scan(scene_workspace, "skipped_cached", frames)
                continue
            active_scenes.append(scene_workspace)

        if not active_scenes:
            for scene_workspace in scene_workspaces:
                if substep == "all":
                    frame_counts = _phase2_frame_counts(
                        scene_workspace, len(cache_context[scene_workspace]["pose_names"]),
                        enable_tsdf=args.enable_tsdf)
                    timing_recorder.set_frame_counts(scene_workspace, **frame_counts)
            ctx.metric("scans", scan_stats)
            ctx.metric("frames_processed", total_frames)
            timing_recorder.write(status="cached")
            return 0

        if substep in ("enclosure", "diagnostics"):
            for scene_workspace in active_scenes:
                try:
                    with _phase2_scan_context(
                            timing_recorder, scene_workspace, "scene_metadata") as scan_ctx:
                        depth_dir = scene_workspace / "depth"
                        depth_ply_path = depth_dir / "points3D_depth.ply"
                        if not depth_ply_path.exists():
                            raise FileNotFoundError(f"Cannot run enclosure diagnostics: {depth_ply_path} does not exist.")
                        plane_report = diagnose_planes_quads(
                            depth_ply_path=depth_ply_path,
                            output_dir=depth_dir,
                            artifact_dir=scan_ctx.artifacts_dir,
                            min_area=2.0,
                            max_vertices=5,
                        )
                        scan_ctx.note(f"Plane polygon enclosure diagnostic wrote {plane_report['report_path']}")
                        scan_stats.append({"scan": scene_workspace.name, "status": "diagnosed"})
                except Exception as exc:
                    failures.append((scene_workspace.name, exc))
                    scan_stats.append({"scan": scene_workspace.name, "status": "failed", "error": str(exc)})
                    ctx.note(f"{scene_workspace.name}: diagnostics failed: {type(exc).__name__}: {exc}")
        elif substep in ("surfels", "tsdf"):
            for scene_workspace in active_scenes:
                try:
                    with _phase2_scan_context(
                            timing_recorder, scene_workspace, "final_cloud_assembly") as scan_ctx:
                        cache_info = cache_context[scene_workspace]
                        cache_state = _phase2_cache_state(
                            scene_workspace, cache_info["pose_names"], cache_info["signature"])
                        if not cache_state["clean"]:
                            raise RuntimeError(
                                "Current registered-frame depth maps are required before surfel/TSDF fusion; "
                                "run --substep all to produce them"
                            )
                        if substep == "tsdf" or (substep == "all" and args.enable_tsdf):
                            run_tsdf_substep(scene_workspace, scan_ctx,
                                             voxel_size=VOXEL_DOWNSAMPLE_M,
                                             debug_output=args.debug_output)
                        else:
                            run_surfels_substep(
                                workspace=scene_workspace,
                                ctx=scan_ctx,
                                voxel_downsample_m=VOXEL_DOWNSAMPLE_M,
                                min_consensus=args.min_consensus,
                                max_grazing_angle_deg=args.max_grazing_angle,
                                enable_normal_consensus=not args.no_normal_consensus,
                                enable_saturation_mask=not args.no_saturation_mask,
                                enable_freespace_filter=args.enable_freespace_filter and not args.no_freespace_filter,
                                max_freespace_violations=args.max_freespace_violations,
                                enable_tube_collapse=args.enable_tube_collapse,
                                tube_radius_m=args.tube_radius,
                                tube_length_m=args.tube_length,
                                enable_multiscale_pyramid=args.enable_multiscale_pyramid,
                                enable_hybrid_sampling=args.enable_hybrid_sampling,
                                hybrid_energy_threshold=args.hybrid_energy_threshold,
                                hybrid_coarse_stride=args.hybrid_coarse_stride,
                                enable_plane_diagnostics=args.debug_output and not args.no_plane_diagnostics,
                                enable_plane_regularization=args.enable_plane_regularization,
                                plane_fill_spacing=args.plane_fill_spacing,
                                plane_fill_min_dist=args.fill_min_dist,
                                enable_storeys=args.enable_storeys,
                                debug_output=args.debug_output,
                            )
                        _update_phase2_manifest(
                            scene_workspace / "depth", cache_info["signature"],
                            image_names=cache_info["pose_names"],
                            cloud_complete=True,
                        )
                        with scan_ctx.timer("scene_size_and_floor_count"):
                            extent = _write_scene_metric_metadata(scene_workspace)
                        if extent is not None:
                            dimensions = extent["aligned"]["point_cloud"]["size"]
                            floors = extent.get("floors")
                            scan_ctx.metric("scene_geometry", {
                                "size": dimensions,
                                "units": extent["coordinate_units"],
                                "floor_count": floors,
                            })
                        if not args.debug_output:
                            _clean_debug_outputs(scene_workspace / "depth")
                        frames = scan_ctx.metrics.get("frames_processed", len(_scene_manifest(scene_workspace).names))
                        total_frames += int(frames)
                        scan_stats.append({"scan": scene_workspace.name, "status": "complete", "frames": int(frames)})
                        ctx.note(f"{scene_workspace.name}: completed {substep} substep for {frames} frames")
                except Exception as exc:
                    failures.append((scene_workspace.name, exc))
                    scan_stats.append({"scan": scene_workspace.name, "status": "failed", "error": str(exc)})
                    ctx.note(f"{scene_workspace.name}: {substep} substep failed: {type(exc).__name__}: {exc}")
        else:
            phase_stats, phase_frames, phase_failures = _run_registered_scan_pipeline(
                active_scenes, args, cache_context, phase2_settings, ctx, substep,
                all_scenes=scene_workspaces, timing_recorder=timing_recorder)
            scan_stats.extend(phase_stats)
            total_frames += phase_frames
            failures.extend(phase_failures)

        if substep == "all":
            for scene_workspace in scene_workspaces:
                frame_counts = _phase2_frame_counts(
                    scene_workspace, len(cache_context[scene_workspace]["pose_names"]),
                    enable_tsdf=args.enable_tsdf)
                if timing_recorder.records[scene_workspace.name]["stage_status"][
                        "final_cloud_assembly"] not in {"complete", "cached"}:
                    frame_counts["final_ply_accepted_frames"] = None
                timing_recorder.set_frame_counts(scene_workspace, **frame_counts)

        ctx.metric("scans", scan_stats)
        ctx.metric("frames_processed", total_frames)
        stats_by_scan = {record["scan"]: record for record in scan_stats}
        for scene_workspace in scene_workspaces:
            scan_record = stats_by_scan.get(scene_workspace.name, {})
            timing_recorder.finish_scan(
                scene_workspace,
                scan_record.get("status", "not_processed"),
                scan_record.get("frames", 0),
            )
        timing_recorder.write(status="failed" if failures else "complete")
        if failures:
            raise RuntimeError("Depth estimation failed for: " + ", ".join(name for name, _ in failures)) from failures[0][1]

    return 0


if __name__ == "__main__":
    raise SystemExit(main())



