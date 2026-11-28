#!/usr/bin/env python3
"""Authoritative Step: Upfront 2D Panoptic Segmentation & Visual Embedding Extraction.

Executes Stages 1-8 of the 2D panoptic pipeline across all scans in a workspace:
- SAM 2.1 mask proposal generation & GPU overlap regularization
- DINOv2 patch pooling & single-image iterative merging
- Streaming global memory bank class propagation & consolidation
- Visual overlays and compressed NPZ mask archives
- Normalized global DINOv2 [CLS] embeddings (dinov2_image_embeddings.npy)

All outputs are saved to <scan>/segmentation/panoptic_data/ so downstream
Stage 05 (step_segmentation.py) detects the complete cache and skips 2D inference entirely.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_backend_dir = Path(__file__).resolve().parents[1]
if str(_backend_dir) not in sys.path:
    sys.path.insert(0, str(_backend_dir))
_stage05_dir = Path(__file__).resolve().parent
if str(_stage05_dir) not in sys.path:
    sys.path.insert(0, str(_stage05_dir))

from Utilities.pipeline_paths import bootstrap
bootstrap()

from Utilities.pipeline_step import StepContext, is_done, update_pipeline_stats
from run_full_scene_pipeline import (
    init_sam2_generator,
    run_stage1_and_2,
    init_dinov2_model,
    run_stage3_to_8,
)

DEFAULT_WORKSPACE = _backend_dir / "current_scene"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def _image_files(images_dir: Path) -> list[Path]:
    if not images_dir.is_dir():
        return []
    return sorted(
        path for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
    )


def discover_scans(workspace: Path) -> list[Path]:
    """Find all scan directories under workspace (scan_0, scan_1, ...) or return workspace."""
    workspace = Path(workspace)
    if not workspace.is_dir():
        if (_backend_dir / workspace).is_dir():
            workspace = _backend_dir / workspace
    workspace = workspace.resolve()
    if not workspace.is_dir():
        raise FileNotFoundError(f"Scene workspace does not exist: {workspace}")
    scans = sorted(
        (p for p in workspace.iterdir()
         if p.is_dir() and p.name.startswith("scan_") and p.name[5:].isdigit()),
        key=lambda p: int(p.name[5:]),
    )
    if scans:
        return scans
    if (workspace / "images").is_dir():
        return [workspace]
    return []


def check_scan_needs_panoptic2d(scan_dir: Path, image_files: list[Path], recompute: bool = False) -> bool:
    """Check if 2D panoptic segmentation is already complete for this scan."""
    if recompute:
        return True
    panoptic_dir = scan_dir / "segmentation" / "panoptic_data"
    emb_file = panoptic_dir / "dinov2_image_embeddings.npy"
    stems_file = panoptic_dir / "dinov2_image_stems.json"
    npz_dir = panoptic_dir / "npz_data"

    if not (emb_file.is_file() and stems_file.is_file() and npz_dir.is_dir()):
        return True

    try:
        stems = json.loads(stems_file.read_text(encoding="utf-8"))
        if len(stems) < len(image_files):
            return True
        expected_stems = {p.stem for p in image_files}
        if not expected_stems.issubset(set(stems)):
            return True
        npz_files = {p.name for p in npz_dir.glob("*_final.npz")}
        if not {f"{s}_final.npz" for s in expected_stems}.issubset(npz_files):
            return True
    except (OSError, ValueError):
        return True

    return False


def run_panoptic2d_step(workspace: Path, recompute: bool = False, scan_filter: str | None = None) -> int:
    """Execute upfront 2D panoptic segmentation for all eligible scans under workspace."""
    workspace = Path(workspace)
    if not workspace.is_dir() and (_backend_dir / workspace).is_dir():
        workspace = _backend_dir / workspace
    workspace = workspace.resolve()
    scans = discover_scans(workspace)
    if not scans:
        print(f"[step_panoptic2d] No valid scan directories found in {workspace}")
        return 0

    if scan_filter:
        scans = [s for s in scans if s.name == scan_filter or s.resolve() == Path(scan_filter).resolve()]
        if not scans:
            print(f"[step_panoptic2d] Scan {scan_filter} not found in {workspace}")
            return 1

    scan_images: dict[Path, list[Path]] = {}
    scans_needing_inference: list[Path] = []

    for s in scans:
        imgs = _image_files(s / "images")
        if not imgs:
            print(f"[step_panoptic2d] Skipping {s.name}: no images found in {s / 'images'}")
            continue
        scan_images[s] = imgs
        if check_scan_needs_panoptic2d(s, imgs, recompute=recompute):
            scans_needing_inference.append(s)
        else:
            print(f"[step_panoptic2d] Scan {s.name}: 2D panoptic segmentation already complete ({len(imgs)} frames). Skipping.")

    if not scans_needing_inference:
        print("[step_panoptic2d] All scans have complete 2D panoptic data. Nothing to do.")
        return 0

    print(f"\n[step_panoptic2d] Executing 2D panoptic pipeline across {len(scans_needing_inference)} scan(s): "
          f"{', '.join(s.name for s in scans_needing_inference)}")

    t_pass_start = time.perf_counter()
    scan_timings: dict[Path, dict[str, float]] = {s: {} for s in scans_needing_inference}

    # Pass 1: SAM 2.1 mask proposal generation across all scans
    print(f"\n=== [step_panoptic2d] Pass 1/2: SAM 2.1 Proposals across {len(scans_needing_inference)} scan(s) ===")
    sam_gen = init_sam2_generator()
    try:
        for s in scans_needing_inference:
            imgs = scan_images[s]
            out_dir = s / "segmentation" / "panoptic_data"
            t_s1, t_s2 = run_stage1_and_2(
                image_paths=imgs,
                out_dir=out_dir,
                sam_gen=sam_gen,
                recompute=recompute,
            )
            scan_timings[s]["stage1_time"] = t_s1
            scan_timings[s]["stage2_time"] = t_s2
    finally:
        del sam_gen
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Pass 2: DINOv2 feature inference, merging, and global embedding extraction
    print(f"\n=== [step_panoptic2d] Pass 2/2: DINOv2 Feature Inference & Embeddings across {len(scans_needing_inference)} scan(s) ===")
    dino_raw, dino_model = init_dinov2_model()
    try:
        for s in scans_needing_inference:
            imgs = scan_images[s]
            out_dir = s / "segmentation" / "panoptic_data"
            t_start_s = time.perf_counter()
            with StepContext("panoptic2d", s, write_artifacts=True) as scan_ctx:
                summary = run_stage3_to_8(
                    image_paths=imgs,
                    scan=s,
                    out_dir=out_dir,
                    dino_model=dino_model,
                    dino_raw=dino_raw,
                    stage1_time=scan_timings[s].get("stage1_time", 0.0),
                    stage2_time=scan_timings[s].get("stage2_time", 0.0),
                    colmap_threshold=0,
                )
                dur = time.perf_counter() - t_start_s + scan_timings[s].get("stage1_time", 0.0) + scan_timings[s].get("stage2_time", 0.0)
                scan_ctx.metric("frames_processed", len(imgs))
                scan_ctx.metric("total_time", round(dur, 2))
                scan_ctx.metric("time_per_frame", round(dur / max(len(imgs), 1), 4))
                scan_ctx.metric("classes_discovered", summary.get("final_classes_count", 0))
                scan_ctx.metric("dinov2_embeddings_path", str(out_dir / "dinov2_image_embeddings.npy"))
    finally:
        del dino_model, dino_raw
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    total_dur = time.perf_counter() - t_pass_start
    print(f"\n[step_panoptic2d] Completed 2D panoptic segmentation for {len(scans_needing_inference)} scan(s) in {total_dur:.2f}s ({total_dur/60:.2f} min).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE, help="Workspace or scan directory")
    parser.add_argument("--scan", type=str, default=None, help="Filter to specific scan (e.g. scan_4)")
    parser.add_argument("--recompute-2d", "--force", dest="recompute_2d", action="store_true", default=False, help="Force recomputing 2D panoptic inference")
    args = parser.parse_args(argv)

    return run_panoptic2d_step(
        workspace=args.workspace,
        recompute=args.recompute_2d,
        scan_filter=args.scan,
    )


if __name__ == "__main__":
    sys.exit(main())
