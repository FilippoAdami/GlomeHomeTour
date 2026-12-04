#!/usr/bin/env python3
"""Multi-region DINOv2 visual retrieval utilities for O(N) SfM pair selection."""

from __future__ import annotations

import contextlib
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np

DINOV2_REGION_EMB_FILENAME = "dinov2_region_embeddings.npy"
DINOV2_REGION_STEMS_FILENAME = "dinov2_region_stems.json"
DINOV2_MODEL_ID = "facebook/dinov2-small"
DINOV2_INPUT_SIZE = 224
NUM_REGIONS = 7  # [CLS, top_half, bottom_half, quad_tl, quad_tr, quad_bl, quad_br]

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _l2_normalize(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=axis, keepdims=True)
    return arr / np.clip(norms, 1e-12, None)


def compute_multiregion_similarity(embeddings: np.ndarray, block_size: int = 256) -> np.ndarray:
    """Return NxN pairwise similarity matrix from 2D global or 3D multi-region embeddings.

    When given shape (N, R, D), slice 0 is the global [CLS] embedding and slices 1..R-1 are
    spatial sub-region embeddings (top/bottom halves and 2x2 quadrants). The combined score is
    max(S_global, 0.85 * S_region_max + 0.15 * S_global), surfacing partial-overlap bridge frames
    while keeping full global context weighting.
    """
    emb = np.asarray(embeddings, dtype=np.float32)
    if emb.ndim == 2:
        emb_norm = _l2_normalize(emb, axis=1)
        sim = emb_norm @ emb_norm.T
        np.fill_diagonal(sim, 1.0)
        return np.clip(sim, -1.0, 1.0)
    if emb.ndim != 3:
        raise ValueError(f"Expected 2D or 3D embeddings array, got shape {emb.shape}")

    n_imgs, n_reg, _ = emb.shape
    if n_reg <= 1:
        emb_norm = _l2_normalize(emb[:, 0, :], axis=1)
        sim = emb_norm @ emb_norm.T
        np.fill_diagonal(sim, 1.0)
        return np.clip(sim, -1.0, 1.0)

    emb_norm = _l2_normalize(emb, axis=2)
    g = emb_norm[:, 0, :]
    s_glob = g @ g.T

    regs = emb_norm[:, 1:, :]  # (N, R-1, D)
    s_reg = np.full((n_imgs, n_imgs), -1.0, dtype=np.float32)
    r_sub = n_reg - 1
    flat_all = regs.reshape(n_imgs * r_sub, -1)

    # Process sub-region dot products in blocks of rows so peak host RAM stays O(block_size * N * (R-1)^2)
    # rather than allocating a full (N * (R-1)) x (N * (R-1)) 4D tensor.
    for i0 in range(0, n_imgs, block_size):
        i1 = min(n_imgs, i0 + block_size)
        blk = regs[i0:i1].reshape((i1 - i0) * r_sub, -1)
        prod = blk @ flat_all.T  # ((i1-i0)*r_sub, N*r_sub)
        prod = prod.reshape(i1 - i0, r_sub, n_imgs, r_sub)
        s_reg[i0:i1] = prod.max(axis=(1, 3))
        del blk, prod

    sim = np.maximum(s_glob, 0.85 * s_reg + 0.15 * s_glob)
    del s_glob, s_reg, emb_norm, regs, flat_all
    np.fill_diagonal(sim, 1.0)
    return np.clip(sim, -1.0, 1.0)


def pool_dinov2_tokens_to_regions(last_hidden_state: np.ndarray | "torch.Tensor") -> "torch.Tensor":
    """Pool ViT last_hidden_state (B, 1+H*W, D) into L2-normalized (B, 7, D) region descriptors."""
    import torch
    import torch.nn.functional as F

    tokens = last_hidden_state
    bsz, n_tok, dim = tokens.shape
    cls_tok = tokens[:, 0:1, :]
    patches = tokens[:, 1:, :]
    n_p = patches.shape[1]
    side = int(round(math.sqrt(n_p)))
    if side * side != n_p or side < 2:
        pooled = patches.mean(dim=1, keepdim=True)
        regions = torch.cat([cls_tok] + [pooled] * (NUM_REGIONS - 1), dim=1)
        return F.normalize(regions.float(), dim=-1)

    grid = patches.reshape(bsz, side, side, dim)
    mid_h = side // 2
    mid_w = side // 2

    top_half = grid[:, :mid_h, :, :].mean(dim=(1, 2))
    bot_half = grid[:, mid_h:, :, :].mean(dim=(1, 2))
    q_tl = grid[:, :mid_h, :mid_w, :].mean(dim=(1, 2))
    q_tr = grid[:, :mid_h, mid_w:, :].mean(dim=(1, 2))
    q_bl = grid[:, mid_h:, :mid_w, :].mean(dim=(1, 2))
    q_br = grid[:, mid_h:, mid_w:, :].mean(dim=(1, 2))

    stacked = torch.stack([cls_tok.squeeze(1), top_half, bot_half, q_tl, q_tr, q_bl, q_br], dim=1)
    return F.normalize(stacked.float(), dim=-1)


def _load_dinov2_model(device_str: str):
    from transformers import AutoModel

    try:
        model = AutoModel.from_pretrained(DINOV2_MODEL_ID, local_files_only=True)
    except OSError:
        model = AutoModel.from_pretrained(DINOV2_MODEL_ID)
    return model.to(device_str).eval()


def ensure_dinov2_region_embeddings(
    scene_dir: Path,
    image_files: list[Path],
    batch_size: int = int(os.environ.get("COLMAP_DINOV2_BATCH_SIZE", "32")),
    timings_out: Optional[dict[str, float]] = None,
) -> tuple[list[str], np.ndarray]:
    """Compute or load cached (N, 7, 384) multi-region DINOv2 embeddings in O(N) time.

    OOM safety:
    - Cached embeddings are stored in float16 (~5 KB/image) and returned as float32 on demand.
    - Runs under torch.inference_mode() + fp16 autocast on GPU; on torch.cuda.OutOfMemoryError
      dynamically halves batch size down to 1, falling back to CPU if even batch=1 OOMs.
    - Model and GPU activation tensors are always freed in `finally` before returning so
      downstream LightGlue and COLMAP matching start with a clean VRAM slate.
    """
    t0 = time.perf_counter()
    panoptic_dir = Path(scene_dir) / "segmentation" / "panoptic_data"
    emb_path = panoptic_dir / DINOV2_REGION_EMB_FILENAME
    stems_path = panoptic_dir / DINOV2_REGION_STEMS_FILENAME
    expected_stems = [p.stem for p in image_files]

    if emb_path.is_file() and stems_path.is_file():
        try:
            cached_stems = json.loads(stems_path.read_text(encoding="utf-8"))
            if cached_stems == expected_stems:
                cached_emb = np.load(emb_path)
                if cached_emb.ndim == 3 and cached_emb.shape[:2] == (len(expected_stems), NUM_REGIONS):
                    dt = time.perf_counter() - t0
                    if timings_out is not None:
                        timings_out["dinov2_embedding_s"] = round(dt, 3)
                        timings_out["dinov2_cache_hit"] = 1.0
                    print(f"[DINOv2] Loaded cached multi-region embeddings ({len(expected_stems)}x{NUM_REGIONS}) in {dt:.2f}s.")
                    return cached_stems, cached_emb.astype(np.float32)
        except Exception:
            pass

    import cv2
    import torch

    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    model = _load_dinov2_model(dev_str)
    all_embs: list[np.ndarray] = []
    cur_bs = max(1, int(batch_size))

    def _prepare_batch_np(batch_paths: list[Path]) -> np.ndarray:
        imgs_nchw = []
        for img_path in batch_paths:
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                rgb = np.zeros((DINOV2_INPUT_SIZE, DINOV2_INPUT_SIZE, 3), dtype=np.uint8)
            else:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if rgb.shape[0] != DINOV2_INPUT_SIZE or rgb.shape[1] != DINOV2_INPUT_SIZE:
                    rgb = cv2.resize(rgb, (DINOV2_INPUT_SIZE, DINOV2_INPUT_SIZE), interpolation=cv2.INTER_AREA)
            chw = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))
            imgs_nchw.append(chw)
        return (np.stack(imgs_nchw, axis=0) - _IMAGENET_MEAN) / _IMAGENET_STD

    try:
        idx = 0
        total = len(image_files)
        while idx < total:
            batch_paths = image_files[idx : idx + cur_bs]
            batch_np = _prepare_batch_np(batch_paths)
            pixel_values = None
            out = None
            reg_embs = None
            try:
                amp_ctx = (
                    torch.amp.autocast(device_type="cuda", dtype=torch.float16)
                    if dev_str == "cuda"
                    else contextlib.nullcontext()
                )
                with torch.inference_mode(), amp_ctx:
                    pixel_values = torch.from_numpy(batch_np).to(dev_str, dtype=torch.float32)
                    out = model(pixel_values=pixel_values)
                    reg_embs = pool_dinov2_tokens_to_regions(out.last_hidden_state)
                    all_embs.append(reg_embs.cpu().numpy().astype(np.float16))
                idx += len(batch_paths)
            except torch.cuda.OutOfMemoryError:
                del pixel_values, out, reg_embs
                pixel_values = out = reg_embs = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if dev_str == "cuda" and cur_bs > 1:
                    cur_bs = max(1, cur_bs // 2)
                    print(f"[DINOv2] CUDA OOM at image {idx}; reducing batch size to {cur_bs}.")
                    continue
                if dev_str == "cuda":
                    print("[DINOv2] CUDA OOM at batch_size=1; falling back to CPU.")
                    model = model.to("cpu").eval()
                    dev_str = "cpu"
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue
                raise
            finally:
                del pixel_values, out, reg_embs, batch_np
    finally:
        # Unload DINOv2 weights immediately so LightGlue owns full GPU VRAM.
        try:
            del model
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    emb_arr = np.concatenate(all_embs, axis=0) if all_embs else np.zeros((0, NUM_REGIONS, 384), dtype=np.float16)
    panoptic_dir.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, emb_arr)
    stems_path.write_text(json.dumps(expected_stems, indent=2), encoding="utf-8")
    dt = time.perf_counter() - t0
    if timings_out is not None:
        timings_out["dinov2_embedding_s"] = round(dt, 3)
        timings_out["dinov2_cache_hit"] = 0.0
    print(f"[DINOv2] Extracted {len(expected_stems)} multi-region embeddings ({NUM_REGIONS} regions/img, batch={cur_bs}, dev={dev_str}) in {dt:.2f}s.")
    return expected_stems, emb_arr.astype(np.float32)
