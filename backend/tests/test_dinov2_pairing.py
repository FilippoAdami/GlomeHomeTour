#!/usr/bin/env python3
"""Unit tests for DINOv2-guided candidate pair generation with dynamic thresholding."""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

_backend = Path(__file__).resolve().parents[1]
if str(_backend) not in sys.path:
    sys.path.insert(0, str(_backend))
_stage01 = _backend / "01_poses_refinment"
if str(_stage01) not in sys.path:
    sys.path.insert(0, str(_stage01))

from pytorch_lightglue_matcher import generate_dinov2_candidate_pairs


def _create_mock_colmap_db(db_path: Path, num_images: int) -> list[str]:
    """Create a mock COLMAP DB with `num_images` images named frame_00000.jpg, ..."""
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE images (
                image_id INTEGER PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                camera_id INTEGER NOT NULL
            )
        """)
        stems = []
        for i in range(num_images):
            name = f"frame_{i:05d}.jpg"
            stems.append(f"frame_{i:05d}")
            conn.execute("INSERT INTO images (image_id, name, camera_id) VALUES (?, ?, ?)", (i + 1, name, 1))
        conn.commit()
    return stems


def test_sequential_pairs_only_when_no_semantic_match(tmp_path):
    """When all non-local images have similarity < min_threshold (0.35), only sequential pairs are kept."""
    db_path = tmp_path / "test.db"
    N = 30
    stems = _create_mock_colmap_db(db_path, N)

    # Random orthogonal embeddings (similarity ~0 between non-local frames)
    rng = np.random.default_rng(42)
    embeddings = rng.standard_normal((N, 384)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

    k_seq = 5
    pairs = generate_dinov2_candidate_pairs(
        database_path=db_path,
        stems=stems,
        embeddings=embeddings,
        sequential_overlap=k_seq,
        target_min_images=5,
        target_max_images=10,
        max_threshold=0.70,
        min_threshold=0.50, # High enough that random vectors don't pass
    )

    # Expected sequential pairs count: sum_{i=0}^{N-1} min(k_seq, N - 1 - i)
    expected_seq_count = sum(min(k_seq, N - 1 - i) for i in range(N))
    assert len(pairs) == expected_seq_count

    # Verify all pairs satisfy |id1 - id2| <= k_seq
    for id1, id2 in pairs:
        assert id1 < id2
        assert abs(id1 - id2) <= k_seq


def test_dynamic_threshold_stops_when_too_many_at_high_threshold(tmp_path):
    """When >= target_max_images pass at max_threshold (0.70), it keeps them and proceeds."""
    db_path = tmp_path / "test.db"
    N = 40
    stems = _create_mock_colmap_db(db_path, N)

    # Image 0 and images 20..35 have identical embedding (sim = 1.0 > 0.70)
    # Total 16 images in non-local region (|0 - j| >= 10 for j in 20..35 with k_seq=5)
    embeddings = np.zeros((N, 384), dtype=np.float32)
    embeddings[:, 0] = 1.0 # default unit vector

    # Create distinct clusters
    rng = np.random.default_rng(123)
    for i in range(N):
        embeddings[i] = rng.standard_normal(384)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

    # Force images 0 and 20..35 to be identical
    base_vec = rng.standard_normal(384)
    base_vec /= np.linalg.norm(base_vec)
    embeddings[0] = base_vec
    for j in range(20, 36):
        embeddings[j] = base_vec

    pairs = generate_dinov2_candidate_pairs(
        database_path=db_path,
        stems=stems,
        embeddings=embeddings,
        sequential_overlap=5,
        target_min_images=5,
        target_max_images=10,
        max_threshold=0.70,
        min_threshold=0.35,
    )

    # For image 0 (image_id 1), all 16 candidates (ids 21..36) should be retrieved
    id0_pairs = [id2 for id1, id2 in pairs if id1 == 1]
    for target_id in range(21, 37):
        assert target_id in id0_pairs


def test_dynamic_threshold_steps_down_when_too_few(tmp_path):
    """When fewer than target_min_images pass at 0.70, steps down to lower threshold to capture matches."""
    db_path = tmp_path / "test.db"
    N = 30
    stems = _create_mock_colmap_db(db_path, N)

    embeddings = np.zeros((N, 384), dtype=np.float32)
    embeddings[:, 0] = 1.0

    # Image 0 has base vector
    v0 = np.zeros(384, dtype=np.float32)
    v0[0] = 1.0

    # Non-local images 15..22 (8 images) have similarity ~0.55 (between 0.50 and 0.60)
    # At max_threshold=0.70, count is 0 (< target_min=5).
    # Stepping down to 0.55 captures all 8 images.
    for i in range(N):
        v = np.zeros(384, dtype=np.float32)
        v[i % 384] = 1.0
        embeddings[i] = v

    embeddings[0] = v0
    for j in range(15, 23):
        # Mix v0 with orthogonal vector to get cos sim ~0.55
        v_mix = 0.55 * v0.copy()
        v_mix[j + 10] = np.sqrt(1.0 - 0.55**2)
        embeddings[j] = v_mix

    pairs = generate_dinov2_candidate_pairs(
        database_path=db_path,
        stems=stems,
        embeddings=embeddings,
        sequential_overlap=5,
        target_min_images=5,
        target_max_images=10,
        max_threshold=0.70,
        min_threshold=0.35,
        threshold_step=0.05,
    )

    # Image 0 (id 1) should step down from 0.70 -> 0.65 -> 0.60 -> 0.55 and capture all 8 frames
    id0_pairs = [id2 for id1, id2 in pairs if id1 == 1]
    for target_id in range(16, 24):
        assert target_id in id0_pairs


def test_no_duplicate_pairs_and_proper_sorting(tmp_path):
    """Verifies all output pairs are unique, non-reflexive, and strictly sorted (id1 < id2)."""
    db_path = tmp_path / "test.db"
    N = 25
    stems = _create_mock_colmap_db(db_path, N)

    rng = np.random.default_rng(999)
    embeddings = rng.standard_normal((N, 384)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

    pairs = generate_dinov2_candidate_pairs(
        database_path=db_path,
        stems=stems,
        embeddings=embeddings,
        sequential_overlap=3,
        target_min_images=3,
        target_max_images=6,
        max_threshold=0.60,
        min_threshold=0.30,
    )

    pair_set = set(pairs)
    assert len(pairs) == len(pair_set), "Duplicate pairs found"
    for id1, id2 in pairs:
        assert id1 < id2, f"Pair ({id1}, {id2}) not ordered id1 < id2"
        assert 1 <= id1 <= N
        assert 1 <= id2 <= N


def test_include_sequential_false_contains_zero_sequential_pairs(tmp_path):
    """When include_sequential=False, ONLY non-local pairs (|i - j| > k) are returned."""
    db_path = tmp_path / "test.db"
    N = 30
    stems = _create_mock_colmap_db(db_path, N)

    # Force identical embeddings between frame 0 and frame 25
    rng = np.random.default_rng(777)
    embeddings = rng.standard_normal((N, 384)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings[25] = embeddings[0].copy()

    k_seq = 10
    pairs = generate_dinov2_candidate_pairs(
        database_path=db_path,
        stems=stems,
        embeddings=embeddings,
        sequential_overlap=k_seq,
        target_min_images=1,
        target_max_images=5,
        max_threshold=0.80,
        min_threshold=0.50,
        include_sequential=False,
    )

    # All returned pairs must be non-local: |id1 - id2| > k_seq
    assert len(pairs) > 0, "Expected at least pair (1, 26)"
    for id1, id2 in pairs:
        assert abs(id1 - id2) > k_seq, f"Sequential pair ({id1}, {id2}) found with include_sequential=False"
    assert (1, 26) in pairs


def test_anchor_subsampling_candidate_reduction(tmp_path):
    """When anchor_stride=2, queries are subsampled, producing fewer candidate pairs while maintaining loop coverage."""
    db_path = tmp_path / "test_anchor.db"
    N = 40
    stems = _create_mock_colmap_db(db_path, N)

    # Embeddings where every image has high similarity with an image ~20 frames ahead
    rng = np.random.default_rng(999)
    embeddings = rng.standard_normal((N, 384)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    for i in range(15):
        embeddings[i + 20] = embeddings[i].copy()

    k_seq = 10
    pairs_stride1 = generate_dinov2_candidate_pairs(
        database_path=db_path,
        stems=stems,
        embeddings=embeddings,
        sequential_overlap=k_seq,
        target_min_images=5,
        target_max_images=10,
        include_sequential=False,
        anchor_stride=1,
    )

    pairs_stride2 = generate_dinov2_candidate_pairs(
        database_path=db_path,
        stems=stems,
        embeddings=embeddings,
        sequential_overlap=k_seq,
        target_min_images=5,
        target_max_images=10,
        include_sequential=False,
        anchor_stride=2,
    )

    assert len(pairs_stride2) < len(pairs_stride1), (
        f"Expected stride=2 ({len(pairs_stride2)}) to produce strictly fewer pairs than stride=1 ({len(pairs_stride1)})"
    )
    # Stride 2 should still capture key loop closures
    assert len(pairs_stride2) > 0
    # Boundary frames (1 and N) must be anchor queries
    anchor_frames = {id1 for id1, id2 in pairs_stride2} | {id2 for id1, id2 in pairs_stride2}
    assert 1 in anchor_frames


