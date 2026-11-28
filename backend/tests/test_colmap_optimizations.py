import os
from pathlib import Path
import sqlite3
import sys
import threading
import tempfile
import numpy as np
import pytest

backend = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend))
sys.path.insert(0, str(backend / "01_poses_refinment"))

from Utilities.pipeline_paths import bootstrap
bootstrap()

import step_colmap
from pytorch_lightglue_matcher import (
    image_ids_to_pair_id,
    pair_id_to_image_ids,
    ColmapDatabaseData,
    run_pytorch_lightglue_matcher,
)


def test_pair_id_conversions():
    id1, id2 = 1, 42
    pair_id = image_ids_to_pair_id(id1, id2)
    assert pair_id_to_image_ids(pair_id) == (id1, id2)


def test_stage_images_multithreaded(tmp_path):
    images_dir = tmp_path / "src_images"
    images_dir.mkdir()
    target_dir = tmp_path / "dst_images"

    files = []
    for i in range(20):
        f = images_dir / f"frame_{i:04d}.jpg"
        f.write_bytes(b"dummy image data %d" % i)
        files.append(f)

    step_colmap._stage_images(images_dir, files, target_dir)

    staged_files = sorted(target_dir.glob("*.jpg"))
    assert len(staged_files) == 20
    for orig, staged in zip(files, staged_files):
        assert staged.name == orig.name
        assert staged.read_bytes() == orig.read_bytes()
        # Verify hardlink if supported on filesystem
        if hasattr(os.path, "sameopenfile"):
            assert orig.stat().st_ino == staged.stat().st_ino


def test_compute_pruned_frames_cascade(tmp_path):
    # Construct a synthetic images.txt model
    # Image 1 has 35 features: 30 shared with Image 2 (pts 1..30), 5 shared with Image 3 (pts 31..35)
    # Image 2 has 30 features (pts 1..30)
    # Image 3 has 5 features (pts 31..35) - initial low feature (< 30)
    # When Image 3 is dropped, points 31..35 drop below 2 observations, so Image 1 loses 5 observations.
    # Image 1 now has 30 observations (>= 30), so it survives!
    # Image 4 has only 10 features - should drop immediately.
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    images_txt = model_dir / "images.txt"

    lines = [
        "# COLMAP text model",
        "1 1 0 0 0 0 0 0 1 img1.jpg",
        " ".join([f"0.0 0.0 {p}" for p in range(1, 36)]),
        "2 1 0 0 0 0 0 0 1 img2.jpg",
        " ".join([f"0.0 0.0 {p}" for p in range(1, 31)]),
        "3 1 0 0 0 0 0 0 1 img3.jpg",
        " ".join([f"0.0 0.0 {p}" for p in range(31, 36)]),
        "4 1 0 0 0 0 0 0 1 img4.jpg",
        " ".join([f"0.0 0.0 {p}" for p in range(101, 111)]),
    ]
    images_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    keep = {"img1.jpg", "img2.jpg", "img3.jpg", "img4.jpg"}
    dropped = step_colmap.compute_pruned_frames_cascade(model_dir, keep, min_obs=30)

    assert "img3.jpg" in dropped
    assert "img4.jpg" in dropped
    assert "img1.jpg" not in dropped
    assert "img2.jpg" not in dropped


def test_signature_and_file_hash_caching(tmp_path):
    img = tmp_path / "test.jpg"
    img.write_bytes(b"content_a")

    hash1 = step_colmap._sha256_file(img)
    stat1 = img.stat()
    assert (str(img.resolve()), stat1.st_mtime_ns, stat1.st_size) in step_colmap._FILE_HASH_CACHE

    hash2 = step_colmap._sha256_file(img)
    assert hash1 == hash2

    # Modify content and touch
    img.write_bytes(b"content_b_modified")
    hash3 = step_colmap._sha256_file(img)
    assert hash3 != hash1


def test_pytorch_lightglue_matcher_db_pipeline(tmp_path, monkeypatch):
    db_path = tmp_path / "test.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER, params BLOB, prior_focal_length INTEGER)")
        conn.execute("INSERT INTO cameras VALUES (1, 1, 1920, 1080, X'', 1)")
        conn.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
        conn.execute("CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.execute("CREATE TABLE descriptors (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.execute("CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB, config INTEGER, F BLOB, E BLOB, H BLOB, qvec BLOB, tvec BLOB)")

        # Create 2 images with 50 random keypoints and descriptors
        np.random.seed(42)
        for img_id, name in [(1, "frame_0001.jpg"), (2, "frame_0002.jpg")]:
            conn.execute("INSERT INTO images VALUES (?, ?, 1)", (img_id, name))
            kpts = np.random.uniform(10, 500, (50, 6)).astype(np.float32)
            conn.execute("INSERT INTO keypoints VALUES (?, 50, 6, ?)", (img_id, kpts.tobytes()))
            desc = np.random.randint(0, 255, (50, 128), dtype=np.uint8)
            conn.execute("INSERT INTO descriptors VALUES (?, 50, 128, ?)", (img_id, desc.tobytes()))
        conn.commit()

    # Mock geometric_verifier subprocess run to succeed and insert dummy geometry
    def fake_subprocess_run(cmd, *, env, check):
        assert cmd[0] == "colmap"
        assert cmd[1] == "geometric_verifier"
        with sqlite3.connect(db_path) as c:
            c.execute("INSERT INTO two_view_geometries (pair_id, rows, cols, data) VALUES (1, 20, 2, X'00')")
            c.commit()

    monkeypatch.setattr(step_colmap.subprocess, "run", fake_subprocess_run)
    import pytorch_lightglue_matcher
    monkeypatch.setattr(pytorch_lightglue_matcher.subprocess, "run", fake_subprocess_run)

    verified = run_pytorch_lightglue_matcher(db_path, device="cpu", min_matches=5, num_threads=2)
    assert verified == 1


def test_lightglue_matcher_singleton_caching():
    from pytorch_lightglue_matcher import get_lightglue_matcher
    m1 = get_lightglue_matcher(features="sift", device="cpu")
    m2 = get_lightglue_matcher(features="sift", device="cpu")
    assert m1 is m2


def test_multi_scan_default_reuses_and_releases_lightglue_after_cpu_overlap(tmp_path, monkeypatch):
    import json
    import pytorch_lightglue_matcher as lightglue

    workspace = tmp_path / "scene"
    workspace.mkdir()
    scans = []
    for index in range(2):
        scan = workspace / f"scan_{index}"
        scan.mkdir()
        result_path = scan / "ingestion_results.json"
        result_path.write_text(json.dumps({"source_format": "arcore"}))
        scans.append((scan, result_path))

    monkeypatch.delenv("COLMAP_MAX_WORKERS", raising=False)
    monkeypatch.setattr(step_colmap, "discover_scenes", lambda _: scans)
    monkeypatch.setattr(step_colmap, "_scene_outputs_current", lambda *_: False)
    monkeypatch.setattr(step_colmap, "_invalidate_downstream_stats", lambda *_: None)
    monkeypatch.setattr(step_colmap, "ProcessPoolExecutor", lambda **_: pytest.fail(
        "default Phase 1 must keep one matcher process"))

    next_scan_prepared = threading.Event()
    events = []
    matcher_instances = []

    def prepare(scene_dir, *_args, **_kwargs):
        matcher_instances.append(lightglue.get_lightglue_matcher("sift", "cpu"))
        events.append(("prepare", scene_dir.name))
        if scene_dir.name == "scan_1":
            next_scan_prepared.set()
        return {"scene_dir": scene_dir, "input_image_count": 1}

    def finalize(prepared, _matcher):
        if prepared["scene_dir"].name == "scan_0":
            assert next_scan_prepared.wait(5), "next scan did not overlap CPU finalization"
        events.append(("finalize", prepared["scene_dir"].name))
        return {"scene": prepared["scene_dir"].name, "input_images": 1}, []

    monkeypatch.setattr(step_colmap, "_prepare_scene", prepare)
    monkeypatch.setattr(step_colmap, "_finalize_scene_buffered", finalize)

    assert step_colmap.main(["--workspace", str(workspace)]) == 0

    assert [event for event in events if event[0] == "prepare"] == [
        ("prepare", "scan_0"), ("prepare", "scan_1"),
    ]
    assert matcher_instances[0] is matcher_instances[1]
    assert not lightglue._MATCHER_CACHE


def test_lightglue_keypoint_index_remapping(tmp_path, monkeypatch):
    import torch
    import pytorch_lightglue_matcher as matcher_mod
    db_path = tmp_path / "test_remap.db"

    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER, params BLOB, prior_focal_length INTEGER)")
        conn.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
        conn.execute("CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.execute("CREATE TABLE descriptors (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.execute("CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB, config INTEGER, F BLOB, E BLOB, H BLOB, qvec BLOB, tvec BLOB)")

        conn.execute("INSERT INTO cameras VALUES (1, 1, 1000, 1000, X'00', 1)")

        for img_id, name in [(1, "img1.jpg"), (2, "img2.jpg")]:
            conn.execute("INSERT INTO images VALUES (?, ?, 1)", (img_id, name))
            # 50 keypoints, row 42 has a huge scale (100.0) so it sorts to index 0 of truncated array!
            kpts = np.zeros((50, 6), dtype=np.float32)
            kpts[:, 0] = np.arange(50) * 10.0  # x
            kpts[:, 1] = np.arange(50) * 10.0  # y
            kpts[:, 2] = 1.0  # a11 (scale ~ 1.0)
            kpts[42, 2] = 100.0  # huge scale on index 42!

            desc = np.zeros((50, 128), dtype=np.uint8)
            desc[:] = 10
            conn.execute("INSERT INTO keypoints VALUES (?, 50, 6, ?)", (img_id, kpts.tobytes()))
            conn.execute("INSERT INTO descriptors VALUES (?, 50, 128, ?)", (img_id, desc.tobytes()))
        conn.commit()

    # Load db with max_keypoints=5
    db_data = matcher_mod.ColmapDatabaseData(db_path, max_keypoints=5)
    # Check that orig_indices is tracked and row 42 is at index 0 of the truncated data
    assert db_data.image_data[1]["orig_indices"] is not None
    assert db_data.image_data[1]["orig_indices"][0] == 42

    # Mock geometric_verifier
    monkeypatch.setattr(matcher_mod.subprocess, "run", lambda *a, **kw: None)

    # Run matcher with max_keypoints=5 (mock matcher out to return match between index 0 and index 0)
    class FakeMatcher:
        def __call__(self, feed):
            # Matches local index 0 with local index 0
            return {"matches": [torch.tensor([[0, 0]], dtype=torch.long)]}

    monkeypatch.setattr(matcher_mod, "get_lightglue_matcher", lambda *a, **kw: FakeMatcher())

    matcher_mod.run_pytorch_lightglue_matcher(db_path, device="cpu", min_matches=1, max_keypoints=5)

    # Query matches table to verify that index was remapped from 0 -> 42!
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT rows, data FROM matches").fetchone()
        assert row is not None
        assert row[0] == 1
        m = np.frombuffer(row[1], dtype=np.uint32).reshape(-1, 2)
        assert m[0, 0] == 42, f"Expected remapped index 42, got {m[0, 0]}"
        assert m[0, 1] == 42, f"Expected remapped index 42, got {m[0, 1]}"


