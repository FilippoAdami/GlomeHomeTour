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


def test_compute_frame_chunks_and_gated_exemption():
    from pytorch_lightglue_matcher import compute_frame_chunks

    names = ["frame_00000.jpg", "frame_00001.jpg", "frame_00002.jpg", "frame_00003.jpg"]
    timestamps = {
        "frame_00000.jpg": 1_000_000_000,
        "frame_00001.jpg": 2_000_000_000,
        "frame_00002.jpg": 15_000_000_000,  # 13s pause -> break
        "frame_00003.jpg": 16_000_000_000,
    }
    positions = {
        "frame_00000.jpg": np.array([0.0, 0.0, 0.0]),
        "frame_00001.jpg": np.array([0.2, 0.0, 0.0]),
        "frame_00002.jpg": np.array([0.4, 0.0, 0.0]),
        "frame_00003.jpg": np.array([0.6, 0.0, 0.0]),
    }

    chunks = compute_frame_chunks(names, timestamps, positions, max_time_gap_s=6.0, max_position_jump_m=1.0)
    assert chunks["frame_00000"] == 0
    assert chunks["frame_00001"] == 0
    assert chunks["frame_00002"] == 1
    assert chunks["frame_00003"] == 1


def test_boundary_bridge_high_inlier_exemption(tmp_path):
    from pytorch_lightglue_matcher import filter_verified_matches_by_vio, image_ids_to_pair_id
    import cv2

    db_path = tmp_path / "test_boundary.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER, params BLOB, prior_focal_length INTEGER)")
        conn.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
        conn.execute("CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.execute("CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB, config INTEGER, F BLOB, E BLOB, H BLOB, qvec BLOB, tvec BLOB)")

        params = np.array([1000.0, 500.0, 500.0], dtype=np.float64)
        conn.execute("INSERT INTO cameras VALUES (1, 1, 1000, 1000, ?, 1)", (params.tobytes(),))
        conn.execute("INSERT INTO images VALUES (1, 'frame_00001.jpg', 1)")
        conn.execute("INSERT INTO images VALUES (2, 'frame_00002.jpg', 1)")
        conn.execute("INSERT INTO images VALUES (3, 'frame_00003.jpg', 1)")

        kpts = np.zeros((30, 2), dtype=np.float32)
        conn.execute("INSERT INTO keypoints VALUES (1, 30, 2, ?)", (kpts.tobytes(),))
        conn.execute("INSERT INTO keypoints VALUES (2, 30, 2, ?)", (kpts.tobytes(),))
        conn.execute("INSERT INTO keypoints VALUES (3, 30, 2, ?)", (kpts.tobytes(),))

        # Pair (1, 2): Boundary bridge with 25 inliers (high inliers)
        pid12 = image_ids_to_pair_id(1, 2)
        conn.execute("INSERT INTO matches VALUES (?, 25, 2, X'00')", (pid12,))
        conn.execute("INSERT INTO two_view_geometries VALUES (?, 25, 2, X'00', 2, NULL, NULL, NULL, NULL, NULL)", (pid12,))

        # Pair (2, 3): Boundary bridge with 7 inliers (low inliers < 10)
        pid23 = image_ids_to_pair_id(2, 3)
        conn.execute("INSERT INTO matches VALUES (?, 7, 2, X'00')", (pid23,))
        conn.execute("INSERT INTO two_view_geometries VALUES (?, 7, 2, X'00', 2, NULL, NULL, NULL, NULL, NULL)", (pid23,))
        conn.commit()

    # VIO rotations with 90-degree discrepancy across frames
    frame_rotations = {
        "frame_00001": np.eye(3),
        "frame_00002": cv2.Rodrigues(np.array([0.0, np.pi/2, 0.0]))[0],  # 90 deg yaw
        "frame_00003": cv2.Rodrigues(np.array([0.0, np.pi, 0.0]))[0],    # 180 deg yaw
    }
    # Separate chunks
    chunks = {"frame_00001": 0, "frame_00002": 1, "frame_00003": 2}

    # filter_verified_matches_by_vio should preserve (1, 2) because r=25 >= 10
    # and prune (2, 3) because r=7 < 10 and angle fails
    purged = filter_verified_matches_by_vio(
        db_path,
        frame_rotations=frame_rotations,
        max_vio_angle_deg=65.0,
        frame_chunk_ids=chunks,
    )
    assert purged == 1

    with sqlite3.connect(db_path) as conn:
        geoms = conn.execute("SELECT pair_id FROM two_view_geometries WHERE rows > 0").fetchall()
        pids = [g[0] for g in geoms]
        assert pid12 in pids, "High-inlier boundary bridge should be preserved!"
        assert pid23 not in pids, "Low-inlier divergent pair should be pruned!"


def test_high_inlier_loop_closure_exemption(tmp_path):
    from pytorch_lightglue_matcher import filter_verified_matches_by_vio, image_ids_to_pair_id
    import cv2

    db_path = tmp_path / "test_high_inlier.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER, params BLOB, prior_focal_length INTEGER)")
        conn.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
        conn.execute("CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.execute("CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB, config INTEGER, F BLOB, E BLOB, H BLOB, qvec BLOB, tvec BLOB)")

        params = np.array([1000.0, 500.0, 500.0], dtype=np.float64)
        conn.execute("INSERT INTO cameras VALUES (1, 1, 1000, 1000, ?, 1)", (params.tobytes(),))
        conn.execute("INSERT INTO images VALUES (1, 'frame_00001.jpg', 1)")
        conn.execute("INSERT INTO images VALUES (2, 'frame_00080.jpg', 1)")

        kpts = np.zeros((30, 2), dtype=np.float32)
        conn.execute("INSERT INTO keypoints VALUES (1, 30, 2, ?)", (kpts.tobytes(),))
        conn.execute("INSERT INTO keypoints VALUES (2, 30, 2, ?)", (kpts.tobytes(),))

        # Pair (1, 2): Wide loop closure (|80 - 1| = 79 > 8) with 50 inliers (>= 45)
        pid12 = image_ids_to_pair_id(1, 2)
        conn.execute("INSERT INTO matches VALUES (?, 50, 2, X'00')", (pid12,))
        conn.execute("INSERT INTO two_view_geometries VALUES (?, 50, 2, X'00', 2, NULL, NULL, NULL, NULL, NULL)", (pid12,))
        conn.commit()

    # VIO rotations with 90-degree discrepancy across frames
    frame_rotations = {
        "frame_00001": np.eye(3),
        "frame_00080": cv2.Rodrigues(np.array([0.0, np.pi/2, 0.0]))[0],
    }
    chunks = {"frame_00001": 0, "frame_00080": 3}

    # filter_verified_matches_by_vio should preserve (1, 2) despite wide baseline and VIO angle divergence
    # because r=50 >= min_high_inliers (45) and E is absent (no gravity flip detected)
    purged = filter_verified_matches_by_vio(
        db_path,
        frame_rotations=frame_rotations,
        max_vio_angle_deg=65.0,
        frame_chunk_ids=chunks,
    )
    assert purged == 0

    with sqlite3.connect(db_path) as conn:
        geoms = conn.execute("SELECT pair_id FROM two_view_geometries WHERE rows > 0").fetchall()
        pids = [g[0] for g in geoms]
        assert pid12 in pids, "High-inlier loop closure should be preserved despite VIO divergence!"


def _make_calibrated_e_pair(R1_gl, R2_gl, R_est_override=None):
    """Build synthetic OpenCV E matrix and positive-depth keypoints for recoverPose."""
    F = np.diag([1.0, -1.0, -1.0])
    R1_cv = R1_gl @ F
    R2_cv = R2_gl @ F
    R_est = (R2_cv.T @ R1_cv) if R_est_override is None else R_est_override
    K = np.array([[1000.0, 0.0, 500.0], [0.0, 1000.0, 500.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    t = np.array([0.3, -0.05, 0.1], dtype=np.float64)
    t_x = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]], dtype=np.float64)
    E = t_x @ R_est
    rng = np.random.default_rng(7)
    pts3d = rng.uniform([-0.8, -0.8, 2.5], [0.8, 0.8, 4.5], size=(20, 3))
    p1 = (pts3d @ K.T)
    uv1 = (p1[:, :2] / p1[:, 2:3]).astype(np.float32)
    pts2 = pts3d @ R_est.T + t
    p2 = (pts2 @ K.T)
    uv2 = (p2[:, :2] / p2[:, 2:3]).astype(np.float32)
    return E, uv1, uv2, np.array([1000.0, 500.0, 500.0], dtype=np.float64)


def test_vio_filter_opengl_flip_cross_chunk_and_gravity_rejection(tmp_path):
    from pytorch_lightglue_matcher import filter_verified_matches_by_vio, image_ids_to_pair_id
    import cv2

    db_path = tmp_path / "test_vio_e.db"
    E_same, uv1_s, uv2_s, cam_params = _make_calibrated_e_pair(
        cv2.Rodrigues(np.array([0.3, 0.0, 0.0]))[0],
        cv2.Rodrigues(np.array([0.0, 0.45, 0.0]))[0] @ cv2.Rodrigues(np.array([0.3, 0.0, 0.0]))[0],
    )
    # Cross-chunk 85 deg yaw drift but valid E -> consistent gravity
    R_yaw85 = cv2.Rodrigues(np.array([0.0, np.radians(85.0), 0.0]))[0]
    E_cross, uv1_c, uv2_c, _ = _make_calibrated_e_pair(np.eye(3), R_yaw85)
    # High-inlier (60) false 90 deg pitch flip -> must be purged by gravity sanity check
    R_pitch90 = cv2.Rodrigues(np.array([np.pi / 2, 0.0, 0.0]))[0]
    E_flip, uv1_f, uv2_f, _ = _make_calibrated_e_pair(np.eye(3), np.eye(3), R_est_override=R_pitch90)

    k1_all = np.vstack([uv1_s, uv1_c, uv1_f])
    k2_all = np.vstack([uv2_s, uv2_c, uv2_f])
    m_same = np.column_stack([np.arange(20), np.arange(20)]).astype(np.uint32)
    m_cross = np.column_stack([np.arange(20, 40), np.arange(20, 40)]).astype(np.uint32)
    # Repeat 60 matches from 40..59 for high-inlier flipped pair
    idx_f = np.arange(40, 60)
    m_flip = np.column_stack([np.tile(idx_f, 3), np.tile(idx_f, 3)]).astype(np.uint32)

    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER, params BLOB, prior_focal_length INTEGER)")
        conn.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
        conn.execute("CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.execute("CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB, config INTEGER, F BLOB, E BLOB, H BLOB, qvec BLOB, tvec BLOB)")
        conn.execute("INSERT INTO cameras VALUES (1, 0, 1000, 1000, ?, 1)", (cam_params.tobytes(),))
        for iid, nm in [(1, "frame_00001.jpg"), (2, "frame_00025.jpg"), (3, "frame_00050.jpg"), (4, "frame_00080.jpg")]:
            conn.execute("INSERT INTO images VALUES (?, ?, 1)", (iid, nm))
            arr = k1_all if iid in (1, 3) else k2_all
            conn.execute("INSERT INTO keypoints VALUES (?, ?, 2, ?)", (iid, len(arr), arr.astype(np.float32).tobytes()))

        pid_same = image_ids_to_pair_id(1, 2)
        conn.execute("INSERT INTO matches VALUES (?, 20, 2, ?)", (pid_same, m_same.tobytes()))
        conn.execute("INSERT INTO two_view_geometries VALUES (?, 20, 2, ?, 2, NULL, ?, NULL, NULL, NULL)", (pid_same, m_same.tobytes(), E_same.tobytes()))

        pid_cross = image_ids_to_pair_id(1, 4)
        conn.execute("INSERT INTO matches VALUES (?, 20, 2, ?)", (pid_cross, m_cross.tobytes()))
        conn.execute("INSERT INTO two_view_geometries VALUES (?, 20, 2, ?, 2, NULL, ?, NULL, NULL, NULL)", (pid_cross, m_cross.tobytes(), E_cross.tobytes()))

        pid_flip = image_ids_to_pair_id(1, 3)
        conn.execute("INSERT INTO matches VALUES (?, 60, 2, ?)", (pid_flip, m_flip.tobytes()))
        conn.execute("INSERT INTO two_view_geometries VALUES (?, 60, 2, ?, 2, NULL, ?, NULL, NULL, NULL)", (pid_flip, m_flip.tobytes(), E_flip.tobytes()))
        conn.commit()

    frame_rotations = {
        "frame_00001": cv2.Rodrigues(np.array([0.3, 0.0, 0.0]))[0],
        "frame_00025": cv2.Rodrigues(np.array([0.0, 0.45, 0.0]))[0] @ cv2.Rodrigues(np.array([0.3, 0.0, 0.0]))[0],
        "frame_00050": np.eye(3),
        "frame_00080": R_yaw85,
    }
    # Use np.eye(3) for 1<->3/1<->4 E test: make frame_00001 eye and check 1<->2 with pitch separately
    frame_rotations["frame_00001"] = np.eye(3)
    # Recompute same-chunk E for eye -> pitched/yawed
    E_same2, uv1_s2, uv2_s2, _ = _make_calibrated_e_pair(frame_rotations["frame_00001"], frame_rotations["frame_00025"])
    with sqlite3.connect(db_path) as conn:
        k1_all[:20] = uv1_s2
        k2_all[:20] = uv2_s2
        conn.execute("UPDATE keypoints SET data = ? WHERE image_id = 1", (k1_all.astype(np.float32).tobytes(),))
        conn.execute("UPDATE keypoints SET data = ? WHERE image_id = 2", (k2_all.astype(np.float32).tobytes(),))
        conn.execute("UPDATE two_view_geometries SET E = ? WHERE pair_id = ?", (E_same2.tobytes(), pid_same))
        conn.commit()

    chunks = {"frame_00001": 0, "frame_00025": 0, "frame_00050": 0, "frame_00080": 1}
    purged = filter_verified_matches_by_vio(
        db_path,
        frame_rotations=frame_rotations,
        camera_params=tuple(cam_params),
        sequential_overlap=0,
        frame_chunk_ids=chunks,
    )
    assert purged == 1
    with sqlite3.connect(db_path) as conn:
        kept = {r[0] for r in conn.execute("SELECT pair_id FROM two_view_geometries WHERE rows > 0").fetchall()}
    assert pid_same in kept
    assert pid_cross in kept
    assert pid_flip not in kept


def test_find_gravity_flipped_frames(tmp_path):
    import cv2
    from scene.colmap_loader import rotmat2qvec

    sparse_dir = tmp_path / "sparse"
    sparse_dir.mkdir()
    flip = np.diag([1.0, -1.0, -1.0])
    frame_rotations = {}
    lines = []
    for i in range(7):
        name = f"frame_{i:05d}.jpg"
        r_arc_gl = cv2.Rodrigues(np.array([0.0, i * 0.2, 0.0]))[0]
        frame_rotations[name] = r_arc_gl
        r_arc_cv = r_arc_gl @ flip
        # Make frame_00005 pitch-flipped by 85 degrees in COLMAP
        r_col_c2w = r_arc_cv if i != 5 else (r_arc_cv @ cv2.Rodrigues(np.array([np.radians(85.0), 0.0, 0.0]))[0])
        r_w2c = r_col_c2w.T
        qvec = rotmat2qvec(r_w2c)
        lines.append(f"{i + 1} {qvec[0]} {qvec[1]} {qvec[2]} {qvec[3]} 0 0 0 1 {name}")
        lines.append("10 10 -1")
    (sparse_dir / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    flipped = step_colmap.find_gravity_flipped_frames(sparse_dir, frame_rotations, max_gravity_error_deg=25.0)
    assert list(flipped.keys()) == ["frame_00005.jpg"]
    assert 80.0 <= flipped["frame_00005.jpg"] <= 90.0


def test_find_chunk_boundary_pairs(tmp_path):
    from pytorch_lightglue_matcher import find_chunk_boundary_pairs, image_ids_to_pair_id

    db_path = tmp_path / "boundary_pairs.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
        for i in range(1, 7):
            conn.execute("INSERT INTO images VALUES (?, ?, 1)", (i, f"frame_{i:05d}.jpg"))
        conn.commit()
    chunks = {f"frame_{i:05d}": (0 if i <= 3 else 1) for i in range(1, 7)}
    pairs = find_chunk_boundary_pairs(db_path, chunks, half_window=2)
    # Boundary at index 3 (frame_00004): window [1, 5) -> image_ids 2,3,4,5
    assert image_ids_to_pair_id(3, 4) in [image_ids_to_pair_id(a, b) for a, b in pairs]
    assert (2, 5) in pairs
    assert (1, 6) not in pairs


def test_merge_colmap_models(tmp_path):
    from step_colmap import merge_colmap_models

    # Empty list
    assert merge_colmap_models([], tmp_path) is None

    # Single model
    m0 = tmp_path / "0"
    m0.mkdir()
    (m0 / "cameras.bin").touch()
    assert merge_colmap_models([m0], tmp_path) == m0


def test_run_image_only_colmap_disables_structure_less_fallback(tmp_path, monkeypatch):
    import torch
    import pytorch_lightglue_matcher as lightglue
    import colmap_recovery

    images_dir = tmp_path / "images"
    images_dir.mkdir()
    files = []
    for i in range(2):
        p = images_dir / f"frame_{i:05d}.jpg"
        p.write_bytes(b"img")
        files.append(p)

    monkeypatch.delenv("COLMAP_STRUCTURE_LESS_FALLBACK", raising=False)
    monkeypatch.delenv("COLMAP_TRI_MIN_ANGLE", raising=False)
    monkeypatch.delenv("COLMAP_FILTER_MIN_TRI_ANGLE", raising=False)
    monkeypatch.delenv("COLMAP_TRI_IGNORE_TWO_VIEW_TRACKS", raising=False)
    monkeypatch.delenv("COLMAP_PASS2_TRI_MIN_ANGLE", raising=False)
    monkeypatch.delenv("COLMAP_PASS2_FILTER_MIN_TRI_ANGLE", raising=False)
    monkeypatch.delenv("COLMAP_PASS2_TRI_IGNORE_TWO_VIEW_TRACKS", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(lightglue, "run_pytorch_lightglue_matcher", lambda *a, **kw: 1)
    monkeypatch.setattr(colmap_recovery, "augment_difficult_frames_sift", lambda *a, **kw: 0)
    monkeypatch.setattr(colmap_recovery, "recover_unregistered_submodels", lambda *a, **kw: (kw["main_bin_dir"], tmp_path / "work" / "text_models" / "0"))

    mapper_cmds = []

    def fake_run_colmap(cmd):
        sub = cmd[1]
        if sub == "feature_extractor":
            db_path = Path(cmd[cmd.index("--database_path") + 1])
            with sqlite3.connect(db_path) as conn:
                conn.execute("CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER, params BLOB, prior_focal_length INTEGER)")
                conn.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
                conn.execute("CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
                conn.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB, config INTEGER, F BLOB, E BLOB, H BLOB, qvec BLOB, tvec BLOB)")
                conn.execute("INSERT INTO cameras VALUES (1, 0, 100, 100, X'00', 1)")
                for idx, f in enumerate(files, 1):
                    conn.execute("INSERT INTO images VALUES (?, ?, 1)", (idx, f.name))
                    conn.execute("INSERT INTO keypoints VALUES (?, 300, 6, X'00')", (idx,))
                conn.commit()
        elif sub == "mapper":
            mapper_cmds.append(cmd)
            out_dir = Path(cmd[cmd.index("--output_path") + 1])
            is_pass2 = "--input_path" in cmd
            m_dir = out_dir if is_pass2 else (out_dir / "0")
            m_dir.mkdir(parents=True, exist_ok=True)
            (m_dir / "cameras.bin").write_bytes(b"cam")
            marker = "both" if is_pass2 else "one"
            (m_dir / "images.txt").write_text(marker, encoding="utf-8")
        elif sub == "model_converter":
            in_dir = Path(cmd[cmd.index("--input_path") + 1])
            out_dir = Path(cmd[cmd.index("--output_path") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            mode = (in_dir / "images.txt").read_text(encoding="utf-8") if (in_dir / "images.txt").exists() else "one"
            rows = ["1 1 0 0 0 0 0 0 1 frame_00000.jpg", "10 10 -1"]
            if mode == "both":
                rows.extend(["2 1 0 0 0 0 0 0 1 frame_00001.jpg", "10 10 -1"])
            (out_dir / "images.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")

    monkeypatch.setattr(step_colmap, "_run_colmap", fake_run_colmap)

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    step_colmap.run_image_only_colmap(images_dir, files, work_dir, matcher="exhaustive")

    assert len(mapper_cmds) == 2
    p1_cmd, p2_cmd = mapper_cmds
    for cmd in mapper_cmds:
        assert cmd[cmd.index("--Mapper.structure_less_registration_fallback") + 1] == "0"
    assert p1_cmd[p1_cmd.index("--Mapper.tri_min_angle") + 1] == "2.0"
    assert p1_cmd[p1_cmd.index("--Mapper.filter_min_tri_angle") + 1] == "1.5"
    assert p1_cmd[p1_cmd.index("--Mapper.tri_ignore_two_view_tracks") + 1] == "1"
    assert p2_cmd[p2_cmd.index("--Mapper.tri_min_angle") + 1] == "1.5"
    assert p2_cmd[p2_cmd.index("--Mapper.tri_ignore_two_view_tracks") + 1] == "0"
    assert p2_cmd[p2_cmd.index("--Mapper.abs_pose_min_num_inliers") + 1] == "12"


def test_vio_filter_blocks_same_chunk_high_inlier_wall_fold(tmp_path):
    """High-inlier (>= 45) 180-deg opposite-wall aliases inside the same chunk must be purged (scan_5)."""
    from pytorch_lightglue_matcher import filter_verified_matches_by_vio, image_ids_to_pair_id
    import cv2

    db_path = tmp_path / "wall_fold.db"
    R_0 = np.eye(3)
    R_180 = cv2.Rodrigues(np.array([0.0, np.pi, 0.0]))[0]
    E_fold, uv1, uv2, cam_params = _make_calibrated_e_pair(R_0, R_0, R_est_override=R_180)
    idx = np.arange(20)
    m_high = np.column_stack([np.tile(idx, 3), np.tile(idx, 3)]).astype(np.uint32)

    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER, params BLOB, prior_focal_length INTEGER)")
        conn.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
        conn.execute("CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.execute("CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB, config INTEGER, F BLOB, E BLOB, H BLOB, qvec BLOB, tvec BLOB)")
        conn.execute("INSERT INTO cameras VALUES (1, 0, 1000, 1000, ?, 1)", (cam_params.tobytes(),))
        conn.execute("INSERT INTO images VALUES (1, 'frame_00001.jpg', 1)")
        conn.execute("INSERT INTO images VALUES (2, 'frame_00040.jpg', 1)")
        conn.execute("INSERT INTO keypoints VALUES (1, 20, 2, ?)", (uv1.tobytes(),))
        conn.execute("INSERT INTO keypoints VALUES (2, 20, 2, ?)", (uv2.tobytes(),))
        pid = image_ids_to_pair_id(1, 2)
        conn.execute("INSERT INTO matches VALUES (?, 60, 2, ?)", (pid, m_high.tobytes()))
        conn.execute("INSERT INTO two_view_geometries VALUES (?, 60, 2, ?, 2, NULL, ?, NULL, NULL, NULL)", (pid, m_high.tobytes(), E_fold.tobytes()))
        conn.commit()

    purged = filter_verified_matches_by_vio(
        db_path,
        frame_rotations={"frame_00001": R_0, "frame_00040": R_0},
        camera_params=tuple(cam_params),
        sequential_overlap=0,
        frame_chunk_ids={"frame_00001": 0, "frame_00040": 0},
    )
    assert purged == 1


def test_cycle_and_chunk_consensus_purges_cross_chunk_alias(tmp_path):
    """Cross-chunk SO(2) consensus keeps consistent bridges and purges 180-deg aliased edges."""
    from pytorch_lightglue_matcher import filter_matches_by_cycle_and_chunk_consensus, image_ids_to_pair_id
    import cv2

    db_path = tmp_path / "chunk_cons.db"
    # Chunk 0 has yaw 0; Chunk 1 has world yaw +40 deg relative to Chunk 0
    R_c0 = np.eye(3)
    R_c1_true = cv2.Rodrigues(np.array([0.0, np.radians(40.0), 0.0]))[0]
    R_c1_alias = cv2.Rodrigues(np.array([0.0, np.radians(-140.0), 0.0]))[0]

    E_t1, uv1_a, uv2_a, cam_params = _make_calibrated_e_pair(R_c0, R_c1_true)
    E_t2, uv1_b, uv2_b, _ = _make_calibrated_e_pair(R_c0, R_c1_true)
    E_bad, uv1_c, uv2_c, _ = _make_calibrated_e_pair(R_c0, R_c1_alias)

    # Node VIO rotations have R_c1 = I (yaw lost across chunk break) while physical camera had +40 deg
    k_all_0 = np.vstack([uv1_a, uv1_b, uv1_c])
    k_all_1 = np.vstack([uv2_a, uv2_b, uv2_c])
    m_t1 = np.column_stack([np.arange(0, 20), np.arange(0, 20)]).astype(np.uint32)
    m_t2 = np.column_stack([np.arange(20, 40), np.arange(20, 40)]).astype(np.uint32)
    m_bad = np.column_stack([np.arange(40, 60), np.arange(40, 60)]).astype(np.uint32)

    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER, params BLOB, prior_focal_length INTEGER)")
        conn.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
        conn.execute("CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.execute("CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB, config INTEGER, F BLOB, E BLOB, H BLOB, qvec BLOB, tvec BLOB)")
        conn.execute("INSERT INTO cameras VALUES (1, 0, 1000, 1000, ?, 1)", (cam_params.tobytes(),))
        for iid, nm in [(1, "frame_00001.jpg"), (2, "frame_00002.jpg"), (3, "frame_00025.jpg"), (4, "frame_00026.jpg")]:
            conn.execute("INSERT INTO images VALUES (?, ?, 1)", (iid, nm))
            arr = k_all_0 if iid in (1, 2) else k_all_1
            conn.execute("INSERT INTO keypoints VALUES (?, ?, 2, ?)", (iid, len(arr), arr.tobytes()))
        for pid, r_cnt, m_arr, E_m in [
            (image_ids_to_pair_id(1, 3), 20, m_t1, E_t1),
            (image_ids_to_pair_id(2, 4), 20, m_t2, E_t2),
            (image_ids_to_pair_id(1, 4), 20, m_bad, E_bad),
        ]:
            conn.execute("INSERT INTO matches VALUES (?, ?, 2, ?)", (pid, r_cnt, m_arr.tobytes()))
            conn.execute("INSERT INTO two_view_geometries VALUES (?, ?, 2, ?, 2, NULL, ?, NULL, NULL, NULL)", (pid, r_cnt, m_arr.tobytes(), E_m.tobytes()))
        conn.commit()

    purged = filter_matches_by_cycle_and_chunk_consensus(
        db_path,
        frame_rotations={"frame_00001": R_c0, "frame_00002": R_c0, "frame_00025": np.eye(3), "frame_00026": np.eye(3)},
        camera_params=tuple(cam_params),
        frame_chunk_ids={"frame_00001": 0, "frame_00002": 0, "frame_00025": 1, "frame_00026": 1},
    )
    assert purged == 1
    with sqlite3.connect(db_path) as conn:
        kept = {r[0] for r in conn.execute("SELECT pair_id FROM two_view_geometries").fetchall()}
    assert image_ids_to_pair_id(1, 3) in kept
    assert image_ids_to_pair_id(2, 4) in kept
    assert image_ids_to_pair_id(1, 4) not in kept


def test_find_orientation_outlier_frames_catches_yaw_fold_and_tolerates_smooth_drift(tmp_path):
    import cv2
    from colmap_recovery import find_orientation_outlier_frames
    from scene.colmap_loader import rotmat2qvec

    sparse_dir = tmp_path / "sparse"
    sparse_dir.mkdir()
    flip = np.diag([1.0, -1.0, -1.0])
    frame_rotations = {}
    lines = []
    # Frames 0..7: smooth drift (0..21 deg), Frame 8: 85 deg gravity flip, Frames 9..10: 180 deg wall fold
    for i in range(11):
        name = f"frame_{i:05d}.jpg"
        r_arc_gl = cv2.Rodrigues(np.array([0.0, i * 0.15, 0.0]))[0]
        frame_rotations[name] = r_arc_gl
        r_arc_cv = r_arc_gl @ flip
        if i <= 7:
            r_col_c2w = cv2.Rodrigues(np.array([0.0, np.radians(i * 3.0), 0.0]))[0] @ r_arc_cv
        elif i == 8:
            r_col_c2w = r_arc_cv @ cv2.Rodrigues(np.array([np.radians(85.0), 0.0, 0.0]))[0]
        else:
            r_col_c2w = cv2.Rodrigues(np.array([0.0, np.pi, 0.0]))[0] @ r_arc_cv
        r_w2c = r_col_c2w.T
        qvec = rotmat2qvec(r_w2c)
        lines.append(f"{i + 1} {qvec[0]} {qvec[1]} {qvec[2]} {qvec[3]} 0 0 0 1 {name}")
        lines.append("10 10 1")
    (sparse_dir / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    bad = find_orientation_outlier_frames(sparse_dir, frame_rotations, max_gravity_error_deg=25.0, max_yaw_fold_deg=35.0)
    assert set(bad.keys()) == {"frame_00008.jpg", "frame_00009.jpg", "frame_00010.jpg"}
    assert bad["frame_00008.jpg"][0] == "gravity_flip"
    assert bad["frame_00009.jpg"][0] == "yaw_fold"
    assert bad["frame_00010.jpg"][0] == "yaw_fold"


def test_sim3_and_articulation_bridge_alignment():
    from colmap_recovery import compute_submodel_to_main_sim3

    rng = np.random.default_rng(7)
    R_true = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    s_true = 2.5
    t_true = np.array([1.2, -0.4, 3.1], dtype=np.float64)

    sub_imgs, main_imgs = {}, {}
    arc_pos = {}
    for idx in range(6):
        nm = f"frame_{idx:05d}.jpg"
        c_sub = np.array([idx * 0.4, rng.uniform(-0.05, 0.05), 0.2 * (idx % 2)], dtype=np.float64)
        c_main = s_true * (R_true @ c_sub) + t_true
        arc_pos[nm] = c_main * 0.5  # 0.5m per main unit -> 1.25m per sub unit
        r_sub = np.eye(3)
        r_main = R_true @ r_sub
        sub_imgs[nm] = {"t_c2w": c_sub, "R_c2w": r_sub}
        main_imgs[nm] = {"t_c2w": c_main, "R_c2w": r_main}

    # Multi-bridge >= 3
    s3, R3, t3 = compute_submodel_to_main_sim3(main_imgs, sub_imgs, ["frame_00000.jpg", "frame_00001.jpg", "frame_00002.jpg"], ["frame_00003.jpg", "frame_00004.jpg", "frame_00005.jpg"])
    assert abs(s3 - s_true) < 1e-5
    assert np.allclose(R3, R_true, atol=1e-5)
    assert np.allclose(t3, t_true, atol=1e-5)

    # Single-bridge articulation (1 shared + internal continuous steps)
    s1, R1, t1 = compute_submodel_to_main_sim3(
        main_imgs, sub_imgs, ["frame_00001.jpg"],
        ["frame_00002.jpg", "frame_00003.jpg", "frame_00004.jpg", "frame_00005.jpg"],
        frame_positions=arc_pos,
    )
    assert abs(s1 - s_true) < 0.05
    assert np.allclose(R1, R_true, atol=1e-5)
    assert np.allclose(t1, t_true, atol=0.1)


def test_two_hop_expansion_pairs(tmp_path):
    from pytorch_lightglue_matcher import find_two_hop_expansion_pairs, image_ids_to_pair_id

    db_path = tmp_path / "two_hop.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
        conn.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER)")
        for i in range(1, 6):
            conn.execute("INSERT INTO images VALUES (?, ?, 1)", (i, f"frame_{i:05d}.jpg"))
        # 1 connected to 2,3; 4 connected to 2,3 (shares 2 common neighbors with 1!)
        for a, b, r in [(1, 2, 40), (1, 3, 45), (2, 4, 35), (3, 4, 50)]:
            conn.execute("INSERT INTO two_view_geometries VALUES (?, ?)", (image_ids_to_pair_id(a, b), r))
        conn.commit()
    pairs = find_two_hop_expansion_pairs(db_path, target_ids=[1], min_bridge_inliers=20, max_per_node=4, min_common_neighbors=2)
    assert pairs == [(1, 4)]


def test_find_orientation_outlier_small_3frame_chunk_yaw_fold(tmp_path):
    """A 3-frame chunk with 2 consistent frames and 1 45-deg folded frame flags only the folded frame."""
    import cv2
    from colmap_recovery import find_orientation_outlier_frames
    from scene.colmap_loader import rotmat2qvec

    sparse_dir = tmp_path / "sparse"
    sparse_dir.mkdir()
    flip = np.diag([1.0, -1.0, -1.0])
    frame_rotations = {}
    frame_chunk_ids = {}
    lines = []

    # 5 anchor frames in chunk 0 (to establish gravity) + 3 frames in small chunk 1
    specs = [
        (0, 0, 0.0), (1, 0, 2.0), (2, 0, -1.0), (3, 0, 1.0), (4, 0, 0.0),
        (5, 1, 0.0), (6, 1, 45.0), (7, 1, 1.5),
    ]
    for iid, cid, yaw_deg in specs:
        nm = f"frame_{iid:05d}.jpg"
        r_arc_gl = np.eye(3)
        frame_rotations[nm] = r_arc_gl
        frame_chunk_ids[f"frame_{iid:05d}"] = cid
        r_col_c2w = cv2.Rodrigues(np.array([0.0, np.radians(yaw_deg), 0.0]))[0] @ (r_arc_gl @ flip)
        qvec = rotmat2qvec(r_col_c2w.T)
        lines.append(f"{iid + 1} {qvec[0]} {qvec[1]} {qvec[2]} {qvec[3]} 0 0 0 1 {nm}")
        lines.append("10 10 1 20 20 2")
    (sparse_dir / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    bad = find_orientation_outlier_frames(
        sparse_dir, frame_rotations, frame_chunk_ids=frame_chunk_ids,
        max_gravity_error_deg=25.0, max_yaw_fold_deg=35.0,
    )
    assert set(bad.keys()) == {"frame_00006.jpg"}
    assert bad["frame_00006.jpg"][0] == "yaw_fold"


def test_compute_submodel_sim3_ransac_rejects_corrupted_bridges():
    """RANSAC Umeyama recovers exact Sim(3) when 2 of 8 shared cameras are severely corrupted."""
    import cv2
    from colmap_recovery import compute_submodel_to_main_sim3

    rng = np.random.default_rng(42)
    R_true = cv2.Rodrigues(np.array([0.1, -0.7, 0.05]))[0]
    s_true = 0.25
    t_true = np.array([-2.0, 0.5, 1.4], dtype=np.float64)

    sub_imgs, main_imgs = {}, {}
    shared = []
    for idx in range(8):
        nm = f"frame_{idx:05d}.jpg"
        shared.append(nm)
        c_sub = np.array([idx * 1.1, rng.uniform(-0.3, 0.3), np.sin(idx) * 0.8], dtype=np.float64)
        c_main = s_true * (R_true @ c_sub) + t_true
        r_sub = cv2.Rodrigues(np.array([0.05 * idx, 0.1 * idx, 0.0]))[0]
        r_main = R_true @ r_sub
        if idx in (2, 6):
            # Corrupt both position (+5m shift) and orientation (90-deg fold)
            c_main = c_main + np.array([5.0, -2.0, 3.0])
            r_main = cv2.Rodrigues(np.array([0.0, np.pi / 2.0, 0.0]))[0] @ r_main
        sub_imgs[nm] = {"t_c2w": c_sub, "R_c2w": r_sub, "p3d_ids": [1, 2, 3]}
        main_imgs[nm] = {"t_c2w": c_main, "R_c2w": r_main, "p3d_ids": [1, 2, 3]}

    res = compute_submodel_to_main_sim3(main_imgs, sub_imgs, shared, ["frame_00009.jpg"])
    assert res is not None
    s_est, R_est, t_est = res
    assert abs(s_est - s_true) < 1e-3
    assert np.allclose(R_est, R_true, atol=1e-3)
    assert np.allclose(t_est, t_true, atol=1e-3)


def test_compute_submodel_sim3_single_bridge_visual_depth_scale():
    """With 1 shared bridge camera and zero ARCore positions, 3D point depth ratios recover exact Sim(3) scale."""
    import cv2
    from colmap_recovery import compute_submodel_to_main_sim3

    R_true = cv2.Rodrigues(np.array([0.0, 0.6, 0.0]))[0]
    s_true = 0.11
    t_true = np.array([1.5, -0.2, -0.8], dtype=np.float64)

    c_sub = np.array([2.0, 0.1, -1.0], dtype=np.float64)
    c_main = s_true * (R_true @ c_sub) + t_true
    r_sub = np.eye(3)
    r_main = R_true @ r_sub

    rng = np.random.default_rng(11)
    pts_sub_xyz = c_sub + rng.uniform([-3.0, -2.0, 4.0], [3.0, 2.0, 10.0], size=(10, 3))
    pts_main_xyz = s_true * (pts_sub_xyz @ R_true.T) + t_true

    sub_pts = {100 + i: {"xyz": pts_sub_xyz[i]} for i in range(10)}
    main_pts = {200 + i: {"xyz": pts_main_xyz[i]} for i in range(10)}

    sub_imgs = {
        "frame_00430.jpg": {"t_c2w": c_sub, "R_c2w": r_sub, "p3d_ids": [100 + i for i in range(10)]},
        "frame_00431.jpg": {"t_c2w": c_sub + np.array([0.5, 0.0, 0.0]), "R_c2w": r_sub, "p3d_ids": []},
    }
    main_imgs = {
        "frame_00430.jpg": {"t_c2w": c_main, "R_c2w": r_main, "p3d_ids": [200 + i for i in range(10)]},
    }

    res = compute_submodel_to_main_sim3(
        main_imgs, sub_imgs, ["frame_00430.jpg"], ["frame_00431.jpg"],
        frame_positions=None, main_pts=main_pts, sub_pts=sub_pts,
    )
    assert res is not None
    s_est, R_est, t_est = res
    assert abs(s_est - s_true) < 1e-4
    assert np.allclose(R_est, R_true, atol=1e-5)
    assert np.allclose(t_est, t_true, atol=1e-3)


def test_compute_frame_chunks_splits_vio_rotation_relocalization():
    """Large VIO rotation relocalization break (dt=3.5s, dp=0.6m, dR=76 deg) splits chunks, while smooth 25 deg motion does not."""
    import cv2
    from pytorch_lightglue_matcher import compute_frame_chunks

    names = ["frame_00000.jpg", "frame_00001.jpg", "frame_00002.jpg"]
    timestamps = {
        "frame_00000.jpg": 1_000_000_000,
        "frame_00001.jpg": 4_700_000_000,   # dt = 3.7s
        "frame_00002.jpg": 8_200_000_000,   # dt = 3.5s
    }
    positions = {
        "frame_00000.jpg": np.array([0.0, 0.0, 0.0]),
        "frame_00001.jpg": np.array([0.11, 0.0, 0.0]),  # dp = 0.11m
        "frame_00002.jpg": np.array([0.71, 0.0, 0.0]),  # dp = 0.60m
    }
    rotations = {
        "frame_00000.jpg": np.eye(3),
        "frame_00001.jpg": cv2.Rodrigues(np.array([0.0, np.radians(25.0), 0.0]))[0],
        "frame_00002.jpg": cv2.Rodrigues(np.array([0.0, np.radians(101.0), 0.0]))[0],  # dR = 76 deg
    }
    chunks = compute_frame_chunks(names, timestamps, positions, frame_rotations=rotations)
    assert chunks["frame_00000"] == 0
    assert chunks["frame_00001"] == 0
    assert chunks["frame_00002"] == 1


def test_compute_submodel_sim3_crosschecks_noisy_visual_scale_against_chords():
    """With 1 bridge and only 6 noisy visual depth ratios (~1.0 vs true 0.165), chord scale wins cleanly."""
    import cv2
    from colmap_recovery import compute_submodel_to_main_sim3

    R_true = cv2.Rodrigues(np.array([0.0, 0.4, 0.0]))[0]
    s_true = 0.165
    t_true = np.array([1.0, -0.3, 0.5], dtype=np.float64)

    sub_imgs, main_imgs, arc_pos = {}, {}, {}
    pts_sub, pts_main = {}, {}
    rng = np.random.default_rng(19)
    for idx in range(5):
        nm = f"frame_{idx:05d}.jpg"
        c_sub = np.array([idx * 1.5, 0.1 * (idx % 2), 0.3 * idx], dtype=np.float64)
        c_main = s_true * (R_true @ c_sub) + t_true
        arc_pos[nm] = c_main * 1.0  # 1m per main unit
        p_ids = list(range(10, 16)) if idx == 0 else []
        sub_imgs[nm] = {"t_c2w": c_sub, "R_c2w": np.eye(3), "p3d_ids": p_ids}
        if idx == 0:
            main_imgs[nm] = {"t_c2w": c_main, "R_c2w": R_true, "p3d_ids": p_ids}
        elif idx >= 3:
            # Add extra main frames so main_chord_scale is well-defined
            main_imgs[nm] = {"t_c2w": c_main, "R_c2w": R_true, "p3d_ids": []}

    # Give the 6 shared 3D depth points a 6x inflated visual ratio (s_vis ~ 1.0 instead of 0.165)
    c0_s = sub_imgs["frame_00000.jpg"]["t_c2w"]
    c0_m = main_imgs["frame_00000.jpg"]["t_c2w"]
    for pid in range(10, 16):
        vec = rng.uniform([-0.5, -0.5, 2.0], [0.5, 0.5, 3.0])
        pts_sub[pid] = {"xyz": c0_s + vec}
        pts_main[pid] = {"xyz": c0_m + 1.0 * vec}

    res = compute_submodel_to_main_sim3(
        main_imgs, sub_imgs, ["frame_00000.jpg"], ["frame_00001.jpg", "frame_00002.jpg"],
        frame_positions=arc_pos, main_pts=pts_main, sub_pts=pts_sub,
    )
    assert res is not None
    s_est, R_est, t_est = res
    assert abs(s_est - s_true) < 0.01
    assert np.allclose(R_est, R_true, atol=1e-5)
    assert np.allclose(t_est, t_true, atol=0.05)


def test_dinov2_oom_halves_batch_size_and_records_timing(tmp_path, monkeypatch):
    """ensure_dinov2_region_embeddings halves batch size on CUDA OOM and populates atomic timings."""
    import types
    import cv2
    import torch
    import dinov2_retrieval

    img_dir = tmp_path / "images"
    img_dir.mkdir()
    img_paths = []
    for i in range(4):
        p = img_dir / f"frame_{i:05d}.jpg"
        cv2.imwrite(str(p), np.full((64, 64, 3), 80 + i * 20, dtype=np.uint8))
        img_paths.append(p)

    seen_batches = []

    class _FakeModel:
        def to(self, _dev):
            return self

        def eval(self):
            return self

        def __call__(self, pixel_values):
            bs = int(pixel_values.shape[0])
            seen_batches.append(bs)
            if bs > 2:
                raise torch.cuda.OutOfMemoryError("simulated OOM")
            # (B, 1 + 16*16, 384) tokens
            tok = torch.ones((bs, 1 + 256, 384), dtype=torch.float32)
            return types.SimpleNamespace(last_hidden_state=tok)

    monkeypatch.setattr(dinov2_retrieval, "_load_dinov2_model", lambda _dev: _FakeModel())
    timings = {}
    stems, emb = dinov2_retrieval.ensure_dinov2_region_embeddings(
        tmp_path, img_paths, batch_size=4, timings_out=timings
    )
    assert seen_batches[0] == 4
    assert all(b <= 2 for b in seen_batches[1:])
    assert stems == [p.stem for p in img_paths]
    assert emb.shape == (4, 7, 384)
    assert timings["dinov2_embedding_s"] >= 0.0
    assert timings["dinov2_cache_hit"] == 0.0

    # Subsequent call hits cache and reports cache_hit=1.0
    timings_cached = {}
    stems2, emb2 = dinov2_retrieval.ensure_dinov2_region_embeddings(
        tmp_path, img_paths, batch_size=4, timings_out=timings_cached
    )
    assert stems2 == stems
    assert emb2.shape == emb.shape
    assert timings_cached["dinov2_cache_hit"] == 1.0


def test_lightglue_timings_out_records_atomic_substeps(tmp_path, monkeypatch):
    """run_pytorch_lightglue_matcher records atomic timings_out keys cleanly on a minimal DB."""
    import sqlite3
    import subprocess
    import torch
    import pytorch_lightglue_matcher as plg

    db_path = tmp_path / "test.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER, params BLOB, prior_focal_length INTEGER)")
        conn.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER, prior_qw REAL, prior_qx REAL, prior_qy REAL, prior_qz REAL, prior_tx REAL, prior_ty REAL, prior_tz REAL)")
        conn.execute("CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.execute("CREATE TABLE descriptors (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.execute("CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB, config INTEGER, F BLOB, E BLOB, H BLOB, qvec BLOB, tvec BLOB)")
        cam_params = np.array([1000.0, 320.0, 240.0], dtype=np.float64).tobytes()
        conn.execute("INSERT INTO cameras VALUES (1, 0, 640, 480, ?, 1)", (cam_params,))
        kpts = np.zeros((20, 6), dtype=np.float32)
        kpts[:, :2] = np.linspace(10.0, 200.0, 20)[:, None]
        descs = np.full((20, 128), 32, dtype=np.uint8)
        for iid in (1, 2):
            conn.execute("INSERT INTO images VALUES (?, ?, 1, 1, 0, 0, 0, 0, 0, 0)", (iid, f"frame_{iid:05d}.jpg"))
            conn.execute("INSERT INTO keypoints VALUES (?, 20, 6, ?)", (iid, kpts.tobytes()))
            conn.execute("INSERT INTO descriptors VALUES (?, 20, 128, ?)", (iid, descs.tobytes()))
        conn.commit()

    class _FakeMatcher:
        def __call__(self, inputs):
            pairs = torch.stack([torch.arange(15), torch.arange(15)], dim=1)
            return {"matches": [pairs]}

    monkeypatch.setattr(plg, "get_lightglue_matcher", lambda **kwargs: _FakeMatcher())
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kwargs: type("R", (), {"returncode": 0})(),
    )

    timings = {}
    plg.run_pytorch_lightglue_matcher(
        db_path, pairs=[(1, 2)], min_matches=10, device="cpu", timings_out=timings
    )
    for key in (
        "db_load_s",
        "gpu_prestage_s",
        "lightglue_inference_s",
        "geometric_verifier_s",
        "vio_rot_filter_s",
        "cycle_chunk_filter_s",
        "total_s",
    ):
        assert key in timings
        assert timings[key] >= 0.0
    assert timings["pairs_requested"] == 1.0
    assert timings["pairs_matched"] == 1.0


def test_compute_frame_chunks_splits_relocalization_snap_not_inplace_turn():
    """Splits ARCore snap (dt=0.87s, dp=0.60m, dR=48.5d), keeps in-place turn and normal walk."""
    import cv2
    from pytorch_lightglue_matcher import compute_frame_chunks

    names = ["frame_00000.jpg", "frame_00001.jpg", "frame_00002.jpg", "frame_00003.jpg"]
    timestamps = {
        "frame_00000.jpg": 1_000_000_000,
        "frame_00001.jpg": 1_530_000_000,  # +0.53s normal walk
        "frame_00002.jpg": 2_060_000_000,  # +0.53s in-place turn (dp=0.05m, dR=48.5d)
        "frame_00003.jpg": 2_930_000_000,  # +0.87s relocalization snap (dp=0.60m, dR=48.5d)
    }
    positions = {
        "frame_00000.jpg": np.array([0.0, 0.0, 0.0]),
        "frame_00001.jpg": np.array([0.12, 0.0, 0.0]),
        "frame_00002.jpg": np.array([0.17, 0.0, 0.0]),
        "frame_00003.jpg": np.array([0.77, 0.0, 0.0]),
    }
    rotations = {
        "frame_00000.jpg": np.eye(3),
        "frame_00001.jpg": cv2.Rodrigues(np.array([0.0, np.radians(15.0), 0.0]))[0],
        "frame_00002.jpg": cv2.Rodrigues(np.array([0.0, np.radians(63.5), 0.0]))[0],
        "frame_00003.jpg": cv2.Rodrigues(np.array([0.0, np.radians(112.0), 0.0]))[0],
    }
    chunks = compute_frame_chunks(names, timestamps, positions, frame_rotations=rotations)
    assert chunks["frame_00000"] == 0
    assert chunks["frame_00001"] == 0
    assert chunks["frame_00002"] == 0
    assert chunks["frame_00003"] == 1


def test_vio_filter_rejects_same_chunk_high_inlier_calibrated_34deg_pair(tmp_path):
    """Calibrated (config=2) high-inlier same-chunk pair with 34.6 deg error must be purged (scan_2)."""
    import cv2
    from pytorch_lightglue_matcher import filter_verified_matches_by_vio, image_ids_to_pair_id

    db_path = tmp_path / "calibrated_34deg.db"
    R_0 = np.eye(3)
    R_twist = cv2.Rodrigues(np.array([0.26, 0.54, 0.0]))[0]  # ~34.5 deg total rotation error
    E_bad, uv1, uv2, cam_params = _make_calibrated_e_pair(R_0, R_0, R_est_override=R_twist)
    idx = np.arange(20)
    m_high = np.column_stack([np.tile(idx, 3), np.tile(idx, 3)]).astype(np.uint32)

    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER, params BLOB, prior_focal_length INTEGER)")
        conn.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
        conn.execute("CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.execute("CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB, config INTEGER, F BLOB, E BLOB, H BLOB, qvec BLOB, tvec BLOB)")
        conn.execute("INSERT INTO cameras VALUES (1, 0, 1000, 1000, ?, 1)", (cam_params.tobytes(),))
        conn.execute("INSERT INTO images VALUES (1, 'frame_00000.jpg', 1)")
        conn.execute("INSERT INTO images VALUES (2, 'frame_00344.jpg', 1)")
        conn.execute("INSERT INTO keypoints VALUES (1, 20, 2, ?)", (uv1.tobytes(),))
        conn.execute("INSERT INTO keypoints VALUES (2, 20, 2, ?)", (uv2.tobytes(),))
        pid = image_ids_to_pair_id(1, 2)
        conn.execute("INSERT INTO matches VALUES (?, 60, 2, ?)", (pid, m_high.tobytes()))
        conn.execute("INSERT INTO two_view_geometries VALUES (?, 60, 2, ?, 2, NULL, ?, NULL, NULL, NULL)", (pid, m_high.tobytes(), E_bad.tobytes()))
        conn.commit()

    purged = filter_verified_matches_by_vio(
        db_path,
        frame_rotations={"frame_00000": R_0, "frame_00344": R_0},
        camera_params=tuple(cam_params),
        max_rot_discrepancy_deg=30.0,
        sequential_overlap=0,
        frame_chunk_ids={"frame_00000": 0, "frame_00344": 0},
    )
    assert purged == 1


def test_find_orientation_outlier_ignores_arcore_vio_snap_but_catches_colmap_fold(tmp_path):
    """Smooth COLMAP across an ARCore VIO snap is preserved; genuine COLMAP wall fold is flagged."""
    import cv2
    from colmap_recovery import find_orientation_outlier_frames
    from scene.colmap_loader import rotmat2qvec

    sparse_dir = tmp_path / "sparse"
    sparse_dir.mkdir()
    flip = np.diag([1.0, -1.0, -1.0])
    frame_rotations = {}
    frame_chunk_ids = {}
    lines = []

    # Chunk 0: frames 0..4 normal, then at frame 5 ARCore snaps +48 deg while COLMAP rotates smoothly +12 deg.
    # Frames 5..9 remain smooth in both COLMAP and ARCore.
    # Frames 10..11 in chunk 0 have a genuine COLMAP 180 deg wall fold while ARCore stays smooth.
    for i in range(12):
        nm = f"frame_{i:05d}.jpg"
        frame_chunk_ids[f"frame_{i:05d}"] = 0
        col_yaw_deg = i * 12.0
        if i <= 4:
            arc_yaw_deg = col_yaw_deg
        elif i <= 9:
            arc_yaw_deg = col_yaw_deg + 48.0
        else:
            arc_yaw_deg = col_yaw_deg + 48.0
            col_yaw_deg = col_yaw_deg + 180.0

        frame_rotations[nm] = cv2.Rodrigues(np.array([0.0, np.radians(arc_yaw_deg), 0.0]))[0]
        r_col_c2w = cv2.Rodrigues(np.array([0.0, np.radians(col_yaw_deg), 0.0]))[0] @ flip
        qvec = rotmat2qvec(r_col_c2w.T)
        lines.append(f"{i + 1} {qvec[0]} {qvec[1]} {qvec[2]} {qvec[3]} 0 0 0 1 {nm}")
        lines.append("10 10 1 20 20 2")

    (sparse_dir / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    bad = find_orientation_outlier_frames(
        sparse_dir, frame_rotations, frame_chunk_ids=frame_chunk_ids,
        max_gravity_error_deg=25.0, max_yaw_fold_deg=35.0,
    )
    assert set(bad.keys()) == {"frame_00010.jpg", "frame_00011.jpg"}
    assert all(tag == "yaw_fold" for tag, _ in bad.values())


def test_compute_submodel_to_main_sim3_from_3d_corrs_recovers_exact_sim3(tmp_path):
    """3D-3D correspondence Sim(3) fallback aligns a 0-shared sub-model via verified 2D-2D DB matches."""
    import cv2
    from colmap_recovery import compute_submodel_to_main_sim3_from_3d_corrs
    from pytorch_lightglue_matcher import image_ids_to_pair_id

    R_true = cv2.Rodrigues(np.array([0.0, -0.55, 0.0]))[0]
    s_true = 1.8
    t_true = np.array([2.5, -0.7, 1.1], dtype=np.float64)

    rng = np.random.default_rng(101)
    pts_sub_xyz = rng.uniform([-2.0, -1.0, 1.0], [2.0, 1.5, 5.0], size=(24, 3))
    pts_main_xyz = s_true * (pts_sub_xyz @ R_true.T) + t_true

    sub_pts = {100 + i: {"xyz": pts_sub_xyz[i]} for i in range(24)}
    main_pts = {200 + i: {"xyz": pts_main_xyz[i]} for i in range(24)}

    sub_imgs = {
        "frame_00001.jpg": {"t_c2w": np.zeros(3), "R_c2w": np.eye(3), "p3d_ids": [100 + i for i in range(24)]},
    }
    main_imgs = {
        "frame_00050.jpg": {"t_c2w": t_true, "R_c2w": R_true, "p3d_ids": [200 + i for i in range(24)]},
    }

    db_path = tmp_path / "sim3_3d.db"
    id_to_name = {1: "frame_00001.jpg", 2: "frame_00050.jpg"}
    matches = np.column_stack([np.arange(24), np.arange(24)]).astype(np.uint32)
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.execute("INSERT INTO two_view_geometries VALUES (?, 24, 2, ?)", (image_ids_to_pair_id(1, 2), matches.tobytes()))
        conn.commit()

    res = compute_submodel_to_main_sim3_from_3d_corrs(
        main_imgs, sub_imgs, main_pts, sub_pts, db_path, id_to_name, frame_rotations=None
    )
    assert res is not None
    s_est, R_est, t_est = res
    assert abs(s_est - s_true) < 1e-4
    assert np.allclose(R_est, R_true, atol=1e-4)
    assert np.allclose(t_est, t_true, atol=1e-4)


def test_run_image_only_colmap_retries_on_pass1_collapse(tmp_path, monkeypatch):
    """When Pass 1 collapses to 6 frames on a 20-image connected DB, multi-model retry recovers it."""
    import torch
    import pytorch_lightglue_matcher as lightglue
    import colmap_recovery
    from pytorch_lightglue_matcher import image_ids_to_pair_id

    images_dir = tmp_path / "images"
    images_dir.mkdir()
    files = []
    for i in range(20):
        p = images_dir / f"frame_{i:05d}.jpg"
        p.write_bytes(b"img")
        files.append(p)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(lightglue, "run_pytorch_lightglue_matcher", lambda *a, **kw: 19)
    monkeypatch.setattr(colmap_recovery, "augment_difficult_frames_sift", lambda *a, **kw: 0)
    monkeypatch.setattr(
        colmap_recovery,
        "recover_unregistered_submodels",
        lambda *a, **kw: (kw["main_bin_dir"], tmp_path / "work" / "text_models_retry1" / "0"),
    )

    mapper_calls = []

    def fake_run_colmap(cmd):
        sub = cmd[1]
        if sub == "feature_extractor":
            db_path = Path(cmd[cmd.index("--database_path") + 1])
            with sqlite3.connect(db_path) as conn:
                conn.execute("CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER, params BLOB, prior_focal_length INTEGER)")
                conn.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
                conn.execute("CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
                conn.execute("CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
                conn.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB, config INTEGER, F BLOB, E BLOB, H BLOB, qvec BLOB, tvec BLOB)")
                conn.execute("INSERT INTO cameras VALUES (1, 0, 100, 100, X'00', 1)")
                for idx, f in enumerate(files, 1):
                    conn.execute("INSERT INTO images VALUES (?, ?, 1)", (idx, f.name))
                    conn.execute("INSERT INTO keypoints VALUES (?, 300, 6, X'00')", (idx,))
                # Chain all 20 images into one connected component of 20
                for idx in range(1, 20):
                    pid = image_ids_to_pair_id(idx, idx + 1)
                    conn.execute("INSERT INTO two_view_geometries VALUES (?, 30, 2, X'00', 2, NULL, NULL, NULL, NULL, NULL)", (pid,))
                conn.commit()
        elif sub == "mapper":
            mapper_calls.append(cmd)
            out_dir = Path(cmd[cmd.index("--output_path") + 1])
            is_retry1 = "mapper_models_retry1" in str(out_dir)
            m_dir = out_dir / "0"
            m_dir.mkdir(parents=True, exist_ok=True)
            (m_dir / "cameras.bin").write_bytes(b"cam")
            # Initial Pass 1 collapses to 6 frames; retry1 recovers all 20
            cnt = 20 if is_retry1 else 6
            (m_dir / "images.txt").write_text(str(cnt), encoding="utf-8")
        elif sub == "model_converter":
            in_dir = Path(cmd[cmd.index("--input_path") + 1])
            out_dir = Path(cmd[cmd.index("--output_path") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            cnt = int((in_dir / "images.txt").read_text(encoding="utf-8")) if (in_dir / "images.txt").exists() else 6
            rows = []
            for idx in range(cnt):
                rows.append(f"{idx + 1} 1 0 0 0 0 0 0 1 frame_{idx:05d}.jpg")
                rows.append("10 10 1")
            (out_dir / "images.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")

    monkeypatch.setattr(step_colmap, "_run_colmap", fake_run_colmap)

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    largest_model, _ = step_colmap.run_image_only_colmap(images_dir, files, work_dir, matcher="exhaustive")

    assert len(mapper_calls) == 2
    assert mapper_calls[0][mapper_calls[0].index("--Mapper.multiple_models") + 1] == "0"
    assert mapper_calls[1][mapper_calls[1].index("--Mapper.multiple_models") + 1] == "1"
    assert len(step_colmap.parse_images_txt(largest_model / "images.txt")) == 20






