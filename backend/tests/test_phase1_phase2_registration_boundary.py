import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import step_colmap
import step_depth


def test_phase1_outputs_require_exact_registered_unregistered_partition(tmp_path, monkeypatch):
    scan = tmp_path
    result_path = scan / "ingestion_results.json"
    result_path.write_text(json.dumps({
        "source_format": "colmap",
        "poses_format": "colmap",
        "colmap_model_path": "sparse/0",
    }))
    images = scan / "images"
    images.mkdir()
    registered_image = images / "registered.jpg"
    unregistered_image = images / "unregistered.jpg"
    registered_image.touch()
    unregistered_image.touch()
    sparse = scan / "sparse" / "0"
    sparse.mkdir(parents=True)
    (sparse / "images.txt").write_text("registered", encoding="utf-8")
    (sparse / "points3D.ply").touch()
    (scan / "metric_scale.json").write_text(json.dumps({
        "available": False,
        "scale_applied_to_colmap_geometry": False,
        "output_coordinate_units": "COLMAP units",
    }))

    registered_folder = scan / "registered_frames"
    unregistered_folder = scan / "unregistered_frames"
    registered_folder.mkdir()
    unregistered_folder.mkdir()
    (registered_folder / registered_image.name).touch()
    (unregistered_folder / unregistered_image.name).touch()
    frame_matches = scan / step_colmap.FRAME_MATCHES_DIRNAME
    (frame_matches / "frames").mkdir(parents=True)
    frame_metadata = {}
    for name in (registered_image.name, unregistered_image.name):
        metadata_path = Path("frames") / f"{Path(name).stem}.json"
        (frame_matches / metadata_path).write_text("{}", encoding="utf-8")
        frame_metadata[name] = {"metadata": metadata_path.as_posix()}
    (frame_matches / "index.json").write_text(json.dumps({
        "schema_version": 1,
        "source_format": "colmap",
        "database": None,
        "frames": frame_metadata,
    }))

    def image_files(folder):
        folder = Path(folder)
        return {
            "images": [registered_image, unregistered_image],
            "registered_frames": [registered_folder / registered_image.name],
            "unregistered_frames": [unregistered_folder / unregistered_image.name],
        }.get(folder.name, [])

    monkeypatch.setattr(step_colmap, "_image_files", image_files)
    monkeypatch.setattr(step_colmap, "parse_images_txt", lambda _: {"registered.jpg": {}})
    monkeypatch.setattr(step_colmap, "_phase1_input_signature", lambda *args, **kwargs: "current")
    manifest = {
        "stage_version": step_colmap.COLMAP_STAGE_VERSION,
        "input_signature": "current",
        "pair_search_method": "exhaustive",
        "image_names": ["registered.jpg", "unregistered.jpg"],
        "registered_image_names": ["registered.jpg"],
        "unregistered_image_names": ["unregistered.jpg"],
        "preserves_unregistered_images": True,
    }
    (scan / step_colmap.COLMAP_STAGE_MANIFEST).write_text(json.dumps(manifest))

    assert step_colmap._scene_outputs_current(scan, result_path)

    manifest["unregistered_image_names"] = []
    (scan / step_colmap.COLMAP_STAGE_MANIFEST).write_text(json.dumps(manifest))
    assert not step_colmap._scene_outputs_current(scan, result_path)


def test_phase1_signature_changes_when_source_image_or_metadata_changes(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    image = images / "frame.jpg"
    image.write_bytes(b"image-v1")
    source_transforms = tmp_path / "source_transforms.json"
    source_transforms.write_text("metadata-v1")
    transforms_path = tmp_path / "transforms.json"
    transforms_path.write_text("filtered-output")
    monkeypatch.setattr(step_colmap, "load_ingestion_result", lambda _: (
        {"source_format": "arcore"}, images, transforms_path))

    initial = step_colmap._phase1_input_signature(tmp_path, tmp_path / "result.json", "spatial")
    image.write_bytes(b"image-v2")
    changed_image = step_colmap._phase1_input_signature(
        tmp_path, tmp_path / "result.json", "spatial")
    source_transforms.write_text("metadata-v2")
    changed_metadata = step_colmap._phase1_input_signature(
        tmp_path, tmp_path / "result.json", "spatial")

    assert initial != changed_image
    assert changed_image != changed_metadata


def test_phase2_uses_only_registered_images_and_reports_all_unregistered(tmp_path, monkeypatch):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        (image_dir / name).write_bytes(b"image")
    sparse = tmp_path / "sparse" / "0"
    sparse.mkdir(parents=True)
    (sparse / "images.txt").touch()
    frames = [
        {"file_path": f"images/{name}", "transform_matrix": np.eye(4).tolist()}
        for name in ("a.jpg", "b.jpg")
    ]
    monkeypatch.setattr(step_depth, "_scene_manifest", lambda _: SimpleNamespace(frames=frames))
    monkeypatch.setattr(step_depth, "parse_images_txt", lambda _: {"a.jpg": {}})
    w2c = np.eye(4, dtype=np.float32)[None]
    intrinsics = np.eye(3, dtype=np.float32)[None]
    monkeypatch.setattr(step_depth, "build_da3_poses", lambda *_: (w2c, intrinsics, ["a.jpg"]))
    monkeypatch.setattr(step_depth, "validate_poses", lambda *_: {"max_ortho_err": 0.0})

    _, names, _, _, _, unregistered = step_depth._load_registered_pose_inputs(tmp_path)

    assert names == ["a.jpg"]
    assert unregistered == ["b.jpg", "c.jpg"]


def test_phase2_direct_colmap_model_supplies_registered_scene_metadata(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "registered.jpg").touch()
    (images / "unregistered.jpg").touch()
    (tmp_path / "ingestion_results.json").write_text(json.dumps({
        "source_format": "colmap",
        "poses_format": "colmap",
    }))
    sparse = tmp_path / "sparse" / "0"
    sparse.mkdir(parents=True)
    (sparse / "cameras.txt").write_text("1 PINHOLE 640 480 500 500 320 240\n")
    (sparse / "images.txt").write_text(
        "1 1 0 0 0 0 0 0 1 registered.jpg\n10 10 -1\n"
    )

    scene, names, w2c, intrinsics, _, unregistered = step_depth._load_registered_pose_inputs(tmp_path)

    assert names == ["registered.jpg"]
    assert scene.names == names
    assert unregistered == ["unregistered.jpg"]
    np.testing.assert_allclose(w2c[0], np.eye(4))
    np.testing.assert_allclose(intrinsics[0], [[500, 0, 320], [0, 500, 240], [0, 0, 1]])


def test_phase2_direct_colmap_rejects_distorted_camera(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "registered.jpg").touch()
    (tmp_path / "ingestion_results.json").write_text(json.dumps({"source_format": "colmap"}))
    sparse = tmp_path / "sparse" / "0"
    sparse.mkdir(parents=True)
    (sparse / "cameras.txt").write_text("1 SIMPLE_RADIAL 640 480 500 320 240 0.01\n")
    (sparse / "images.txt").write_text(
        "1 1 0 0 0 0 0 0 1 registered.jpg\n10 10 -1\n"
    )

    with pytest.raises(ValueError, match="zero-distortion pinhole"):
        step_depth._scene_manifest(tmp_path)


def test_phase2_rejects_missing_or_empty_colmap_model(tmp_path, monkeypatch):
    monkeypatch.setattr(step_depth, "_scene_manifest", lambda _: SimpleNamespace(frames=[]))
    with pytest.raises(FileNotFoundError, match="COLMAP image model missing"):
        step_depth._load_registered_pose_inputs(tmp_path)

    image_model = tmp_path / "sparse" / "0" / "images.txt"
    image_model.parent.mkdir(parents=True)
    image_model.touch()
    with pytest.raises(ValueError, match="no registered images"):
        step_depth._load_registered_pose_inputs(tmp_path)


def test_phase2_rejects_bad_depth_shapes_and_nonfinite_maps():
    class Images:
        def __getitem__(self, index):
            return np.zeros((5, 7, 3), dtype=np.uint8)

    images = Images()

    with pytest.raises(step_depth.DepthEstimationError, match=r"expected \(5, 7\)"):
        step_depth._validate_depth_outputs([np.ones((7, 5))], images, ["frame.jpg"])
    invalid = np.ones((5, 7), dtype=np.float32)
    invalid[2, 3] = np.nan
    with pytest.raises(step_depth.DepthEstimationError, match="non-finite"):
        step_depth._validate_depth_outputs([invalid], images, ["frame.jpg"])
    cleaned = np.zeros((5, 7), dtype=np.float32)
    assert np.array_equal(
        step_depth._validate_depth_outputs([cleaned], images, ["frame.jpg"], allow_zero=True)[0],
        cleaned,
    )


def test_da3_single_view_failure_is_not_replaced_with_synthetic_depth():
    estimator = object.__new__(step_depth.DepthPriorEstimator)
    estimator.min_depth = 0.2
    estimator.max_depth = 15.0
    estimator.max_invalid_depth_frac = 0.05
    estimator._use_da3 = True

    class BrokenModel:
        def inference(self, *_args, **_kwargs):
            raise RuntimeError("inference failed")

    estimator._da3_model = BrokenModel()
    with pytest.raises(step_depth.DepthEstimationError, match="single-view inference failed"):
        estimator.estimate_depth(np.zeros((5, 7, 3), dtype=np.uint8))


def test_phase2_cache_requires_manifest_identity_and_every_valid_map(tmp_path):
    depth = tmp_path / "depth"
    raw = depth / "_raw_depth_maps"
    raw.mkdir(parents=True)
    (depth / step_depth.ALIGNMENT_FILENAME).write_text("{}")
    names = ["a.jpg", "b.jpg"]
    for name in names:
        np.save(raw / f"{Path(name).stem}.npy", np.ones((5, 7), dtype=np.float16))
    (depth / step_depth.PHASE2_MANIFEST_FILENAME).write_text(json.dumps({
        "cache_schema": step_depth.PHASE2_CACHE_SCHEMA,
        "run_signature": "same",
        "model_revision": "commit",
        "normal_model_revision": "normal-commit",
        "image_names": names,
        "local_alignment_complete": True,
        "depth_rejected_image_names": [],
        "raw_complete": True,
    }))
    (tmp_path / "depth_rejected_frames").mkdir()

    assert step_depth._phase2_cache_state(tmp_path, names, "same")["raw"]
    (raw / "b.npy").unlink()
    assert not step_depth._phase2_cache_state(tmp_path, names, "same")["raw"]
    assert not step_depth._phase2_cache_state(tmp_path, names, "changed")["raw"]


def test_stablenormal_turbo_cache_revision_tracks_the_loaded_checkpoint(monkeypatch):
    calls = []

    def cached_revision(model_id):
        calls.append(model_id)
        return "yoso-commit" if model_id == "Stable-X/yoso-normal-v0-3" else None

    monkeypatch.setattr(step_depth, "_cached_hf_revision", cached_revision)

    assert step_depth._cached_stablenormal_revision() == "yoso-commit"
    assert calls == ["Stable-X/yoso-normal-v0-3"]


def test_phase2_signature_tracks_images_poses_intrinsics_and_settings(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    (images / "frame.jpg").write_bytes(b"image")
    sparse = tmp_path / "sparse" / "0"
    sparse.mkdir(parents=True)
    for name in ("cameras.txt", "images.txt", "points3D.txt"):
        (sparse / name).write_text(name)
    monkeypatch.setattr(step_depth, "_phase2_code_identity", lambda: {"code": "fixed"})
    w2c = np.eye(4, dtype=np.float32)[None]
    intrinsics = np.eye(3, dtype=np.float32)[None]
    settings = {"process_res": 756}
    signature = step_depth._phase2_run_signature(
        tmp_path, ["frame.jpg"], w2c, intrinsics, settings, model_revision="commit")

    pose_changed = w2c.copy()
    pose_changed[0, 0, 3] = 1
    settings_changed = {"process_res": 504}
    assert signature != step_depth._phase2_run_signature(
        tmp_path, ["frame.jpg"], pose_changed, intrinsics, settings, model_revision="commit")
    assert signature != step_depth._phase2_run_signature(
        tmp_path, ["frame.jpg"], w2c, intrinsics, settings_changed, model_revision="commit")
    (images / "frame.jpg").write_bytes(b"changed image")
    assert signature != step_depth._phase2_run_signature(
        tmp_path, ["frame.jpg"], w2c, intrinsics, settings, model_revision="commit")
